"""Download and load the official WDC Block benchmark."""

from __future__ import annotations

import hashlib
import json
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

BASE_URL = "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-block"
DATASET_CODES = {"small": "s", "medium": "m", "large": "l"}
DEV_CODES = {"small": "s", "medium": "m", "large": "l"}


@dataclass
class WDCBlockData:
    table_a: pd.DataFrame
    table_b: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    archive_path: Path
    archive_sha256: str
    dataset_size: str
    development_size: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _url(dataset_size: str, development_size: str) -> str:
    if dataset_size not in DATASET_CODES or development_size not in DEV_CODES:
        raise ValueError("dataset_size and development_size must be small, medium or large.")
    name = f"wdcproducts80cc20rnd050un_block_{DATASET_CODES[dataset_size]}_train_{DEV_CODES[development_size]}.zip"
    return f"{BASE_URL}/{name}"


def download_wdc_block(
    output_dir: str | Path = "data/raw/wdc_block",
    dataset_size: str = "small",
    development_size: str = "small",
    force: bool = False,
) -> tuple[Path, dict[str, Any]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    url = _url(dataset_size, development_size)
    archive = output_dir / url.rsplit("/", 1)[-1]
    manifest_path = output_dir / (archive.stem + ".manifest.json")

    # Reuse an existing archive only when a prior downloader manifest proves
    # that its URL, byte count and digest match the current file.
    prior_manifest: dict[str, Any] = {}
    prior_download_verified = False
    if archive.exists() and manifest_path.exists():
        try:
            prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            archive_digest = _sha256(archive)
            with zipfile.ZipFile(archive) as zipped:
                archive_is_valid_zip = zipped.testzip() is None
            prior_download_verified = (
                archive_is_valid_zip
                and prior_manifest.get("source_verified") is True
                and prior_manifest.get("source_url") == url
                and prior_manifest.get("archive") == archive.name
                and prior_manifest.get("sha256") == archive_digest
                and prior_manifest.get("archive_size_bytes") == archive.stat().st_size
            )
        except (OSError, ValueError, zipfile.BadZipFile, json.JSONDecodeError):
            prior_download_verified = False

    downloaded = force or not prior_download_verified
    if downloaded:
        request = Request(url, headers={"User-Agent": "Product-Entity-Resolution/1.0"})
        temporary = archive.with_suffix(archive.suffix + ".part")
        try:
            with urlopen(request, timeout=60) as response, temporary.open("wb") as target:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
            if temporary.stat().st_size == 0:
                raise RuntimeError("The downloaded WDC Block archive is empty.")
            with zipfile.ZipFile(temporary) as zipped:
                bad_file = zipped.testzip()
                if bad_file:
                    raise RuntimeError(f"WDC Block archive failed integrity check: {bad_file}")
            temporary.replace(archive)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    try:
        with zipfile.ZipFile(archive) as zipped:
            bad_file = zipped.testzip()
            if bad_file:
                raise RuntimeError(f"Existing WDC Block archive failed integrity check: {bad_file}")
    except zipfile.BadZipFile as exc:
        raise RuntimeError("WDC Block archive is not a valid ZIP file; download it again.") from exc

    digest = _sha256(archive)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if downloaded:
        manifest = {
            "dataset": "WDC Block",
            "dataset_size": dataset_size,
            "development_size": development_size,
            "source_url": url,
            "retrieved_at_utc": now,
            "archive": archive.name,
            "archive_size_bytes": archive.stat().st_size,
            "sha256": digest,
            "source_verified": True,
            "retrieval_action": "downloaded",
        }
    else:
        manifest = dict(prior_manifest)
        manifest["last_verified_at_utc"] = now
        manifest["retrieval_action"] = "reused_verified_download"

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return archive, manifest

def _kind(name: str) -> str | None:
    stem = Path(name).stem.lower().replace("-", "_")
    stem = re.sub(r"[^a-z0-9_]+", "", stem)
    if "tablea" in stem or "table_a" in stem or stem in {"a", "dataset_a"}:
        return "table_a"
    if "tableb" in stem or "table_b" in stem or stem in {"b", "dataset_b"}:
        return "table_b"
    if "validation" in stem or "valid" in stem or "val" in stem:
        return "validation"
    if "train" in stem:
        return "train"
    if "test" in stem:
        return "test"
    return None


def _read_archive(archive: Path) -> dict[str, pd.DataFrame]:
    members_by_kind: dict[str, list[str]] = {}
    with zipfile.ZipFile(archive) as zipped:
        csv_names = [
            name for name in zipped.namelist() if name.lower().endswith(".csv")
        ]
        for name in csv_names:
            kind = _kind(name)
            if kind:
                members_by_kind.setdefault(kind, []).append(name)

        ambiguous = {
            kind: sorted(names)
            for kind, names in members_by_kind.items()
            if len(names) > 1
        }
        if ambiguous:
            raise ValueError(
                "WDC Block archive contains multiple CSV members for the same "
                f"table/split; refusing to select one ambiguously: {ambiguous}"
            )

        required = {"table_a", "table_b", "train", "validation", "test"}
        missing = required - set(members_by_kind)
        if missing:
            raise ValueError(
                f"WDC Block archive is missing expected CSV tables: {sorted(missing)}. "
                f"Found: {sorted(members_by_kind)}"
            )

        found: dict[str, pd.DataFrame] = {}
        for kind, names in members_by_kind.items():
            with zipped.open(names[0]) as file:
                found[kind] = pd.read_csv(file)
    return found


def _normalise_offers(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    frame = frame.copy()
    aliases = {"offer_id": ("id", "offer_id", "record_id"), "cluster_id": ("cluster_id", "cluster")}
    for target, choices in aliases.items():
        if target not in frame.columns:
            for choice in choices:
                if choice in frame.columns:
                    frame[target] = frame[choice]
                    break
    required = {"offer_id", "cluster_id", "brand", "title", "description", "price", "priceCurrency"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required WDC Block columns: {sorted(missing)}")
    if frame["offer_id"].isna().any() or frame["cluster_id"].isna().any():
        raise ValueError(f"{name} contains missing offer or cluster identifiers.")
    if frame["offer_id"].duplicated().any():
        raise ValueError(f"{name} contains duplicate offer identifiers.")
    return frame


def _normalise_pairs(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    frame = frame.copy()
    left_names = ("ltable_id", "id_left", "left_id", "id1", "id_a", "table_a_id")
    right_names = ("rtable_id", "id_right", "right_id", "id2", "id_b", "table_b_id")
    for target, choices in (("left_id", left_names), ("right_id", right_names)):
        if target not in frame.columns:
            for choice in choices:
                if choice in frame.columns:
                    frame[target] = frame[choice]
                    break
    if "label" not in frame.columns:
        for choice in ("match", "is_match", "gold", "similar"):
            if choice in frame.columns:
                frame["label"] = frame[choice]
                break
    missing = {"left_id", "right_id", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required pair columns: {sorted(missing)}")
    frame["label"] = frame["label"].map(_label_value)
    if frame[["left_id", "right_id"]].isna().any().any():
        raise ValueError(f"{name} contains missing pair identifiers.")
    return frame


def _label_value(value: Any) -> int:
    if value in (1, True, "1", "1.0", "match", "MATCH", "true", "True"):
        return 1
    if value in (0, False, "0", "0.0", "no_match", "non-match", "false", "False"):
        return 0
    raise ValueError(f"Unrecognised WDC Block pair label: {value!r}")


def load_wdc_block(
    archive: str | Path,
    dataset_size: str = "small",
    development_size: str = "small",
) -> WDCBlockData:
    archive = Path(archive)
    if not archive.exists():
        raise FileNotFoundError(archive)
    tables = _read_archive(archive)
    table_a = _normalise_offers(tables["table_a"], "table A")
    table_b = _normalise_offers(tables["table_b"], "table B")
    train = _normalise_pairs(tables["train"], "train")
    validation = _normalise_pairs(tables["validation"], "validation")
    test = _normalise_pairs(tables["test"], "test")
    ids_a = set(table_a["offer_id"].astype(str))
    ids_b = set(table_b["offer_id"].astype(str))
    for name, pairs in (("train", train), ("validation", validation), ("test", test)):
        if not set(pairs["left_id"].astype(str)).issubset(ids_a):
            raise ValueError(f"{name} contains left IDs absent from table A.")
        if not set(pairs["right_id"].astype(str)).issubset(ids_b):
            raise ValueError(f"{name} contains right IDs absent from table B.")
        if pairs.duplicated(["left_id", "right_id"]).any():
            raise ValueError(f"{name} contains duplicate offer pairs.")
    split_pairs = {
        name: set(zip(frame["left_id"].astype(str), frame["right_id"].astype(str)))
        for name, frame in (
            ("train", train),
            ("validation", validation),
            ("test", test),
        )
    }
    for left_name, right_name in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        if split_pairs[left_name] & split_pairs[right_name]:
            raise ValueError(
                f"{left_name} and {right_name} contain duplicate pair records."
            )
    cluster_a = table_a.set_index(table_a["offer_id"].astype(str))["cluster_id"].astype(str)
    cluster_b = table_b.set_index(table_b["offer_id"].astype(str))["cluster_id"].astype(str)
    for name, pairs in (("train", train), ("validation", validation), ("test", test)):
        for row in pairs.itertuples(index=False):
            same_entity = cluster_a.loc[str(row.left_id)] == cluster_b.loc[str(row.right_id)]
            if int(same_entity) != int(row.label):
                raise ValueError(
                    f"{name} contains a label inconsistent with offer cluster IDs."
                )
    return WDCBlockData(
        table_a=table_a,
        table_b=table_b,
        train=train,
        validation=validation,
        test=test,
        archive_path=archive,
        archive_sha256=_sha256(archive),
        dataset_size=dataset_size,
        development_size=development_size,
    )
