"""Join WDC pairwise offer IDs to PDC2020-C URLs and profile source-domain coverage.

The PDC2020-C corpus is streamed from gzip. Exact source URLs are read from the
local raw corpus but never written to reports, logs, or the derived sidecar.
The sidecar contains offer IDs and normalized hostnames only and should remain
in the gitignored data/processed tree until source redistribution terms are clear.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import stat
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

PDC2020C_URL = (
    "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/"
    "wdc-products/wdcproducts_corpus_with_url.json.gz"
)
WDC_BASE_URL = (
    "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products"
)
ARCHIVE_NAMES = ("20pair", "50pair", "80pair")
MULTICLASS_ARCHIVE_NAMES = ("20multi", "50multi", "80multi")
ADDITIONAL_VALIDATION_PAIRWISE_NAMES = ("val_pair",)
ADDITIONAL_VALIDATION_MULTICLASS_NAMES = ("val_multi",)
ID_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
ISO_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
PRICE_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant is not permitted: {value}")


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _id(value: Any, *, field_name: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{field_name} must be a string or integer identifier")
    result = str(value).strip()
    if not result or not ID_RE.fullmatch(result):
        raise ValueError(f"{field_name} is blank or has unsupported characters")
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path, *, timeout: int = 180) -> dict[str, Any]:
    """Download atomically with mode 0600; do not print or persist response URLs."""
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        destination.parent.chmod(0o700)
    except OSError:
        pass
    if destination.exists():
        try:
            destination.chmod(0o600)
        except OSError:
            pass
        return {
            "path": str(destination),
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
            "downloaded_now": False,
        }
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
    )
    temporary = Path(temporary_name)
    digest = hashlib.sha256()
    size = 0
    try:
        os.fchmod(descriptor, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(descriptor, "wb") as output:
            request = urllib.request.Request(url, headers={"User-Agent": "WDC-source-audit/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        try:
            destination.chmod(0o600)
        except OSError:
            pass
    except (OSError, urllib.error.URLError):
        temporary.unlink(missing_ok=True)
        raise
    return {
        "path": str(destination),
        "bytes": size,
        "sha256": digest.hexdigest(),
        "downloaded_now": True,
    }


def _validate_member_name(name: str) -> None:
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or "\\" in name
        or not path.parts
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"Unsafe ZIP member path: {name!r}")


def _iter_archive_json_rows(
    archive: zipfile.ZipFile,
    archive_label: str,
) -> Iterator[dict[str, Any]]:
    """Recursively stream JSON rows from an archive or nested ZIP archives."""
    names: set[str] = set()
    for info in archive.infolist():
        _validate_member_name(info.filename)
        if info.filename in names:
            raise ValueError(
                f"Duplicate member in archive {archive_label}: {info.filename!r}"
            )
        names.add(info.filename)
    corrupt_member = archive.testzip()
    if corrupt_member is not None:
        raise ValueError(f"ZIP CRC failed for {archive_label}:{corrupt_member}")

    found_supported_member = False
    for info in archive.infolist():
        if info.is_dir():
            continue
        member_name = info.filename.lower()
        if member_name.endswith(".zip"):
            nested_bytes = archive.read(info)
            try:
                with zipfile.ZipFile(io.BytesIO(nested_bytes)) as nested:
                    yield from _iter_archive_json_rows(
                        nested,
                        f"{archive_label}:{info.filename}",
                    )
            except zipfile.BadZipFile as error:
                raise ValueError(
                    f"Nested ZIP is malformed in {archive_label}:{info.filename}"
                ) from error
            continue

        is_gzip = member_name.endswith((".json.gz", ".jsonl.gz"))
        is_plain_json = member_name.endswith((".json", ".jsonl"))
        if not (is_gzip or is_plain_json):
            continue
        found_supported_member = True
        with archive.open(info, "r") as zipped:
            if is_gzip:
                with gzip.GzipFile(fileobj=zipped, mode="rb") as source:
                    first_nonspace = b""
                    buffered: list[bytes] = []
                    while not first_nonspace:
                        line = source.readline()
                        if not line:
                            break
                        buffered.append(line)
                        first_nonspace = line.lstrip()[:1]
                    if first_nonspace == b"[":
                        payload = b"".join(buffered) + source.read()
                        rows = json.loads(
                            payload,
                            object_pairs_hook=_json_object,
                            parse_constant=_reject_json_constant,
                        )
                        if not isinstance(rows, list):
                            raise ValueError(
                                f"Expected a JSON array in {archive_label}:{info.filename}"
                            )
                        for row in rows:
                            if not isinstance(row, dict):
                                raise ValueError(
                                    f"Expected an object in {archive_label}:{info.filename}"
                                )
                            yield row
                    else:
                        for line_number, line in enumerate(chain(buffered, source), start=1):
                            if not line.strip():
                                continue
                            row = json.loads(
                                line,
                                object_pairs_hook=_json_object,
                                parse_constant=_reject_json_constant,
                            )
                            if not isinstance(row, dict):
                                raise ValueError(
                                    f"Expected an object in "
                                    f"{archive_label}:{info.filename}:{line_number}"
                                )
                            yield row
            else:
                first_nonspace = b""
                buffered = []
                while not first_nonspace:
                    line = zipped.readline()
                    if not line:
                        break
                    buffered.append(line)
                    first_nonspace = line.lstrip()[:1]
                if first_nonspace == b"[":
                    payload = b"".join(buffered) + zipped.read()
                    rows = json.loads(
                        payload,
                        object_pairs_hook=_json_object,
                        parse_constant=_reject_json_constant,
                    )
                    if not isinstance(rows, list):
                        raise ValueError(
                            f"Expected a JSON array in {archive_label}:{info.filename}"
                        )
                    for row in rows:
                        if not isinstance(row, dict):
                            raise ValueError(
                                f"Expected an object in {archive_label}:{info.filename}"
                            )
                        yield row
                else:
                    for line_number, line in enumerate(chain(buffered, zipped), start=1):
                        if not line.strip():
                            continue
                        row = json.loads(
                            line,
                            object_pairs_hook=_json_object,
                            parse_constant=_reject_json_constant,
                        )
                        if not isinstance(row, dict):
                            raise ValueError(
                                f"Expected an object in "
                                f"{archive_label}:{info.filename}:{line_number}"
                            )
                        yield row

    if not found_supported_member and not any(
        not info.is_dir() and info.filename.lower().endswith(".zip")
        for info in archive.infolist()
    ):
        raise ValueError(f"No supported JSON members found in {archive_label}")


def _archive_pair_rows(path: Path) -> Iterator[dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        for row in _iter_archive_json_rows(archive, path.name):
            yield row


def _archive_multiclass_rows(path: Path) -> Iterator[dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        for row in _iter_archive_json_rows(archive, path.name):
            yield row


@dataclass
class BenchmarkOffer:
    entity_ids: set[str] = field(default_factory=set)
    observed_values: set[tuple[str | None, str | None]] = field(default_factory=set)
    record_count: int = 0
    pairwise_record_count: int = 0
    multiclass_record_count: int = 0
    additional_pairwise_record_count: int = 0
    additional_multiclass_record_count: int = 0


@dataclass
class CorpusOffer:
    record_count: int = 0
    row_digests: set[str] = field(default_factory=set)
    domains: set[str] = field(default_factory=set)
    source_entity_ids: set[str] = field(default_factory=set)
    missing_url_records: int = 0
    malformed_url_records: int = 0
    valid_url_records: int = 0
    prices: set[tuple[str | None, str | None]] = field(default_factory=set)


def load_benchmark_inventory(
    pairwise_archives: list[Path],
    multiclass_archives: list[Path] | None = None,
    additional_pairwise_archives: list[Path] | None = None,
    additional_multiclass_archives: list[Path] | None = None,
) -> tuple[dict[str, BenchmarkOffer], dict[str, Any]]:
    """Build an inventory from official task splits and supplemental validation archives."""
    multiclass_archives = multiclass_archives or []
    additional_pairwise_archives = additional_pairwise_archives or []
    additional_multiclass_archives = additional_multiclass_archives or []
    inventory: dict[str, BenchmarkOffer] = {}
    pairwise_archive_meta: list[dict[str, Any]] = []
    multiclass_archive_meta: list[dict[str, Any]] = []
    additional_pairwise_meta: list[dict[str, Any]] = []
    additional_multiclass_meta: list[dict[str, Any]] = []
    pairwise_ids: set[str] = set()
    multiclass_ids: set[str] = set()
    additional_pairwise_ids: set[str] = set()
    additional_multiclass_ids: set[str] = set()

    def add_pair_rows(
        archive_path: Path,
        *,
        is_additional_validation: bool,
    ) -> dict[str, Any]:
        rows = 0
        target_ids = additional_pairwise_ids if is_additional_validation else pairwise_ids
        for row in _archive_pair_rows(archive_path):
            rows += 1
            left_id = _id(row.get("id_left"), field_name="id_left")
            right_id = _id(row.get("id_right"), field_name="id_right")
            expected_pair_id = f"{left_id}#{right_id}"
            if row.get("pair_id") != expected_pair_id:
                raise ValueError(
                    f"pair_id does not preserve left/right offer order in {archive_path.name}: "
                    f"{row.get('pair_id')!r}"
                )
            for side in ("left", "right"):
                offer_id = _id(row.get(f"id_{side}"), field_name=f"id_{side}")
                entity_id = _id(row.get(f"cluster_id_{side}"), field_name=f"cluster_id_{side}")
                target = inventory.setdefault(offer_id, BenchmarkOffer())
                target.record_count += 1
                if is_additional_validation:
                    target.additional_pairwise_record_count += 1
                else:
                    target.pairwise_record_count += 1
                target.entity_ids.add(entity_id)
                price = row.get(f"price_{side}")
                currency = row.get(f"priceCurrency_{side}")
                target.observed_values.add(
                    (
                        None if price is None else str(price),
                        None if currency is None else str(currency),
                    )
                )
                target_ids.add(offer_id)
        return {
            "name": archive_path.name,
            "bytes": archive_path.stat().st_size,
            "sha256": sha256_file(archive_path),
            "pair_rows": rows,
        }

    def add_multiclass_rows(
        archive_path: Path,
        *,
        is_additional_validation: bool,
    ) -> dict[str, Any]:
        rows = 0
        target_ids = additional_multiclass_ids if is_additional_validation else multiclass_ids
        for row in _archive_multiclass_rows(archive_path):
            rows += 1
            offer_id = _id(row.get("id"), field_name="id")
            entity_id = _id(row.get("cluster_id"), field_name="cluster_id")
            if row.get("label") is not None:
                label = _id(row["label"], field_name="label")
                if label != entity_id:
                    raise ValueError(
                        f"multi-class label does not match cluster_id in {archive_path.name}: "
                        f"{offer_id!r}"
                    )
            if "unseen" in row and not isinstance(row["unseen"], bool):
                raise ValueError(
                    f"multi-class unseen flag must be boolean in {archive_path.name}: {offer_id!r}"
                )
            target = inventory.setdefault(offer_id, BenchmarkOffer())
            target.record_count += 1
            if is_additional_validation:
                target.additional_multiclass_record_count += 1
            else:
                target.multiclass_record_count += 1
            target.entity_ids.add(entity_id)
            price = row.get("price")
            currency = row.get("priceCurrency")
            target.observed_values.add(
                (
                    None if price is None else str(price),
                    None if currency is None else str(currency),
                )
            )
            target_ids.add(offer_id)
        return {
            "name": archive_path.name,
            "bytes": archive_path.stat().st_size,
            "sha256": sha256_file(archive_path),
            "offer_rows": rows,
        }

    pairwise_archive_meta.extend(
        add_pair_rows(path, is_additional_validation=False) for path in pairwise_archives
    )
    multiclass_archive_meta.extend(
        add_multiclass_rows(path, is_additional_validation=False) for path in multiclass_archives
    )
    additional_pairwise_meta.extend(
        add_pair_rows(path, is_additional_validation=True) for path in additional_pairwise_archives
    )
    additional_multiclass_meta.extend(
        add_multiclass_rows(path, is_additional_validation=True)
        for path in additional_multiclass_archives
    )

    canonical_task_ids = pairwise_ids | multiclass_ids
    additional_validation_ids = additional_pairwise_ids | additional_multiclass_ids
    selected_ids = canonical_task_ids | additional_validation_ids
    conflicted_entities = sum(1 for value in inventory.values() if len(value.entity_ids) != 1)
    conflicting_snapshots = sum(1 for value in inventory.values() if len(value.observed_values) > 1)
    all_entities = {entity_id for value in inventory.values() for entity_id in value.entity_ids}
    return inventory, {
        "pairwise_archives": pairwise_archive_meta,
        "multiclass_archives": multiclass_archive_meta,
        "additional_validation_pairwise_archives": additional_pairwise_meta,
        "additional_validation_multiclass_archives": additional_multiclass_meta,
        "pairwise_pair_rows_total": sum(item["pair_rows"] for item in pairwise_archive_meta),
        "multiclass_offer_rows_total": sum(item["offer_rows"] for item in multiclass_archive_meta),
        "additional_validation_pair_rows_total": sum(
            item["pair_rows"] for item in additional_pairwise_meta
        ),
        "additional_validation_offer_rows_total": sum(
            item["offer_rows"] for item in additional_multiclass_meta
        ),
        "pairwise_unique_offer_ids": len(pairwise_ids),
        "multiclass_unique_offer_ids": len(multiclass_ids),
        "offer_ids_in_both_pairwise_and_multiclass": len(pairwise_ids & multiclass_ids),
        "pairwise_only_offer_ids": len(pairwise_ids - multiclass_ids),
        "multiclass_only_offer_ids": len(multiclass_ids - pairwise_ids),
        "canonical_task_unique_offer_ids": len(canonical_task_ids),
        "additional_validation_pairwise_unique_offer_ids": len(additional_pairwise_ids),
        "additional_validation_multiclass_unique_offer_ids": len(additional_multiclass_ids),
        "additional_validation_unique_offer_ids": len(additional_validation_ids),
        "additional_validation_ids_shared_with_canonical_tasks": len(
            additional_validation_ids & canonical_task_ids
        ),
        "additional_validation_only_offer_ids": len(additional_validation_ids - canonical_task_ids),
        "selected_offer_ids": len(selected_ids),
        "benchmark_product_entities": len(all_entities),
        "offer_ids_with_conflicting_entity_ids": conflicted_entities,
        "offer_ids_with_conflicting_price_currency_snapshots": conflicting_snapshots,
    }


def _domain_from_url(value: Any) -> tuple[str | None, str]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, "missing"
    if not isinstance(value, str):
        return None, "malformed"
    try:
        parsed = urlsplit(value.strip())
        _ = parsed.port
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return None, "malformed"
        host = parsed.hostname.encode("idna").decode("ascii").lower().rstrip(".")
        if not host or any(ch.isspace() for ch in host):
            return None, "malformed"
        return host, "valid"
    except (ValueError, UnicodeError):
        return None, "malformed"


def scan_pdc_corpus(
    path: Path,
    selected_ids: set[str],
) -> tuple[dict[str, CorpusOffer], dict[str, int]]:
    matches: dict[str, CorpusOffer] = {}
    totals = {"corpus_rows_scanned": 0, "selected_id_records": 0}
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            totals["corpus_rows_scanned"] += 1
            row = json.loads(
                line, object_pairs_hook=_json_object, parse_constant=_reject_json_constant
            )
            if not isinstance(row, dict):
                raise ValueError(f"PDC2020-C row {line_number} is not a JSON object")
            raw_id = row.get("id")
            if raw_id is None or isinstance(raw_id, bool):
                continue
            offer_id = _id(raw_id, field_name=f"PDC2020-C id at row {line_number}")
            if offer_id not in selected_ids:
                continue
            totals["selected_id_records"] += 1
            target = matches.setdefault(offer_id, CorpusOffer())
            target.record_count += 1
            canonical = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            target.row_digests.add(hashlib.sha256(canonical.encode("utf-8")).hexdigest())
            host, url_status = _domain_from_url(row.get("url"))
            if url_status == "valid":
                target.valid_url_records += 1
                assert host is not None
                target.domains.add(host)
            elif url_status == "missing":
                target.missing_url_records += 1
            else:
                target.malformed_url_records += 1
            if row.get("cluster_id") is not None:
                target.source_entity_ids.add(
                    _id(row["cluster_id"], field_name="PDC2020-C cluster_id")
                )
            price = row.get("price")
            currency = row.get("priceCurrency")
            target.prices.add(
                (None if price is None else str(price), None if currency is None else str(currency))
            )
    return matches, totals


def _valid_price(value: str | None) -> bool:
    if value is None or not PRICE_RE.fullmatch(value.strip()):
        return False
    try:
        return Decimal(value.strip()).is_finite() and Decimal(value.strip()) > Decimal("0")
    except InvalidOperation:
        return False


def build_join_outputs(
    benchmark: dict[str, BenchmarkOffer],
    corpus: dict[str, CorpusOffer],
    benchmark_meta: dict[str, Any],
    corpus_meta: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sidecar: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    domain_offer_counts: Counter[str] = Counter()
    unresolved_entity_ids: set[str] = set()

    def offer_sort_key(value: str) -> tuple[bool, int | str]:
        if value.isdigit():
            return False, int(value)
        return True, value

    for offer_id in sorted(benchmark, key=offer_sort_key):
        source = corpus.get(offer_id)
        bench = benchmark[offer_id]
        domain: str | None = None
        cluster_match: bool | None = None
        if source is None:
            status = "missing_source_record"
        else:
            if len(source.row_digests) > 1:
                status = "conflicting_source_records"
            elif len(source.domains) > 1:
                status = "conflicting_domains"
            elif (
                len(source.domains) == 1
                and source.malformed_url_records == 0
                and source.missing_url_records == 0
            ):
                domain = next(iter(source.domains))
                status = "resolved_unique"
                if source.record_count > 1:
                    status = "resolved_duplicate_identical"
            elif source.malformed_url_records > 0:
                status = "malformed_url"
            else:
                status = "missing_url"
            if len(source.source_entity_ids) == 1 and len(bench.entity_ids) == 1:
                cluster_match = source.source_entity_ids == bench.entity_ids
            elif source.source_entity_ids or bench.entity_ids:
                cluster_match = False
            if cluster_match is False:
                unresolved_entity_ids.update(bench.entity_ids)
        status_counts[status] += 1
        if domain is not None:
            domain_offer_counts[domain] += 1
        price_snapshot_match: bool | None = None
        if source is not None and len(source.prices) == 1 and len(bench.observed_values) == 1:
            price_snapshot_match = source.prices == bench.observed_values
        sidecar.append(
            {
                "offer_id": offer_id,
                "source_domain": domain,
                "resolution_status": status,
                "pdc_record_count": 0 if source is None else source.record_count,
                "benchmark_cluster_id_matches_pdc": cluster_match,
                "price_currency_matches_benchmark_snapshot": price_snapshot_match,
            }
        )

    matched_ids = set(benchmark).intersection(corpus)
    price_currency_mismatches = sum(
        1
        for offer_id in matched_ids
        if len(benchmark[offer_id].observed_values) == 1
        and len(corpus[offer_id].prices) == 1
        and benchmark[offer_id].observed_values != corpus[offer_id].prices
    )
    resolved_rows = [row for row in sidecar if row["source_domain"] is not None]
    resolved_domains = sorted({row["source_domain"] for row in resolved_rows})
    all_entities = {entity_id for value in benchmark.values() for entity_id in value.entity_ids}
    domains_per_entity: dict[str, set[str]] = defaultdict(set)
    same_currency_per_entity: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for row in sidecar:
        source = corpus.get(row["offer_id"])
        bench = benchmark[row["offer_id"]]
        domain = row["source_domain"]
        if source is None or domain is None or row["benchmark_cluster_id_matches_pdc"] is not True:
            continue
        if len(bench.entity_ids) != 1:
            continue
        entity_id = next(iter(bench.entity_ids))
        if entity_id in unresolved_entity_ids:
            continue
        domains_per_entity[entity_id].add(domain)
        if (
            len(source.prices) != 1
            or len(bench.observed_values) != 1
            or source.prices != bench.observed_values
        ):
            continue
        price, currency = next(iter(source.prices))
        if not _valid_price(price) or currency is None or not ISO_CURRENCY_RE.fullmatch(currency):
            continue
        same_currency_per_entity[entity_id][currency].add((row["offer_id"], domain))

    multi_domain_entities = {
        entity for entity, domains in domains_per_entity.items() if len(domains) >= 2
    }
    same_currency_entities: set[str] = set()
    same_currency_offer_ids: set[str] = set()
    for entity_id, currencies in same_currency_per_entity.items():
        for entries in currencies.values():
            if len({domain for _, domain in entries}) >= 2:
                same_currency_entities.add(entity_id)
                same_currency_offer_ids.update(offer_id for offer_id, _ in entries)

    report = {
        "schema_version": 1,
        "source": {
            "dataset": "WDC PDC2020-C cleansed corpus with URL",
            "corpus_url": PDC2020C_URL,
            "corpus_bytes": corpus_meta["bytes"],
            "corpus_sha256": corpus_meta["sha256"],
            "raw_urls_written_to_report": False,
        },
        "benchmark": benchmark_meta,
        "corpus_scan": {
            "rows_scanned": corpus_meta.get("corpus_rows_scanned", 0),
            "matched_id_records": corpus_meta.get("selected_id_records", 0),
        },
        "join": {
            "selected_offer_ids": len(benchmark),
            "matched_offer_ids": len(matched_ids),
            "unmatched_offer_ids": len(set(benchmark) - matched_ids),
            "offer_id_coverage_fraction": len(matched_ids) / len(benchmark) if benchmark else 0.0,
            "matched_pdc_records_for_selected_ids": corpus_meta.get("selected_id_records", 0),
            "duplicate_pdc_offer_ids": sum(1 for item in corpus.values() if item.record_count > 1),
            "duplicate_pdc_records_beyond_first": sum(
                max(0, item.record_count - 1) for item in corpus.values()
            ),
            "selected_offer_ids_without_any_valid_url": sum(
                1
                for offer_id in benchmark
                if offer_id not in corpus or corpus[offer_id].valid_url_records == 0
            ),
            "conflicting_pdc_records": sum(
                1 for item in corpus.values() if len(item.row_digests) > 1
            ),
            "conflicting_source_domains": sum(
                1 for item in corpus.values() if len(item.domains) > 1
            ),
            "unique_price_currency_mismatches_vs_benchmark": price_currency_mismatches,
            "offers_with_price_currency_uncomparable_or_conflicting_snapshots": sum(
                1
                for offer_id in benchmark
                if offer_id not in corpus
                or len(benchmark[offer_id].observed_values) != 1
                or len(corpus[offer_id].prices) != 1
            ),
            "missing_url_records": sum(item.missing_url_records for item in corpus.values()),
            "malformed_url_records": sum(item.malformed_url_records for item in corpus.values()),
            "offers_by_resolution_status": dict(sorted(status_counts.items())),
            "resolved_offer_ids": len(resolved_rows),
            "resolved_domain_count": len(resolved_domains),
            "distinct_source_domains": resolved_domains,
            "offers_per_domain": dict(sorted(domain_offer_counts.items())),
            "benchmark_entity_ids_with_pdc_cluster_mismatch": len(unresolved_entity_ids),
            "benchmark_offer_ids_with_pdc_cluster_mismatch": sum(
                1 for row in sidecar if row["benchmark_cluster_id_matches_pdc"] is False
            ),
        },
        "entity_coverage": {
            "benchmark_product_entities": len(all_entities),
            "entities_with_at_least_two_resolved_source_domains": len(multi_domain_entities),
            "entities_with_insufficient_source_domain_coverage": len(
                all_entities - multi_domain_entities
            ),
            "entities_with_same_currency_numeric_price_on_multiple_domains": len(
                same_currency_entities
            ),
            "entities_with_insufficient_same_currency_price_coverage": len(
                all_entities - same_currency_entities
            ),
            "offers_in_same_currency_multi_domain_price_coverage": len(same_currency_offer_ids),
        },
        "interpretation": {
            "source_domain_is_not_marketplace_identity": True,
            "country_inferred_from_currency": False,
            "source_urls_in_sidecar": False,
            "entity_coverage_requires_benchmark_cluster_id_agreement": True,
            "external_marketplace_evaluation_approved": False,
        },
    }
    return report, sidecar


def run_audit(
    corpus_path: Path,
    pairwise_paths: list[Path],
    multiclass_paths: list[Path],
    additional_validation_pairwise_paths: list[Path],
    additional_validation_multiclass_paths: list[Path],
    report_json: Path,
    report_markdown: Path,
    sidecar_jsonl: Path,
) -> dict[str, Any]:
    benchmark, benchmark_meta = load_benchmark_inventory(
        pairwise_paths,
        multiclass_paths,
        additional_validation_pairwise_paths,
        additional_validation_multiclass_paths,
    )
    corpus_meta = {
        "bytes": corpus_path.stat().st_size,
        "sha256": sha256_file(corpus_path),
    }
    corpus, scan_meta = scan_pdc_corpus(corpus_path, set(benchmark))
    corpus_meta.update(scan_meta)
    report, sidecar = build_join_outputs(benchmark, corpus, benchmark_meta, corpus_meta)
    report_json.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    report_markdown.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    sidecar_jsonl.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    for directory in {report_json.parent, report_markdown.parent, sidecar_jsonl.parent}:
        try:
            directory.chmod(0o700)
        except OSError:
            pass
    report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with sidecar_jsonl.open("w", encoding="utf-8") as destination:
        for row in sidecar:
            destination.write(json.dumps(row, sort_keys=True) + "\n")
    try:
        sidecar_jsonl.chmod(0o600)
    except OSError:
        pass
    report_markdown.write_text(render_markdown(report), encoding="utf-8")
    for output_file in (report_json, report_markdown):
        try:
            output_file.chmod(0o600)
        except OSError:
            pass
    return report


def render_markdown(report: dict[str, Any]) -> str:
    join = report["join"]
    entity = report["entity_coverage"]
    lines = [
        "# WDC PDC2020-C offer-ID to source-domain join audit",
        "",
        "> This is a source-domain/website-origin audit, not a marketplace or country audit.",
        "",
        "## Corpus and benchmark provenance",
        "",
        f"- PDC2020-C corpus bytes: {report['source']['corpus_bytes']:,}",
        f"- PDC2020-C SHA-256: \`{report['source']['corpus_sha256']}\`",
        f"- Rows scanned: {report['corpus_scan']['rows_scanned']:,}",
        f"- Pairwise archives: {len(report['benchmark']['pairwise_archives'])}",
        f"- Pair rows scanned: {report['benchmark']['pairwise_pair_rows_total']:,}",
        f"- Multi-class archives: {len(report['benchmark']['multiclass_archives'])}",
        f"- Multi-class offer rows scanned: {report['benchmark']['multiclass_offer_rows_total']:,}",
        f"- Additional validation pair rows scanned: "
        f"{report['benchmark']['additional_validation_pair_rows_total']:,}",
        f"- Additional validation multi-class rows scanned: "
        f"{report['benchmark']['additional_validation_offer_rows_total']:,}",
        f"- Pairwise unique offer IDs: {report['benchmark']['pairwise_unique_offer_ids']:,}",
        f"- Multi-class unique offer IDs: {report['benchmark']['multiclass_unique_offer_ids']:,}",
        f"- Pairwise/multi-class ID intersection: "
        f"{report['benchmark']['offer_ids_in_both_pairwise_and_multiclass']:,}",
        f"- Pairwise-only offer IDs: {report['benchmark']['pairwise_only_offer_ids']:,}",
        f"- Multi-class-only offer IDs: {report['benchmark']['multiclass_only_offer_ids']:,}",
        f"- Canonical task-set unique offer IDs: "
        f"{report['benchmark']['canonical_task_unique_offer_ids']:,}",
        f"- Additional validation pairwise IDs: "
        f"{report['benchmark']['additional_validation_pairwise_unique_offer_ids']:,}",
        f"- Additional validation multi-class IDs: "
        f"{report['benchmark']['additional_validation_multiclass_unique_offer_ids']:,}",
        f"- Additional validation unique offer IDs: "
        f"{report['benchmark']['additional_validation_unique_offer_ids']:,}",
        f"- Additional validation IDs shared with canonical tasks: "
        f"{report['benchmark']['additional_validation_ids_shared_with_canonical_tasks']:,}",
        f"- Additional validation-only offer IDs: "
        f"{report['benchmark']['additional_validation_only_offer_ids']:,}",
        f"- Full task plus additional validation ID union: "
        f"{report['benchmark']['selected_offer_ids']:,}",
        f"- Full benchmark product entities: {report['benchmark']['benchmark_product_entities']:,}",
        "",
        "## Offer-ID join",
        "",
        f"- Selected offer IDs: {join['selected_offer_ids']:,}",
        f"- Matched IDs: {join['matched_offer_ids']:,} ({join['offer_id_coverage_fraction']:.2%})",
        f"- Unmatched IDs: {join['unmatched_offer_ids']:,}",
        f"- Duplicate PDC IDs: {join['duplicate_pdc_offer_ids']:,}",
        f"- Additional duplicate PDC rows: {join['duplicate_pdc_records_beyond_first']:,}",
        f"- Selected offer IDs without a valid URL: "
        f"{join['selected_offer_ids_without_any_valid_url']:,}",
        f"- Conflicting PDC records: {join['conflicting_pdc_records']:,}",
        f"- Conflicting source domains: {join['conflicting_source_domains']:,}",
        f"- Unique price/currency mismatches vs benchmark snapshots: "
        f"{join['unique_price_currency_mismatches_vs_benchmark']:,}",
        f"- Missing URL records: {join['missing_url_records']:,}",
        f"- Malformed URL records: {join['malformed_url_records']:,}",
        f"- Resolved offer IDs: {join['resolved_offer_ids']:,}",
        f"- Distinct resolved source domains: {join['resolved_domain_count']:,}",
        f"- Benchmark/PDC cluster-ID mismatches (entity IDs): "
        f"{join['benchmark_entity_ids_with_pdc_cluster_mismatch']:,}",
        f"- Benchmark/PDC cluster-ID mismatches (offer IDs): "
        f"{join['benchmark_offer_ids_with_pdc_cluster_mismatch']:,}",
        "",
        "## Entity and same-currency price coverage",
        "",
        f"- Benchmark entities: {entity['benchmark_product_entities']:,}",
        f"- Entities with offers across at least two source domains: "
        f"{entity['entities_with_at_least_two_resolved_source_domains']:,}",
        f"- Entities with insufficient multi-domain coverage: "
        f"{entity['entities_with_insufficient_source_domain_coverage']:,}",
        f"- Entities with numeric same-currency prices across multiple domains: "
        f"{entity['entities_with_same_currency_numeric_price_on_multiple_domains']:,}",
        f"- Entities with insufficient same-currency price coverage: "
        f"{entity['entities_with_insufficient_same_currency_price_coverage']:,}",
        f"- Offers in same-currency multi-domain coverage: "
        f"{entity['offers_in_same_currency_multi_domain_price_coverage']:,}",
        "",
        "## Domain counts",
        "",
        "| Source domain | Offer IDs |",
        "|---|---:|",
    ]
    for domain, count in sorted(
        join["offers_per_domain"].items(),
        key=lambda item: (-item[1], item[0]),
    ):
        lines.append(f"| \`{domain}\` | {count:,} |")
    lines.extend(
        [
            "",
            "## Limitations and interpretation",
            "",
            "- Hostnames identify website origins, not verified marketplace platforms, "
            "merchant legal entities, or countries.",
            "- URL strings are not included in this report or sidecar; keep the original "
            "corpus local and access-controlled.",
            "- Same-currency price coverage requires a unique numeric price/currency snapshot "
            "that agrees exactly with the benchmark snapshot; no currency conversion is performed.",
            "- Product-entity coverage requires PDC cluster IDs to agree with the benchmark's "
            "cluster IDs.",
            "- This audit makes no legal determination about corpus redistribution. Keep "
            "outputs local pending rights review.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/raw/pdc2020-c/wdcproducts_corpus_with_url.json.gz"),
    )
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/raw/wdc-products"))
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the 4.3 GB corpus and missing pair archives",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/wdc-pdc2020c-domain-audit"),
    )
    args = parser.parse_args()
    args.corpus.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        args.corpus.parent.chmod(0o700)
    except OSError:
        pass
    if args.corpus.exists():
        try:
            args.corpus.chmod(0o600)
        except OSError:
            pass
    args.benchmark_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        args.benchmark_dir.chmod(0o700)
    except OSError:
        pass
    if args.download:
        if not args.corpus.exists():
            _download(PDC2020C_URL, args.corpus)
        archive_names = (
            *ARCHIVE_NAMES,
            *MULTICLASS_ARCHIVE_NAMES,
            *ADDITIONAL_VALIDATION_PAIRWISE_NAMES,
            *ADDITIONAL_VALIDATION_MULTICLASS_NAMES,
        )
        for name in archive_names:
            archive = args.benchmark_dir / f"{name}.zip"
            if not archive.exists():
                _download(f"{WDC_BASE_URL}/{name}.zip", archive)
    pairwise_paths = [args.benchmark_dir / f"{name}.zip" for name in ARCHIVE_NAMES]
    multiclass_paths = [args.benchmark_dir / f"{name}.zip" for name in MULTICLASS_ARCHIVE_NAMES]
    additional_validation_pairwise_paths = [
        args.benchmark_dir / f"{name}.zip" for name in ADDITIONAL_VALIDATION_PAIRWISE_NAMES
    ]
    additional_validation_multiclass_paths = [
        args.benchmark_dir / f"{name}.zip" for name in ADDITIONAL_VALIDATION_MULTICLASS_NAMES
    ]
    missing = [
        str(path)
        for path in [
            args.corpus,
            *pairwise_paths,
            *multiclass_paths,
            *additional_validation_pairwise_paths,
            *additional_validation_multiclass_paths,
        ]
        if not path.is_file()
    ]
    if missing:
        parser.error(f"Missing source files; pass --download or acquire them manually: {missing}")
    output = args.output_dir
    report = run_audit(
        args.corpus,
        pairwise_paths,
        multiclass_paths,
        additional_validation_pairwise_paths,
        additional_validation_multiclass_paths,
        output / "wdc_pdc2020c_domain_audit.json",
        output / "wdc_pdc2020c_domain_audit.md",
        output / "offer_to_source_domain.jsonl",
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "selected_offer_ids": report["join"]["selected_offer_ids"],
                "matched_offer_ids": report["join"]["matched_offer_ids"],
                "resolved_domains": report["join"]["resolved_domain_count"],
                "report": str(output / "wdc_pdc2020c_domain_audit.md"),
                "pairwise_unique_offer_ids": report["benchmark"]["pairwise_unique_offer_ids"],
                "multiclass_unique_offer_ids": report["benchmark"]["multiclass_unique_offer_ids"],
                "additional_validation_only_offer_ids": report["benchmark"][
                    "additional_validation_only_offer_ids"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
