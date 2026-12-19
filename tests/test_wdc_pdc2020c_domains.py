from __future__ import annotations

import gzip
import io
import json
import zipfile
from pathlib import Path

import pytest
from scripts.audit_wdc_pdc2020c_domains import (
    _domain_from_url,
    _json_object,
    build_join_outputs,
    load_benchmark_inventory,
    run_audit,
    scan_pdc_corpus,
)

from product_resolution.external.contracts import (
    EvaluationLabel,
    ExternalOffer,
    IdentityAttributes,
    ObservedPrice,
    SourceProvenance,
)


def _pair_row(left: str, right: str, entity: str) -> dict[str, object]:
    return {
        "id_left": left,
        "cluster_id_left": entity,
        "price_left": "9.99",
        "priceCurrency_left": "USD",
        "id_right": right,
        "cluster_id_right": entity,
        "price_right": "10.99",
        "priceCurrency_right": "USD",
        "pair_id": f"{left}#{right}",
        "label": 1,
        "is_hard_negative": False,
    }


def _write_archive(
    path: Path,
    rows: list[dict[str, object]],
    *,
    duplicate_name: bool = False,
) -> None:
    payload = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("records.json.gz", gzip.compress(payload))
        if duplicate_name:
            archive.writestr("records.json.gz", gzip.compress(payload))


def _write_multi_archive(path: Path, rows: list[dict[str, object]]) -> None:
    payload = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("records.json.gz", gzip.compress(payload))


def _write_nested_validation_archive(
    path: Path,
    rows: list[dict[str, object]],
    *,
    member_name: str,
) -> None:
    payload = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    nested_bytes = io.BytesIO()
    with zipfile.ZipFile(nested_bytes, "w", compression=zipfile.ZIP_DEFLATED) as nested:
        nested.writestr("records.json.gz", gzip.compress(payload))
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(f"{member_name}.zip", nested_bytes.getvalue())


def _write_corpus(path: Path, rows: list[dict[str, object]]) -> None:
    payload = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    path.write_bytes(gzip.compress(payload))


def test_offer_id_join_duplicate_missing_malformed_and_multi_domain_coverage(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "80pair.zip"
    repeated_a = _pair_row("a", "b", "p1")
    repeated_a["price_left"] = "12.50"
    repeated_a["price_right"] = "10.99"
    rows = [
        _pair_row("a", "b", "p1"),
        repeated_a,
        _pair_row("c", "d", "p2"),
        _pair_row("e", "f", "p3"),
        _pair_row("g", "h", "p4"),
    ]
    _write_archive(archive, rows)
    inventory, benchmark_meta = load_benchmark_inventory([archive])
    assert benchmark_meta["offer_ids_with_conflicting_price_currency_snapshots"] == 1

    pdc_rows = [
        {
            "id": "a",
            "cluster_id": "p1",
            "price": "9.99",
            "priceCurrency": "USD",
            "url": "https://one.example/item/1",
        },
        {
            "id": "a",
            "cluster_id": "p1",
            "price": "9.99",
            "priceCurrency": "USD",
            "url": "https://one.example/item/1",
        },
        {
            "id": "b",
            "cluster_id": "p1",
            "price": "10.99",
            "priceCurrency": "USD",
            "url": "https://two.example/item/2",
        },
        {"id": "c", "cluster_id": "p2", "price": "2.00", "priceCurrency": "USD", "url": None},
        {
            "id": "d",
            "cluster_id": "p2",
            "price": "3.00",
            "priceCurrency": "USD",
            "url": "ftp://bad.example/file",
        },
        {
            "id": "g",
            "cluster_id": "p4",
            "price": "9.99",
            "priceCurrency": "USD",
            "url": "https://three.example/g",
        },
        {
            "id": "h",
            "cluster_id": "p4",
            "price": "10.99",
            "priceCurrency": "USD",
            "url": "https://four.example/h",
        },
        {
            "id": "e",
            "cluster_id": "p3",
            "price": "4.00",
            "priceCurrency": "USD",
            "url": "https://old.example/e",
        },
        {
            "id": "e",
            "cluster_id": "p3",
            "price": "4.00",
            "priceCurrency": "USD",
            "url": "https://new.example/e",
        },
    ]
    corpus_path = tmp_path / "pdc.json.gz"
    _write_corpus(corpus_path, pdc_rows)
    corpus, scan_meta = scan_pdc_corpus(corpus_path, set(inventory))
    report, sidecar = build_join_outputs(
        inventory,
        corpus,
        benchmark_meta,
        {"bytes": corpus_path.stat().st_size, "sha256": "a" * 64, **scan_meta},
    )

    join = report["join"]
    assert join["selected_offer_ids"] == 8
    assert join["matched_offer_ids"] == 7
    assert join["unmatched_offer_ids"] == 1
    assert join["duplicate_pdc_offer_ids"] == 2
    assert join["conflicting_pdc_records"] == 1
    assert join["conflicting_source_domains"] == 1
    assert join["missing_url_records"] == 1
    assert join["malformed_url_records"] == 1
    assert join["resolved_domain_count"] == 4
    assert report["entity_coverage"]["entities_with_at_least_two_resolved_source_domains"] == 2
    entity_coverage = report["entity_coverage"]
    assert entity_coverage["entities_with_same_currency_numeric_price_on_multiple_domains"] == 1
    assert entity_coverage["offers_in_same_currency_multi_domain_price_coverage"] == 2

    by_id = {row["offer_id"]: row for row in sidecar}
    assert by_id["a"]["resolution_status"] == "resolved_duplicate_identical"
    assert by_id["a"]["source_domain"] == "one.example"
    assert by_id["c"]["resolution_status"] == "missing_url"
    assert by_id["d"]["resolution_status"] == "malformed_url"
    assert by_id["e"]["resolution_status"] == "conflicting_source_records"
    assert by_id["e"]["source_domain"] is None
    assert by_id["f"]["resolution_status"] == "missing_source_record"
    assert by_id["a"]["price_currency_matches_benchmark_snapshot"] is None
    assert by_id["g"]["price_currency_matches_benchmark_snapshot"] is True
    assert all("url" not in row and "offer_url" not in row for row in sidecar)


def test_benchmark_inventory_unions_pairwise_and_multiclass_ids(tmp_path: Path) -> None:
    pairwise = tmp_path / "20pair.zip"
    _write_archive(pairwise, [_pair_row("a", "b", "p1")])
    multiclass = tmp_path / "20multi.zip"
    _write_multi_archive(
        multiclass,
        [
            {
                "id": "a",
                "cluster_id": "p1",
                "label": "p1",
                "unseen": False,
                "price": "9.99",
                "priceCurrency": "USD",
            },
            {
                "id": "b",
                "cluster_id": "p1",
                "label": "p1",
                "unseen": False,
                "price": "10.99",
                "priceCurrency": "USD",
            },
            {
                "id": "c",
                "cluster_id": "p2",
                "label": "p2",
                "unseen": True,
                "price": "5.00",
                "priceCurrency": "EUR",
            },
            {
                "id": "d",
                "cluster_id": "p3",
                "label": "p3",
                "unseen": True,
                "price": None,
                "priceCurrency": None,
            },
        ],
    )
    inventory, metadata = load_benchmark_inventory([pairwise], [multiclass])

    assert set(inventory) == {"a", "b", "c", "d"}
    assert metadata["pairwise_unique_offer_ids"] == 2
    assert metadata["multiclass_unique_offer_ids"] == 4
    assert metadata["offer_ids_in_both_pairwise_and_multiclass"] == 2
    assert metadata["pairwise_only_offer_ids"] == 0
    assert metadata["multiclass_only_offer_ids"] == 2
    assert metadata["selected_offer_ids"] == 4
    assert metadata["benchmark_product_entities"] == 3
    assert metadata["offer_ids_with_conflicting_entity_ids"] == 0
    assert metadata["offer_ids_with_conflicting_price_currency_snapshots"] == 0
    assert inventory["a"].pairwise_record_count == 1
    assert inventory["a"].multiclass_record_count == 1


def test_multiclass_inventory_rejects_label_cluster_mismatch(tmp_path: Path) -> None:
    archive = tmp_path / "badmulti.zip"
    _write_multi_archive(
        archive,
        [
            {
                "id": "a",
                "cluster_id": "entity-a",
                "label": "entity-b",
                "unseen": False,
            }
        ],
    )
    with pytest.raises(ValueError, match="label does not match cluster_id"):
        load_benchmark_inventory([], [archive])


def test_multiclass_inventory_rejects_non_boolean_unseen(tmp_path: Path) -> None:
    archive = tmp_path / "badmulti.zip"
    _write_multi_archive(
        archive,
        [
            {
                "id": "a",
                "cluster_id": "entity-a",
                "label": "entity-a",
                "unseen": "false",
            }
        ],
    )
    with pytest.raises(ValueError, match="unseen flag must be boolean"):
        load_benchmark_inventory([], [archive])


def test_additional_validation_archives_expand_benchmark_offer_union(tmp_path: Path) -> None:
    pairwise = tmp_path / "20pair.zip"
    _write_archive(pairwise, [_pair_row("a", "b", "p1")])
    multiclass = tmp_path / "20multi.zip"
    _write_multi_archive(
        multiclass,
        [
            {
                "id": "a",
                "cluster_id": "p1",
                "label": "p1",
                "unseen": False,
                "price": "9.99",
                "priceCurrency": "USD",
            },
            {
                "id": "b",
                "cluster_id": "p1",
                "label": "p1",
                "unseen": False,
                "price": "10.99",
                "priceCurrency": "USD",
            },
            {
                "id": "c",
                "cluster_id": "p2",
                "label": "p2",
                "unseen": True,
                "price": "5.00",
                "priceCurrency": "EUR",
            },
        ],
    )
    val_pair = tmp_path / "val_pair.zip"
    _write_nested_validation_archive(
        val_pair,
        [_pair_row("c", "d", "p2")],
        member_name="20pair_addvalid",
    )
    val_multi = tmp_path / "val_multi.zip"
    _write_nested_validation_archive(
        val_multi,
        [
            {
                "id": "c",
                "cluster_id": "p2",
                "label": "p2",
                "unseen": True,
                "price": "5.00",
                "priceCurrency": "EUR",
            },
            {
                "id": "d",
                "cluster_id": "p2",
                "label": "p2",
                "unseen": True,
                "price": "6.00",
                "priceCurrency": "EUR",
            },
            {
                "id": "e",
                "cluster_id": "p3",
                "label": "p3",
                "unseen": True,
                "price": "7.00",
                "priceCurrency": "USD",
            },
        ],
        member_name="20multi_addvalid",
    )
    inventory, metadata = load_benchmark_inventory(
        [pairwise],
        [multiclass],
        [val_pair],
        [val_multi],
    )

    assert set(inventory) == {"a", "b", "c", "d", "e"}
    assert metadata["canonical_task_unique_offer_ids"] == 3
    assert metadata["additional_validation_pairwise_unique_offer_ids"] == 2
    assert metadata["additional_validation_multiclass_unique_offer_ids"] == 3
    assert metadata["additional_validation_unique_offer_ids"] == 3
    assert metadata["additional_validation_ids_shared_with_canonical_tasks"] == 1
    assert metadata["additional_validation_only_offer_ids"] == 2
    assert metadata["selected_offer_ids"] == 5
    assert inventory["d"].additional_pairwise_record_count == 1
    assert inventory["d"].additional_multiclass_record_count == 1


def test_archive_duplicate_member_names_fail_closed(tmp_path: Path) -> None:
    archive = tmp_path / "duplicate.zip"
    _write_archive(archive, [_pair_row("a", "b", "p1")], duplicate_name=True)
    with pytest.raises(ValueError, match="Duplicate .*member"):
        load_benchmark_inventory([archive])


def test_invalid_or_duplicate_json_fields_fail_closed() -> None:
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        _json_object([("id", "a"), ("id", "b")])


def test_domain_parser_rejects_non_http_schemes_and_bad_hosts() -> None:
    assert _domain_from_url("https://Shop.Example/path")[0] == "shop.example"
    assert _domain_from_url("http://xn--bcher-kva.example/")[0] == "xn--bcher-kva.example"
    assert _domain_from_url("ftp://shop.example/file")[1] == "malformed"
    assert _domain_from_url("https://bad host/item")[1] == "malformed"
    assert _domain_from_url(None)[1] == "missing"


def test_external_offer_contract_keeps_feature_and_metadata_groups_separate() -> None:
    offer = ExternalOffer(
        identity=IdentityAttributes("Acme", "Phone X", "128 GB"),
        provenance=SourceProvenance(
            source_dataset="wdc-pdc2020-c",
            source_release="PDC2020-C",
            offer_id="offer-1",
            source_domain="shop.example",
            merchant_name="Shop",
            record_provenance={"archive_sha256": "a" * 64},
        ),
        observed_price=ObservedPrice("100.00", "USD", "2020-01-01T00:00:00Z"),
        evaluation_label=EvaluationLabel("entity-1"),
    )
    identity = offer.predictive_identity()
    assert identity == IdentityAttributes("Acme", "Phone X", "128 GB")
    assert set(identity.__dataclass_fields__) == {"brand", "title", "description"}
    assert offer.provenance.offer_id == "offer-1"
    assert offer.provenance.canonical_offer_key == "external-offer:wdc-pdc2020-c/PDC2020-C/offer-1"
    assert offer.observed_price.currency == "USD"
    assert offer.evaluation_label is not None
    assert offer.evaluation_label.product_entity_id == "entity-1"


def test_run_audit_writes_local_reports_without_raw_urls(tmp_path: Path) -> None:
    archive = tmp_path / "80pair.zip"
    _write_archive(archive, [_pair_row("a", "b", "p1")])
    corpus = tmp_path / "pdc.json.gz"
    _write_corpus(
        corpus,
        [
            {
                "id": "a",
                "cluster_id": "p1",
                "price": "9.99",
                "priceCurrency": "USD",
                "url": "https://shop.example/private/path?token=do-not-publish",
            },
            {
                "id": "b",
                "cluster_id": "p1",
                "price": "10.99",
                "priceCurrency": "USD",
                "url": "https://market.example/private/path?secret=do-not-publish",
            },
        ],
    )
    report_path = tmp_path / "processed" / "audit.json"
    markdown_path = tmp_path / "processed" / "audit.md"
    sidecar_path = tmp_path / "processed" / "sidecar.jsonl"

    report = run_audit(
        corpus,
        [archive],
        [],
        [],
        [],
        report_path,
        markdown_path,
        sidecar_path,
    )

    assert report["join"]["matched_offer_ids"] == 2
    for output in (report_path, markdown_path, sidecar_path):
        content = output.read_text(encoding="utf-8")
        assert "private/path" not in content
        assert "token=do-not-publish" not in content
    assert oct(sidecar_path.stat().st_mode & 0o777) == "0o600"
    assert oct(report_path.parent.stat().st_mode & 0o777) == "0o700"
