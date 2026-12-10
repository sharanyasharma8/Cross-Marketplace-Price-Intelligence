from __future__ import annotations

from scripts.run_wdc_block_hybrid import _partition_query_ids


def test_source_test_preserving_protocol_keeps_complete_test_query_population() -> None:
    validation = {f"v{i}" for i in range(20)} | {f"shared{i}" for i in range(13)}
    test = {f"t{i}" for i in range(100)} | {f"shared{i}" for i in range(13)}

    selected_validation, selected_test, overlap_count = _partition_query_ids(
        validation, test, "source_test_preserving_v1"
    )

    assert overlap_count == 13
    assert selected_test == test
    assert selected_validation == {f"v{i}" for i in range(20)}
    assert selected_validation.isdisjoint(selected_test)


def test_legacy_alternation_protocol_remains_available() -> None:
    validation = {"v0", "shared0", "shared1", "shared2"}
    test = {"t0", "shared0", "shared1", "shared2"}
    selected_validation, selected_test, overlap_count = _partition_query_ids(
        validation, test, "sha256_sorted_alternation_legacy"
    )
    assert overlap_count == 3
    assert selected_validation.isdisjoint(selected_test)
    assert selected_validation | selected_test == validation | test


def test_source_test_protocol_is_label_blind_and_stable() -> None:
    validation = {"v1", "shared-b", "shared-a"}
    test = {"t1", "shared-a", "shared-b"}
    first = _partition_query_ids(validation, test, "source_test_preserving_v1")
    second = _partition_query_ids(validation, test, "source_test_preserving_v1")
    assert first == second
    assert first[1] == test
