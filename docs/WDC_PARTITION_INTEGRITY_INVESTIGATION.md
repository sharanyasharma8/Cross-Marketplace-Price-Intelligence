# WDC Products partition-integrity investigation

## Executive finding

The 18 failed pairwise configurations are source-payload offer-leakage failures, not a partition-selection, identifier-construction, canonicalisation, or entity-membership implementation defect.

The investigation reads the original gzip JSON rows from the three downloaded WDC archives, verifies the selected archive member names and hashes, and compares the source identifiers with the typed loader output. It found:

- 27 of 27 configurations inspected; zero incomplete configurations.
- 9 of 27 configurations pass offer/pair split integrity. These are all nine `unseen` configurations.
- 18 of 27 configurations fail. These are all nine `seen` and all nine `half-seen` configurations.
- 0 partition-selection errors.
- 0 source-to-loader identifier mismatches.
- 0 source pair-ID construction mismatches.
- 0 partition SHA-256 mismatches.
- 0 archive, manifest, or ZIP CRC verification errors.
- 29,169 distinct original source rows retained in the deduplicated row-level evidence index.
- No source row was deleted, rewritten, filtered, regenerated, or reassigned.

The correct operational result is to keep the nine unseen cells available to downstream work and keep the other eighteen cells blocked pending an authoritative upstream correction or explanation. No changes were made to Account 2 retrieval modules, Account 3 classical models, or Account 4 Transformer implementation.

## Contract interpretation: entities are not offers

WDC defines three different test entity-membership modes:

- `seen`: all test product entities are represented in development (train plus validation).
- `half-seen`: approximately half of the distinct test product entities are represented in development.
- `unseen`: no test product entities are represented in development.

This is a product-entity / cluster-level condition. It does not relax offer-level split isolation. WDC separately states that every offer must be assigned to exactly one of train, validation, and test. The official benchmark page describes both the split isolation and the replacement of seen product clusters by unseen product clusters. WDC Products benchmark (Link: Link: https://webdatacommons.org/largescaleproductcorpus/wdc-products/index.html); see also the EDBT benchmark paper (Link: Link: https://openproceedings.org/2024/conf/edbt/paper-14.pdf).

The validator therefore keeps two independent checks:

1. Entity membership is measured across train plus validation versus test and evaluated against the configured mode. Shared entity IDs are expected and accepted for seen and half-seen; unseen requires zero shared entities.
2. Offer IDs must be disjoint across all three source partitions for every mode. Ordered `pair_id` values and unordered offer-pair identities are independently checked for reuse.

Repeated endpoint references within a partition are normal for pairwise data. They are not treated as duplicate pair records. A cross-partition appearance of the same offer is different and remains an integrity failure.

## Root cause and processing attribution

The investigation verified the complete source-to-loader path.

| Check | Result | Attribution |
|---|---:|---|
| Archive download-manifest checks | 3 / 3 pass | No local provenance mismatch |
| ZIP CRC checks | 3 / 3 pass | All archive members pass CRC |
| Archive member list / selected filename checks | 0 errors across 27 configurations | Configuration-to-file mapping is correct |
| Partition SHA-256 recomputation | 0 mismatches | Extracted inputs are unchanged |
| Source ID to loader ID comparison | 0 mismatches | Loader preserves offer and entity identifiers |
| Source pair ID vs `id_left#id_right` | 0 mismatches | Pair IDs are not being constructed or rewritten incorrectly |
| Cross-partition offer overlap | Present in 18 configurations | Already present in original source JSON |
| Canonicalisation in ID processing | Not used | Text cleaning cannot explain these identifier overlaps |

The selected training and validation files carry the expected development-size suffix and `rnd000un` tag. The selected test member is the gold-standard `_gs` file and uses the matching test tag: `rnd000un` for seen, `rnd050un` for half-seen, and `rnd100un` for unseen. Each selection was also confirmed against the member names in the corresponding ZIP archive. The investigation records the selected filenames and partition SHA-256 values for every configuration.

The raw JSON records already contain the repeated offer IDs before the loader runs. The loader maps `id_left`, `id_right`, `cluster_id_left`, `cluster_id_right`, and `pair_id` without text normalisation or ID generation. Canonical text processing is a separate feature-cleaning operation and is not used to derive these identifiers.

Attribution boundary: the retrieved official archive payloads violate the published offer-disjointness contract. Because WDC does not publish independently signed upstream ZIP checksums, this investigation cannot determine whether the mismatch is an upstream dataset-release defect or an issue in the hosted archive bytes. It can rule out the repository's observed partition selector, loader ID projection, pair-ID projection, canonicalisation, local partition changes, and archive CRC handling as the cause.

## Archive provenance

The verified downloads were obtained from the official WDC Products archive host.

| Archive | Bytes | SHA-256 | ZIP CRC | Extracted members |
|---|---:|---|---|---:|
| `20pair` | 20,500,888 | `7d23e706ed56d5e4ae53088251240725492a3b1e7425e3cee379c0edb1044d25` | Pass | 9 |
| `50pair` | 22,112,083 | `57fca0c66bd1d7a09298dfb5df4ed6428251487517e9cfbce209aad99388359d` | Pass | 9 |
| `80pair` | 21,985,075 | `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a` | Pass | 9 |

These SHA-256 values record the exact downloaded bytes in the local `download_manifest.json`. They are provenance digests, not publisher-supplied signatures. ZIP CRC validation verifies internal member integrity; it does not authenticate the publisher.

Each configuration report also contains the exact selected train, validation, and test member names and the SHA-256 hash for each selected gzip partition.

## Refreshed 27-configuration results

The full matrix is the Cartesian product of three corner-case archive families, three development sizes, and three test entity modes. The table shows distinct offer IDs shared across partitions, ordered pair IDs shared across partitions, unordered offer-pair identities shared across partitions, and the number of distinct test entities also present in development.

| Archive | Development | Mode | Shared offers | Shared pair IDs | Shared unordered pairs | Shared test entities | Result |
|---|---|---|---:|---:|---:|---:|---|
| 20pair | small | seen | 4 | 0 | 1 | 500 / 500 | Blocked |
| 20pair | small | half-seen | 202 | 19 | 34 | 250 / 500 | Blocked |
| 20pair | small | unseen | 0 | 0 | 0 | 0 / 500 | Pass |
| 20pair | medium | seen | 4 | 0 | 1 | 500 / 500 | Blocked |
| 20pair | medium | half-seen | 260 | 32 | 65 | 250 / 500 | Blocked |
| 20pair | medium | unseen | 0 | 0 | 0 | 0 / 500 | Pass |
| 20pair | large | seen | 4 | 1 | 1 | 500 / 500 | Blocked |
| 20pair | large | half-seen | 374 | 85 | 162 | 250 / 500 | Blocked |
| 20pair | large | unseen | 0 | 0 | 0 | 0 / 500 | Pass |
| 50pair | small | seen | 4 | 0 | 0 | 500 / 500 | Blocked |
| 50pair | small | half-seen | 216 | 21 | 43 | 250 / 500 | Blocked |
| 50pair | small | unseen | 0 | 0 | 0 | 0 / 500 | Pass |
| 50pair | medium | seen | 4 | 0 | 0 | 500 / 500 | Blocked |
| 50pair | medium | half-seen | 268 | 41 | 85 | 250 / 500 | Blocked |
| 50pair | medium | unseen | 0 | 0 | 0 | 0 / 500 | Pass |
| 50pair | large | seen | 4 | 0 | 0 | 500 / 500 | Blocked |
| 50pair | large | half-seen | 380 | 84 | 182 | 250 / 500 | Blocked |
| 50pair | large | unseen | 0 | 0 | 0 | 0 / 500 | Pass |
| 80pair | small | seen | 4 | 0 | 0 | 500 / 500 | Blocked |
| 80pair | small | half-seen | 213 | 19 | 37 | 250 / 500 | Blocked |
| 80pair | small | unseen | 0 | 0 | 0 | 0 / 500 | Pass |
| 80pair | medium | seen | 4 | 0 | 0 | 500 / 500 | Blocked |
| 80pair | medium | half-seen | 262 | 45 | 87 | 250 / 500 | Blocked |
| 80pair | medium | unseen | 0 | 0 | 0 | 0 / 500 | Pass |
| 80pair | large | seen | 4 | 0 | 0 | 500 / 500 | Blocked |
| 80pair | large | half-seen | 375 | 103 | 207 | 250 / 500 | Blocked |
| 80pair | large | unseen | 0 | 0 | 0 | 0 / 500 | Pass |

All nine seen configurations have exactly four shared offer IDs between validation and test. No seen configuration has train/test offer overlap. The 20pair seen configurations also share one unordered pair between validation and test; the 20pair large/seen configuration additionally repeats the ordered pair ID.

The nine half-seen configurations contain 202–380 shared offer IDs per configuration, spanning both train/test and validation/test boundaries. They also contain repeated ordered pair IDs and unordered pairs. Unseen configurations have zero offer overlap, zero pair-ID overlap, zero unordered-pair overlap, and zero test entity intersection with development.

Across the complete matrix, the boundary totals count each overlapping identifier occurrence once per affected configuration. They are not global unique-ID counts: there are 1,608 train/test offer-overlap occurrences and 978 validation/test offer-overlap occurrences, with no train/validation offer overlap. Ordered pair-ID and unordered-pair overlaps are separately captured in the JSON evidence.

## Exact row-level examples

The following records come from the original `20pair` small/seen source members:

| Offer ID | Product entity (`cluster_id`) | Validation row | Test row | Source member |
|---|---:|---:|---:|---|
| `15396241` | `939822` | 126 | 2102 | `wdcproducts20cc80rnd000un_valid_small.json.gz` / `wdcproducts20cc80rnd000un_gs.json.gz` |
| `29412015` | `5860529` | 1708 | 578 | Same validation / test members |
| `57644517` | `2682919` | 1708 | 578 | Same validation / test members |
| `83555610` | `1044678` | 1319 | 1842 | Same validation / test members |

In validation row 1708, the ordered pair is `29412015#57644517`. In test row 578, the same two offers occur in reverse order as `57644517#29412015`. This is why the ordered pair-ID overlap count is zero for that cell while the unordered pair overlap count is one. The pair ID correctly reflects the source row's endpoint order; this is a source-level mirrored pair, not a loader-generated ID.

The JSON investigation artifact retains all 29,169 distinct affected raw rows with their source archive member, one-based row number, source partition SHA-256, raw-row SHA-256, pair ID, label, hard-negative flag, both endpoint offer IDs, both product entity IDs, source row payload, overlap reason, and every configuration in which the row is implicated. The Markdown report provides the row references and IDs in a readable index. The JSON is the complete evidence source; the table above is an illustrative subset.

## Implementation changes and regression coverage

No correction to archive member selection, loader ID mapping, pair-ID construction, or canonicalisation was warranted. Validation rules have not been weakened.

The changes in this branch are:

- Split-overlap report output now exposes shared product entity IDs separately as evaluation diagnostics and explicitly marks them as non-blocking.
- The validation docstring and data contract describe entity membership and offer leakage as separate invariants.
- A reproducible raw-source investigation script verifies archive members, expected configuration tags, source partition hashes, raw-to-loader identifiers, and pair-ID construction; it writes deduplicated JSON/Markdown row-level evidence.
- The matrix workflow runs the investigation alongside the full matrix and uploads the report artifacts only.
- Regression tests verify that shared entity IDs with distinct offers are accepted in seen mode, while exact pair-ID reuse and reversed unordered-pair reuse are independently detected. Within-partition mirrored unordered pairs are also rejected.

No Account 2, Account 3, or Account 4 model/retrieval implementation files are changed.

## Reproduction

From the repository root with the locked project environment installed:

~~~bash
uv run --no-sync python scripts/profile_wdc_matrix.py \
  --data-dir data/raw/wdc-products \
  --output-dir reports/data-quality/wdc-pairwise-matrix

uv run --no-sync python scripts/investigate_wdc_partition_integrity.py \
  --data-dir data/raw/wdc-products \
  --output-dir reports/data-quality/wdc-integrity-investigation \
  --matrix-summary reports/data-quality/wdc-pairwise-matrix/matrix_summary.json
~~~

Both commands profile all 27 configurations. The matrix command returns non-zero when integrity failures are present but writes the complete matrix first. The investigation command writes the source-row findings and returns non-zero only for incomplete inputs or failures in archive/member/partition/loader provenance checks. The raw ZIP archives and extracted source rows are kept outside GitHub artifacts and are not committed.

The original pre-investigation baseline remains available in WDC matrix workflow run #16 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48131520703). The row-level re-execution, matrix comparison, and artifacts are retained in the current branch's WDC pairwise investigation workflow runs; PR #7 records the latest run IDs and artifact digests.

## Disposition

Available to downstream work: all nine unseen configurations (three archive families by three development sizes), because all pass offer, ordered-pair, unordered-pair, entity-membership, and provenance checks.

Blocked pending upstream resolution: all nine seen and all nine half-seen configurations. Their source rows violate the published offer-disjointness guarantee. Do not treat them as leakage-free or repair them by deleting rows, changing split assignment, reconstructing a test set, or mutating the official archives.
