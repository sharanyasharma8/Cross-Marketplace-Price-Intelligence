# Shared data contract

This contract is the interface between data preparation and downstream matching work.
The internal representation is defined in `src/product_resolution/schema.py` and uses
Python frozen dataclasses with explicit type aliases.

## Types and fields

- `BenchmarkConfig(task, corner_case_percent, development_size, evaluation)` identifies
  one WDC benchmark variant. `task` is `pairwise` or `multiclass`; difficulty is 20, 50,
  or 80; development size is `small`, `medium`, or `large`; test evaluation is `seen`,
  `half-seen`, or `unseen`. `archive_name` resolves to `20pair` … `80multi`.
- `BenchmarkSplitMetadata(config, split, source_file, source_sha256)` records the exact
  input file and split. `split` is `train`, `validation`, or `test`.
- `Offer(offer_id, brand, title, description, price, price_currency,
  product_entity_id, source_fields)` represents one marketplace offer. The official
  source `id` becomes `offer_id`; `cluster_id` becomes `product_entity_id`; `priceCurrency`
  becomes `price_currency`. All five WDC offer attributes are preserved.
- `PairwiseExample(pair_id, left, right, label, is_hard_negative, metadata,
  source_fields)` represents one binary matching example. `label` is 0 or 1.
- `MulticlassExample(offer, label, unseen, metadata, source_fields)` represents one
  multiclass example. `label` is kept as a string because the source cluster identifier
  can be numeric; `unseen` remains evaluation metadata.
- `OfferFeatures(brand, title, description)` is the only typed predictive
  representation. `identity` is the only supported feature profile. There is no
  price-bearing `official` feature profile.

## Leakage boundary

`offer_id`, `product_entity_id` / source `cluster_id`, `pair_id`, labels, `is_hard_negative`,
`unseen`, split information, source filenames, hashes, and arbitrary `source_fields` are
metadata. They are not accepted by `OfferFeatures` and are never emitted by
`offer_to_features`. The only supported identity profile contains no price or currency. A downstream
pipeline must consume `OfferFeatures`, not raw source dictionaries.

## Loading interfaces

```python
from pathlib import Path
from product_resolution.schema import BenchmarkConfig
from product_resolution.loader import load_pairwise, load_multiclass

config = BenchmarkConfig(
    task="pairwise", corner_case_percent=80, development_size="small", evaluation="unseen"
)
train = load_pairwise(Path("train.json.gz"), config, split="train")
```

Signatures:

- `load_pairwise(path: Path, config: BenchmarkConfig, split: SplitName) -> list[PairwiseExample]`
- `load_multiclass(path: Path, config: BenchmarkConfig, split: SplitName) -> list[MulticlassExample]`
- `offer_to_features(offer: Offer, profile: FeatureProfile = "identity") -> OfferFeatures`

The loader preserves raw source columns under `source_fields` and does not rewrite or
regenerate any official partition.

## Validation semantics

- Pairwise labels are checked against left/right `product_entity_id` values, and
  `pair_id` must preserve the official `id_left#id_right` ordering.
- Multiclass labels must equal the offer's `product_entity_id`.
- Offer IDs must remain disjoint across train, validation, and test. Repeated offer
  attributes and duplicate pair identifiers are checked within partitions.
- Seen/half-seen/unseen membership is evaluated against the complete development
  set (training plus validation), matching the benchmark's development/test boundary.
  For multiclass test records, each `unseen` flag must agree with that offer's entity
  membership in the development set.
- The validator reads the supplied official partitions only; it never regenerates
  or reshuffles them.
- Pair identifiers and unordered pair identities must be unique within each split and
  disjoint across splits. An offer identifier must resolve to one stable
  attribute/entity signature wherever it appears. Pair labels are checked against
  entity-ID equality.
- Each loaded row carries its source filename and SHA-256. Full split validation rejects
  empty source names, malformed SHA-256 values, a task type inconsistent with its
  record type, mixed configurations, and metadata whose declared split is incorrect.

See module docstrings for the acquisition and validation interfaces.

## Reproducible data-quality report

Once the official archive is downloaded and all three partitions are extracted, run:

~~~bash
uv run --no-sync python scripts/profile_wdc.py --data-dir data/raw/wdc-products/extracted --task pairwise --corner-case-percent 80 --development-size small --evaluation unseen --output-dir reports/data-quality/wdc-80pair-small-unseen
~~~

The command loads train, validation and test, validates the split boundary, verifies
the downloaded archive against `download_manifest.json`, checks the ZIP CRC and
recomputes each partition SHA-256. It writes `data_quality_report.json` and
`data_quality_report.md` with measured per-split and aggregate counts, missingness
counts/rates, label distributions, duplicate/conflict diagnostics, source hashes and
integrity-check outcomes. When offer IDs cross a split boundary, the report also records
the affected source partitions, entity IDs, titles and associated pair IDs so the
violation can be traced back to source rows without committing raw archives.
Missingness rates use distinct offer IDs as the population;
a separate occurrence-weighted view is included for pairwise endpoints. A failed
integrity check is recorded in the report and returns a non-zero exit status. Repeated
offer references in pairwise rows are reported separately from duplicated pair records;
identical feature signatures across different offer IDs are diagnostics, not automatic
proof of a duplicate marketplace listing.

Run the complete official pairwise matrix (all 27 combinations) with:

~~~bash
uv run --no-sync python scripts/profile_wdc_matrix.py \
  --data-dir data/raw/wdc-products \
  --output-dir reports/data-quality/wdc-pairwise-matrix
~~~

The matrix runner downloads and extracts the official `20pair`, `50pair`, and
`80pair` archives using the downloader and its integrity manifest. It profiles
each corner-case proportion (20%, 50%, 80%), development size (small, medium,
large), and test entity mode (seen, half-seen, unseen). It writes one JSON and
Markdown report per configuration plus `matrix_summary.json` and
`matrix_summary.md`. The matrix summary records archive SHA-256 and byte size,
ZIP CRC and manifest outcomes, all completed/incomplete configurations, measured
partition counts, and exact failures. Integrity-failed configurations are still
fully reported before the command returns non-zero; unavailable archives or
unloadable partitions are marked incomplete rather than assigned invented values.

Pairwise reports separately count hard negatives and random negatives among
negative-labelled rows. Test membership is measured by distinct product entities
in the combined train-plus-validation development set. The report includes the
seen/unseen entity counts and fractions, membership result, and separate offer-ID,
pair-ID, and unordered-pair disjointness summaries. Exact overlapping offer IDs
retain their source partition, entity, title, and pair-ID evidence.

The GitHub Actions workflow `WDC pairwise 27-configuration data quality` runs
this matrix and uploads only JSON/Markdown reports. Downloaded archives and
extracted source partitions stay outside Git and are not included in the workflow
artifact.


## Live archive integrity observation

A live acquisition of the official 80pair archive on 2026-12-08 succeeded and
passed ZIP CRC validation. The downloaded archive was 21,985,075 bytes with
SHA-256
`b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`.
The selected small/seen files contained 2,500 training pairs, 2,500 validation
pairs and 4,500 gold-standard test pairs. The report found four offer IDs shared
between `wdcproducts80cc20rnd000un_valid_small.json.gz` and
`wdcproducts80cc20rnd000un_gs.json.gz`:

- `40482961` (entity `1671509`)
- `5700486` (entity `295197`)
- `82648755` (entity `939822`)
- `87668280` (entity `1456309`)

This conflicts with the WDC benchmark's published guarantee that offers are
assigned to exactly one split. The integrity workflow therefore exits non-zero
for this acquired archive. Do not silently remove, reassign, or regenerate these
offers to make the check pass; retain the failure evidence and seek an authoritative
corrected archive or explanation before treating these partitions as leakage-free.
This observation applies to the downloaded archive digest above and must be
rechecked if the upstream archive changes.

## Entity visibility versus offer leakage

The WDC evaluation modes describe product-entity membership, not permission to reuse
the same offer in different partitions:

- `seen`: every test product entity is represented in train or validation.
- `half-seen`: approximately half of the distinct test product entities are represented
  in train or validation.
- `unseen`: no test product entities are represented in train or validation.

An entity ID may therefore appear in both development and test for seen/half-seen
configurations. This is expected and is measured separately by
`validate_evaluation_config`. It is not a leakage failure.

Offer IDs remain strictly partition-disjoint in all three modes. Pair IDs and unordered
pair identities are independently checked for cross-partition reuse. Repeated
appearances of an offer as an endpoint in multiple pair rows inside one partition are
normal pairwise references; the same offer ID appearing in another partition is not.

The quality report records entity-ID intersections as non-blocking evaluation diagnostics.
Only offer-ID, pair-ID, unordered-pair reuse and other source/metadata validation
violations affect the integrity result.

## Reproducing the row-level partition investigation

Run the complete acquisition, matrix profile, and raw-source investigation:

~~~bash
uv run --no-sync python scripts/profile_wdc_matrix.py \
  --data-dir data/raw/wdc-products \
  --output-dir reports/data-quality/wdc-pairwise-matrix

uv run --no-sync python scripts/investigate_wdc_partition_integrity.py \
  --data-dir data/raw/wdc-products \
  --output-dir reports/data-quality/wdc-integrity-investigation
~~~

The investigation lists every archive member and records each selected train,
validation and test member for all 27 configurations. It reads the original
compressed JSON rows, records one-based source row numbers, row-level SHA-256
digests, original pair IDs, endpoint offer/entity IDs and full source row payloads
for every row implicated in cross-split offer, pair-ID or unordered-pair overlap.
It independently compares original source IDs with the canonical loader output and
checks that the source pair ID equals `id_left#id_right`.

The investigation also records entity intersections separately and confirms that
entity overlap does not itself fail validation. If the raw source rows already contain
the overlapping IDs, the selected archive members are correct, and loader ID/pair
projection mismatches are zero, the failure is attributed to the official archive
payload rather than canonicalisation or identifier construction. No overlapping row
is removed, rewritten, reassigned, or filtered.

The source SHA-256 values in the downloader manifest establish byte-for-byte
provenance for the files retrieved from the official URL; WDC does not publish a
separate signed upstream checksum for these ZIP files. ZIP CRC checks verify
archive-member integrity but are not an upstream authenticity signature.

The original matrix evidence from branch head
`a7d99fcd54df00231912d46b73e0ffe4ef7a04f5` is retained in GitHub Actions matrix
run `48131520703` (artifact `16197569805`). The later investigation report includes
the baseline counts and a side-by-side comparison against the refreshed 27-cell run.

## Investigation report

The row-level source investigation and current disposition are documented in
`docs/WDC_PARTITION_INTEGRITY_INVESTIGATION.md` (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/main/docs/WDC_PARTITION_INTEGRITY_INVESTIGATION.md).
It distinguishes expected seen/half-seen product-entity membership from strict
cross-partition offer isolation and records exact original source rows, archive
member provenance, identifier checks, and the 27-configuration disposition.

## Official partition file resolution

The WDC archive members use training and validation filenames with `small`,
`medium`, or `large` suffixes. Gold-standard test members use the `*_gs`
suffix. Test unseen share is encoded as `rnd000un` (seen), `rnd050un`
(half-seen), or `rnd100un` (unseen). The resolver also accepts simple fixture
names such as `train_small.jsonl`, `val_small.jsonl`, and `test_unseen.jsonl`,
and raises an error rather than guessing when no unique match exists.

## Empirical scoring allowlist

The completed source investigation covered all 27 official pairwise configurations (20%, 50% and 80% corner-case levels; small, medium and large development sets; seen, half-seen and unseen modes). Nine unseen configurations passed offer-ID, pair-ID and unordered-pair disjointness checks. All nine seen and all nine half-seen configurations failed because the original source archive members contain source-level cross-partition offer/pair reuse. There were no incomplete cells and the investigation found no loader or pair-ID projection defect.

Only the nine unseen configurations are approved for empirical model scoring. The full 27-cell grid remains a source-integrity profiling and documentation design; it must not be presented as 27 valid model evaluations. Keep the original failed seen/half-seen evidence. Do not filter, drop, regenerate, rewrite or reassign source rows to force an integrity pass.

The per-configuration profiler and matrix investigator can still inspect seen and half-seen archive members to make source defects visible. Their output is data-quality evidence, not model evaluation or permission to score those cells. Use the safe unseen configuration in model, calibration and benchmark examples.

The original 80pair/small/seen observation is retained in the source report for traceability: it recorded four offer IDs shared by validation and the gold-standard file. The later full investigation established that the issue is not limited to that one cell.