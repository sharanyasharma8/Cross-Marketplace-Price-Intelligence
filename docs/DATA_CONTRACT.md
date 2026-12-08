# Shared data contract

This contract is the interface between official benchmark data and downstream retrieval, matching, clustering and observed-price analysis. The implementation is defined in `src/product_resolution/schema.py`.

## Types and fields

- `BenchmarkConfig(task, corner_case_percent, development_size, evaluation)` identifies one WDC benchmark variant. The safe default evaluation mode is `unseen`. The official dimensions remain 20/50/80 corner-case level, small/medium/large development size and seen/half-seen/unseen test mode.
- `BenchmarkSplitMetadata(config, split, source_file, source_sha256)` records the exact input file and split.
- `Offer` stores the canonical `offer_id`, identity attributes, observed `price`, `price_currency`, `product_entity_id` and source fields. Raw prices and identifiers are retained for audit and downstream observed-price aggregation; they are not predictive features.
- `PairwiseExample` and `MulticlassExample` retain benchmark labels and split metadata separately from the offer identity attributes.
- `OfferFeatures(brand, title, description)` is the only model-facing predictive representation.

The official WDC source names are canonicalised as follows: `id` → `offer_id`, `cluster_id` → `product_entity_id`, and `priceCurrency` → `price_currency`.

## Predictive feature boundary

Every predictive component must use exactly these fields:

- `brand`
- `title`
- `description`

The `OfferFeatures` type contains only these three attributes. It has no price, currency, ID, entity ID, label, pair ID, hard-negative indicator, split field or arbitrary source metadata. `offer_to_features(offer)` applies this explicit allow-list. Any non-identity feature profile is rejected.

Prices and currency remain available on raw `Offer` records for observed-price reporting after resolution. Their availability in the data contract does not make them permitted matching features.

## Loading interfaces

```python
from pathlib import Path
from product_resolution.schema import BenchmarkConfig
from product_resolution.loader import load_pairwise, load_multiclass

config = BenchmarkConfig(
    task="pairwise",
    corner_case_percent=80,
    development_size="small",
    evaluation="unseen",
)
train = load_pairwise(Path("train.json.gz"), config, split="train")
```

Signatures:

- `load_pairwise(path: Path, config: BenchmarkConfig, split: SplitName) -> list[PairwiseExample]`
- `load_multiclass(path: Path, config: BenchmarkConfig, split: SplitName) -> list[MulticlassExample]`
- `offer_to_features(offer: Offer, profile: FeatureProfile = "identity") -> OfferFeatures`

The loader preserves source columns under `source_fields` and does not rewrite, filter or regenerate official partition rows.

## Validation semantics

- Pairwise labels are checked against left/right `product_entity_id` values, and `pair_id` must preserve the source `id_left#id_right` ordering.
- Multiclass labels must equal the offer's `product_entity_id`.
- Offer IDs must be disjoint across train, validation and test. Duplicate records, pair IDs and repeated unordered pairs are checked within and across partitions.
- Seen/half-seen/unseen membership is evaluated against the complete development set (training plus validation). For multiclass test records, each `unseen` flag must agree with entity membership in development.
- The validator reads the supplied official partitions only; it never regenerates, shuffles or edits them.

## Current WDC Products source-integrity disposition

The completed source-level investigation found that only the nine `unseen` pairwise configurations passed the offer/pair disjointness checks. All nine `seen` and all nine `half-seen` configurations contain cross-partition source offer/pair reuse. The investigation traced this to the original archive members, not the loader or pair-ID construction.

Therefore, only the nine unseen configurations are approved for current empirical pairwise scoring. The seen and half-seen partitions remain blocked unless the benchmark publisher provides corrected data or an authoritative explanation. Do not bypass the validator by filtering, reassigning or rewriting source rows.

See `docs/PROJECT_EVIDENCE_STATUS.md` and the source investigation linked from Account 1 PR #7 for the evidence and archive hashes.
