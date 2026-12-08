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
- `OfferFeatures(brand, title, description, price, price_currency)` is the only typed
  predictive representation. Use `offer_to_features(offer, profile="identity")` by
  default. The `official` profile explicitly adds price and currency.

## Leakage boundary

`offer_id`, `product_entity_id` / source `cluster_id`, `pair_id`, labels, `is_hard_negative`,
`unseen`, split information, source filenames, hashes, and arbitrary `source_fields` are
metadata. They are not accepted by `OfferFeatures` and are never emitted by
`offer_to_features`. The identity profile does not contain price or currency. A downstream
pipeline should consume `OfferFeatures`, not raw source dictionaries.

## Loading interfaces

```python
from pathlib import Path
from product_resolution.schema import BenchmarkConfig
from product_resolution.loader import load_pairwise, load_multiclass

config = BenchmarkConfig(task="pairwise", corner_case_percent=80,
                         development_size="small", evaluation="seen")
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

See module docstrings for the acquisition and validation interfaces.


## Official partition file resolution

The WDC archive members use training and validation filenames with `small`,
`medium`, or `large` suffixes. Gold-standard test members use the `*_gs`
suffix. Test unseen share is encoded as `rnd000un` (seen), `rnd050un`
(half-seen), or `rnd100un` (unseen). The resolver also accepts simple fixture
names such as `train_small.jsonl`, `val_small.jsonl`, and `test_seen.jsonl`,
and raises an error rather than guessing when no unique match exists.
