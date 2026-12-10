# Identity attribute representation and variant-aware disambiguation

## Scope and contract

This change adds a typed, confidence-aware identity layer for classical matching and
conservative cluster compatibility. The parser reads exactly three fields:

- brand
- title
- description

It does not inspect offer identifiers, pair identifiers, labels, entity identifiers,
price, currency, category, source fields, marketplace attributes, or external
metadata. Raw matched values are retained beside normalized values. A missing
attribute is never filled from a catalogue, schema, label, or another offer.

The historical 18-feature structured profile remains the default and keeps its
original feature names and order. The typed profiles are opt-in so existing
baseline artifacts and callers are not silently reinterpreted. RF and XGBoost
accept a feature-profile argument; their default profile remains baseline.

## Typed parser interface

The public parser API is in
src/product_resolution/classical/identity_attributes.py:

- extract_identity_attributes(record) returns an IdentityAttributes object.
- AttributeValue keeps raw, canonical, confidence, and source_field.
- compare_attribute(left, right, name) emits one AttributeComparison.
- compare_identity_attributes(left, right) compares the full supported vocabulary.
- ComparisonState is one of exact_agreement, normalized_agreement,
  partial_agreement, missing, contradiction, or ambiguous.

Callers should pass an Offer or a mapping/object with brand, title, and description.
For mappings, the parser accesses only those exact keys. For objects, it accesses
only those three attributes.

### Supported attributes

| Attribute | Canonical unit / representation | Notes |
|---|---|---|
| brand | normalized documented alias / Unicode text | Alias table is intentionally finite; unknown brands remain normalized text |
| model_number | alphanumeric lowercase token | Explicit model/part cue and known device-family patterns receive high confidence; standards/protocol tokens are excluded |
| storage_gb | decimal GB | TB=1000 GB; TiB=1024 GB; GiB=1.073741824 GB |
| ram_gb | decimal GB | Classified only with nearby RAM/memory/DDR context |
| capacity_gb | decimal GB | Generic GB/TB value without storage-vs-RAM context stays low-confidence |
| screen_size_mm | millimetres | Inches are converted using 25.4 mm/in |
| dimensions_mm | sorted millimetre components | Two- or three-dimensional values; a shared trailing unit is supported |
| weight_g | grams | kg, mg, oz and lb normalized to grams |
| battery_capacity_mah | milliamp-hours | Ah converted to mAh |
| voltage_v | volts | mV and kV converted to volts |
| power_w | watts | mW and kW converted to watts |
| frequency_hz | hertz | kHz, MHz and GHz converted to Hz |
| pack_quantity | integer count | Pack/package/set/bundle of N and N-pack/pieces/count cues |
| generation | integer | Explicit Gen N and Nth generation cues |
| product_type | normalized type cue | Distinguishes devices from accessories where the text supports it |
| variant_tier | normalized tier token | Pro/Max/Ultra/Mini/FE/etc.; high confidence only with a recognized model family |
| connectivity | normalized standard token | Wi-Fi, LTE/4G/5G and Bluetooth; pairwise evidence only, not a universal hard veto |

Raw substrings and source field are preserved. Unit conversions affect the canonical
comparison value, not the original text. Values with a comma followed by three digits
are skipped as numerically ambiguous rather than guessing whether the comma is a
decimal or thousands separator.

## Confidence and comparison semantics

Model extraction confidence is highest when an explicit model/part-number label is
present, followed by separator-rich codes and uppercase alphanumeric tokens.
Lowercase mixed alphanumeric strings without identifying context are ambiguous.
A finite set of protocol/standards tokens such as Wi-Fi, USB, HDMI, DDR and PCIe
versions is excluded from model-number extraction.

High-confidence unit-bearing specifications normalize into attribute-specific
spaces. A bare value such as 128GB is not automatically assumed to be storage or RAM;
without a local cue it is retained as capacity_gb with confidence below the hard
contradiction threshold.

Comparison rules:

1. Missing on either side yields missing.
2. Exact raw agreement yields exact_agreement.
3. Equal canonical values with different raw formatting/units yield normalized_agreement.
4. Overlapping multi-valued candidate sets yield partial_agreement, with capped
   confidence.
5. Multiple incompatible values within one offer, low-confidence extraction, or
   non-overlapping multi-value sets yield ambiguous.
6. A single high-confidence, non-overlapping value on each side yields contradiction.

The minimum confidence threshold for a contradiction is 0.88. An attribute with
several distinct values in one offer is capped at 0.65 because descriptions often
list selectable options, compatibility lists or multiple bundle contents rather
than one unambiguous SKU.

## Pairwise structured features

The baseline profile remains exactly 18 historical columns. Typed profiles append
brand canonical agreement states, one-hot comparison states for each selected
attribute, per-attribute comparison confidence, and aggregate counts of
contradictions, ambiguities, agreements and comparable attributes.

Profiles:

- typed_model
- typed_specs
- typed_pack
- typed_variants
- typed_all
- typed_without_model
- typed_without_specs
- typed_without_pack
- typed_without_variants
- typed_without_product_type
- typed_without_<attribute> (single-attribute ablation)
- typed_only_<attribute> (single-attribute feature group)

The brand ablation removes the added canonical brand-state features but retains
historical baseline brand exact/token features; it is therefore an ablation of the
new alias-aware brand representation, not of brand evidence altogether. The
baseline is kept intact for a valid paired comparison.

The feature builder obtains OfferFeatures through the identity profile and then
parses typed values from the same brand/title/description inputs. No label, pair
ID, entity ID, source metadata, price, currency, category, or model field from
metadata is used. IDs may be used by the evaluation and clustering code only for
record lookup, never as predictive inputs.

## Clustering compatibility

The constrained union-find and complete-linkage algorithms continue checking every
cross-cluster pair before joining clusters. The compatibility layer now calls the
same typed parser used by the RF/XGBoost features. It ignores structured metadata
fields and only emits a veto for high-confidence contradictions in:

- model number
- storage
- RAM
- screen size
- dimensions
- pack quantity
- generation
- product type
- recognized variant tier

Weak generic capacity, weight, battery capacity, voltage, power, frequency and
connectivity differences remain pairwise evidence rather than universal hard
constraints. Generic "case" cues also have reduced confidence. Missing and ambiguous
attributes never veto a merge. This reduces the risk of one poorly extracted number
blocking an otherwise valid cluster while still stopping high-confidence model,
configuration, pack, generation, device/accessory and variant contradictions along
transitive paths.

A title that says "iPhone 15 Pro" and another that says "iPhone 15" does not receive
an invented "base" tier for the latter; the tier comparison is missing, not a hard
conflict. The pairwise model can still use the observed Pro cue. This is an explicit
recall-preserving limitation rather than manufacturing missing information.

## Validation-only experiment

scripts/run_identity_attribute_ablation.py uses the approved 50pair archive and
exactly the 50_small_unseen train and validation partitions. It verifies the archive
SHA-256 and size against the approved provenance registry, validates both partitions,
and checks train/validation offer and pair disjointness. It never resolves or opens
the held-out test partition; the result records zero held-out test rows loaded.

The experiment verifies the official 50pair archive hash, inspects ZIP member
metadata, and extracts only the uniquely matched train and validation members
into an isolated experiment directory. The archive downloader's CRC integrity
check can scan ZIP member bytes, but the experiment never extracts or deserializes
test rows. It does not use the repository's full archive extractor. Dedicated unit
tests check that test-named and ambiguous members are not selected.

The primary model comparison uses the same train/validation rows and seeds 42,
123 and 2026 for:

- word and character TF-IDF baselines
- baseline RF and XGBoost
- full typed RF and XGBoost

The primary RF/XGBoost models use the existing configured candidate grids and
validation-only model/threshold selection. RF feature-group ablations use one
predeclared fixed RF candidate for every profile, including the baseline and full
typed reference; this makes the deltas paired without repeating a separate
four-candidate search for each feature subset. These group ablations use all three
seeds. Single-attribute leave-one-out ablations use the same fixed candidate on
seed 42, reusing the corresponding fixed baseline/full references from the group
ablation rather than refitting them. Single-attribute effects are exploratory
single-seed evidence.

The report includes precision, recall, F1, average precision (PR-AUC),
hard-negative and random-negative false-positive rates, raw probability
Brier/log loss/ECE, match/review/reject coverage under explicit assumed decision
costs, per-attribute missing/ambiguous sensitivity, and representative validation
errors. Validation-graph clustering diagnostics are computed once at seed 42 for
the word/character TF-IDF and primary baseline/full-typed RF/XGBoost comparisons;
group and single-attribute ablations retain pairwise metrics without repeating
the expensive cluster-construction step. False-positive cluster pairs represent
false merges, while false-negative cluster pairs represent fragmentation on that
observed validation graph.

The pair-graph clustering diagnostic uses entity IDs only as truth labels for
clustering metrics. It is not an end-to-end catalogue clustering benchmark. The
validation scores are model-development estimates because this same partition is
used for model/profile selection and threshold tuning. Calibration metrics are
diagnostics on raw validation probabilities, not a held-out calibration estimate.

## Limits and operating guidance

- A text-only parser cannot recover a missing model number, unit or generation.
- Brand aliases, product-type vocabulary and model-family patterns are finite and
  need domain review before expanding.
- Marketplace titles may list multiple configurations or products compatible with
  a device. Such values are retained but marked ambiguous.
- Unit strings and locale-specific numeric conventions outside the implemented
  vocabulary may be missed; ambiguous thousands/decimal punctuation is skipped.
- Product type can be obscured by short or promotional text. A generic case/cover
  cue is not treated as a reliable product-type veto.
- Model names that differ only by unrecognized suffixes can still be missed.
- A normalized attribute agreement is not a guarantee of same-SKU identity; text
  similarity and the full pairwise model remain necessary.
- No new model family, Transformer change, retrieval method, data-ingestion change
  or test-set tuning is part of this work.
