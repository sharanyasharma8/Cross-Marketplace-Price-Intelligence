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

Matched source text and source field are retained alongside canonical values for
attributes with literal text matches. Product type is categorical. Its raw value is
the normalized cue text used to assign the category, not an exact source substring.
Unit conversions affect the canonical comparison value, not the original numeric
text. Values with a comma followed by three digits are skipped as numerically
ambiguous rather than guessing whether the comma is a decimal or thousands separator.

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

- `typed_model`, `typed_specs`, `typed_pack` and `typed_variants` add one typed
  attribute group to the historical 18 columns.
- `typed_all` adds the full typed attribute vocabulary.
- `typed_without_model`, `typed_without_specs`, `typed_without_pack`,
  `typed_without_variants` and `typed_without_product_type` remove one group from
  the full typed representation.
- `typed_without_<attribute>` and `typed_only_<attribute>` are also available in
  the feature builder for targeted experiments.

The four group-addition profiles exclude the new alias-aware brand-state columns.
This isolates each typed group against the historical 18-column baseline.
The full typed profile and group-removal profiles include the alias-aware brand
states. The historical brand exact and token-similarity features remain unchanged.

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

`scripts/run_identity_attribute_ablation.py` uses the approved 50pair archive and
exactly the `50_small_unseen` train and validation partitions. It verifies the
archive SHA-256 and size against the approved provenance registry, validates both
partitions, and checks train/validation offer and pair disjointness. It never
extracts, parses or loads the held-out test partition. The result records zero
held-out test rows loaded.

The experiment inspects ZIP member metadata and extracts only the uniquely matched
train and validation members into an isolated directory. The archive integrity
check may read ZIP member bytes for CRC validation, but test rows are never
deserialized. The full archive extractor is not used.

The experiment runs 45 model fits across seeds 42, 123 and 2026:

- Word and character TF-IDF baselines. Each model selects from the configured
  regularization values using validation data. Vocabularies are fitted on training
  offers only.
- Random Forest baseline, full typed profile and group-level additions/removals.
  All profiles use one fixed 150-tree candidate, with the same train and validation
  rows and the same three seeds.
- XGBoost baseline and full typed profile. Both use the same first configured
  candidate, the same train and validation rows, and the same three seeds.
  Early stopping uses the validation partition.

The group-addition profiles compare each typed group against the original
18-column baseline. Group-removal profiles compare the full typed profile with
one group removed. The alias-aware brand-state features are excluded from
group-addition profiles and retained in the full and group-removal profiles.
This keeps the feature contribution comparisons distinct. Random Forest and
XGBoost parameters used for each fitted run, including XGBoost best iteration,
are saved with the JSON evidence.

The JSON records precision, recall, F1, PR-AUC, hard-negative and random-negative
false-positive rates, calibration diagnostics, decision coverage, per-attribute
missing and ambiguous subgroup metrics, representative validation errors,
fit and inference times, and fitted model parameters. The JSON and Markdown
progress files are updated after every completed model fit. If a workflow is
cancelled, the saved files show the completed runs and an incomplete status.
An incomplete run is not accepted as a completed experiment.

Validation graph clustering diagnostics are computed once at seed 42 for the
baseline and full typed Random Forest and XGBoost models. The report includes
B-cubed and pairwise clustering precision, recall and F1, false-merge pairs and
fragmented pairs. These metrics describe the graph induced by validation pairs.
They are not an end-to-end catalogue clustering benchmark. Entity IDs are used
only as clustering truth labels, never as predictive features.

All model and threshold selection use validation data. Precision, recall, F1,
PR-AUC, calibration and decision coverage are development estimates, not
independent final performance estimates. Decision thresholds use assumed costs
(FP=5, FN=1, review=0.25). The experiment covers one approved WDC Products
configuration: 50% corner-case, small, unseen. It does not establish
generalisation to other benchmark configurations or marketplace domains.

The JSON stores the experiment commit and script hashes, configuration hash,
archive and partition hashes, seed list, package versions, Python version,
platform details and model parameters. The Markdown report is generated from
the same JSON evidence after the experiment completes.
 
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
