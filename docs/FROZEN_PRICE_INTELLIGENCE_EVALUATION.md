# Frozen-prediction clustering and observed-price evaluation

Disposition: downstream price grouping is not reliable enough for unattended price intelligence. This is a post-hoc diagnostic on the completed WDC Products 80pair/small/unseen test population. It uses only saved binary decisions and scores from the canonical classical cell artifact. No model fitting, test rescoring, calibration, threshold selection, or model selection was performed.

## Population and provenance

- Canonical classical workflow: 48292182515 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48292182515).
- Frozen cell artifact: 16299090953 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16299090953); SHA-256 pin `bcbc75e573a5358303bfabe919a277975960bac143eceb0583a33bf08b18298d`.
- Post-hoc evaluation workflow: 48563373122 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48563373122).
- Evaluation report artifact: 16414216037 (Link: Link: https://api.github.com/repos/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/artifacts/16414216037); GitHub artifact digest `sha256:951b4009908ecebfb0af5041b60cb73f85a935117da62a370fca2c66d05aea30`.
- Official source archive: 80pair, 21,985,075 bytes, SHA-256 `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`.
- Test partition SHA-256: `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297`.
- Population: 4,500 pair rows, 1,000 unique offers and 500 true product entities.

The workflow verifies the fixed cell manifest, self-digest, exact 215-file payload inventory, each file's size and SHA-256, the official source archive, the test partition, ordered test pair IDs/labels, saved scores and thresholds, and frozen prediction consistency before evaluating the graph.

## Observed-price coverage

Of the 1,000 test offers:
- 803 have a positive parseable observed price and an explicit three-letter currency code.
- 197 have a missing/invalid price or missing/unsupported currency and are excluded from same-currency pair comparison.
- The eligible offers contain 40 distinct three-letter currency codes. This is a syntactic code check, not a claim that every code is validated against a current ISO currency registry.
- The ground-truth test offers form 120 distinct same-product, same-currency pairs with usable prices.

The pair metric is defined as follows. A predicted pair consists of two distinct price-eligible offers placed in the same predicted cluster and carrying the same explicit currency. A gold pair consists of two distinct price-eligible offers with the same true product entity and the same currency. Precision/recall/F1 compare those two pair sets. No conversion or comparison across currencies is performed.

These metrics assess whether the resolver groups offers correctly for potential same-currency aggregation. They do not measure numerical price-summary error, price forecasting accuracy, or live-marketplace coverage.

## Results across the four learned baselines

Means are unweighted averages over the three saved seed outputs for the *same held-out population*. They are descriptive only; the seeds are not independent test samples and the table is not a model-selection exercise.

| Frozen baseline | Cluster pairwise P | Cluster pairwise R | Cluster pairwise F1 | Price-pair P | Price-pair R | Price-pair F1 | False price pairs (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Word TF-IDF | 0.1890 | 0.5580 | 0.2824 | 0.2114 | 0.6167 | 0.3149 | 276.0 |
| Character TF-IDF | 0.1946 | 0.6320 | 0.2976 | 0.2214 | 0.7250 | 0.3392 | 306.0 |
| Magellan-style Random Forest | 0.2279 | 0.5613 | 0.3241 | 0.2366 | 0.6028 | 0.3398 | 233.7 |
| XGBoost | 0.2218 | 0.5947 | 0.3230 | 0.2279 | 0.6417 | 0.3363 | 260.3 |

The three-seed ranges are narrow for some models but are still repeated runs on one fixed test population. The small differences do not support a universal winner.

The tree baselines improve cluster precision/F1 over the text-only models, but price-pair precision remains only about 21–24%. This means roughly 76–79% of predicted comparable-price offer pairs are incorrect at these frozen operating points. The false price-pair counts range from about 234 to 306 per model on this test graph. That is not a safe basis for automated product-price comparisons.

## Exact-rule baselines

| Rule | Cluster pairwise F1 | Price-pair P | Price-pair R | Price-pair F1 |
|---|---:|---:|---:|---:|
| Brand | 0.1084 | 0.2623 | 0.1333 | 0.1768 |
| Model number | 0.1377 | 0.4231 | 0.1833 | 0.2558 |
| Brand + title | 0.0000 | n/a | 0.0000 | n/a |
| Title | 0.0000 | n/a | 0.0000 | n/a |

The model-number rule has higher precision but retrieves very few gold comparable-price pairs. Exact title and brand-plus-title make no positive decisions, so price-pair precision and F1 are undefined rather than zero.

## Interpretation and release boundary

- Only saved positive pair decisions become graph edges.
- All bundles use the existing `constrained_union_find` clustering method, which checks cross-cluster identity compatibility. Unconstrained connected components are not used.
- The same completed 80pair/small/unseen test population was already used for the original pairwise benchmark. This post-hoc analysis adds a downstream diagnostic; it is not an independent holdout and must not be used for model or threshold selection.
- WDC Products records do not provide a verified marketplace/site identifier. This dataset cannot establish distinct marketplace coverage, seller diversity, or cross-marketplace spread.
- Currency is kept separate. FX conversion is false; inferred prices and live price histories are false.
- The reported pair metrics do not validate the numerical accuracy of median/min/max price summaries. They validate only the predicted grouping of observed-price offers against gold product identity.

Decision: the observed-price aggregation code is implemented and guarded, but these frozen predictions do not produce sufficiently precise product groups for dependable automated price intelligence. The next research priority is better candidate recall and variant/model-number disambiguation, followed by a separately designed downstream evaluation—not a larger scorer or a new model family.
