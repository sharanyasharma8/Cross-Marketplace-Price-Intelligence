# Cross-source marketplace product-matching protocol

**Protocol ID:** cross-source-domain-generalisation-v1  
**Pre-registration date:** 2026-12-10  
**Owner:** Account 4, independent evaluation  
**Status:** pre-registered; real-data execution blocked on source scan, data rights, and approved data availability

## 1. Research question and estimand

The primary question is whether a matcher can identify the same product when the two offers originate from different source domains and the query domain was absent from model development.

This is a **source-domain generalisation** experiment. It is not automatically a marketplace-platform generalisation experiment: a hostname is evidence of a website origin, not a verified legal merchant, marketplace platform, parent company, or country. A claim about unseen marketplaces is permitted only if independently verified marketplace identifiers are available and grouped in a separate platform-level analysis.

Product identity is allowed to recur across train, validation, and test. That is intentional. Unlike WDC unseen-entity evaluation, the test estimand is matching known product identities as they appear on previously unseen source domains. An unseen-entity split would answer a different question and is not substituted for this benchmark.

The primary test population is every source-scoped offer assigned to held-out test domains before fitting or policy selection. Candidate pairs are generated from that fixed population by the frozen retrieval depth. The primary candidate denominator is every same-product offer pair across distinct test domains.

## 2. Offer and metadata contract

Input is UTF-8 JSONL matching Account 3's nested ExternalOffer contract:

- \`identity\`: brand, title, description.
- \`provenance\`: source dataset, source release, source offer ID, source domain, optional explicitly known marketplace and merchant identifiers.
- \`observed_price\`: price string, explicit currency string, observed timestamp when verified.
- \`evaluation_label\`: optional gold product entity ID.

Offer identity is namespaced by dataset, release, and source offer ID. Duplicate source-scoped IDs fail closed. Source domain is normalized to a lowercase IDNA hostname. URLs, paths, query parameters, and host:port strings are not accepted as a source-domain identifier.

The evaluator deliberately mirrors the Account 3 external contract and does not alter or import the shared ingestion implementation. Predictive input is restricted to brand, title, and description. Offer ID, product entity ID, source domain, merchant ID/name, marketplace ID, price, currency, timestamp, record provenance, and split membership are not feature inputs.

Marketplace and merchant identifiers remain null unless a source provides verified identifiers. They are never inferred from the hostname. An unknown or unverified observation time remains null.

## 3. Source-domain split

The split unit is the normalized source hostname. Default assignment is deterministic from SHA-256 ordering with seed 20261210:

- 60% of distinct domains for training.
- 20% for validation.
- 20% for the locked test population.

At least 14 distinct domains are required so the default 60/20/20 allocation contains at least three held-out test domains. The proportions are applied to domains, not offer rows; realized ratios can differ for small domain counts. Fewer than 14 domains is a readiness failure for this pre-registered protocol.

The implementation verifies:
- each observed source domain maps to exactly one split;
- train, validation, and test domain sets are pairwise disjoint;
- each canonical source-scoped offer ID is unique and occurs once;
- no data row is duplicated across partitions.

Product entity IDs may recur across splits. This is not leakage for this estimand; it is required to ask whether identical catalogued products can be recognized from a new source domain. Product labels do not affect domain assignment.

## 4. Pair construction and negative strata

Only cross-domain pairs are eligible.

**Positive:** same non-null gold product entity ID, offers from distinct source domains.

**Hard negative:** different gold entity IDs, drawn from the existing TF-IDF candidate retrieval population, and with lexical candidate similarity at least 0.12. The intent is to expose near-duplicate titles, models, capacities, and variants that are not the same purchasable product.

**Random negative:** a deterministic sample of different-entity, cross-domain pairs drawn separately from the lexical hard-negative pool. It is retained and reported as a separate stratum. The default target is two negatives per positive in aggregate, split between available hard and random candidates. Each product's positive pairs are capped at 100 to avoid letting a single high-frequency entity dominate.

These are benchmark pair strata, not claims that every sampled hard negative is a semantically perfect near-variant. Hard-negative examples must be reviewed in error analysis, especially where the gold catalogue entity labels collapse or split variants inconsistently.

## 5. Candidate retrieval and fixed candidate population

Candidate retrieval reuses \`product_resolution.retrieval.tfidf_index.TfidfIndex\`. Each query-domain group is searched against a catalogue containing only offers from other domains in the same split; same-domain candidates are excluded.

Candidate depths 20, 50, and 100 are assessed on validation only. The smallest depth attaining at least 0.95 validation candidate recall is selected; if none meets the target, the maximum tested depth is selected and the shortfall is reported. This selection occurs before model scoring, calibration, or threshold selection.

The resulting retrieval population is shared by every pair scorer. DistilBERT and RoBERTa do not get a different candidate set from TF-IDF, so their comparison is a reranking comparison conditional on the same retrieval opportunities. Candidate recall is reported separately from pairwise discrimination.

## 6. Controlled model comparison

The controlled model set is:

1. Existing word + character TF-IDF retrieval similarity.
2. Existing structured Random Forest.
3. Existing structured XGBoost, when the optional dependency is installed.
4. Account 2's \`typed_all\` feature profile for RF/XGBoost, only after its implementation is available on the target branch. The evaluator detects the API and records an explicit not-run reason if it is not present.
5. Existing DistilBERT cross-encoder.
6. Existing RoBERTa cross-encoder.

The TF-IDF baseline is scored directly from the frozen retrieval similarity. RF/XGBoost and Transformers score precisely the same training pair sample and validation/test candidate pairs. Transformer training reuses the existing \`TransformerPairwiseScorer\` and shared training/checkpoint helper; no new architecture is introduced. Remote backbone revisions are immutable commits:

- DistilBERT: \`12040accade4e8a0f71eabdb258fecc2e7e948be\`
- RoBERTa: \`e2da8e2f811d1448a5b465c236feacd80ffbac7b\`

Default seeds are 42, 123, and 2026. Classical models are run for each seed by default. Transformer training is available through \`--train-transformers\` and uses the same seed list, pair samples, and validation population. If compute or model downloads prevent all seeds, the actual seed count is reported; a single-seed result is not presented as a multi-seed comparison.

The evaluator reports each seed rather than choosing a winner on the locked test. Validation PR-AUC is descriptive; no test outcomes are used to change feature profiles, models, retrieval depth, calibration, or thresholds.

## 7. Calibration and selective decisions

A temperature scaler is fitted on validation model scores only. Pair scorers that output probabilities (TF-IDF similarity and RF/XGBoost) are transformed to logits with clipping before calibration; Transformer cross-encoder outputs are treated as logits.

The existing validation threshold selector chooses automatic-match and reject thresholds by minimizing the pre-registered expected cost:

- False positive: 5.
- False negative: 1.
- Manual review: 0.25.

Every candidate pair is assigned to automatic match, manual review, or reject. The report includes pairwise precision/recall/F1, PR-AUC where estimable, Brier score, log loss, expected calibration error, risk/coverage, automatic-match precision and coverage, and decision counts. Policies are frozen independently for each model/seed.

## 8. End-to-end clusters and prices

Only automatic-match relationships are passed to the existing conservative \`constrained_union_find\` implementation. Review and reject pairs are never clustering edges. Existing hard identity compatibility checks remain in force.

Cluster quality uses the existing pairwise precision/recall/F1, B-cubed precision/recall/F1, purity, completeness, and false-merge/false-split examples.

A predicted price comparison is eligible only when:
- both offers are in the same predicted product cluster;
- source domains differ;
- both observed prices parse as positive values;
- both carry the same explicit three-letter currency code.

The evaluator reports correct/incorrect/missed comparable pairs, pair precision/recall/F1, eligible priced-offer coverage, currency-level breakdowns, domain diversity, and observed min/median/max summary errors where a predicted cluster is pure for one gold entity and currency. It also emits the repository's existing \`aggregate_prices\` output.

No foreign-exchange conversion is applied. Unknown currency symbols/codes are not treated as comparable. No forecasting, real-time monitoring, current price, or merchant-wide availability claim is made from historical snapshots.

## 9. Source-domain and verified-merchant evidence

All reports contain two distinct result families:

1. **Source-domain results:** pairs from distinct normalized hostnames, including pairwise metrics, candidate recall, conservative cluster metrics, price metrics, per-domain-pair breakdowns and domain diversity. These test unseen-hostname generalisation.
2. **Verified cross-merchant results:** only pairs whose two offers have explicit, non-empty, distinct `merchant_id` values **and** distinct source domains. Merchant IDs are never inferred from hostnames, merchant names, URLs, marketplace IDs or geography. Cluster and price pairs must obey the same rule. Missing merchant IDs make these metrics not estimable; source-domain results are not substituted.

The locked test supports a positive decision only when **all** of the following are met:

- At least 30 independently labelled cross-domain product groups across at least three held-out source domains.
- 100% of locked test offers have a source-record SHA-256; the full source JSONL SHA-256 is also bound in the test lock.
- At least 95% of test offers have explicit verified merchant IDs, with at least three distinct merchant IDs.
- At least 30 cross-merchant product groups, 30 gold cross-merchant positive candidate pairs, and 30 held-out cross-merchant hard negatives.
- Cross-merchant candidate recall at least 0.95.
- Automatic-match precision on verified cross-merchant candidate pairs at least 0.99, with product-group bootstrap 95% lower bound at least 0.95, and coverage at least 1% of the verified cross-merchant candidate population.
- End-to-end verified cross-merchant cluster pairwise precision at least 0.99 and recall at least 0.50.
- Verified cross-merchant same-currency price-comparison precision at least 0.99, recall at least 0.50, and coverage of at least 5% of eligible priced offers.

Source-domain performance alone cannot satisfy the merchant-level criteria. Insufficient denominators, missing merchant IDs, missing group-bootstrap bounds, zero automatic matches, or an absent same-currency merchant-comparison population are no-go, not implied passes. These conservative thresholds are pre-registered and cannot be adjusted after test results are viewed.

## 10. Uncertainty, metrics, and error analysis

Pairwise confidence intervals use a cluster bootstrap over query product groups, never an independent-pair bootstrap. All pairs belonging to a sampled product/query group travel together. The default is 500 replicates with percentile 95% intervals. When fewer than two independent groups are available, intervals are marked not estimable.

Cluster and price metrics retain exact test counts and denominators. Price summaries are descriptive for the fixed test snapshot; they are not sampled as if individual pair rows were independent observations. Error output is capped at the first 100 deterministic examples and includes source-domain identifiers, not source-page URLs.

Runtime reports candidate-pair inference time, average seconds per scored pair, training time, checkpoint/artifact bytes, backbone revision, and training seed.

## 11. Locked test procedure

The CLI is intentionally two-phase.

### Fit phase

The \`fit\` phase:
1. Reads the input without materializing product entity labels.
2. assigns and verifies source-domain partitions;
3. reads labels only for train and validation domains;
4. selects retrieval depth on validation;
5. writes a lock with input SHA-256, source-domain assignments, exact test offer IDs, test population SHA-256, and selected retrieval depth;
6. trains all requested models on the same training pairs;
7. fits calibration and match/review/reject thresholds on validation only;
8. saves model registry, checkpoint metadata, validation comparison, calibrators, policies and their SHA-256 values.

### Test phase

The \`test\` phase:
1. reads the input label-blind and verifies its full-file SHA-256, domain assignments, and test offer population against the lock;
2. verifies that all validation policies are frozen and bound to the exact lock;
3. writes a single-use start marker;
4. only then loads test product labels;
5. generates the frozen candidate population once, evaluates each registered model once, and writes the test report plus detached reproducibility manifest.

The test command refuses a second attempt, an existing result, a modified input, or a changed lock. If a process fails after the start marker, the attempt must be audited; the same test population is not silently rerun. Any revised system requires a new independent test population.

## 12. Reproduction commands

Prepare the approved JSONL locally; do not commit external raw data or source-page URLs.

\`\`\`bash
python scripts/run_marketplace_domain_evaluation.py \\
  --phase fit \\
  --input data/processed/external_offers.jsonl \\
  --output-dir data/processed/marketplace_eval_v1 \\
  --seeds 42,123,2026 \\
  --train-transformers

python scripts/run_marketplace_domain_evaluation.py \\
  --phase test \\
  --input data/processed/external_offers.jsonl \\
  --output-dir data/processed/marketplace_eval_v1
\`\`\`

The fit phase intentionally refuses to reuse an output directory containing a prior lock. The test phase is single-use.

## 13. Current evidence boundary

The current external-source foundation PR (#27) is still a draft. It documents that the full PDC2020-C corpus and WDC pairwise archives have not yet been scanned together; measured offer-ID join coverage, duplicate conflicts, domain counts, cross-domain entity counts, and same-currency coverage are therefore not available. The official WDC documentation describes PDC2020-C as the cleansed source corpus for WDC Products, but the reviewed source does not settle corpus redistribution rights. Keep raw data and derived sidecars local pending an authoritative licence review.

Account 2's typed identity work is also on a separate open PR (#28), so its feature profile is reported as not run until the API is actually present on the target branch.

Synthetic regression tests establish framework mechanics only. They are not external benchmark scores and cannot support a positive scientific decision. The present scientific decision is **NO-GO pending empirical source-domain scan, data-rights approval, and one locked real-data evaluation**.
