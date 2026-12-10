# Marketplace evaluation: empirical readiness and scientific decision

**Protocol:** \`cross-source-domain-generalisation-v1\`  
**Account:** 4, independent evaluation  
**Current decision:** **NO-GO — real-world cross-merchant performance has not yet been measured.**

## What is complete in this branch

The independent evaluation framework and pre-registration are implemented as additive files. It includes:
- a nested external-offer JSONL adapter aligned with Account 3's \`ExternalOffer\` field groups;
- deterministic source-domain train/validation/test assignments with at least 14 distinct hostnames and at least three held-out test domains;
- label-blind lock creation and test candidate retrieval;
- positive, hard-negative, and independently sampled random-negative train-pair generation;
- shared candidate retrieval across TF-IDF, RF/XGBoost and Transformer scorers;
- optional Account 2 typed-profile adapters that activate only when the feature-profile API exists on the target branch;
- validation-only calibration, match/review/reject threshold selection and primary model selection;
- conservative cluster evaluation, source-domain and verified-merchant metrics, currency-separated observed-price analysis, risk/coverage and product-group bootstrap uncertainty;
- single-use locked test execution, full candidate and pair prediction outputs, and SHA-256 provenance manifests;
- synthetic regression fixtures.

No model architecture has been added. Existing retrieval, structured models, Transformer scorer, calibration, clustering and price aggregation implementations are reused. Existing WDC benchmark artifacts and historical Transformer comparison reports are not modified.

## External data blockers

### WDC PDC2020-C

Account 3's PR #27 is still **open and draft**. It provides the external-offer provenance contract and an audit utility, but explicitly states that the full PDC2020-C corpus and pairwise archives have not been downloaded and scanned together. Therefore there are no measured results for:
- exact offer-ID join coverage or conflicting/duplicate row counts;
- number and distribution of usable source domains;
- cross-domain product-group coverage after the PDC and pairwise gold \`cluster_id\` agree;
- verified same-currency positive-price coverage.

The PDC source adapter sets \`merchant_id\`, \`merchant_name\`, \`marketplace_id\`, and observation time to null where the reviewed source does not provide verified values. A hostname parsed from a URL identifies a source website; it does not establish a legal merchant or marketplace platform. Consequently, the current PDC contract can support a source-domain evaluation only if the gold-label join audit succeeds. It cannot, by itself, establish a cross-merchant or cross-marketplace claim.

The reviewed WDC benchmark documentation does not settle corpus redistribution/commercial rights. The dataset and derived sidecars must remain local pending authoritative rights review. The evaluation framework does not download, commit, or redistribute source data.

### Pricelists.org

Account 3's audit records this source as **NO-GO** pending written resolution of conflicting licence/terms statements and confirmation of record/file-level rights. The reviewed public schema does not provide raw source domains or stable verified merchant identifiers. This framework does not use it as a fallback.

### Account 2 typed identity representation

Account 2's PR #28 is open but not merged into \`main\`. The evaluator checks for the optional \`feature_profile\` API and records a not-run reason if absent. It does not copy or alter Account 2's implementation. Until the PR is merged and reviewed, the typed-profile comparison is not included in an empirical main-branch run.

## Why no real locked test was run

No complete, rights-cleared external JSONL benchmark with verified product labels and sufficient source/merchant coverage is currently available on \`main\`. The Account 3 PDC scan is outstanding and its PR remains draft. Starting a test with synthetic data, unverified labels or hostname-as-merchant assumptions would not answer the research question.

The CLI therefore has not been run on real external offers. There are no real-data training runs, calibrated policies, candidate-recall values, pairwise metrics, cluster metrics, price-quality results or measured runtime/cost comparison to report from this branch. Synthetic test results validate framework mechanics only and are not external benchmark evidence.

## Scientific conclusion

**NO-GO / NOT YET EVALUATED.** The repository has not demonstrated that it can reliably match the same product across previously unseen merchants or produce trustworthy same-currency price comparisons.

This is an evidence/readiness decision, not a claim that the newly implemented evaluation framework failed, and not a new performance result for any existing model. Current historical WDC results remain separate and unchanged. No new Transformer/other architecture is justified or proposed.

A later GO requires all pre-registered test criteria in \`MARKETPLACE_DOMAIN_EVALUATION_PROTOCOL.md\`, including verified merchant-ID coverage, cross-merchant candidate recall and risk/coverage, conservative cluster precision/recall, and same-currency price precision/recall/coverage with product-group bootstrap uncertainty. Missing merchant IDs or insufficient denominators are NO-GO, not implicit passes.

## Reproduction after data readiness

After Account 3 has completed the whole-source join/domain/price scan, verified its data rights and produced an approved JSONL whose gold labels are justified by the source join, and after Account 2's typed-profile API has merged, run:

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

The \`test\` phase is single-use. Any failed attempt after the test start marker must be preserved and audited; do not rerun or tune on the same held-out population. Any revised system requires a new independent source-domain test population.
