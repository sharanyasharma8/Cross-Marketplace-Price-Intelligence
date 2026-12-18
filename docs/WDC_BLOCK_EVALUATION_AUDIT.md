# WDC Block evaluation audit

Disposition: the completed run supports a result on a derived query-disjoint evaluation population, not a result on the complete, untouched official WDC Block test partition. The source archive is official and verified; the evaluated query populations were filtered to resolve source query overlap.

This audit inspects the archived source CSVs, the benchmark runner at the benchmark commit, and the generated JSON/report/manifest from the completed Actions run. It does not rerun retrieval or use test results to tune a method or K.

## Evidence and scope

- Dataset: WDC Block small, archive `wdcproducts80cc20rnd050un_block_s_train_s.zip`
- Canonical source: Link: https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-block/wdcproducts80cc20rnd050un_block_s_train_s.zip
- Archive SHA-256: `dd18af229f14376c50dc63c67f44354bb05d9e7b1ddfde5efdedb85a0edefc88`
- Latest corrected-feature benchmark: Actions run 48153629785 (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629785)
- Latest evidence artifact: artifact 16211494120 (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629785/artifacts/16211494120)
- Corrected benchmark code commit: `9d8a2bf833ce8ee4c977af50346a7f1a77000d1e`
- Historical earlier run: Actions run 48146543579 (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48146543579); it is superseded for feature-contract evidence by the corrected rerun
- Current PR head at audit time: `9d8a2bf833ce8ee4c977af50346a7f1a77000d1e`

All five CSV members passed ZIP CRC verification. The archive has 5,000 Table A offers, 5,000 Table B offers, 674 train pairs, 336 validation pairs and 4,500 test pairs. The archive and per-member hashes, member schemas, inferred dtypes, null counts and label counts are retained in the evidence artifact.

## 1. Original source populations

The original populations were read from the archive itself, before applying the runner's query-disjoint selection:

| Source member | Pair rows | Positive labels | Negative labels | Distinct left/query IDs | Distinct right/catalogue IDs |
|---|---:|---:|---:|---:|---:|
| train.csv | 674 | 266 | 408 | 313 | 370 |
| valid.csv | 336 | 133 | 203 | 212 | 235 |
| test.csv | 4,500 | 500 | 4,000 | 1,000 | 885 |

The 5,000 Table B offers form the retrieval catalogue. The 5,000 Table A offers provide query records. Table A and Table B reuse all 5,000 numeric offer IDs; the runner namespaces them as A: and B: for joins and self-match filtering. Those identifiers are not retrieval text.

## 2. Exact assignment of the 13 overlapping query IDs

The runner computes the intersection of the left-side IDs in source validation and source test. It converts each ID to a string, computes SHA-256 over its UTF-8 bytes, sorts the 13 IDs by the resulting lowercase hexadecimal digest in ascending lexicographic order, then alternates assignments:

- Sorted positions 1, 3, 5, 7, 9, 11 and 13 (Python slice `ordered[::2]`) go to evaluated validation.
- Sorted positions 2, 4, 6, 8, 10 and 12 go to evaluated test.
- The IDs assigned to the other split are filtered out of that split's pair rows.
- Assignment does not inspect labels, pair IDs, product text or retrieval scores.

The exact sorted sequence and assignments are:

| Hash order | Left query ID | SHA-256 prefix | Evaluated population |
|---:|---:|---|---|
| 1 | 3417 | 0bb96d87216f5159 | validation |
| 2 | 1692 | 2740db06dfb5b0b6 | test |
| 3 | 179 | 3068430da9e4b7a6 | validation |
| 4 | 3061 | 31dd3d260bd7e904 | test |
| 5 | 729 | 509694b0a010c643 | validation |
| 6 | 3155 | 673a620c399f2825 | test |
| 7 | 587 | 82a93b152b275d4c | validation |
| 8 | 626 | 87acb1e183a2b0f7 | test |
| 9 | 197 | 8bcbb4c131df56f7 | validation |
| 10 | 2424 | aa82088246685c17 | test |
| 11 | 2126 | d8adfb796bd27cf4 | validation |
| 12 | 2318 | edbf8a7109ded44c | test |
| 13 | 3481 | f23ab45f058247a0 | validation |

The code uses the full SHA-256 digest; the table shows a prefix for readability. The assignment is reproducible, but deterministic does not mean that the resulting populations are the official, unmodified source partitions.

## 3. What the query-disjoint procedure preserved and removed

The procedure preserves all non-overlapping query IDs in their source population, plus the overlapping IDs assigned to that population. It does not preserve all rows from either source split:

| Population | Source queries | Source pairs | Rows excluded from this split | Evaluated queries | Evaluated pairs |
|---|---:|---:|---:|---:|---:|
| Validation | 212 | 336 | 6 queries / 10 pairs | 206 | 326 |
| Test | 1,000 | 4,500 | 7 queries / 31 pairs | 993 | 4,469 |

The six validation-side exclusions are query IDs 1692, 3061, 3155, 626, 2424 and 2318. Their ten validation rows comprise two positive and eight negative pairs.

The seven test-side exclusions are query IDs 3417, 179, 729, 587, 197, 2126 and 3481. Their 31 test rows comprise three positive and 28 negative pairs.

Therefore the evaluated test population has 497 positive and 3,972 negative labels, not the source test's 500 positive and 4,000 negative labels. The test result denominator is 497 positive labelled pairs. Similarly, validation K selection uses 131 positive and 195 negative labels from 326 pairs, not the original 133 positive and 203 negative labels from 336 pairs.

Answer: no, the procedure did not preserve every source test query or pair. It removed seven source test queries and 31 source test pair rows to create the derived test evaluation population.

## 4. Does the validation/test pair overlap affect K selection?

The single exact validation/test pair overlap is:

| Left query ID | Right catalogue ID | Label | Query assignment |
|---:|---:|---:|---|
| 2318 | 2250 | 0 | test |

Query 2318 is assigned to test. The copy of pair (2318, 2250) in source validation is consequently excluded from evaluated validation; the test copy remains in the derived test population.

Answer: the one duplicated validation/test pair does not enter both evaluated populations and does not affect validation-based K selection in this completed run. K is selected using the 206 evaluated validation queries and their 326 labelled pairs. The validation copy of the overlapping pair is absent from those labels.

This conclusion is specific to the actual assignment above; it is not inferred merely from the deterministic nature of the policy.

## 5. Do the train/test pair overlaps affect this unsupervised experiment?

The three exact train/test pair overlaps are:

| Left query ID | Right catalogue ID | Label in both files |
|---:|---:|---:|
| 1692 | 1726 | 1 |
| 2848 | 2719 | 0 |
| 3417 | 3378 | 1 |

There are no train/validation pair overlaps. The three train/test duplicate rows have the same label in both source files.

The runner loads and normalizes the train pair file, validates pair endpoints against Table A/Table B IDs, counts its rows, audits exact cross-split pair overlap, and checks that a repeated pair does not carry conflicting labels. It does not pass train pairs to the candidate-retrieval metric function or use their labels to fit or tune a retrieval index.

Each of the four candidate generators is fitted on Table B offer records only. Retrieval text and rule features use only brand, title and description. IDs, entity/cluster IDs, pair labels, pair IDs, category, product type, separately supplied model-number/specification/attribute fields, price and currency are excluded. Model-number and numeric-specification signals are parsed only from the allowed title and description text. The validation and test pair labels are used only as the corresponding split's relevance annotations for evaluation.

Answer: the three train/test pair overlaps do not affect this unsupervised retrieval experiment's fitted features, fitted indexes, K selection or reported test metrics. They are an integrity/provenance overlap, not supervised training leakage. This does not mean the rows are distinct across the original source files; the duplication is explicitly disclosed above.

## 6. Correct claim for the completed test numbers

The data archive and original CSV members are from the official WDC Block source. However, the reported test metrics are calculated over 993 query IDs and 4,469 pair rows after removing seven source test queries and their 31 rows.

The scientifically supportable description is:

> Results on a deterministic, query-disjoint derived evaluation population selected from the official WDC Block small source test partition.

Do not describe the current 96.58% TF-IDF result as a score on the complete official WDC Block test partition. Do not use the unqualified phrase “official WDC Block test result.” The phrase “official source archive” is accurate; “complete official test partition” is not.

The completed run did not score the seven excluded source test queries. The current report does not provide performance on all 1,000 source test queries / 4,500 source test pair rows.

## 7. Alternative protocol, not executed

A future protocol could preserve the complete official source test partition by assigning all 13 overlapping query IDs to test and excluding all of their rows from validation. That would leave the 1,000-query / 4,500-pair source test unchanged and produce a query-disjoint validation population of 199 queries, 315 pairs (125 positive, 190 negative).

This alternative has a smaller validation population and therefore less validation evidence for selecting K and assessing the 99.5% target. It would require a new, separately identified run; its metrics cannot be inferred from the current run. It was not executed here, and no new test scoring was launched for this audit.

## Final disposition

- The SHA-256/alternating assignment is deterministic and label-blind, and it removes the actual validation/test query and pair overlap from the scored populations.
- It creates derived validation and test populations; it does not preserve the complete official validation or test split.
- The one validation/test pair duplicate is excluded from validation and retained in derived test, so it does not contaminate validation K selection.
- The three train/test duplicate pairs do not influence unsupervised retrieval fitting because train labels are not used to fit any candidate generator.
- The existing scores must be reported as derived-population results. The configured 99.5% validation target remains unmet.
- No model, algorithm, candidate K or test score was changed or retuned during this audit.

See WDC_BLOCK_BENCHMARK_REPORT.md (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/blob/main/docs/WDC_BLOCK_BENCHMARK_REPORT.md) for the corrected result tables and metric interpretation.


## 8. Feature-manifest discrepancy and corrected rerun

The archived WDC Block runner's protocol manifest declared `category` and `product_type` in `retrieval_features`, and the historical rule blocker accepted category/product-type, separately supplied `model_number`, `specifications` and `attributes` fields. However, the five archived CSV members contain only the audited source columns listed in the benchmark report; they do not contain those additional fields. The completed benchmark therefore had no values for those fields in its source records. The archived Table A/Table B records include `price` and `pricecurrency`, but the benchmark runner's lexical text call used the default `include_price=False`, so they were not included in lexical retrieval text.

This was both a feature-policy defect in the general-purpose retrieval interface and an over-broad declaration in the run manifest. The maintenance correction removes the price opt-in and category/product-type/separate metadata paths from shared retrieval text and rule blocking. Model identifiers and numeric specifications may be derived only by parsing the permitted title and description text. The manifest emitted by future runs now records exactly `brand`, `title`, and `description`, and explicitly lists the excluded fields.

The earlier artifact and its checksums are not rewritten. A corrected-feature rerun was completed on commit `9d8a2bf833ce8ee4c977af50346a7f1a77000d1e` in workflow 48153629785 (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629785), producing artifact 16211494120 (Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629785/artifacts/16211494120). Its manifest explicitly records exactly `brand`, `title`, and `description` as retrieval features and excludes IDs, labels, cluster IDs, price/currency, category/product type, separately supplied model-number/specification/attribute fields. The result JSON SHA-256 is `9d6b426b1ba93eefb1f7f7eb6c0f350bfa55a89b432c0853a94430101ae65337`; the report Markdown SHA-256 is `4f391a64613174642b9950c9b1ec37ec8789af9211e5a33d4f7cfa77121d4a26`; the provenance manifest SHA-256 is `6eb22c3b050de869d2a81328e8927954847b4678430032d5dcaca59e85a7f852`; the Actions artifact ZIP digest is `a2f74b1f72e2f8b0bf71c36d7e0c149e080611f4ed185b837531d52a045fa20a`. The corrected rerun reproduced the same candidate metrics on the same derived query populations; the 99.5% validation target remains unmet. The historical earlier artifact remains available and unchanged.
