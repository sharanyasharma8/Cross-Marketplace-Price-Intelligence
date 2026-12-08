# Retrieval methodology

## Purpose

Candidate generation narrows a product catalogue before a pairwise matcher evaluates candidate pairs. Retrieval results and pairwise classification results are separate experiments.

## WDC Block benchmark

The implementation uses the official WDC Block CSV archive. The completed small run used:

`wdcproducts80cc20rnd050un_block_s_train_s.zip`

The source URL, archive SHA-256, member CRCs/hashes, row counts, columns, dtypes, null counts and label counts are recorded in the run artifacts. Table A and Table B each contain 5,000 offers. The pair files contain 674 train, 336 validation and 4,500 test rows.

The latest corrected identity-only run is [Actions run 48153629785](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629785), on code commit `9d8a2bf833ce8ee4c977af50346a7f1a77000d1e`, with evidence artifact [16211494120](https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48153629785/artifacts/16211494120). Its manifest records exactly `brand`, `title`, and `description` as retrieval features. It records price/currency, identifiers, labels, category/product type and separately supplied model/specification/attribute fields as excluded.

### Source split caveat

The source validation and test pair files share 13 left-side query IDs. The completed run assigns the overlapping IDs deterministically, using SHA-256 ordering and alternating assignment, into non-overlapping *derived* query populations. It does not inspect their labels to perform this assignment.

As a result, the run's 206 validation queries and 993 test queries are derived query-disjoint populations, not the untouched original source validation/test query populations. Any quoted test result must explicitly retain that qualification. Exact pair-row overlaps (3 train/test and 1 validation/test) are separately audited. See `docs/WDC_BLOCK_EVALUATION_AUDIT.md` for full details and interpretation.

## Candidate generators

- **TF-IDF:** word unigrams/bigrams and character n-grams.
- **BM25:** token-based lexical retrieval.
- **BM25 + character trigrams:** BM25 with character-trigram terms.
- **Rule blocking:** deterministic brand/model/specification rules derived only from the permitted brand, title and description text.
- **Dense retrieval:** an external identity-only offer encoder supplies vectors. Faiss inner-product indexing is used when installed; exact NumPy search is the fallback. Dense retrieval was not included in the completed WDC Block empirical leaderboard because that run did not use a benchmark-controlled trained encoder.

Every retrieval and rule feature uses exactly brand, title and description. Model identifiers and numeric specifications are parsed from title and description, not from separate metadata fields. Category, product type, separately supplied model-number/specification/attribute fields, price and currency are excluded. IDs and labels are used only for joins, self-match filtering and evaluation. Table A/B IDs are namespaced separately to prevent numeric ID collisions. Table-local cluster IDs are not compared across tables; explicit pair-file labels define candidate relevance.

## Validation and test protocol

Candidate depth is selected using validation pair completeness only. The configured target is 99.5%, with maximum K=50. No evaluated method reached the target, so K=50 is reported as the declared fallback and the target remains unmet. The frozen depth is then reported on the derived query-disjoint test population once per method.

The corrected identity-only run reproduced the following results at K=50:

| Method | Validation pair completeness | Derived test pair completeness |
|---|---:|---:|
| Word + character TF-IDF | 96.95% | 96.58% |
| BM25 | 90.08% | 91.15% |
| BM25 + character trigrams | 80.92% | 84.51% |
| Rule blocking | 46.56% | 29.58% |

These figures are not evidence that the 99.5% target was met. Candidate precision is calculated only for retrieved pairs with an explicit source label. Unlabelled candidates are unknown, not assumed negatives; labelled-candidate coverage is therefore reported beside precision. It is not catalogue-wide precision.

## Matcher interface

`rerank_candidates(query, candidates, scorer)` accepts a callable receiving `(query, candidate)` pairs or an object exposing `score_pairs(pairs)`. The scorer returns one finite raw logit per pair in input order. No second Transformer is created in the retrieval module.

The integrated pipeline treats raw scores as logits by default. A fitted calibrator may be supplied to convert raw scores to probabilities. Use `scores_are_logits=False` only when the scorer explicitly returns probabilities.

## Limitations

- Rule blocks are transparent candidate-generation heuristics, not final match decisions.
- The WDC Block benchmark's query-overlap handling creates derived query populations; do not call them untouched original source splits.
- Labelled-candidate precision is conditional on the subset of candidates with explicit labels.
- Dense retrieval is not empirically ranked on the completed WDC Block run.
- Exact NumPy dense search is intended for small benchmarks; larger catalogues should use Faiss after backend parity checks.
- Candidate recall uses benchmark labels for evaluation, never as model input.
