# Entity clustering methodology

Pairwise match predictions are represented as weighted edges between offer nodes. Offers without accepted edges remain singleton entities.

Three methods are provided:

1. Connected components joins all nodes connected by an edge above the selected threshold.
2. Greedy constrained union-find processes edges in descending score order and rejects a merge when any cross-cluster offer pair has a hard identity contradiction.
3. Complete linkage requires every cross-cluster pair to have an observed edge at or above the threshold and to pass the identity constraints.

Identity checks cover conflicting model numbers, capacities, dimensions, pack quantities, explicit configurations and product types when both offers provide the relevant attribute. Missing information alone is not treated as a contradiction.

Evaluation reports B-cubed precision, recall and F1, pairwise precision, recall and F1, cluster purity, cluster completeness, false merges and fragmented entities. Ground-truth entity identifiers are used only for evaluation.

## Edge and transitivity safeguards

Graph edges are undirected, duplicate edges retain the highest supplied probability, and all
edge probabilities must be finite values in [0, 1]. The constrained union-find method checks
every cross-cluster offer pair for known identity contradictions before merging; this prevents
a high-scoring A-B / B-C chain from forcing A and C together when their model, capacity,
dimensions, pack quantity, configuration, generation or product type contradict. Missing
attributes alone are not treated as contradictions. Connected components is retained as an
unconstrained baseline and can propagate false positives transitively; it should not be used as
the conservative production default.
