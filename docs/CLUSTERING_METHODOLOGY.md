# Entity clustering methodology

Pairwise match predictions are represented as weighted edges between offer nodes. Offers without accepted edges remain singleton entities.

Three methods are provided:

1. Connected components joins all nodes connected by an edge above the selected threshold.
2. Greedy constrained union-find processes edges in descending score order and rejects a merge when any cross-cluster offer pair has a hard identity contradiction.
3. Complete linkage requires every cross-cluster pair to have an observed edge at or above the threshold and to pass the identity constraints.

Identity checks derive model numbers, capacities, dimensions and pack quantities only by parsing brand/title/description (with structured checks parsed from title and description). Separately supplied model-number, specification, attribute, category, product-type, configuration, variant and generation metadata are not consulted. Missing information alone is not treated as a contradiction.

Evaluation reports B-cubed precision, recall and F1, pairwise precision, recall and F1, cluster purity, cluster completeness, false merges and fragmented entities. Ground-truth entity identifiers are used only for evaluation.
