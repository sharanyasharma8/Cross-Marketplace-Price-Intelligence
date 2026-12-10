"""Source-domain split and cross-domain pair-generation rules."""

from __future__ import annotations

import hashlib
import itertools
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from product_resolution.retrieval.tfidf_index import TfidfIndex
from product_resolution.schema import Offer

from product_resolution.marketplace_eval.contracts import MarketplaceOffer

SplitName = Literal["train", "validation", "test"]


@dataclass(frozen=True, slots=True)
class DomainSplit:
    assignments: dict[str, SplitName]
    seed: int
    ratios: dict[str, float]

    def offers_for(self, offers: list[MarketplaceOffer], split: SplitName) -> list[MarketplaceOffer]:
        return [offer for offer in offers if self.assignments[offer.source_domain] == split]


@dataclass(frozen=True, slots=True)
class PairRecord:
    """A model pair; the product label is present only for training/evaluation."""

    pair_id: str
    left: Offer
    right: Offer
    label: int
    negative_stratum: str | None
    query_group: str
    query_domain: str | None = None
    candidate_domain: str | None = None
    retrieval_score: float | None = None

    @property
    def is_hard_negative(self) -> bool:
        return self.negative_stratum == "hard"


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    query_id: str
    candidate_id: str
    retrieval_score: float
    query_domain: str
    candidate_domain: str


def _pair_id(left: MarketplaceOffer, right: MarketplaceOffer) -> str:
    keys = sorted((left.canonical_offer_id, right.canonical_offer_id))
    return hashlib.sha256("\0".join(keys).encode("utf-8")).hexdigest()


def _stable_order(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def assign_domain_splits(
    offers: list[MarketplaceOffer],
    *,
    seed: int = 20261210,
    train_ratio: float = 0.6,
    validation_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> DomainSplit:
    """Assign whole source hostnames to disjoint train/validation/test partitions.

    Product entities are deliberately allowed to occur in multiple splits: the
    task is matching products across merchants/sites that were absent from model
    development, not generalizing to previously unseen product identities.
    """
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(value <= 0 or value >= 1 for value in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("Split ratios must be positive and sum to one.")
    domains = sorted({offer.source_domain for offer in offers})
    if len(domains) < 14:
        raise ValueError(
            "At least 14 distinct source domains are required for a 60/20/20 split "
            "with at least three held-out test domains."
        )
    ordered = sorted(domains, key=lambda domain: (_stable_order(seed, domain), domain))
    count = len(ordered)
    train_count = max(1, int(round(count * train_ratio)))
    validation_count = max(1, int(round(count * validation_ratio)))
    if train_count + validation_count >= count:
        train_count = max(1, count - 2)
        validation_count = 1
    train_domains = ordered[:train_count]
    validation_domains = ordered[train_count : train_count + validation_count]
    test_domains = ordered[train_count + validation_count :]
    if not test_domains:
        raise ValueError("The domain split did not reserve a held-out test domain.")
    assignments: dict[str, SplitName] = {}
    for domain in train_domains:
        assignments[domain] = "train"
    for domain in validation_domains:
        assignments[domain] = "validation"
    for domain in test_domains:
        assignments[domain] = "test"
    if set(assignments) != set(domains):
        raise RuntimeError("Not every source domain was assigned exactly once.")
    split = DomainSplit(
        assignments=assignments,
        seed=seed,
        ratios={
            "train": len(train_domains) / count,
            "validation": len(validation_domains) / count,
            "test": len(test_domains) / count,
        },
    )
    validate_domain_split(offers, split)
    return split


def validate_domain_split(offers: list[MarketplaceOffer], split: DomainSplit) -> None:
    """Fail closed on duplicate IDs, unassigned domains, or domain leakage."""
    ids = [offer.canonical_offer_id for offer in offers]
    if len(ids) != len(set(ids)):
        raise ValueError("Source-scoped offer IDs must be globally unique.")
    domains = {offer.source_domain for offer in offers}
    if domains != set(split.assignments):
        raise ValueError("Every observed source domain must have exactly one split assignment.")
    domain_sets = {
        name: {domain for domain, assigned in split.assignments.items() if assigned == name}
        for name in ("train", "validation", "test")
    }
    if any(not values for values in domain_sets.values()):
        raise ValueError("Train, validation, and test must each contain source domains.")
    if (
        domain_sets["train"] & domain_sets["validation"]
        or domain_sets["train"] & domain_sets["test"]
        or domain_sets["validation"] & domain_sets["test"]
    ):
        raise ValueError("Source domains leak across train, validation, and test.")


def retrieve_cross_domain_candidates(
    offers: list[MarketplaceOffer],
    *,
    depth: int = 50,
) -> list[CandidateRecord]:
    """Use the existing TF-IDF index, with an external-domain catalogue per query host."""
    if depth < 1:
        raise ValueError("Candidate retrieval depth must be positive.")
    if not offers:
        return []
    by_domain: dict[str, list[MarketplaceOffer]] = defaultdict(list)
    for offer in offers:
        by_domain[offer.source_domain].append(offer)
    strongest: dict[tuple[str, str], CandidateRecord] = {}
    offer_by_id = {offer.canonical_offer_id: offer for offer in offers}
    for query_domain in sorted(by_domain):
        queries = by_domain[query_domain]
        catalogue = [
            offer for domain, values in by_domain.items()
            if domain != query_domain for offer in values
        ]
        if not catalogue:
            continue
        index = TfidfIndex().fit([offer.to_model_offer() for offer in catalogue])
        for query in queries:
            for row in index.search(query.to_model_offer(), k=depth):
                candidate = row["offer"]
                candidate_id = str(row["offer_id"])
                query_id = query.canonical_offer_id
                key = tuple(sorted((query_id, candidate_id)))
                item = CandidateRecord(
                    query_id=query_id,
                    candidate_id=candidate_id,
                    retrieval_score=float(row["score"]),
                    query_domain=query_domain,
                    candidate_domain=offer_by_id[candidate_id].source_domain,
                )
                previous = strongest.get(key)
                if previous is None or item.retrieval_score > previous.retrieval_score:
                    strongest[key] = item
    return sorted(
        strongest.values(),
        key=lambda row: (-row.retrieval_score, row.query_id, row.candidate_id),
    )


def _all_positive_pairs(
    offers: list[MarketplaceOffer],
    *,
    seed: int,
    max_pairs_per_product: int,
) -> list[tuple[MarketplaceOffer, MarketplaceOffer]]:
    by_entity: dict[str, list[MarketplaceOffer]] = defaultdict(list)
    for offer in offers:
        if offer.product_entity_id:
            by_entity[offer.product_entity_id].append(offer)
    output: list[tuple[MarketplaceOffer, MarketplaceOffer]] = []
    for entity_id, members in sorted(by_entity.items()):
        pairs = [
            (left, right)
            for left, right in itertools.combinations(members, 2)
            if left.source_domain != right.source_domain
        ]
        pairs.sort(key=lambda pair: _stable_order(seed, _pair_id(*pair)))
        output.extend(pairs[:max_pairs_per_product])
    return output


def generate_pair_records(
    offers: list[MarketplaceOffer],
    *,
    seed: int,
    candidate_depth: int = 100,
    hard_similarity_min: float = 0.12,
    negatives_per_positive: int = 2,
    max_pairs_per_product: int = 100,
) -> list[PairRecord]:
    """Create positives plus distinct hard/random negative strata.

    Positives are sampled from all cross-domain same-entity pairs. Hard negatives
    are different-entity pairs surfaced by the shared lexical candidate retriever.
    Random negatives are sampled independently and retained as their own stratum.
    """
    if any(offer.product_entity_id is None for offer in offers):
        raise ValueError("Pair generation requires evaluation-only product entity labels.")
    if negatives_per_positive < 1 or max_pairs_per_product < 1:
        raise ValueError("Negative ratio and per-product pair cap must be positive.")
    positives = _all_positive_pairs(
        offers,
        seed=seed,
        max_pairs_per_product=max_pairs_per_product,
    )
    if not positives:
        raise ValueError("No same-product offers occur across distinct source domains.")
    target_negative_count = len(positives) * negatives_per_positive
    hard_target = target_negative_count // 2
    offer_by_id = {offer.canonical_offer_id: offer for offer in offers}
    hard_pool: dict[str, tuple[MarketplaceOffer, MarketplaceOffer]] = {}
    for row in retrieve_cross_domain_candidates(offers, depth=candidate_depth):
        left = offer_by_id[row.query_id]
        right = offer_by_id[row.candidate_id]
        if left.product_entity_id != right.product_entity_id:
            if row.retrieval_score >= hard_similarity_min:
                hard_pool[_pair_id(left, right)] = (left, right)
    hard_rows = sorted(
        hard_pool.values(),
        key=lambda pair: _stable_order(seed, _pair_id(*pair)),
    )[:hard_target]
    selected = {_pair_id(*pair) for pair in positives + hard_rows}
    random_target = target_negative_count - len(hard_rows)

    rng = random.Random(seed)
    random_rows: list[tuple[MarketplaceOffer, MarketplaceOffer]] = []
    attempts = max(100, target_negative_count * 100)
    for _ in range(attempts):
        if len(random_rows) >= random_target:
            break
        left, right = rng.sample(offers, 2)
        if left.source_domain == right.source_domain:
            continue
        if left.product_entity_id == right.product_entity_id:
            continue
        key = _pair_id(left, right)
        if key in selected:
            continue
        selected.add(key)
        random_rows.append((left, right))

    pair_rows: list[PairRecord] = []
    for left, right in positives:
        pair_rows.append(
            PairRecord(
                pair_id=_pair_id(left, right),
                left=left.to_model_offer(),
                right=right.to_model_offer(),
                label=1,
                negative_stratum=None,
                query_group=left.product_entity_id or "",
                query_domain=left.source_domain,
                candidate_domain=right.source_domain,
            )
        )
    for stratum, rows in (("hard", hard_rows), ("random", random_rows)):
        for left, right in rows:
            pair_rows.append(
                PairRecord(
                    pair_id=_pair_id(left, right),
                    left=left.to_model_offer(),
                    right=right.to_model_offer(),
                    label=0,
                    negative_stratum=stratum,
                    query_group=left.product_entity_id or "",
                    query_domain=left.source_domain,
                    candidate_domain=right.source_domain,
                )
            )
    return sorted(pair_rows, key=lambda row: (row.label == 0, row.negative_stratum or "", row.pair_id))
