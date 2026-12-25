"""Ranking metrics. All take ranked paper IDs, best first, and the set of relevant IDs."""

import math
from typing import Sequence, Set


def recall_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    """Share of the relevant papers found in the top k."""
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    """1 / rank of the first relevant paper, or 0 if it is not in the top k."""
    for rank, paper_id in enumerate(ranked[:k], 1):
        if paper_id in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    """Discounted gain of the top k, relative to a perfect ranking."""
    gain = sum(1 / math.log2(rank + 1) for rank, paper_id in enumerate(ranked[:k], 1) if paper_id in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return gain / ideal
