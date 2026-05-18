"""
aurora_x/retrieval/ranking_metrics.py

Precision@K, Recall@K, and NDCG@K computed over a held-out test split.

All three functions take the same inputs:

    recommended  — dict mapping user_id → ordered list of recommended item_ids
    ground_truth — dict mapping user_id → set of relevant item_ids
    k            — cut-off rank

Averaging is macro (per-user mean) to match the standard RecSys convention.
"""

import math
from typing import Dict, List, Set


def precision_at_k(
    recommended: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    k: int = 10,
) -> float:
    """Fraction of the top-k recs that are actually relevant, averaged over users."""
    scores = []
    for uid, recs in recommended.items():
        relevant = ground_truth.get(uid, set())
        hits = sum(1 for r in recs[:k] if r in relevant)
        scores.append(hits / k)
    return float(sum(scores) / len(scores)) if scores else 0.0


def recall_at_k(
    recommended: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    k: int = 10,
) -> float:
    """Fraction of relevant items that appear in the top-k, averaged over users."""
    scores = []
    for uid, recs in recommended.items():
        relevant = ground_truth.get(uid, set())
        if not relevant:
            continue
        hits = sum(1 for r in recs[:k] if r in relevant)
        scores.append(hits / len(relevant))
    return float(sum(scores) / len(scores)) if scores else 0.0


def ndcg_at_k(
    recommended: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    k: int = 10,
) -> float:
    """Normalised Discounted Cumulative Gain at K, averaged over users."""

    def _dcg(recs, relevant, k):
        return sum(
            1.0 / math.log2(rank + 2)
            for rank, item in enumerate(recs[:k])
            if item in relevant
        )

    def _idcg(relevant, k):
        return sum(1.0 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))

    scores = []
    for uid, recs in recommended.items():
        relevant = ground_truth.get(uid, set())
        if not relevant:
            continue
        idcg = _idcg(relevant, k)
        if idcg == 0:
            continue
        scores.append(_dcg(recs, relevant, k) / idcg)

    return float(sum(scores) / len(scores)) if scores else 0.0


def evaluate(
    recommended: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    k: int = 10,
) -> Dict[str, float]:
    """Run all three metrics and return a summary dict."""
    return {
        f"Precision@{k}": precision_at_k(recommended, ground_truth, k),
        f"Recall@{k}": recall_at_k(recommended, ground_truth, k),
        f"NDCG@{k}": ndcg_at_k(recommended, ground_truth, k),
    }
