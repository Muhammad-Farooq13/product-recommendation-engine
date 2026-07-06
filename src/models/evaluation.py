"""Ranking evaluation metrics for the recommendation system."""

from __future__ import annotations

import numpy as np


def precision_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    top_k = recommended[:k]
    if len(top_k) == 0:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    if len(relevant) == 0:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    top_k = recommended[:k]
    dcg = sum(1.0 / np.log2(rank + 2) for rank, item in enumerate(top_k) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_recommendations(
    predicted_scores: np.ndarray,
    train_interacted: set[int],
    test_relevant: set[int],
    k: int = 10,
) -> dict:
    """
    Args:
        predicted_scores: (n_items,) model scores for one user.
        train_interacted: item indices to exclude (already seen at train time).
        test_relevant: held-out item indices this user actually interacted with.
        k: cutoff.
    """
    scores = predicted_scores.copy()
    if train_interacted:
        scores[list(train_interacted)] = -np.inf
    ranked = np.argsort(-scores)

    return {
        "precision_at_k": precision_at_k(ranked, test_relevant, k),
        "recall_at_k": recall_at_k(ranked, test_relevant, k),
        "ndcg_at_k": ndcg_at_k(ranked, test_relevant, k),
    }
