import math

import numpy as np

from src.models.evaluation import (
    evaluate_recommendations,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_precision_at_k_perfect_match():
    recommended = np.array([1, 2, 3, 4, 5])
    relevant = {1, 2, 3, 4, 5}
    assert precision_at_k(recommended, relevant, k=5) == 1.0


def test_precision_at_k_no_match():
    recommended = np.array([1, 2, 3])
    relevant = {7, 8, 9}
    assert precision_at_k(recommended, relevant, k=3) == 0.0


def test_precision_at_k_partial_match():
    recommended = np.array([1, 2, 3, 4])
    relevant = {2, 4}
    assert precision_at_k(recommended, relevant, k=4) == 0.5


def test_recall_at_k():
    recommended = np.array([1, 2, 3])
    relevant = {1, 2, 3, 4, 5, 6}
    assert recall_at_k(recommended, relevant, k=3) == 0.5


def test_recall_at_k_empty_relevant_set_returns_zero():
    recommended = np.array([1, 2, 3])
    assert recall_at_k(recommended, set(), k=3) == 0.0


def test_ndcg_at_k_perfect_ranking_is_one():
    recommended = np.array([1, 2, 3])
    relevant = {1, 2, 3}
    assert math.isclose(ndcg_at_k(recommended, relevant, k=3), 1.0, abs_tol=1e-9)


def test_ndcg_at_k_rewards_earlier_hits_more():
    relevant = {5}
    recommended_early = np.array([5, 1, 2, 3])
    recommended_late = np.array([1, 2, 3, 5])
    assert ndcg_at_k(recommended_early, relevant, k=4) > ndcg_at_k(recommended_late, relevant, k=4)


def test_evaluate_recommendations_excludes_train_interacted_items():
    scores = np.array([10.0, 9.0, 8.0, 7.0, 6.0])  # item 0 highest score
    result = evaluate_recommendations(
        predicted_scores=scores,
        train_interacted={0},  # exclude the top-scored item
        test_relevant={1},
        k=2,
    )
    # With item 0 excluded, item 1 (score 9.0) should be top -> hit
    assert result["precision_at_k"] == 0.5  # 1 hit out of k=2
