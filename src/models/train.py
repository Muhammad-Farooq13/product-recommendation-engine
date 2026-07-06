"""
Trains the hybrid recommendation system: ALS matrix factorization for
warm items (items with training interactions) + content-based similarity
for cold-start items (zero training interactions -- new products).

Evaluates both halves against genuinely different ground truths:
  - Warm-item CF quality: precision@k/recall@k/NDCG@k on a per-user
    held-out fraction of real (simulated) interactions.
  - Cold-start quality: since cold items have zero interactions by
    construction, there's no held-out interaction to check against. Instead
    this evaluates against the synthetic ground-truth latent factors saved
    at data-generation time -- checking whether the content-based fallback
    ranks cold items sensibly for users whose true latent affinity is high.
    This ground-truth check is only possible because the data is synthetic;
    a real deployment would instead rely on early post-launch signal (first
    N days of clicks) or historical launch data for structurally similar
    products.

Run:
    python -m src.models.train --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from scipy.stats import spearmanr

from src.models.als import ImplicitALS
from src.models.content_based import build_item_feature_matrix, compute_item_similarity
from src.models.evaluation import evaluate_recommendations

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_interaction_matrix(
    interactions_df: pd.DataFrame, n_users: int, n_items: int
) -> sparse.csr_matrix:
    rows = interactions_df["user_id"].values - 1
    cols = interactions_df["item_id"].values - 1
    data = interactions_df["interaction_count"].values.astype(np.float64)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))


def train_test_split_interactions(
    interactions_df: pd.DataFrame, holdout_fraction: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-user random holdout: each user with >=2 interactions contributes
    some to the test set, so every user has *some* training history left."""
    test_rows = []
    train_rows = []

    for _, group in interactions_df.groupby("user_id"):
        n = len(group)
        if n < 2:
            train_rows.append(group)
            continue
        n_test = max(1, int(round(n * holdout_fraction)))
        n_test = min(n_test, n - 1)  # always leave >=1 in train
        shuffled = group.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
        test_rows.append(shuffled.iloc[:n_test])
        train_rows.append(shuffled.iloc[n_test:])

    return pd.concat(train_rows, ignore_index=True), pd.concat(test_rows, ignore_index=True)


def evaluate_warm_cf(
    als_model: ImplicitALS,
    train_matrix: sparse.csr_matrix,
    test_df: pd.DataFrame,
    k: int,
) -> dict:
    test_by_user = test_df.groupby("user_id")["item_id"].apply(set)
    metrics = {"precision_at_k": [], "recall_at_k": [], "ndcg_at_k": []}

    for user_id, relevant_item_ids in test_by_user.items():
        user_idx = user_id - 1
        relevant_idx = {i - 1 for i in relevant_item_ids}
        train_interacted = set(train_matrix[user_idx].indices)

        scores = als_model.recommend_scores(user_idx)
        result = evaluate_recommendations(scores, train_interacted, relevant_idx, k=k)
        for key, value in result.items():
            metrics[key].append(value)

    return {key: float(np.mean(values)) for key, values in metrics.items()}


def evaluate_cold_start(
    item_similarity: np.ndarray,
    train_matrix: sparse.csr_matrix,
    cold_mask: np.ndarray,
    ground_truth_user_factors: np.ndarray,
    ground_truth_item_factors: np.ndarray,
    n_sample_users: int = 200,
    rng: np.random.Generator = None,
) -> dict:
    """
    For a sample of users, compute content-based affinity scores for cold
    items, and check rank correlation against TRUE propensity (from the
    synthetic ground-truth factors) for those same cold items -- i.e. does
    the content-based fallback rank cold items the way the true underlying
    preference structure would, even though it never saw a single
    interaction for any of them.
    """
    from src.models.content_based import content_based_scores

    rng = rng or np.random.default_rng(0)
    n_users = train_matrix.shape[0]
    cold_item_idx = np.where(cold_mask)[0]

    if len(cold_item_idx) < 3:
        return {"rank_correlation": None, "note": "too few cold items to evaluate"}

    sample_users = rng.choice(n_users, size=min(n_sample_users, n_users), replace=False)
    true_propensity = ground_truth_user_factors @ ground_truth_item_factors.T

    correlations = []
    for user_idx in sample_users:
        interacted_idx = train_matrix[user_idx].indices
        interacted_weights = train_matrix[user_idx].data
        if len(interacted_idx) == 0:
            continue

        scores = content_based_scores(interacted_idx, interacted_weights, item_similarity)
        cold_scores = scores[cold_item_idx]
        cold_true = true_propensity[user_idx, cold_item_idx]

        if np.std(cold_scores) < 1e-9 or np.std(cold_true) < 1e-9:
            continue
        rho, _ = spearmanr(cold_scores, cold_true)
        if not np.isnan(rho):
            correlations.append(rho)

    return {
        "rank_correlation": float(np.mean(correlations)) if correlations else None,
        "n_users_evaluated": len(correlations),
        "n_cold_items": int(len(cold_item_idx)),
    }


def evaluate_popularity_baseline(
    train_matrix: sparse.csr_matrix, test_df: pd.DataFrame, k: int
) -> dict:
    """
    Recommend the globally most-popular (by training interaction count)
    items, identically for every user. This is the standard baseline any
    real recommender system evaluation should report: if a personalized
    model can't beat 'just recommend what's popular,' it isn't adding
    value. An earlier version of the synthetic data generator accidentally
    baked item popularity almost perfectly into the ground truth itself
    (see generate_data.py docstring), which made this baseline artificially
    unbeatable -- caught by comparing against it here, not assumed.
    """
    item_popularity = np.asarray(train_matrix.sum(axis=0)).ravel()
    test_by_user = test_df.groupby("user_id")["item_id"].apply(set)
    metrics = {"precision_at_k": [], "recall_at_k": [], "ndcg_at_k": []}

    for user_id, relevant_item_ids in test_by_user.items():
        user_idx = user_id - 1
        relevant_idx = {i - 1 for i in relevant_item_ids}
        train_interacted = set(train_matrix[user_idx].indices)
        result = evaluate_recommendations(
            item_popularity.copy(), train_interacted, relevant_idx, k=k
        )
        for key, value in result.items():
            metrics[key].append(value)

    return {key: float(np.mean(values)) for key, values in metrics.items()}


def evaluate_random_baseline(
    train_matrix: sparse.csr_matrix, test_df: pd.DataFrame, k: int, seed: int
) -> dict:
    """Score every item uniformly at random, per user -- the floor any
    real model or heuristic must clear."""
    rng = np.random.default_rng(seed)
    n_items = train_matrix.shape[1]
    test_by_user = test_df.groupby("user_id")["item_id"].apply(set)
    metrics = {"precision_at_k": [], "recall_at_k": [], "ndcg_at_k": []}

    for user_id, relevant_item_ids in test_by_user.items():
        user_idx = user_id - 1
        relevant_idx = {i - 1 for i in relevant_item_ids}
        train_interacted = set(train_matrix[user_idx].indices)
        result = evaluate_recommendations(rng.random(n_items), train_interacted, relevant_idx, k=k)
        for key, value in result.items():
            metrics[key].append(value)

    return {key: float(np.mean(values)) for key, values in metrics.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the hybrid recommendation system.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    rng = np.random.default_rng(cfg["project"]["seed"] + 2)

    users_df = pd.read_csv(cfg["data"]["users_path"])
    items_df = pd.read_csv(cfg["data"]["items_path"])
    interactions_df = pd.read_csv(cfg["data"]["interactions_path"])
    ground_truth = np.load(Path(cfg["data"]["raw_dir"]) / "ground_truth_factors.npz")

    n_users, n_items = len(users_df), len(items_df)
    logger.info(
        "Loaded %d users, %d items, %d interactions",
        n_users,
        n_items,
        len(interactions_df),
    )

    train_df, test_df = train_test_split_interactions(
        interactions_df, cfg["data"]["test_holdout_fraction"], rng
    )
    logger.info("Train interactions: %d, Test interactions: %d", len(train_df), len(test_df))

    train_matrix = build_interaction_matrix(train_df, n_users, n_items)

    als_cfg = cfg["als"]
    als_model = ImplicitALS(
        n_factors=als_cfg["n_factors"],
        n_iterations=als_cfg["n_iterations"],
        regularization=als_cfg["regularization"],
        confidence_scaling=als_cfg["confidence_scaling"],
        random_state=cfg["project"]["seed"],
    )
    als_model.fit(train_matrix)

    k = cfg["evaluation"]["k"]
    warm_metrics = evaluate_warm_cf(als_model, train_matrix, test_df, k)
    logger.info("Warm-item CF (ALS) metrics @%d: %s", k, warm_metrics)

    popularity_metrics = evaluate_popularity_baseline(train_matrix, test_df, k)
    logger.info("Popularity baseline metrics @%d: %s", k, popularity_metrics)

    random_metrics = evaluate_random_baseline(
        train_matrix, test_df, k, seed=cfg["project"]["seed"] + 3
    )
    logger.info("Random baseline metrics @%d: %s", k, random_metrics)

    category_onehot, log_price = build_item_feature_matrix(items_df, cfg["categories"])
    item_similarity = compute_item_similarity(category_onehot, log_price)

    cold_mask = ground_truth["cold_mask"]
    cold_metrics = evaluate_cold_start(
        item_similarity,
        train_matrix,
        cold_mask,
        ground_truth["user_factors"],
        ground_truth["item_factors"],
        rng=rng,
    )
    logger.info("Cold-start content-based metrics: %s", cold_metrics)

    model_dir = Path(cfg["artifacts"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    als_model.save(cfg["artifacts"]["als_model_path"])
    np.savez_compressed(cfg["artifacts"]["content_model_path"], item_similarity=item_similarity)

    metadata = {
        "n_users": n_users,
        "n_items": n_items,
        "n_train_interactions": len(train_df),
        "n_test_interactions": len(test_df),
        "n_cold_start_items": int(cold_mask.sum()),
        "als_config": als_cfg,
        "warm_cf_metrics": warm_metrics,
        "popularity_baseline_metrics": popularity_metrics,
        "random_baseline_metrics": random_metrics,
        "cold_start_metrics": cold_metrics,
        "eval_k": k,
        "categories": cfg["categories"],
    }
    with open(cfg["artifacts"]["metadata_path"], "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    logger.info("Saved ALS model, content similarity, and metadata to %s", model_dir)

    reports_dir = Path(cfg["artifacts"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "training_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)


if __name__ == "__main__":
    main()
