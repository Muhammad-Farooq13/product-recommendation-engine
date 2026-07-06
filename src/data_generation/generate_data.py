"""
Synthetic e-commerce interaction data generator.

Why synthetic with an *engineered* latent structure (not just random)?
Real e-commerce clickstream/purchase datasets are proprietary, and public
substitutes (e.g. MovieLens) don't let us control the ground truth. Here,
every user and item is assigned a true latent taste/style vector across
`n_latent_segments` segments, and interaction *propensity* is generated as
the dot product of those vectors -- a genuine low-rank structure. This
means we can later write a controlled test asking "does our from-scratch
ALS implementation actually recover a latent structure close to the true
one?" rather than only checking that it runs without crashing. That's the
same verification discipline used for the anomaly-localization method in
the visual-quality-inspection project in this series.

Implicit feedback (view/purchase counts) is then sampled from that
propensity via a Poisson draw, thresholded to realistic sparsity (each user
interacts with only a small fraction of the catalog, as in real
e-commerce), and a configurable fraction of items are held out entirely
from training interactions to simulate the cold-start problem: brand-new
products with no interaction history yet, which pure collaborative
filtering cannot recommend at all.

Run:
    python -m src.data_generation.generate_data --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def generate_latent_factors(
    n_entities: int,
    n_segments: int,
    rng: np.random.Generator,
    apply_activity_scale: bool = True,
) -> np.ndarray:
    """Each entity (user or item) gets a sparse-ish positive affinity vector
    over latent segments, drawn from a Dirichlet so it sums to 1 (a soft
    'taste profile').

    For users, an overall activity-level scale is applied on top (some users
    are just more active than others -- realistic). For items, that scale is
    intentionally *not* applied: an earlier version of this generator scaled
    both sides, which had an unintended consequence -- averaged over many
    users with a symmetric Dirichlet prior, an item's mean true propensity
    across the population converges almost exactly (correlation 1.000,
    verified numerically) to its own scale factor. That baked "popularity"
    entirely into each item's magnitude rather than into genuine
    segment-match personalization, which made a trivial popularity heuristic
    beat the from-scratch ALS model on held-out precision@k -- not because
    ALS was wrong, but because the synthetic ground truth didn't actually
    reward personalization. Item profiles are left as unit-sum Dirichlet
    draws so an item's appeal depends on *which* segment it serves, not an
    arbitrary overall size.
    """
    concentration = np.full(n_segments, 0.6)  # < 1 => peaky, most mass on 1-2 segments
    profiles = rng.dirichlet(concentration, size=n_entities)
    if not apply_activity_scale:
        return profiles
    activity_scale = rng.gamma(shape=2.0, scale=1.0, size=(n_entities, 1))
    return profiles * activity_scale


def generate_items(cfg: dict, item_factors: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    n_items = cfg["data"]["n_items"]
    categories = cfg["categories"]
    n_segments = cfg["data"]["n_latent_segments"]

    # Assign each latent segment a "home category" so content-based category
    # similarity carries genuine signal correlated with the true latent
    # structure (not independent noise) -- this is what makes the
    # content-based cold-start fallback meaningfully better than random.
    # Every category gets at least one segment (when n_segments >= n_categories)
    # so the synthetic catalog doesn't randomly omit categories.
    n_categories = len(categories)
    if n_segments >= n_categories:
        base_assignment = rng.permutation(categories)
        extra = rng.choice(categories, size=n_segments - n_categories, replace=True)
        segment_home_category = np.concatenate([base_assignment, extra])
    else:
        segment_home_category = rng.choice(categories, size=n_segments, replace=False)
    rng.shuffle(segment_home_category)
    dominant_segment = item_factors.argmax(axis=1)
    item_category = segment_home_category[dominant_segment]

    price = np.round(rng.lognormal(mean=3.2, sigma=0.8, size=n_items), 2)

    return pd.DataFrame(
        {
            "item_id": np.arange(1, n_items + 1),
            "category": item_category,
            "price": price,
            "dominant_segment": dominant_segment,  # ground truth, not used by any model
        }
    )


def generate_users(cfg: dict) -> pd.DataFrame:
    n_users = cfg["data"]["n_users"]
    start = pd.Timestamp("2026-01-01")
    rng = np.random.default_rng(cfg["project"]["seed"] + 1)
    signup_offsets = rng.integers(0, 180, size=n_users)
    return pd.DataFrame(
        {
            "user_id": np.arange(1, n_users + 1),
            "signup_date": start + pd.to_timedelta(signup_offsets, unit="D"),
        }
    )


def generate_interactions(
    cfg: dict,
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray]:
    n_users, n_items = user_factors.shape[0], item_factors.shape[0]

    propensity = user_factors @ item_factors.T  # (n_users, n_items), genuine low-rank signal
    # Scale so each user's expected interaction count matches target_density * n_items
    target_density = 0.05
    row_sums = propensity.sum(axis=1, keepdims=True).clip(min=1e-9)
    scale = (target_density * n_items) / row_sums
    scaled_propensity = propensity * scale

    counts = rng.poisson(lam=np.clip(scaled_propensity, 0, 50))

    # Hold out a fraction of items entirely from interactions -> cold-start items
    cold_fraction = cfg["data"]["cold_start_item_fraction"]
    n_cold = int(n_items * cold_fraction)
    cold_item_ids = rng.choice(n_items, size=n_cold, replace=False)
    cold_mask = np.zeros(n_items, dtype=bool)
    cold_mask[cold_item_ids] = True
    counts[:, cold_mask] = 0

    user_idx, item_idx = np.nonzero(counts)
    interaction_counts = counts[user_idx, item_idx]

    df = pd.DataFrame(
        {
            "user_id": user_idx + 1,
            "item_id": item_idx + 1,
            "interaction_count": interaction_counts,
        }
    )
    logger.info(
        "Generated %d interactions (%.3f%% density), %d cold-start items with zero interactions",
        len(df),
        100 * len(df) / (n_users * n_items),
        n_cold,
    )
    return df, cold_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic e-commerce interaction data.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    rng = np.random.default_rng(cfg["project"]["seed"])

    n_users = cfg["data"]["n_users"]
    n_items = cfg["data"]["n_items"]
    n_segments = cfg["data"]["n_latent_segments"]

    logger.info(
        "Generating latent factors: %d users, %d items, %d segments",
        n_users,
        n_items,
        n_segments,
    )
    user_factors = generate_latent_factors(n_users, n_segments, rng, apply_activity_scale=True)
    item_factors = generate_latent_factors(n_items, n_segments, rng, apply_activity_scale=False)

    users_df = generate_users(cfg)
    items_df = generate_items(cfg, item_factors, rng)
    interactions_df, cold_mask = generate_interactions(cfg, user_factors, item_factors, rng)

    raw_dir = Path(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    users_df.to_csv(cfg["data"]["users_path"], index=False)
    items_df.to_csv(cfg["data"]["items_path"], index=False)
    interactions_df.to_csv(cfg["data"]["interactions_path"], index=False)

    # Ground-truth latent factors are saved separately (not used by any
    # model) purely so tests can check whether ALS recovers structure close
    # to the true one.
    np.savez_compressed(
        raw_dir / "ground_truth_factors.npz",
        user_factors=user_factors,
        item_factors=item_factors,
        cold_mask=cold_mask,
    )
    logger.info("Saved users, items, interactions, and ground-truth factors to %s", raw_dir)


if __name__ == "__main__":
    main()
