import numpy as np

from src.data_generation.generate_data import (
    generate_interactions,
    generate_items,
    generate_latent_factors,
    generate_users,
)


def _small_config():
    return {
        "project": {"seed": 1},
        "data": {
            "n_users": 200,
            "n_items": 80,
            "n_latent_segments": 5,
            "cold_start_item_fraction": 0.1,
        },
        "categories": ["electronics", "books", "beauty", "toys", "fashion"],
    }


def test_generate_latent_factors_shape_and_positivity():
    rng = np.random.default_rng(1)
    factors = generate_latent_factors(100, 5, rng, apply_activity_scale=True)
    assert factors.shape == (100, 5)
    assert (factors >= 0).all()


def test_item_factors_without_activity_scale_have_no_magnitude_variation():
    """Regression test for the popularity-confound bug: item factors must
    NOT vary in overall magnitude (each item profile should sum to ~1),
    otherwise a trivial popularity heuristic becomes artificially strong
    (documented in generate_data.py and caught via train.py's baseline
    comparison)."""
    rng = np.random.default_rng(2)
    item_factors = generate_latent_factors(100, 5, rng, apply_activity_scale=False)
    magnitudes = item_factors.sum(axis=1)
    assert np.allclose(magnitudes, 1.0, atol=1e-6)


def test_user_factors_with_activity_scale_do_vary_in_magnitude():
    rng = np.random.default_rng(3)
    user_factors = generate_latent_factors(200, 5, rng, apply_activity_scale=True)
    magnitudes = user_factors.sum(axis=1)
    assert magnitudes.std() > 0.01  # real variation in user activity level


def test_generate_items_all_categories_represented():
    cfg = _small_config()
    rng = np.random.default_rng(cfg["project"]["seed"])
    item_factors = generate_latent_factors(
        cfg["data"]["n_items"],
        cfg["data"]["n_latent_segments"],
        rng,
        apply_activity_scale=False,
    )
    items_df = generate_items(cfg, item_factors, rng)

    assert set(items_df["category"].unique()) == set(cfg["categories"])
    assert (items_df["price"] > 0).all()


def test_generate_interactions_respects_cold_start_fraction():
    cfg = _small_config()
    rng = np.random.default_rng(cfg["project"]["seed"])
    n_segments = cfg["data"]["n_latent_segments"]
    user_factors = generate_latent_factors(cfg["data"]["n_users"], n_segments, rng, True)
    item_factors = generate_latent_factors(cfg["data"]["n_items"], n_segments, rng, False)

    interactions_df, cold_mask = generate_interactions(cfg, user_factors, item_factors, rng)

    expected_cold = int(cfg["data"]["n_items"] * cfg["data"]["cold_start_item_fraction"])
    assert cold_mask.sum() == expected_cold

    cold_item_ids = set(np.where(cold_mask)[0] + 1)
    interacted_item_ids = set(interactions_df["item_id"].unique())
    assert cold_item_ids.isdisjoint(interacted_item_ids)


def test_generate_users_unique_ids():
    cfg = _small_config()
    users_df = generate_users(cfg)
    assert users_df["user_id"].is_unique
    assert len(users_df) == cfg["data"]["n_users"]
