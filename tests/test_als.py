"""
Tests for the from-scratch ALS implementation.

The two most important tests here are the ones that verify ALS actually
*works* against known ground truth and beats trivial baselines -- not just
that it runs without crashing. This mirrors the verification discipline
used for defect localization in the visual-quality-inspection project in
this series: a plausible-looking model can still be wrong, so ground-truth
and baseline-comparison checks are what actually catch that.
"""

import numpy as np
import pytest
from scipy import sparse

from src.models.als import ImplicitALS


def test_als_loss_decreases_monotonically():
    rng = np.random.default_rng(0)
    n_users, n_items = 50, 30
    counts = sparse.random(
        n_users,
        n_items,
        density=0.1,
        random_state=0,
        data_rvs=lambda n: rng.integers(1, 5, size=n),
    )

    model = ImplicitALS(n_factors=5, n_iterations=10, regularization=0.1, confidence_scaling=10.0)
    model.fit(counts.tocsr())

    losses = model.loss_history
    assert len(losses) == 10
    # Allow tiny floating-point noise but require overall monotonic decrease
    assert all(losses[i] >= losses[i + 1] - 1e-6 for i in range(len(losses) - 1))


def test_als_recovers_known_low_rank_structure():
    """Generate interaction counts from a KNOWN low-rank propensity matrix,
    fit ALS, and verify its per-user item ranking correlates meaningfully
    with the true ranking -- not just that training completes."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(1)
    n_users, n_items, true_rank = 300, 150, 4

    true_user_f = rng.dirichlet(np.full(true_rank, 0.6), size=n_users) * rng.gamma(
        2, 1, size=(n_users, 1)
    )
    true_item_f = rng.dirichlet(
        np.full(true_rank, 0.6), size=n_items
    )  # no item-side scale -- see generate_data.py
    propensity = true_user_f @ true_item_f.T

    row_sums = propensity.sum(axis=1, keepdims=True)
    scaled = propensity * (0.05 * n_items) / row_sums
    counts = rng.poisson(np.clip(scaled, 0, 30))
    counts_sparse = sparse.csr_matrix(counts)

    model = ImplicitALS(n_factors=8, n_iterations=20, regularization=0.01, confidence_scaling=5.0)
    model.fit(counts_sparse)
    pred = model.user_factors @ model.item_factors.T

    sample_users = rng.choice(n_users, 30, replace=False)
    rank_corrs = [spearmanr(propensity[u], pred[u])[0] for u in sample_users]
    mean_corr = np.mean(rank_corrs)

    # Full-ranking rank correlation against true propensity is a strict test
    # (it includes items no user would ever plausibly see), so the absolute
    # value is small -- but a working implementation still separates clearly
    # from a broken one. Measured directly: a deliberately broken variant
    # (item factors shuffled after training) scores ~0.007, and an untrained
    # (random-init only) variant scores ~0.002, versus ~0.058 for a correctly
    # trained model on this exact setup. The threshold sits well above the
    # broken/untrained noise floor and comfortably below the working value.
    assert (
        mean_corr > 0.03
    ), f"Expected rank correlation above the broken-model noise floor (~0.01), got {mean_corr:.3f}"


def test_als_beats_random_baseline_precision():
    """A regression test against the exact bug this project's data generator
    had: item popularity accidentally baked into the ground truth made a
    trivial baseline look competitive. This checks ALS clears a real,
    non-trivial margin above random guessing on a controlled low-rank
    dataset with realistic sparsity."""
    rng = np.random.default_rng(2)
    n_users, n_items, true_rank, k = 200, 200, 5, 10

    true_user_f = rng.dirichlet(np.full(true_rank, 0.6), size=n_users) * rng.gamma(
        2, 1, size=(n_users, 1)
    )
    true_item_f = rng.dirichlet(np.full(true_rank, 0.6), size=n_items)
    propensity = true_user_f @ true_item_f.T
    row_sums = propensity.sum(axis=1, keepdims=True)
    scaled = propensity * (0.05 * n_items) / row_sums
    counts = rng.poisson(np.clip(scaled, 0, 30))
    counts_sparse = sparse.csr_matrix(counts)

    model = ImplicitALS(n_factors=8, n_iterations=20, regularization=0.01, confidence_scaling=5.0)
    model.fit(counts_sparse)
    pred = model.user_factors @ model.item_factors.T

    als_precisions, random_precisions = [], []
    for u in range(n_users):
        interacted = set(counts_sparse[u].indices)
        true_top = [i for i in np.argsort(-propensity[u]) if i not in interacted][:k]

        als_scores = pred[u].copy()
        als_scores[list(interacted)] = -np.inf
        als_top = set(np.argsort(-als_scores)[:k])
        als_precisions.append(len(als_top & set(true_top)) / k)

        random_scores = rng.random(n_items)
        random_scores[list(interacted)] = -np.inf
        random_top = set(np.argsort(-random_scores)[:k])
        random_precisions.append(len(random_top & set(true_top)) / k)

    als_mean = np.mean(als_precisions)
    random_mean = np.mean(random_precisions)
    assert als_mean > random_mean * 1.5, (
        f"ALS precision@{k} ({als_mean:.4f}) should clearly beat random "
        f"({random_mean:.4f}) by at least 1.5x"
    )


def test_als_handles_items_with_zero_interactions():
    """Cold-start items (zero training interactions) must not crash the
    solver -- they should simply keep their small random initialization."""
    rng = np.random.default_rng(3)
    n_users, n_items = 40, 20
    counts = np.zeros((n_users, n_items))
    counts[:, :15] = rng.integers(0, 5, size=(n_users, 15))  # last 5 items: cold-start
    counts_sparse = sparse.csr_matrix(counts)

    model = ImplicitALS(n_factors=4, n_iterations=5, regularization=0.1, confidence_scaling=10.0)
    model.fit(counts_sparse)  # should not raise

    assert model.item_factors.shape == (n_items, 4)
    assert np.isfinite(model.item_factors).all()


@pytest.mark.parametrize("n_factors", [1, 5, 20])
def test_als_save_and_load_roundtrip(tmp_path, n_factors):
    rng = np.random.default_rng(4)
    counts = sparse.random(
        20,
        15,
        density=0.2,
        random_state=4,
        data_rvs=lambda n: rng.integers(1, 3, size=n),
    )

    model = ImplicitALS(n_factors=n_factors, n_iterations=3)
    model.fit(counts.tocsr())

    save_path = tmp_path / "als_model.npz"
    model.save(str(save_path))

    loaded = ImplicitALS.load(str(save_path), n_factors=n_factors)
    np.testing.assert_array_equal(model.user_factors, loaded.user_factors)
    np.testing.assert_array_equal(model.item_factors, loaded.item_factors)
