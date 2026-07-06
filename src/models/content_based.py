"""
Content-based fallback recommender, used for cold-start items (and,
symmetrically, could be used for cold-start users) that pure collaborative
filtering cannot recommend at all -- ALS only learns factors for items with
at least one training interaction; a brand-new product with zero
interactions gets no meaningful ALS score whatsoever.

Approach: represent each item by category and price, compute item-item
similarity as a *weighted combination* of a category match score and a
price-closeness score, and recommend a cold-start item to a user based on
how similar it is to items the user has already interacted with (weighted
by interaction count).

Why not just concatenate one-hot category + standardized price into a
single vector and take cosine similarity? That was the first version of
this module, and it had a real bug caught by
`tests/test_content_based.py::test_items_in_same_category_are_more_similar_than_different_category`:
two items in the *same* category scored a similarity near 0, while two
items in *different* categories scored 0.33. The cause: standardized price
is an unbounded, signed continuous feature, while one-hot category is a
small set of 0/1 dimensions -- when concatenated, the continuous feature's
sign and magnitude can dominate or even invert what the categorical
dimensions contribute to the cosine angle, especially with few categories.
Two same-category items with different standardized prices ended up
closer to *orthogonal* than two different-category items that happened to
have the same standardized price. Computing category and price similarity
separately, each naturally bounded in [0, 1], and combining them with an
explicit weight avoids this entirely.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_item_feature_matrix(
    items_df: pd.DataFrame, categories: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (category_onehot, log_price), kept separate rather than
    concatenated -- see module docstring for why.
    """
    items_sorted = items_df.sort_values("item_id").reset_index(drop=True)

    category_onehot = pd.get_dummies(
        pd.Categorical(items_sorted["category"], categories=categories)
    ).values.astype(np.float64)

    log_price = np.log1p(items_sorted["price"].values).astype(np.float64)

    return category_onehot, log_price


def compute_item_similarity(
    category_onehot: np.ndarray,
    log_price: np.ndarray,
    category_weight: float = 0.7,
    price_weight: float = 0.3,
    price_bandwidth: float = 1.0,
) -> np.ndarray:
    """
    Weighted item-item similarity, combining:
      - category similarity: 1.0 if same category, 0.0 otherwise (one-hot
        vectors are orthonormal by construction, so this is exactly what
        their cosine similarity reduces to -- computed directly rather than
        via cosine for clarity).
      - price similarity: a bounded Gaussian-kernel closeness on log-price,
        so nearby prices score near 1 and far-apart prices decay toward 0,
        regardless of sign (unlike a raw standardized-price cosine term).

    Both components are naturally bounded in [0, 1], so the weights control
    their relative influence directly and predictably.
    """
    category_similarity = (category_onehot @ category_onehot.T > 0).astype(np.float64)

    price_diff = log_price[:, None] - log_price[None, :]
    price_similarity = np.exp(-(price_diff**2) / (2 * price_bandwidth**2))

    return category_weight * category_similarity + price_weight * price_similarity


def content_based_scores(
    user_interacted_item_idx: np.ndarray,
    user_interaction_weights: np.ndarray,
    item_similarity: np.ndarray,
) -> np.ndarray:
    """
    For a single user, score every item by similarity to the user's
    interaction history, weighted by how much they interacted with each
    historical item.

    Args:
        user_interacted_item_idx: 0-indexed item indices the user has interacted with.
        user_interaction_weights: interaction counts for those same items (same order).
        item_similarity: (n_items, n_items) cosine similarity matrix.

    Returns:
        (n_items,) array of content-based affinity scores for every item.
    """
    if len(user_interacted_item_idx) == 0:
        return np.zeros(item_similarity.shape[0])

    weights = user_interaction_weights / user_interaction_weights.sum()
    sim_rows = item_similarity[user_interacted_item_idx]  # (n_interacted, n_items)
    return weights @ sim_rows
