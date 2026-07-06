import numpy as np
import pandas as pd

from src.models.content_based import (
    build_item_feature_matrix,
    compute_item_similarity,
    content_based_scores,
)


def test_build_item_feature_matrix_shape():
    items_df = pd.DataFrame(
        {
            "item_id": [1, 2, 3],
            "category": ["electronics", "books", "electronics"],
            "price": [100.0, 20.0, 150.0],
        }
    )
    category_onehot, log_price = build_item_feature_matrix(
        items_df, ["electronics", "books", "beauty"]
    )
    assert category_onehot.shape == (3, 3)
    assert log_price.shape == (3,)


def test_items_in_same_category_are_more_similar_than_different_category():
    items_df = pd.DataFrame(
        {
            "item_id": [1, 2, 3],
            "category": ["electronics", "electronics", "books"],
            "price": [100.0, 105.0, 100.0],
        }
    )
    category_onehot, log_price = build_item_feature_matrix(items_df, ["electronics", "books"])
    similarity = compute_item_similarity(category_onehot, log_price)

    # item 0 and 1 (both electronics, similar price) should be more similar
    # to each other than either is to item 2 (books)
    assert similarity[0, 1] > similarity[0, 2]
    assert similarity[0, 1] > similarity[1, 2]


def test_same_category_different_price_still_beats_different_category_same_price():
    """The exact scenario that caught the original bug: item 0 and 1 share a
    category but have different prices; item 0 and 2 have the same price but
    different categories. Category match should dominate."""
    items_df = pd.DataFrame(
        {
            "item_id": [1, 2, 3],
            "category": ["electronics", "electronics", "books"],
            "price": [100.0, 105.0, 100.0],
        }
    )
    category_onehot, log_price = build_item_feature_matrix(items_df, ["electronics", "books"])
    similarity = compute_item_similarity(category_onehot, log_price)

    assert similarity[0, 1] > similarity[0, 2], (
        "Same-category items with different prices must be considered more "
        "similar than different-category items that happen to share a price"
    )


def test_content_based_scores_favors_similar_items():
    # 4 items: 0,1 electronics; 2,3 books
    similarity = np.array(
        [
            [1.0, 0.9, 0.1, 0.1],
            [0.9, 1.0, 0.1, 0.1],
            [0.1, 0.1, 1.0, 0.9],
            [0.1, 0.1, 0.9, 1.0],
        ]
    )
    # user only interacted with item 0 (electronics)
    scores = content_based_scores(
        user_interacted_item_idx=np.array([0]),
        user_interaction_weights=np.array([5.0]),
        item_similarity=similarity,
    )
    # item 1 (similar, electronics) should score higher than item 2/3 (books)
    assert scores[1] > scores[2]
    assert scores[1] > scores[3]


def test_content_based_scores_returns_zeros_for_user_with_no_history():
    similarity = np.eye(5)
    scores = content_based_scores(
        user_interacted_item_idx=np.array([], dtype=int),
        user_interaction_weights=np.array([]),
        item_similarity=similarity,
    )
    assert np.all(scores == 0)
