# API Reference

Interactive docs at `http://localhost:8003/docs` once running.

## `GET /health`

```json
{"status": "ok", "n_users": 2000, "n_items": 500}
```

## `GET /model/info`

Returns ALS config plus warm-item CF metrics, popularity baseline, random
baseline, and cold-start content-based metrics -- all four, always, so the
personalization value over trivial baselines is auditable rather than
asserted.

```json
{
  "als_config": {"n_factors": 8, "n_iterations": 30, "regularization": 0.01, "confidence_scaling": 5.0},
  "warm_cf_metrics": {"precision_at_k": 0.0124, "recall_at_k": 0.0269, "ndcg_at_k": 0.0187},
  "popularity_baseline_metrics": {"precision_at_k": 0.0104, "recall_at_k": 0.0226, "ndcg_at_k": 0.0166},
  "random_baseline_metrics": {"precision_at_k": 0.0104, "recall_at_k": 0.0226, "ndcg_at_k": 0.0162},
  "cold_start_metrics": {"rank_correlation": 0.1764, "n_users_evaluated": 200, "n_cold_items": 25},
  "n_cold_start_items": 25
}
```

## `GET /recommend/{user_id}?k=10`

Returns two separate lists (see `docs/ARCHITECTURE.md` Section 6 for why
they're not merged):

```json
{
  "user_id": 1,
  "recommendations": [
    {"item_id": 384, "category": "sports_outdoors", "price": 69.49, "score": 0.367043}
  ],
  "cold_start_recommendations": [
    {"item_id": 377, "category": "sports_outdoors", "price": 23.19, "score": 0.457694}
  ]
}
```

- `recommendations` — ALS collaborative-filtering scores for warm items
  (excludes items the user already interacted with, and excludes cold-start
  items, which ALS has no real signal for).
- `cold_start_recommendations` — content-based similarity scores for
  cold-start items only (new products, zero interaction history), based on
  category/price similarity to the user's interaction history.

**404** — `user_id` outside the valid range.

## `GET /similar-items/{item_id}?k=10`

"Customers who liked this also liked" / "similar products" — pure
content-based similarity, independent of warm/cold status.

```json
{
  "item_id": 1,
  "similar_items": [
    {"item_id": 433, "category": "beauty", "price": 32.52, "score": 0.999957}
  ]
}
```

**404** — `item_id` outside the valid range.
