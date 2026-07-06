"""
FastAPI serving layer for the hybrid product recommendation engine.

Serves two genuinely different recommendation paths rather than merging
them into one artificially-blended ranked list:
  - /recommend: ALS collaborative-filtering scores for warm items (items
    with training interaction history).
  - cold-start items (new products with zero interaction history) are
    scored separately via content-based similarity and returned in their
    own list, since ALS and content-based scores are on incomparable
    scales -- merging them into a single sorted list would silently favor
    whichever score happens to have a larger numeric range, not whichever
    recommendation is actually better.

Run:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8003 --reload
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    RecommendationResponse,
    RecommendedItem,
    SimilarItemsResponse,
)
from src.models.als import ImplicitALS
from src.models.content_based import content_based_scores

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
_state: dict = {}


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_model() -> None:
    cfg = _load_config()

    als_path = Path(cfg["artifacts"]["als_model_path"])
    content_path = Path(cfg["artifacts"]["content_model_path"])
    metadata_path = Path(cfg["artifacts"]["metadata_path"])

    if not als_path.exists() or not metadata_path.exists():
        raise RuntimeError(f"Model artifacts not found at {als_path}. Run `make pipeline` first.")

    logger.info("Loading ALS model from %s", als_path)
    als_config = cfg["als"]
    _state["als_model"] = ImplicitALS.load(
        str(als_path),
        n_factors=als_config["n_factors"],
        n_iterations=als_config["n_iterations"],
        regularization=als_config["regularization"],
        confidence_scaling=als_config["confidence_scaling"],
    )

    content_data = np.load(content_path)
    _state["item_similarity"] = content_data["item_similarity"]

    with open(metadata_path, "r", encoding="utf-8") as fh:
        _state["metadata"] = json.load(fh)

    items_df = pd.read_csv(cfg["data"]["items_path"]).sort_values("item_id").reset_index(drop=True)
    _state["items_df"] = items_df

    interactions_df = pd.read_csv(cfg["data"]["interactions_path"])
    _state["interactions_df"] = interactions_df

    ground_truth = np.load(Path(cfg["data"]["raw_dir"]) / "ground_truth_factors.npz")
    _state["cold_mask"] = ground_truth["cold_mask"]

    _state["config"] = cfg
    logger.info(
        "Model loaded: %d users, %d items, %d cold-start items",
        _state["metadata"]["n_users"],
        _state["metadata"]["n_items"],
        _state["metadata"]["n_cold_start_items"],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    _state.clear()


app = FastAPI(
    title="Product Recommendation Engine API",
    description=(
        "Hybrid recommendation system: from-scratch ALS matrix factorization "
        "for warm items, content-based similarity fallback for cold-start "
        "items with no interaction history yet."
    ),
    version="1.0.0",
    contact={
        "name": "Muhammad Farooq Shafi",
        "email": "mfarooqsgafee333@gmail.com",
        "url": "https://www.linkedin.com/in/muhammadfarooqshafi/",
    },
    license_info={"name": "MIT"},
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _item_row(item_idx: int, score: float) -> RecommendedItem:
    row = _state["items_df"].iloc[item_idx]
    return RecommendedItem(
        item_id=int(row["item_id"]),
        category=row["category"],
        price=float(row["price"]),
        score=round(float(score), 6),
    )


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "service": "product-recommendation-api",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    if "als_model" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return HealthResponse(
        status="ok",
        n_users=_state["metadata"]["n_users"],
        n_items=_state["metadata"]["n_items"],
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["meta"])
def model_info() -> ModelInfoResponse:
    m = _state["metadata"]
    return ModelInfoResponse(
        als_config=m["als_config"],
        warm_cf_metrics=m["warm_cf_metrics"],
        popularity_baseline_metrics=m["popularity_baseline_metrics"],
        random_baseline_metrics=m["random_baseline_metrics"],
        cold_start_metrics=m["cold_start_metrics"],
        n_cold_start_items=m["n_cold_start_items"],
    )


@app.get(
    "/recommend/{user_id}",
    response_model=RecommendationResponse,
    tags=["recommendations"],
)
def recommend(user_id: int, k: int = Query(default=10, ge=1, le=100)) -> RecommendationResponse:
    n_users = _state["metadata"]["n_users"]
    if user_id < 1 or user_id > n_users:
        raise HTTPException(
            status_code=404,
            detail=f"user_id {user_id} not found (valid range: 1-{n_users})",
        )

    user_idx = user_id - 1
    cold_mask = _state["cold_mask"]

    user_interactions = _state["interactions_df"][_state["interactions_df"]["user_id"] == user_id]
    interacted_item_idx = user_interactions["item_id"].values - 1

    als_scores = _state["als_model"].recommend_scores(user_idx)
    als_scores_warm = als_scores.copy()
    als_scores_warm[interacted_item_idx] = -np.inf
    als_scores_warm[cold_mask] = -np.inf  # ALS has no meaningful signal for cold items
    top_warm_idx = np.argsort(-als_scores_warm)[:k]
    warm_recommendations = [_item_row(idx, als_scores_warm[idx]) for idx in top_warm_idx]

    cold_item_idx = np.where(cold_mask)[0]
    if len(interacted_item_idx) > 0 and len(cold_item_idx) > 0:
        interaction_weights = user_interactions["interaction_count"].values.astype(float)
        content_scores = content_based_scores(
            interacted_item_idx, interaction_weights, _state["item_similarity"]
        )
        cold_scores = content_scores[cold_item_idx]
        top_cold_local_idx = np.argsort(-cold_scores)[:k]
        top_cold_idx = cold_item_idx[top_cold_local_idx]
        cold_recommendations = [_item_row(idx, content_scores[idx]) for idx in top_cold_idx]
    else:
        cold_recommendations = []

    return RecommendationResponse(
        user_id=user_id,
        recommendations=warm_recommendations,
        cold_start_recommendations=cold_recommendations,
    )


@app.get(
    "/similar-items/{item_id}",
    response_model=SimilarItemsResponse,
    tags=["recommendations"],
)
def similar_items(item_id: int, k: int = Query(default=10, ge=1, le=100)) -> SimilarItemsResponse:
    n_items = _state["metadata"]["n_items"]
    if item_id < 1 or item_id > n_items:
        raise HTTPException(
            status_code=404,
            detail=f"item_id {item_id} not found (valid range: 1-{n_items})",
        )

    item_idx = item_id - 1
    similarities = _state["item_similarity"][item_idx].copy()
    similarities[item_idx] = -np.inf  # exclude the item itself
    top_idx = np.argsort(-similarities)[:k]

    return SimilarItemsResponse(
        item_id=item_id,
        similar_items=[_item_row(idx, similarities[idx]) for idx in top_idx],
    )
