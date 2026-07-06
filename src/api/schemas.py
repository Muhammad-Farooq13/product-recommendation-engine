"""Pydantic response schemas for the recommendation API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RecommendedItem(BaseModel):
    item_id: int
    category: str
    price: float
    score: float


class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: list[RecommendedItem] = Field(
        ...,
        description="ALS-based recommendations from warm (previously interacted-with) items",
    )
    cold_start_recommendations: list[RecommendedItem] = Field(
        ...,
        description=(
            "Content-based recommendations for cold-start items (new products with no "
            "interaction history yet). Returned separately rather than merged into a single "
            "ranked list, since ALS and content-based scores are on different, incomparable scales."
        ),
    )


class SimilarItemsResponse(BaseModel):
    item_id: int
    similar_items: list[RecommendedItem]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    n_users: int
    n_items: int


class ModelInfoResponse(BaseModel):
    als_config: dict
    warm_cf_metrics: dict
    popularity_baseline_metrics: dict
    random_baseline_metrics: dict
    cold_start_metrics: dict
    n_cold_start_items: int
