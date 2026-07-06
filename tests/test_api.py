from pathlib import Path

import pytest
from fastapi.testclient import TestClient

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "models" / "als_model.npz"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="Model not trained yet -- run `make pipeline` first.",
)


@pytest.fixture(scope="module")
def client():
    from src.api.main import app

    with TestClient(app) as c:
        yield c


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "product-recommendation-api"


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["n_users"] > 0
    assert body["n_items"] > 0


def test_model_info_endpoint(client):
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert "warm_cf_metrics" in body
    assert "popularity_baseline_metrics" in body
    assert "cold_start_metrics" in body


def test_recommend_valid_user(client):
    response = client.get("/recommend/1?k=5")
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == 1
    assert len(body["recommendations"]) <= 5
    assert len(body["cold_start_recommendations"]) <= 5


def test_recommend_respects_k_parameter(client):
    response = client.get("/recommend/1?k=3")
    assert response.status_code == 200
    body = response.json()
    assert len(body["recommendations"]) <= 3


def test_recommend_excludes_items_already_interacted_with(client):
    import pandas as pd

    interactions = pd.read_csv("data/raw/interactions.csv")
    user_1_items = set(interactions[interactions["user_id"] == 1]["item_id"])

    response = client.get("/recommend/1?k=50")
    body = response.json()
    recommended_ids = {r["item_id"] for r in body["recommendations"]}

    assert recommended_ids.isdisjoint(user_1_items)


def test_recommend_invalid_user_returns_404(client):
    response = client.get("/recommend/999999")
    assert response.status_code == 404


def test_recommend_invalid_user_zero_returns_404(client):
    response = client.get("/recommend/0")
    assert response.status_code == 404


def test_similar_items_valid(client):
    response = client.get("/similar-items/1?k=5")
    assert response.status_code == 200
    body = response.json()
    assert body["item_id"] == 1
    assert len(body["similar_items"]) <= 5


def test_similar_items_excludes_self(client):
    response = client.get("/similar-items/1?k=50")
    body = response.json()
    similar_ids = {s["item_id"] for s in body["similar_items"]}
    assert 1 not in similar_ids


def test_similar_items_favors_same_category(client):
    """Regression test (API-level) for the content-similarity bug: similar
    items returned for a given item should mostly share its category."""
    import pandas as pd

    items = pd.read_csv("data/raw/items.csv")
    target_category = items[items["item_id"] == 1]["category"].iloc[0]

    response = client.get("/similar-items/1?k=10")
    body = response.json()
    same_category_count = sum(1 for s in body["similar_items"] if s["category"] == target_category)

    assert same_category_count >= 5  # majority should share category


def test_similar_items_invalid_item_returns_404(client):
    response = client.get("/similar-items/999999")
    assert response.status_code == 404
