from fastapi.testclient import TestClient
from app.main import app
from src.train import train_all

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_recommend_endpoint():
    train_all(k_eval=5)
    r = client.get("/recommend/1?model=svd&k=5")
    assert r.status_code == 200
    body = r.json()
    assert body["k"] == 5
    assert len(body["recommendations"]) <= 5

def test_similar_items_endpoint():
    train_all(k_eval=5)
    r = client.get("/similar_items/50?k=5")
    assert r.status_code == 200
    body = r.json()
    assert body["k"] == 5
    assert len(body["similar_items"]) <= 5
