from fastapi import FastAPI, Query, HTTPException
import joblib
import pandas as pd
from pathlib import Path

from app.schemas import RecommendResponse, RecommendationItem, SimilarItemsResponse

MODEL_DIR = Path("models")

app = FastAPI(title="Recommendation System API (MovieLens 100K)", version="1.0.0")

def load_artifacts():
    pop_path = MODEL_DIR / "popularity.joblib"
    svd_path = MODEL_DIR / "svd.joblib"
    items_path = MODEL_DIR / "items.joblib"
    inter_path = MODEL_DIR / "train_interactions.joblib"

    if not (pop_path.exists() and svd_path.exists() and items_path.exists() and inter_path.exists()):
        raise FileNotFoundError("Artifacts not found. Train first: python -m src.train")

    pop = joblib.load(pop_path)
    svd = joblib.load(svd_path)
    items = joblib.load(items_path)
    inter = joblib.load(inter_path)

    # map for titles
    id_to_title = dict(zip(items["item_id"].astype(int), items["title"].astype(str)))

    # seen items per user
    user_seen = inter.groupby("user_id")["item_id"].apply(set).to_dict()

    return pop, svd, id_to_title, user_seen

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(
    user_id: int,
    model: str = Query(default="svd", pattern="^(svd|popularity)$"),
    k: int = Query(default=10, ge=1, le=50),
):
    try:
        pop, svd, id_to_title, user_seen = load_artifacts()
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))

    seen = user_seen.get(user_id, set())

    if model == "popularity":
        rec_ids = pop.recommend(seen, k=k)
    else:
        rec_ids = svd.recommend(user_id, seen, k=k)
        # fallback if unknown user
        if not rec_ids:
            rec_ids = pop.recommend(seen, k=k)
            model = "popularity"

    recs = [
        RecommendationItem(item_id=int(i), title=id_to_title.get(int(i), "Unknown title"))
        for i in rec_ids
    ]

    return RecommendResponse(user_id=user_id, model=model, k=k, recommendations=recs)

@app.get("/similar_items/{item_id}", response_model=SimilarItemsResponse)
def similar_items(item_id: int, k: int = Query(default=10, ge=1, le=50)):
    try:
        _, svd, id_to_title, _ = load_artifacts()
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))

    sim_ids = svd.similar_items(item_id, k=k)
    sims = [
        RecommendationItem(item_id=int(i), title=id_to_title.get(int(i), "Unknown title"))
        for i in sim_ids
    ]
    return SimilarItemsResponse(item_id=item_id, k=k, similar_items=sims)
