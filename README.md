# Recommendation System — End-to-End ML Deployment (MovieLens 100K)

An end-to-end recommendation system project: data download, training two recommenders, ranking evaluation, saved artifacts, and FastAPI deployment.

## Highlights
- Free dataset: MovieLens 100K
- Two models:
  - Popularity baseline
  - Collaborative filtering (TruncatedSVD matrix factorization)
- Ranking evaluation: Precision@K / Recall@K
- FastAPI endpoints:
  - `GET /recommend/{user_id}?model=svd|popularity&k=10`
  - `GET /similar_items/{item_id}?k=10`
  - `GET /health`
- Tests + GitHub Actions CI

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.train
uvicorn app.main:app --reload
pytest -q
