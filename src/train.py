from pathlib import Path
import json
import joblib

from src.data import load_dataset
from src.utils import train_test_split_by_user
from src.recommenders import train_popularity, train_svd
from src.evaluate import evaluate_model

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

def train_all(k_eval: int = 10) -> dict:
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    ds = load_dataset()
    ratings = ds.ratings

    train, test = train_test_split_by_user(ratings, test_ratio=0.2, seed=42)

    pop = train_popularity(train)
    svd = train_svd(train, n_components=50, seed=42)

    pop_metrics = evaluate_model(pop, train, test, k=k_eval)
    svd_metrics = evaluate_model(svd, train, test, k=k_eval)

    # Save models
    joblib.dump(pop, MODEL_DIR / "popularity.joblib")
    joblib.dump(svd, MODEL_DIR / "svd.joblib")
    # Save item lookup (id -> title)
    joblib.dump(ds.items, MODEL_DIR / "items.joblib")
    # Save train interactions for "seen items" during serving
    joblib.dump(train[["user_id", "item_id"]], MODEL_DIR / "train_interactions.joblib")

    report = {
        "popularity": pop_metrics,
        "svd": svd_metrics,
        "k_eval": k_eval,
        "n_ratings": int(len(ratings)),
        "n_users": int(ratings["user_id"].nunique()),
        "n_items": int(ratings["item_id"].nunique()),
    }

    with open(REPORT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report

if __name__ == "__main__":
    r = train_all()
    print(json.dumps(r, indent=2))
