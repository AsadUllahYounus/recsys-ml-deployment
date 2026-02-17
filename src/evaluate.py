import numpy as np
import pandas as pd
from src.utils import precision_recall_at_k

def evaluate_model(recommender, train: pd.DataFrame, test: pd.DataFrame, k: int = 10) -> dict:
    # Build "seen items" from train
    user_seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
    # Relevant items from test
    user_relevant = test.groupby("user_id")["item_id"].apply(set).to_dict()

    precisions = []
    recalls = []

    users = sorted(user_relevant.keys())
    for u in users:
        seen = user_seen.get(u, set())
        relevant = user_relevant[u]

        # recommender interface: recommend(user_id, seen, k) OR recommend(seen,k)
        try:
            recs = recommender.recommend(u, seen, k=k)
        except TypeError:
            recs = recommender.recommend(seen, k=k)

        p, r = precision_recall_at_k(recs, relevant, k)
        precisions.append(p)
        recalls.append(r)

    return {
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        "n_users_evaluated": int(len(users)),
    }
