from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

@dataclass
class PopularityModel:
    item_scores: pd.Series  # index=item_id, value=score

    def recommend(self, user_seen: set[int], k: int = 10) -> list[int]:
        candidates = self.item_scores.index.tolist()
        recs = [i for i in candidates if i not in user_seen]
        return recs[:k]

@dataclass
class SVDModel:
    user_index: dict[int, int]
    item_index: dict[int, int]
    index_item: dict[int, int]
    user_factors: np.ndarray  # shape (n_users, d)
    item_factors: np.ndarray  # shape (n_items, d)
    item_norm: np.ndarray     # L2 norms for cosine similarity

    def recommend(self, user_id: int, user_seen: set[int], k: int = 10) -> list[int]:
        if user_id not in self.user_index:
            return []  # unknown user

        u = self.user_factors[self.user_index[user_id]]  # (d,)
        scores = self.item_factors @ u  # (n_items,)
        # rank items by score descending
        ranked_idx = np.argsort(-scores)

        recs = []
        for idx in ranked_idx:
            item_id = self.index_item[idx]
            if item_id in user_seen:
                continue
            recs.append(item_id)
            if len(recs) >= k:
                break
        return recs

    def similar_items(self, item_id: int, k: int = 10) -> list[int]:
        if item_id not in self.item_index:
            return []
        idx = self.item_index[item_id]
        v = self.item_factors[idx]
        # cosine similarity
        sims = (self.item_factors @ v) / (self.item_norm * (np.linalg.norm(v) + 1e-12) + 1e-12)
        ranked = np.argsort(-sims)
        out = []
        for j in ranked:
            cand = self.index_item[j]
            if cand == item_id:
                continue
            out.append(cand)
            if len(out) >= k:
                break
        return out

def build_interaction_matrix(train: pd.DataFrame):
    users = sorted(train["user_id"].unique())
    items = sorted(train["item_id"].unique())
    user_index = {u: i for i, u in enumerate(users)}
    item_index = {it: j for j, it in enumerate(items)}
    index_item = {j: it for it, j in item_index.items()}

    rows = train["user_id"].map(user_index).to_numpy()
    cols = train["item_id"].map(item_index).to_numpy()
    vals = train["rating"].to_numpy().astype(float)

    mat = csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)))
    return mat, user_index, item_index, index_item

def train_popularity(train: pd.DataFrame) -> PopularityModel:
    # simple popularity: mean rating * log(1 + count)
    grp = train.groupby("item_id")["rating"]
    mean_rating = grp.mean()
    count = grp.size()
    score = mean_rating * np.log1p(count)
    score = score.sort_values(ascending=False)
    return PopularityModel(item_scores=score)

def train_svd(train: pd.DataFrame, n_components: int = 50, seed: int = 42) -> SVDModel:
    mat, user_index, item_index, index_item = build_interaction_matrix(train)

    # TruncatedSVD on user-item matrix (ratings)
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    user_factors = svd.fit_transform(mat)  # (n_users, d)
    item_factors = svd.components_.T        # (n_items, d)

    # normalize helps cosine similarity (optional but useful)
    item_factors = normalize(item_factors)
    user_factors = normalize(user_factors)

    item_norm = np.linalg.norm(item_factors, axis=1) + 1e-12

    return SVDModel(
        user_index=user_index,
        item_index=item_index,
        index_item=index_item,
        user_factors=user_factors,
        item_factors=item_factors,
        item_norm=item_norm,
    )
