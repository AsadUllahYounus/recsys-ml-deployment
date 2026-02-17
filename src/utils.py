import numpy as np
import pandas as pd

def train_test_split_by_user(ratings: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42):
    """
    Splits ratings per user so every user has train and test interactions.
    """
    rng = np.random.default_rng(seed)
    train_rows = []
    test_rows = []

    for user_id, grp in ratings.groupby("user_id"):
        grp = grp.sample(frac=1.0, random_state=seed)  # shuffle
        n_test = max(1, int(len(grp) * test_ratio))
        test = grp.iloc[:n_test]
        train = grp.iloc[n_test:]
        # if train becomes empty (rare), move one back
        if len(train) == 0:
            train = test.iloc[:1]
            test = test.iloc[1:]
        train_rows.append(train)
        test_rows.append(test)

    return pd.concat(train_rows, ignore_index=True), pd.concat(test_rows, ignore_index=True)

def precision_recall_at_k(recommended: list[int], relevant: set[int], k: int):
    rec_k = recommended[:k]
    if k == 0:
        return 0.0, 0.0
    hits = sum(1 for i in rec_k if i in relevant)
    precision = hits / k
    recall = hits / max(1, len(relevant))
    return precision, recall
