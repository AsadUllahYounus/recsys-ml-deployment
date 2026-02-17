from dataclasses import dataclass
from pathlib import Path
import zipfile
import urllib.request
import pandas as pd

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "ml-100k"

@dataclass
class RecDataset:
    ratings: pd.DataFrame   # columns: user_id, item_id, rating, timestamp
    items: pd.DataFrame     # columns: item_id, title, ...

def download_movielens_100k() -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / "ml-100k.zip"

    if not zip_path.exists():
        print(f"Downloading {MOVIELENS_URL} ...")
        urllib.request.urlretrieve(MOVIELENS_URL, zip_path)

    if not RAW_DIR.exists():
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)

    return RAW_DIR

def load_dataset() -> RecDataset:
    root = download_movielens_100k()

    # Ratings file: user item rating timestamp separated by tabs
    ratings_path = root / "u.data"
    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        encoding="latin-1"
    )

    # Items file: item_id | title | release_date | ...
    items_path = root / "u.item"
    items = pd.read_csv(
        items_path,
        sep="|",
        header=None,
        encoding="latin-1"
    )
    items = items[[0, 1]].rename(columns={0: "item_id", 1: "title"})

    return RecDataset(ratings=ratings, items=items)
