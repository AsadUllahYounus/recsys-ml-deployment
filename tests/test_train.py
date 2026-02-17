from pathlib import Path
from src.train import train_all

def test_training_creates_artifacts():
    report = train_all(k_eval=5)
    assert "svd" in report
    assert Path("models/svd.joblib").exists()
    assert Path("models/popularity.joblib").exists()
    assert Path("models/items.joblib").exists()
    assert Path("models/train_interactions.joblib").exists()
    assert Path("reports/metrics.json").exists()
