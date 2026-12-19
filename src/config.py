from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
DB_PATH = Path(os.getenv("GRIDSHIELD_DB") or DATA_DIR / "app.db")
DATASET_PATH = DATA_DIR / "smart_grid_commands.csv"
PAPER_BENCHMARK_PATH = DATA_DIR / "paper_aligned_benchmark.csv"
CHALLENGE_DATASET_PATH = DATA_DIR / "unseen_challenge_commands.csv"
ERROR_ANALYSIS_HOLDOUT_PATH = DATA_DIR / "final_holdout_commands.csv"
SECONDARY_VALIDATION_PATH = DATA_DIR / "final_test_b_commands.csv"
FINAL_HOLDOUT_PATH = DATA_DIR / "final_frozen_test_commands.csv"
INTENT_MODEL_PATH = MODEL_DIR / "intent_classifier.npz"
MINILM_MODEL_NAME = os.getenv(
    "MINILM_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2",
)

MINILM_REVISION = os.getenv("MINILM_REVISION", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41") or None

for path in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    path.mkdir(parents=True, exist_ok=True)
