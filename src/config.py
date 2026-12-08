from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Input paths
RULES_PATH = ROOT_DIR / "client" / "keyword_rules.csv"
VAL_SPLIT_PATH = ROOT_DIR / "data" / "splits" / "val.csv"

# Output paths
VAL_PRED_PATH = ROOT_DIR / "results" / "val" / "keyword.csv"
VAL_SCORE_PATH = ROOT_DIR / "results" / "val" / "keyword.json"

# Routing labels aligned with client/accept.py
ALLOWED_QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
FALLBACK_QUEUE = "HUMAN"