from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Fixed seed for reproducibility
RANDOM_SEED = 42

# Input paths
TRAIN_SPLIT_PATH = ROOT_DIR / "data" / "splits" / "train.csv"
OOS_TRAIN_PATH = ROOT_DIR / "data" / "oos_train.csv"
VAL_SPLIT_PATH = ROOT_DIR / "data" / "splits" / "val.csv"
FIELD_A_PATH = ROOT_DIR / "data" / "field_a.csv"
FIELD_B_PATH = ROOT_DIR / "data" / "field_b.csv"
RULES_PATH = ROOT_DIR / "client" / "keyword_rules.csv"
INTENT_MAP_PATH = ROOT_DIR / "client" / "intent_to_queue.csv"

# Model artifacts (per models/README.md: .joblib < 50 MiB)
MODELS_DIR = ROOT_DIR / "models"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_v1.joblib"
BASELINE_V2_MODEL_PATH = MODELS_DIR / "baseline_v2.joblib"

# Results paths (per results/README.md naming rules)
RESULTS_DIR = ROOT_DIR / "results"
VAL_DIR = RESULTS_DIR / "val"
FIELD_DIR = RESULTS_DIR / "field"

VAL_PRED_PATH = VAL_DIR / "keyword.csv"
VAL_SCORE_PATH = VAL_DIR / "keyword.json"

BASELINE_PROBS_PATH = VAL_DIR / "baseline_probs.csv"
BASELINE_SWEEP_PATH = VAL_DIR / "baseline_sweep.csv"
BASELINE_PRED_PATH = VAL_DIR / "baseline.csv"
BASELINE_SCORE_PATH = VAL_DIR / "baseline.json"

BASELINE_V2_PROBS_PATH = VAL_DIR / "baseline_v2_probs.csv"
BASELINE_V2_SWEEP_PATH = VAL_DIR / "baseline_v2_sweep.csv"
BASELINE_V2_PRED_PATH = VAL_DIR / "baseline_v2.csv"
BASELINE_V2_SCORE_PATH = VAL_DIR / "baseline_v2.json"

# pm_review.py looks for 'tradeoff' in results/ (e.g. results/baseline_tradeoff.png)
TRADEOFF_CHART_PATH = RESULTS_DIR / "baseline_tradeoff.png"
BASELINE_V2_TRADEOFF_CHART_PATH = RESULTS_DIR / "baseline_v2_tradeoff.png"

# Error sheet path (exact header: id,text,gold_queue,predicted_queue,confidence,cause_tag,note,reviewer)
ERROR_SHEET_PATH = ROOT_DIR / "docs" / "ERROR_SHEET_baseline.csv"
ERROR_TOP_K = 30

# Queues & fallback
ALLOWED_QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
FALLBACK_QUEUE = "HUMAN"
OOS_LABEL = "OUT_OF_SCOPE"

# Cost model constants (matching client/accept.py)
COST_MISROUTE = 40
COST_HUMAN = 12
COST_FRAUD_MISSED = 2000

# Frozen-test client acceptance limits (scaled as validation guide)
MAX_FRAUD_MISSED_RATE = 4.0 / 240.0
MAX_OOS_AUTO_RATE = 30.0 / 300.0
MAX_MISROUTE_AMONG_AUTO = 0.03
MIN_AUTO_SHARE = 0.70
MAX_COST_PER_1000 = 12000.0

# 2017 Kaggle style TF-IDF + Logistic Regression parameters
TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
    "strip_accents": "unicode",
    "token_pattern": r"\w{1,}",
}

LOGREG_PARAMS = {
    "C": 3.0,
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": RANDOM_SEED,
}

# Candidate confidence thresholds to sweep on validation
THRESHOLD_GRID = [round(0.40 + 0.02 * i, 2) for i in range(16)]  # 0.40 to 0.70

# Selected operating point (baseline_v1 reference per DEC-006; baseline_v2 per DG-002 / DEC-007)
SELECTED_THRESHOLD = 0.44
SELECTED_FRAUD_THRESHOLD = 0.42
BASELINE_V2_THRESHOLD = 0.54
BASELINE_V2_FRAUD_THRESHOLD = 0.42
