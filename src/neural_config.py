from pathlib import Path


# Kaggle-style convention:
# Keep neural scripts simple and explicit. Prefer basic functions and loops,
# pandas DataFrames, argparse, and class-based nn.Module definitions over
# modern abstraction-heavy patterns. Put shared result-affecting settings here.
ROOT_DIR = Path(__file__).resolve().parent.parent

TRAIN_SPLIT_PATH = ROOT_DIR / "data" / "splits" / "train.csv"
OOS_TRAIN_PATH = ROOT_DIR / "data" / "oos_train.csv"
VAL_SPLIT_PATH = ROOT_DIR / "data" / "splits" / "val.csv"
INTENT_MAP_PATH = ROOT_DIR / "client" / "intent_to_queue.csv"

DERIVED_TRAIN_PATH = ROOT_DIR / "data" / "neural" / "train.csv"
LABEL_MAP_PATH = ROOT_DIR / "data" / "neural" / "label_mapping.json"
DATA_AUDIT_PATH = ROOT_DIR / "data" / "neural" / "dataset_audit.json"

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

SEED = 42
MAX_LENGTH = 64
VOCAB_SIZE = 30000
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 3
MAX_EPOCHS = 20
DROPOUT = 0.2
OPTIMIZER = "Adam"
LOSS_FUNCTION = "CrossEntropyLoss"

# Phase 3 independent operating points. Thresholds are selected from validation
# data only and updated separately for each architecture.
MEAN_EMBEDDING_THRESHOLD = 0.80
BILSTM_THRESHOLD = 0.90

THRESHOLD_CANDIDATES = [
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
]
