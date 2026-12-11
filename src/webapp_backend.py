"""Backend inference, threshold simulation, and evaluation loaders for the Streamlit web app.

Keeps all model loading, routing logic, cost computation, and artifact parsing
independent of Streamlit UI code so every function is directly unit-testable.
Strictly excludes data/frozen_test.csv from all exploratory workflows.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    ALLOWED_QUEUES,
    BASELINE_MODEL_PATH,
    BASELINE_PROBS_PATH,
    BASELINE_SWEEP_PATH,
    BASELINE_V2_FRAUD_THRESHOLD,
    BASELINE_V2_MODEL_PATH,
    BASELINE_V2_PROBS_PATH,
    BASELINE_V2_SWEEP_PATH,
    BASELINE_V2_THRESHOLD,
    COST_FRAUD_MISSED,
    COST_HUMAN,
    COST_MISROUTE,
    ERROR_SHEET_PATH as BASELINE_ERROR_SHEET_PATH,
    MAX_COST_PER_1000,
    MAX_FRAUD_MISSED_RATE,
    MAX_MISROUTE_AMONG_AUTO,
    MAX_OOS_AUTO_RATE,
    MIN_AUTO_SHARE,
    OOS_LABEL,
    RULES_PATH,
    SELECTED_FRAUD_THRESHOLD,
    SELECTED_THRESHOLD,
    VAL_SPLIT_PATH,
)
from keyword_router import load_rules, prepare_text  # noqa: E402
from neural import (  # noqa: E402
    HUMAN,
    OUT_OF_SCOPE,
    UNK,
    BiLSTMClassifier,
    MeanEmbeddingNet,
    aggregate_queue_probabilities,
    encode_text,
    route_from_probabilities,
    tokenize,
)
from neural_config import (  # noqa: E402
    BILSTM_THRESHOLD,
    EMBEDDING_DIM,
    HIDDEN_DIM,
    MAX_LENGTH,
    MEAN_EMBEDDING_THRESHOLD,
    MODELS_DIR,
    RESULTS_DIR,
)
from baseline import clean_text  # noqa: E402

MEAN_EMBEDDING_MODEL_PATH = MODELS_DIR / "neural_mean_embedding_v1.pt"
BILSTM_MODEL_PATH = MODELS_DIR / "neural_bilstm_v1.pt"
OOS_INTENT = "out_of_scope"

ALL_QUEUES_WITH_OOS = list(ALLOWED_QUEUES) + [OUT_OF_SCOPE]

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "mean_embedding": {
        "label": "Mean Embedding v1",
        "short_label": "Mean Embedding",
        "default_threshold": float(MEAN_EMBEDDING_THRESHOLD),
        "default_fraud_threshold": None,
        "supports_threshold": True,
        "supports_fraud_threshold": False,
        "checkpoint": MEAN_EMBEDDING_MODEL_PATH,
    },
    "tfidf_lr_v2": {
        "label": "TF-IDF + LR v2 (DG-002 OOS)",
        "short_label": "TF-IDF + LR v2",
        "default_threshold": float(BASELINE_V2_THRESHOLD),
        "default_fraud_threshold": float(BASELINE_V2_FRAUD_THRESHOLD),
        "supports_threshold": True,
        "supports_fraud_threshold": True,
        "checkpoint": BASELINE_V2_MODEL_PATH,
    },
    "tfidf_lr": {
        "label": "TF-IDF + LR v1",
        "short_label": "TF-IDF + LR v1",
        "default_threshold": float(SELECTED_THRESHOLD),
        "default_fraud_threshold": float(SELECTED_FRAUD_THRESHOLD),
        "supports_threshold": True,
        "supports_fraud_threshold": True,
        "checkpoint": BASELINE_MODEL_PATH,
    },
    "bilstm": {
        "label": "BiLSTM v1",
        "short_label": "BiLSTM",
        "default_threshold": float(BILSTM_THRESHOLD),
        "default_fraud_threshold": None,
        "supports_threshold": True,
        "supports_fraud_threshold": False,
        "checkpoint": BILSTM_MODEL_PATH,
    },
    "keyword": {
        "label": "Keyword Regex Router",
        "short_label": "Keyword Router",
        "default_threshold": 1.0,
        "default_fraud_threshold": None,
        "supports_threshold": False,
        "supports_fraud_threshold": False,
        "checkpoint": RULES_PATH,
    },
}

SAMPLE_MESSAGES: dict[str, str] = {
    "Fraud Alert": "Someone made an unauthorised Rs 4,500 payment after my card was stolen at the station.",
    "Double Charge": "I think I was charged twice for a transfer yesterday and the extra amount is still missing.",
    "Card Delivery": "My new debit card arrived today but the app will not let me activate it.",
    "ATM Cash": "The ATM gave me Rs 2,000 less than I requested and the receipt is wrong.",
    "Hinglish UPI": "Mere account se ek UPI payment gaya hai jo maine approve nahi kiya.",
    "OOS Query": "Can you suggest a good place for dinner near the office tonight?",
    "Empty / OOV": "asdf qwer blorp zzz",
}

CONTRIBUTORS: list[dict[str, str]] = [
    {
        "name": "Aayush",
        "handle": "@hashincludeaayush",
        "url": "https://github.com/hashincludeaayush",
        "role": "Product & Field Owner",
        "initials": "AA",
        "color": "#6366F1",
    },
    {
        "name": "Malav",
        "handle": "@MalavIITGN",
        "url": "https://github.com/MalavIITGN",
        "role": "Neural Model Owner",
        "initials": "MA",
        "color": "#8B5CF6",
    },
    {
        "name": "Harsh",
        "handle": "@harshavardhanraj197-tech",
        "url": "https://github.com/harshavardhanraj197-tech",
        "role": "Data & Evaluation Owner",
        "initials": "HA",
        "color": "#0EA5E9",
    },
    {
        "name": "Nisha",
        "handle": "@Nisha-Kherala",
        "url": "https://github.com/Nisha-Kherala",
        "role": "Baseline & Op-Point Owner",
        "initials": "NI",
        "color": "#10B981",
    },
]

GITHUB_REPO_URL = "https://github.com/hashincludeaayush/Project-Inbox-Triage-IITGN"
GITHUB_REPO_LABEL = "hashincludeaayush/Project-Inbox-Triage-IITGN"


def load_neural_bundle(architecture: str) -> dict[str, Any]:
    """Load a saved PyTorch checkpoint (mean_embedding or bilstm) for CPU inference."""
    if architecture == "mean_embedding":
        model_path = MEAN_EMBEDDING_MODEL_PATH
    elif architecture == "bilstm":
        model_path = BILSTM_MODEL_PATH
    else:
        raise ValueError(f"Unsupported neural architecture: {architecture}")

    if not model_path.is_file():
        raise FileNotFoundError(f"Saved neural checkpoint not found: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocab"]
    label_to_index = checkpoint["label_to_index"]
    intent_to_queue = checkpoint["intent_to_queue"]
    settings = checkpoint.get("settings", {})

    max_length = int(settings.get("max_length", MAX_LENGTH))
    embedding_dim = int(settings.get("embedding_dim", EMBEDDING_DIM))
    hidden_dim = int(settings.get("hidden_dim", HIDDEN_DIM))

    if architecture == "mean_embedding":
        model = MeanEmbeddingNet(len(vocab), len(label_to_index), embedding_dim)
    else:
        model = BiLSTMClassifier(len(vocab), len(label_to_index), embedding_dim, hidden_dim)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    index_to_label = {idx: label for label, idx in label_to_index.items()}
    return {
        "architecture": architecture,
        "model": model,
        "vocab": vocab,
        "label_to_index": label_to_index,
        "index_to_label": index_to_label,
        "intent_to_queue": intent_to_queue,
        "max_length": max_length,
        "default_threshold": float(
            MEAN_EMBEDDING_THRESHOLD if architecture == "mean_embedding" else BILSTM_THRESHOLD
        ),
    }


def load_baseline_bundle(model_path: Path = BASELINE_MODEL_PATH) -> dict[str, Any]:
    """Load a saved TF-IDF + Logistic Regression joblib bundle (v1 or v2)."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved baseline bundle not found: {model_path}")
    bundle = joblib.load(model_path)
    return {
        "vectorizer": bundle["vectorizer"],
        "classifier": bundle["classifier"],
        "intent_to_queue": bundle["intent_to_queue"],
        "queues": list(bundle.get("queues", ALLOWED_QUEUES)),
        "default_threshold": float(bundle.get("threshold", SELECTED_THRESHOLD)),
        "default_fraud_threshold": float(bundle.get("fraud_threshold", SELECTED_FRAUD_THRESHOLD)),
        "oos_intent": bundle.get("oos_intent"),
    }


def load_keyword_bundle() -> list[tuple[str, Any]]:
    """Load compiled ordered regex rules from client/keyword_rules.csv."""
    return load_rules(RULES_PATH)


def load_all_models() -> dict[str, Any]:
    """Load all routing systems present on disk into a single dictionary."""
    models: dict[str, Any] = {
        "mean_embedding": load_neural_bundle("mean_embedding"),
        "tfidf_lr": load_baseline_bundle(BASELINE_MODEL_PATH),
        "bilstm": load_neural_bundle("bilstm"),
        "keyword": load_keyword_bundle(),
    }
    if BASELINE_V2_MODEL_PATH.is_file():
        models["tfidf_lr_v2"] = load_baseline_bundle(BASELINE_V2_MODEL_PATH)
    return models


def _top_intents_from_probs(
    probs: np.ndarray | list[float],
    index_to_label: dict[int, str],
    intent_to_queue: dict[str, str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    arr = np.asarray(probs, dtype=float)
    top_indices = np.argsort(arr)[::-1][:top_k]
    rows: list[dict[str, Any]] = []
    for idx in top_indices:
        intent = index_to_label[int(idx)]
        queue = (
            OUT_OF_SCOPE
            if intent in (OUT_OF_SCOPE, OOS_INTENT)
            else intent_to_queue.get(intent, HUMAN)
        )
        rows.append(
            {
                "intent": intent,
                "queue": queue,
                "probability": float(arr[int(idx)]),
            }
        )
    return rows


def predict_neural_detailed(
    message: str,
    bundle: dict[str, Any],
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run neural inference and return queue, confidence, guardrail reason, and breakdowns."""
    used_threshold = bundle["default_threshold"] if threshold is None else float(threshold)
    empty_probs = {q: 0.0 for q in ALL_QUEUES_WITH_OOS}

    if message is None or not str(message).strip():
        return {
            "queue": HUMAN,
            "confidence": 0.0,
            "reason": "empty_input",
            "reason_label": "Empty or whitespace-only input handed to HUMAN",
            "queue_probabilities": empty_probs,
            "top_intents": [],
            "matched_rule": None,
            "threshold_used": used_threshold,
        }

    vocab = bundle["vocab"]
    tokens = tokenize(message)
    unk_idx = vocab[UNK]
    has_known = any(tok in vocab and vocab[tok] != unk_idx for tok in tokens)
    if not has_known:
        return {
            "queue": HUMAN,
            "confidence": 0.0,
            "reason": "all_unknown_tokens",
            "reason_label": "All tokens are out-of-vocabulary -> handed to HUMAN",
            "queue_probabilities": empty_probs,
            "top_intents": [],
            "matched_rule": None,
            "threshold_used": used_threshold,
        }

    encoded = torch.tensor(
        [encode_text(message, vocab, bundle["max_length"])],
        dtype=torch.long,
    )
    with torch.no_grad():
        probabilities = torch.softmax(bundle["model"](encoded), dim=1)[0]

    probs_list = probabilities.detach().cpu().tolist()
    label_to_index = bundle["label_to_index"]
    intent_to_queue = bundle["intent_to_queue"]

    queue_probs = aggregate_queue_probabilities(probs_list, label_to_index, intent_to_queue)
    full_probs = {q: float(queue_probs.get(q, 0.0)) for q in ALLOWED_QUEUES}
    oos_prob = (
        float(probs_list[label_to_index[OUT_OF_SCOPE]])
        if OUT_OF_SCOPE in label_to_index
        else 0.0
    )
    full_probs[OUT_OF_SCOPE] = oos_prob

    selected_queue, confidence = route_from_probabilities(
        probs_list,
        label_to_index,
        intent_to_queue,
        used_threshold,
    )
    top_bank_queue = max(ALLOWED_QUEUES, key=lambda q: full_probs[q])
    top_bank_prob = full_probs[top_bank_queue]

    if oos_prob >= top_bank_prob:
        reason = "oos_win"
        reason_label = (
            f"OUT_OF_SCOPE ({oos_prob:.1%}) >= top queue {top_bank_queue} ({top_bank_prob:.1%})"
        )
    elif selected_queue == HUMAN:
        reason = "below_threshold"
        reason_label = (
            f"Top queue {top_bank_queue} ({top_bank_prob:.1%}) < {used_threshold:.2f} threshold"
        )
    else:
        reason = "confident_route"
        reason_label = (
            f"Auto-routed to {selected_queue} ({confidence:.1%} >= {used_threshold:.2f})"
        )

    top_intents = _top_intents_from_probs(
        probs_list,
        bundle["index_to_label"],
        intent_to_queue,
        top_k=5,
    )
    return {
        "queue": selected_queue,
        "confidence": float(confidence),
        "reason": reason,
        "reason_label": reason_label,
        "queue_probabilities": full_probs,
        "top_intents": top_intents,
        "matched_rule": None,
        "threshold_used": used_threshold,
    }


def predict_baseline_detailed(
    message: str,
    bundle: dict[str, Any],
    threshold: float | None = None,
    fraud_threshold: float | None = None,
) -> dict[str, Any]:
    """Run TF-IDF + Logistic Regression inference with FRAUD threshold and optional OOS override."""
    used_threshold = bundle["default_threshold"] if threshold is None else float(threshold)
    used_fraud_threshold = (
        bundle["default_fraud_threshold"] if fraud_threshold is None else float(fraud_threshold)
    )
    empty_probs = {q: 0.0 for q in ALL_QUEUES_WITH_OOS}

    cleaned = clean_text("" if message is None else str(message))
    if not cleaned:
        return {
            "queue": HUMAN,
            "confidence": 0.0,
            "reason": "empty_input",
            "reason_label": "Empty or whitespace-only input handed to HUMAN",
            "queue_probabilities": empty_probs,
            "top_intents": [],
            "matched_rule": None,
            "threshold_used": used_threshold,
            "fraud_threshold_used": used_fraud_threshold,
        }

    vec = bundle["vectorizer"]
    clf = bundle["classifier"]
    intent_to_queue = bundle["intent_to_queue"]

    matrix = vec.transform([cleaned])
    if matrix.nnz == 0:
        return {
            "queue": HUMAN,
            "confidence": 0.0,
            "reason": "all_unknown_tokens",
            "reason_label": "No known n-grams in TF-IDF vocabulary -> handed to HUMAN",
            "queue_probabilities": empty_probs,
            "top_intents": [],
            "matched_rule": None,
            "threshold_used": used_threshold,
            "fraud_threshold_used": used_fraud_threshold,
        }

    raw_probs = clf.predict_proba(matrix)[0]
    queue_probs = {q: 0.0 for q in ALLOWED_QUEUES}
    oos_prob = 0.0
    classes = list(clf.classes_)
    for cls_idx, cls_name in enumerate(classes):
        if cls_name in (OOS_INTENT, OUT_OF_SCOPE):
            oos_prob += float(raw_probs[cls_idx])
            continue
        mapped_q = intent_to_queue.get(cls_name)
        if mapped_q in queue_probs:
            queue_probs[mapped_q] += float(raw_probs[cls_idx])

    full_probs = {q: float(queue_probs[q]) for q in ALLOWED_QUEUES}
    full_probs[OUT_OF_SCOPE] = float(oos_prob)

    top_queue = max(ALLOWED_QUEUES, key=lambda q: full_probs[q])
    top_prob = full_probs[top_queue]
    fraud_prob = full_probs["FRAUD"]

    if fraud_prob >= used_fraud_threshold:
        selected_queue = "FRAUD"
        confidence = fraud_prob
        reason = "fraud_early_trigger"
        reason_label = (
            f"FRAUD priority trigger ({fraud_prob:.1%} >= {used_fraud_threshold:.2f} fraud limit)"
        )
    elif oos_prob > top_prob:
        selected_queue = HUMAN
        confidence = oos_prob
        reason = "oos_win"
        reason_label = (
            f"OUT_OF_SCOPE ({oos_prob:.1%}) > top queue {top_queue} ({top_prob:.1%}) -> HUMAN"
        )
    elif top_prob >= used_threshold:
        selected_queue = top_queue
        confidence = top_prob
        reason = "confident_route"
        reason_label = (
            f"Auto-routed to {selected_queue} ({top_prob:.1%} >= {used_threshold:.2f})"
        )
    else:
        selected_queue = HUMAN
        confidence = top_prob
        reason = "below_threshold"
        reason_label = (
            f"Top queue {top_queue} ({top_prob:.1%}) < {used_threshold:.2f} threshold"
        )

    index_to_label = {idx: str(cls_name) for idx, cls_name in enumerate(classes)}
    top_intents = _top_intents_from_probs(raw_probs, index_to_label, intent_to_queue, top_k=5)

    return {
        "queue": selected_queue,
        "confidence": float(confidence),
        "reason": reason,
        "reason_label": reason_label,
        "queue_probabilities": full_probs,
        "top_intents": top_intents,
        "matched_rule": None,
        "threshold_used": used_threshold,
        "fraud_threshold_used": used_fraud_threshold,
    }


def predict_keyword_detailed(message: str, rules: list[tuple[str, Any]]) -> dict[str, Any]:
    """Evaluate ordered regex rules from client/keyword_rules.csv."""
    cleaned = prepare_text("" if message is None else str(message))
    probs = {q: 0.0 for q in ALL_QUEUES_WITH_OOS}

    if not cleaned:
        return {
            "queue": HUMAN,
            "confidence": 0.0,
            "reason": "empty_input",
            "reason_label": "Empty input handed to HUMAN",
            "queue_probabilities": probs,
            "top_intents": [],
            "matched_rule": None,
            "threshold_used": 1.0,
        }

    for queue, pattern in rules:
        match = pattern.search(cleaned)
        if match:
            probs[queue] = 1.0
            return {
                "queue": queue,
                "confidence": 1.0,
                "reason": "regex_match",
                "reason_label": f"Matched {queue} rule ({match.group(0)!r})",
                "queue_probabilities": probs,
                "top_intents": [],
                "matched_rule": {
                    "queue": queue,
                    "pattern": pattern.pattern,
                    "matched_text": match.group(0),
                },
                "threshold_used": 1.0,
            }

    return {
        "queue": HUMAN,
        "confidence": 0.0,
        "reason": "no_regex_match",
        "reason_label": "No client regex matched -> handed to HUMAN",
        "queue_probabilities": probs,
        "top_intents": [],
        "matched_rule": None,
        "threshold_used": 1.0,
    }


def predict_message_detailed(
    message: str,
    model_key: str,
    models: dict[str, Any],
    threshold: float | None = None,
    fraud_threshold: float | None = None,
) -> dict[str, Any]:
    """Unified prediction dispatcher across all routing systems."""
    if model_key in ("mean_embedding", "bilstm"):
        return predict_neural_detailed(message, models[model_key], threshold=threshold)
    if model_key in ("tfidf_lr", "tfidf_lr_v2"):
        return predict_baseline_detailed(
            message,
            models[model_key],
            threshold=threshold,
            fraud_threshold=fraud_threshold,
        )
    if model_key == "keyword":
        return predict_keyword_detailed(message, models["keyword"])
    raise ValueError(f"Unknown model key: {model_key}")


def predict_batch(
    df: pd.DataFrame,
    model_key: str,
    models: dict[str, Any],
    threshold: float | None = None,
    fraud_threshold: float | None = None,
) -> pd.DataFrame:
    """Score a DataFrame with columns ['id', 'text'] and return predictions DataFrame."""
    if "text" not in df.columns:
        raise ValueError("Input CSV must contain a 'text' column.")

    ids = df["id"].astype(str).tolist() if "id" in df.columns else [
        f"MSG-{i + 1:04d}" for i in range(len(df))
    ]
    rows = []
    for row_id, text in zip(ids, df["text"].fillna("").astype(str).tolist()):
        res = predict_message_detailed(
            text,
            model_key=model_key,
            models=models,
            threshold=threshold,
            fraud_threshold=fraud_threshold,
        )
        rows.append(
            {
                "id": row_id,
                "text": text,
                "queue": res["queue"],
                "confidence": round(float(res["confidence"]), 6),
                "reason": res["reason"],
            }
        )
    return pd.DataFrame(rows)


def compute_acceptance_verdicts(metrics: dict[str, Any]) -> dict[str, Any]:
    """Compute exact client/accept.py metrics, cost breakdown, and 5 acceptance verdicts."""
    n = int(metrics["n"])
    auto = int(metrics["auto"])
    mis = int(metrics["mis"])
    fraud = int(metrics["fraud"])
    fraud_missed = int(metrics["fraud_missed"])
    oos = int(metrics["oos"])
    oos_auto = int(metrics["oos_auto"])
    humans = int(metrics["humans"])

    auto_share = (auto / n) if n else 0.0
    mis_rate = (mis / auto) if auto else 0.0

    fraud_limit = math.floor(fraud * MAX_FRAUD_MISSED_RATE + 1e-9) if fraud else 0
    oos_limit = math.floor(oos * MAX_OOS_AUTO_RATE + 1e-9) if oos else 0

    cost_human_1k = (humans * COST_HUMAN / n * 1000.0) if n else 0.0
    cost_misroute_1k = (mis * COST_MISROUTE / n * 1000.0) if n else 0.0
    cost_fraud_1k = (fraud_missed * COST_FRAUD_MISSED / n * 1000.0) if n else 0.0
    total_cost_1k = cost_human_1k + cost_misroute_1k + cost_fraud_1k

    pass_fraud = None if fraud == 0 else (fraud_missed / fraud <= MAX_FRAUD_MISSED_RATE + 1e-12)
    pass_oos = None if oos == 0 else (oos_auto / oos <= MAX_OOS_AUTO_RATE + 1e-12)
    pass_mis = mis_rate <= MAX_MISROUTE_AMONG_AUTO + 1e-12
    pass_auto = auto_share >= MIN_AUTO_SHARE - 1e-12
    pass_cost = total_cost_1k < MAX_COST_PER_1000

    gates = [
        {
            "name": "Fraud Missed",
            "actual": f"{fraud_missed} / {fraud}",
            "limit": f"<= {fraud_limit} / {fraud}",
            "passed": pass_fraud,
        },
        {
            "name": "OOS Auto-Routed",
            "actual": f"{oos_auto} / {oos}",
            "limit": f"<= {oos_limit} / {oos}",
            "passed": pass_oos,
        },
        {
            "name": "Misroutes / Auto",
            "actual": f"{mis_rate:.2%}",
            "limit": f"<= {MAX_MISROUTE_AMONG_AUTO:.0%}",
            "passed": pass_mis,
        },
        {
            "name": "Coverage (Auto)",
            "actual": f"{auto_share:.1%}",
            "limit": f">= {MIN_AUTO_SHARE:.0%}",
            "passed": pass_auto,
        },
        {
            "name": "Cost / 1,000 Msgs",
            "actual": f"Rs {total_cost_1k:,.0f}",
            "limit": f"< Rs {MAX_COST_PER_1000:,.0f}",
            "passed": pass_cost,
        },
    ]

    return {
        "n": n,
        "auto": auto,
        "humans": humans,
        "mis": mis,
        "fraud": fraud,
        "fraud_missed": fraud_missed,
        "oos": oos,
        "oos_auto": oos_auto,
        "coverage_pct": auto_share * 100.0,
        "misroute_pct": mis_rate * 100.0,
        "cost_human_1k": round(cost_human_1k, 2),
        "cost_misroute_1k": round(cost_misroute_1k, 2),
        "cost_fraud_1k": round(cost_fraud_1k, 2),
        "total_cost_1k": round(total_cost_1k, 2),
        "gates": gates,
        "all_pass": all(g["passed"] for g in gates if g["passed"] is not None),
    }


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_validation_benchmark() -> pd.DataFrame:
    """Load official validation scorer metrics for all systems + All-Human fallback."""
    val_dir = RESULTS_DIR / "val"
    neural_json = val_dir / "neural.json"
    if not neural_json.is_file():
        neural_json = val_dir / "mean_embedding_predictions.json"

    entries: list[tuple[str, str, Path | None]] = [
        ("All-Human Fallback", "All -> HUMAN", None),
        ("Keyword Router", "Client rules", val_dir / "keyword.json"),
        ("TF-IDF + LR v1", "0.44; fraud 0.42", val_dir / "baseline.json"),
    ]
    if (val_dir / "baseline_v2.json").is_file():
        entries.append(("TF-IDF + LR v2", "0.54; fraud 0.42 + OOS", val_dir / "baseline_v2.json"))
    entries.extend(
        [
            ("Mean Embedding", "0.80", neural_json),
            ("BiLSTM", "0.90", val_dir / "bilstm_predictions.json"),
        ]
    )

    rows: list[dict[str, Any]] = []
    for name, op_point, path in entries:
        if path is None:
            raw = {
                "n": 2095,
                "auto": 0,
                "mis": 0,
                "fraud": 159,
                "fraud_missed": 0,
                "oos": 100,
                "oos_auto": 0,
                "humans": 2095,
            }
        else:
            raw = _read_json(path)
        verdict = compute_acceptance_verdicts(raw)
        rows.append(
            {
                "model": name,
                "operating_point": op_point,
                "n": verdict["n"],
                "auto": verdict["auto"],
                "humans": verdict["humans"],
                "coverage_pct": round(verdict["coverage_pct"], 2),
                "mis": verdict["mis"],
                "misroute_pct": round(verdict["misroute_pct"], 2),
                "fraud_missed": verdict["fraud_missed"],
                "fraud_total": verdict["fraud"],
                "oos_auto": verdict["oos_auto"],
                "oos_total": verdict["oos"],
                "cost_human_1k": verdict["cost_human_1k"],
                "cost_misroute_1k": verdict["cost_misroute_1k"],
                "cost_fraud_1k": verdict["cost_fraud_1k"],
                "cost_per_1000": verdict["total_cost_1k"],
                "terms_passed": sum(1 for g in verdict["gates"] if g["passed"]),
                "all_pass": verdict["all_pass"],
                "gates": verdict["gates"],
            }
        )
    return pd.DataFrame(rows)


def _fallback_from_sweep_csv(
    model_key: str,
    threshold: float,
    fraud_threshold: float | None = None,
) -> dict[str, Any]:
    """Fallback evaluator using precomputed threshold CSVs if probability files are absent."""
    if model_key in ("mean_embedding", "bilstm"):
        csv_path = RESULTS_DIR / "neural" / "phase3" / model_key / "threshold_results.csv"
        df = pd.read_csv(csv_path)
        idx = (df["threshold"] - float(threshold)).abs().idxmin()
        row = df.loc[idx]
        total = int(row["total_messages"])
        auto = int(row["auto_routed"])
        summary = compute_acceptance_verdicts(
            {
                "n": total,
                "auto": auto,
                "humans": int(row["human_routed"]),
                "mis": int(row["misroutes"]),
                "fraud": int(row["fraud_total"]),
                "fraud_missed": int(row["fraud_wrong_queue"]),
                "oos": int(row["oos_total"]),
                "oos_auto": int(row["oos_auto_routed"]),
            }
        )
        summary["threshold"] = float(row["threshold"])
        summary["fraud_threshold"] = fraud_threshold
        summary["confidences"] = np.array([], dtype=float)
        summary["predictions"] = np.array([], dtype=str)
        summary["gold"] = np.array([], dtype=str)
        return summary

    csv_path = BASELINE_V2_SWEEP_PATH if model_key == "tfidf_lr_v2" else BASELINE_SWEEP_PATH
    df = pd.read_csv(csv_path)
    idx = (df["threshold"] - float(threshold)).abs().idxmin()
    row = df.loc[idx]
    auto = int(row["auto"])
    humans = int(row["humans"])
    summary = compute_acceptance_verdicts(
        {
            "n": auto + humans,
            "auto": auto,
            "humans": humans,
            "mis": int(row["mis"]),
            "fraud": 159,
            "fraud_missed": int(row["fraud_missed"]),
            "oos": 100,
            "oos_auto": int(row["oos_auto"]),
        }
    )
    summary["threshold"] = float(row["threshold"])
    summary["fraud_threshold"] = float(row["fraud_threshold"])
    summary["confidences"] = np.array([], dtype=float)
    summary["predictions"] = np.array([], dtype=str)
    summary["gold"] = np.array([], dtype=str)
    return summary


def evaluate_val_probs_at_threshold(
    model_key: str,
    threshold: float,
    fraud_threshold: float | None = None,
) -> dict[str, Any]:
    """Simulate validation routing at any threshold using saved probabilities or sweep CSVs."""
    if not VAL_SPLIT_PATH.is_file():
        return _fallback_from_sweep_csv(model_key, threshold, fraud_threshold=fraud_threshold)

    if model_key in ("mean_embedding", "bilstm"):
        probs_path = RESULTS_DIR / "neural" / "phase3" / model_key / "validation_probabilities.csv"
        if not probs_path.is_file():
            return _fallback_from_sweep_csv(model_key, threshold, fraud_threshold=fraud_threshold)
        val_df = pd.read_csv(VAL_SPLIT_PATH, dtype=str, keep_default_na=False)
        gold = val_df.set_index("id")["queue"]
        prob_df = pd.read_csv(probs_path).set_index("id").loc[gold.index]
        q_probs = prob_df[ALLOWED_QUEUES].to_numpy(dtype=float)
        oos_probs = prob_df[OUT_OF_SCOPE].to_numpy(dtype=float)

        best_idx = np.argmax(q_probs, axis=1)
        top_q = np.array([ALLOWED_QUEUES[i] for i in best_idx])
        top_p = q_probs[np.arange(len(q_probs)), best_idx]

        auto_mask = (top_p > oos_probs) & (top_p >= threshold)
        pred = np.where(auto_mask, top_q, HUMAN)
        conf = np.where(oos_probs >= top_p, oos_probs, top_p)
    elif model_key in ("tfidf_lr", "tfidf_lr_v2"):
        probs_path = BASELINE_V2_PROBS_PATH if model_key == "tfidf_lr_v2" else BASELINE_PROBS_PATH
        if not probs_path.is_file():
            return _fallback_from_sweep_csv(model_key, threshold, fraud_threshold=fraud_threshold)
        val_df = pd.read_csv(VAL_SPLIT_PATH, dtype=str, keep_default_na=False)
        gold = val_df.set_index("id")["queue"]
        prob_df = pd.read_csv(probs_path).set_index("id").loc[gold.index]
        default_f = (
            float(BASELINE_V2_FRAUD_THRESHOLD)
            if model_key == "tfidf_lr_v2"
            else float(SELECTED_FRAUD_THRESHOLD)
        )
        f_th = default_f if fraud_threshold is None else float(fraud_threshold)

        top_q = prob_df["top_queue"].to_numpy(dtype=str)
        top_p = prob_df["top_prob"].to_numpy(dtype=float)
        fraud_p = prob_df["fraud_prob"].to_numpy(dtype=float)

        if model_key == "tfidf_lr_v2":
            # baseline_v2 includes an out_of_scope class: oos_prob = 1 - sum(7 banking queues)
            bank_sum = prob_df[ALLOWED_QUEUES].sum(axis=1).to_numpy(dtype=float)
            oos_p = np.clip(1.0 - bank_sum, 0.0, 1.0)
            pred = np.where(
                fraud_p >= f_th,
                "FRAUD",
                np.where(
                    oos_p > top_p,
                    HUMAN,
                    np.where(top_p >= threshold, top_q, HUMAN),
                ),
            )
            conf = np.where(fraud_p >= f_th, fraud_p, np.where(oos_p > top_p, oos_p, top_p))
        else:
            pred = np.where(
                fraud_p >= f_th,
                "FRAUD",
                np.where(top_p >= threshold, top_q, HUMAN),
            )
            conf = np.where(fraud_p >= f_th, fraud_p, top_p)
    else:
        raise ValueError(f"Threshold simulation is not supported for {model_key}")

    gold_arr = gold.to_numpy(dtype=str)
    is_auto = pred != HUMAN
    n_auto = int(is_auto.sum())
    n_human = int(len(gold_arr) - n_auto)
    n_mis = int((is_auto & (pred != gold_arr)).sum())
    n_fraud = int((gold_arr == "FRAUD").sum())
    n_fraud_missed = int(((gold_arr == "FRAUD") & (pred != HUMAN) & (pred != "FRAUD")).sum())
    n_oos = int((gold_arr == OOS_LABEL).sum())
    n_oos_auto = int(((gold_arr == OOS_LABEL) & is_auto).sum())

    summary = compute_acceptance_verdicts(
        {
            "n": len(gold_arr),
            "auto": n_auto,
            "humans": n_human,
            "mis": n_mis,
            "fraud": n_fraud,
            "fraud_missed": n_fraud_missed,
            "oos": n_oos,
            "oos_auto": n_oos_auto,
        }
    )
    summary["threshold"] = float(threshold)
    summary["fraud_threshold"] = fraud_threshold
    summary["confidences"] = conf
    summary["predictions"] = pred
    summary["gold"] = gold_arr
    return summary


def load_threshold_sweep_df(
    model_key: str,
    fraud_threshold: float | None = None,
) -> pd.DataFrame:
    """Build smooth validation sweep DataFrame for Screen 2 charts."""
    if model_key in ("mean_embedding", "bilstm"):
        probs_path = RESULTS_DIR / "neural" / "phase3" / model_key / "validation_probabilities.csv"
        if not probs_path.is_file():
            df = pd.read_csv(RESULTS_DIR / "neural" / "phase3" / model_key / "threshold_results.csv")
            return pd.DataFrame(
                {
                    "threshold": df["threshold"],
                    "coverage_pct": df["coverage_percent"],
                    "misroute_pct": df["misroute_percent"],
                    "fraud_missed": df["fraud_wrong_queue"],
                    "oos_auto": df["oos_auto_routed"],
                    "cost_per_1000": df["cost_per_1000"],
                    "all_pass": (df["coverage_percent"] >= 70.0) & (df["misroute_percent"] <= 3.0),
                }
            )
        grid = [round(0.20 + 0.05 * i, 2) for i in range(15)]
        rows = []
        for th in grid:
            s = evaluate_val_probs_at_threshold(model_key, th)
            rows.append(
                {
                    "threshold": th,
                    "coverage_pct": s["coverage_pct"],
                    "misroute_pct": s["misroute_pct"],
                    "fraud_missed": s["fraud_missed"],
                    "oos_auto": s["oos_auto"],
                    "cost_per_1000": s["total_cost_1k"],
                    "all_pass": s["all_pass"],
                }
            )
        return pd.DataFrame(rows)

    if model_key in ("tfidf_lr", "tfidf_lr_v2"):
        default_f = (
            float(BASELINE_V2_FRAUD_THRESHOLD)
            if model_key == "tfidf_lr_v2"
            else float(SELECTED_FRAUD_THRESHOLD)
        )
        f_th = default_f if fraud_threshold is None else float(fraud_threshold)
        probs_path = BASELINE_V2_PROBS_PATH if model_key == "tfidf_lr_v2" else BASELINE_PROBS_PATH
        sweep_path = BASELINE_V2_SWEEP_PATH if model_key == "tfidf_lr_v2" else BASELINE_SWEEP_PATH

        if not probs_path.is_file() or (
            model_key == "tfidf_lr" and math.isclose(f_th, default_f, abs_tol=1e-6)
        ):
            sweep = pd.read_csv(sweep_path)
            return pd.DataFrame(
                {
                    "threshold": sweep["threshold"],
                    "coverage_pct": sweep["auto_share"] * 100.0,
                    "misroute_pct": sweep["mis_rate"] * 100.0,
                    "fraud_missed": sweep["fraud_missed"],
                    "oos_auto": sweep["oos_auto"],
                    "cost_per_1000": sweep["cost_per_1000"],
                    "all_pass": sweep["all_pass"],
                }
            )
        grid = [round(0.40 + 0.02 * i, 2) for i in range(16)]
        rows = []
        for th in grid:
            s = evaluate_val_probs_at_threshold(model_key, th, fraud_threshold=f_th)
            rows.append(
                {
                    "threshold": th,
                    "coverage_pct": s["coverage_pct"],
                    "misroute_pct": s["misroute_pct"],
                    "fraud_missed": s["fraud_missed"],
                    "oos_auto": s["oos_auto"],
                    "cost_per_1000": s["total_cost_1k"],
                    "all_pass": s["all_pass"],
                }
            )
        return pd.DataFrame(rows)

    raise ValueError(f"Unsupported sweep model key: {model_key}")


def _build_confusion_matrix(gold_path: Path, pred_path: Path) -> pd.DataFrame:
    gold_df = pd.read_csv(gold_path, dtype=str, keep_default_na=False)[["id", "queue"]].rename(
        columns={"queue": "gold_queue"}
    )
    pred_df = pd.read_csv(pred_path, dtype=str, keep_default_na=False)[["id", "queue"]].rename(
        columns={"queue": "predicted_queue"}
    )
    merged = gold_df.merge(pred_df, on="id")
    mis = merged[
        (merged["predicted_queue"] != HUMAN)
        & (merged["predicted_queue"] != merged["gold_queue"])
    ]
    if mis.empty:
        return pd.DataFrame(columns=["gold_queue", "predicted_queue", "count"])
    return (
        mis.groupby(["gold_queue", "predicted_queue"])
        .size()
        .reset_index(name="count")
    )


def load_field_generalisation_data(model_key: str = "mean_embedding") -> dict[str, Any]:
    """Load Validation vs. Field A (n=360) and Field B (n=40) generalisation metrics."""
    val_dir = RESULTS_DIR / "val"
    field_dir = RESULTS_DIR / "field"
    agreement = _read_json(field_dir / "field_b_agreement.json")

    if model_key == "tfidf_lr_v2":
        val_score = _read_json(val_dir / "baseline_v2.json")
        field_a = _read_json(field_dir / "a_baseline_v2.json")
        field_b = _read_json(field_dir / "b_baseline_v2.json")
        val_pred_path = val_dir / "baseline_v2.csv"
        fa_pred_path = field_dir / "a_baseline_v2.csv"
        fb_pred_path = field_dir / "b_baseline_v2.csv"
    elif model_key == "tfidf_lr":
        val_score = _read_json(val_dir / "baseline.json")
        field_a = _read_json(field_dir / "a_baseline.json")
        field_b = _read_json(field_dir / "b_baseline.json")
        val_pred_path = val_dir / "baseline.csv"
        fa_pred_path = field_dir / "a_baseline.csv"
        fb_pred_path = field_dir / "b_baseline.csv"
    else:
        val_score_path = val_dir / "neural.json"
        if not val_score_path.is_file():
            val_score_path = val_dir / "mean_embedding_predictions.json"
        val_score = _read_json(val_score_path)
        field_a = _read_json(field_dir / "field_a_scores.json")
        field_b = _read_json(field_dir / "field_b_scores.json")
        val_pred_path = val_dir / "mean_embedding_predictions.csv"
        fa_pred_path = field_dir / "field_a_predictions.csv"
        fb_pred_path = field_dir / "field_b_predictions.csv"

    datasets = []
    for label, raw in [
        ("Validation (n=2,095)", val_score),
        ("Field A (n=360)", field_a),
        ("Field B (n=40)", field_b),
    ]:
        v = compute_acceptance_verdicts(raw)
        datasets.append(
            {
                "dataset": label,
                "n": v["n"],
                "coverage_pct": round(v["coverage_pct"], 2),
                "human_pct": round(100.0 - v["coverage_pct"], 2),
                "misroute_pct": round(v["misroute_pct"], 2),
                "fraud_missed": v["fraud_missed"],
                "fraud_total": v["fraud"],
                "cost_per_1000": v["total_cost_1k"],
                "all_pass": v["all_pass"],
            }
        )

    dist_rows = []
    for ds_name, pred_path in [
        ("Validation", val_pred_path),
        ("Field A", fa_pred_path),
        ("Field B", fb_pred_path),
    ]:
        preds = pd.read_csv(pred_path)
        counts = preds["queue"].value_counts().reindex(ALLOWED_QUEUES + [HUMAN], fill_value=0)
        total = max(int(counts.sum()), 1)
        for q in ALLOWED_QUEUES + [HUMAN]:
            dist_rows.append(
                {
                    "dataset": ds_name,
                    "queue": q,
                    "count": int(counts[q]),
                    "share_pct": round(float(counts[q]) / total * 100.0, 2),
                }
            )

    if model_key == "mean_embedding":
        fa_matrix = pd.read_csv(field_dir / "field_a_misroute_matrix.csv")
        fb_matrix = pd.read_csv(field_dir / "field_b_misroute_matrix.csv")
    else:
        fa_matrix = _build_confusion_matrix(ROOT_DIR / "data" / "field_a.csv", fa_pred_path)
        fb_matrix = _build_confusion_matrix(ROOT_DIR / "data" / "field_b.csv", fb_pred_path)

    return {
        "summary_df": pd.DataFrame(datasets),
        "queue_dist_df": pd.DataFrame(dist_rows),
        "field_a_matrix": fa_matrix,
        "field_b_matrix": fb_matrix,
        "field_b_agreement": agreement,
    }


def load_error_inspector_data(dataset_key: str) -> pd.DataFrame:
    """Load misroute / fraud error audit tables normalized for Screen 4 display."""
    if dataset_key == "val_mean_embedding":
        df = pd.read_csv(ROOT_DIR / "docs" / "ERROR_SHEET.csv")
        return pd.DataFrame(
            {
                "ID": df["message_id"],
                "Message Snippet": df["message_text"],
                "Gold Queue": df["gold_queue"],
                "Predicted Queue": df["predicted_queue"],
                "Confidence": df["queue_confidence"].astype(float).round(4),
                "Error Tag": df["cause_tag"],
                "Note": df["note"],
            }
        )
    if dataset_key == "val_baseline":
        df = pd.read_csv(BASELINE_ERROR_SHEET_PATH)
        return pd.DataFrame(
            {
                "ID": df["id"],
                "Message Snippet": df["text"],
                "Gold Queue": df["gold_queue"],
                "Predicted Queue": df["predicted_queue"],
                "Confidence": df["confidence"].astype(float).round(4),
                "Error Tag": df["cause_tag"].fillna(""),
                "Note": df["note"].fillna(""),
            }
        )
    if dataset_key == "field_a_fraud":
        df = pd.read_csv(RESULTS_DIR / "field" / "field_a_fraud_errors.csv")
        return pd.DataFrame(
            {
                "ID": df["message_id"],
                "Message Snippet": df["relevant_words"],
                "Gold Queue": df["gold_queue"],
                "Predicted Queue": df["predicted_queue"],
                "Confidence": df["queue_confidence"].astype(float).round(4),
                "Error Tag": df["hypothesis"],
                "Note": "Fraud prob: " + df["fraud_aggregated_probability"].astype(float).round(3).astype(str),
            }
        )
    if dataset_key == "field_b_fraud":
        df = pd.read_csv(RESULTS_DIR / "field" / "field_b_fraud_errors.csv")
        return pd.DataFrame(
            {
                "ID": df["message_id"],
                "Message Snippet": df["relevant_words"],
                "Gold Queue": df["gold_queue"],
                "Predicted Queue": df["predicted_queue"],
                "Confidence": df["queue_confidence"].astype(float).round(4),
                "Error Tag": df["hypothesis"],
                "Note": "Fraud prob: " + df["fraud_aggregated_probability"].astype(float).round(3).astype(str),
            }
        )
    if dataset_key in ("field_a_baseline_v2_fraud", "field_b_baseline_v2_fraud"):
        fname = (
            "a_baseline_v2_fraud_errors.csv"
            if dataset_key == "field_a_baseline_v2_fraud"
            else "b_baseline_v2_fraud_errors.csv"
        )
        df = pd.read_csv(RESULTS_DIR / "field" / fname)
        return pd.DataFrame(
            {
                "ID": df["id"],
                "Message Snippet": df["text"],
                "Gold Queue": df["gold_queue"],
                "Predicted Queue": df["predicted_queue"],
                "Confidence": df["confidence"].astype(float).round(4),
                "Error Tag": df["cause_tag"].fillna(""),
                "Note": df["review_note"].fillna(""),
            }
        )
    raise ValueError(f"Unknown error inspector dataset: {dataset_key}")


def load_confidence_distribution_data(model_key: str = "mean_embedding") -> pd.DataFrame:
    """Return validation confidence values labeled as Correct, Misrouted, or HUMAN."""
    th = float(MODEL_SPECS[model_key]["default_threshold"])
    sim = evaluate_val_probs_at_threshold(model_key, th)
    pred = sim["predictions"]
    gold = sim["gold"]
    conf = sim["confidences"]
    if len(pred) == 0:
        return pd.DataFrame(columns=["confidence", "outcome"])

    outcomes = np.where(
        pred == HUMAN,
        "HUMAN",
        np.where(pred == gold, "Correct", "Misrouted"),
    )
    return pd.DataFrame({"confidence": conf, "outcome": outcomes})
