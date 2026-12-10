"""Route one message with the selected, saved neural model."""

import argparse
import pickle
import sys

import torch

try:
    from .neural import HUMAN
    from .neural import OUT_OF_SCOPE
    from .neural import UNK
    from .neural import MeanEmbeddingNet
    from .neural import encode_text
    from .neural import route_from_probabilities
    from .neural import tokenize
    from .neural_config import EMBEDDING_DIM
    from .neural_config import MEAN_EMBEDDING_THRESHOLD
    from .neural_config import MAX_LENGTH
    from .neural_config import MODELS_DIR
except ImportError:
    from neural import HUMAN
    from neural import OUT_OF_SCOPE
    from neural import UNK
    from neural import MeanEmbeddingNet
    from neural import encode_text
    from neural import route_from_probabilities
    from neural import tokenize
    from neural_config import EMBEDDING_DIM
    from neural_config import MEAN_EMBEDDING_THRESHOLD
    from neural_config import MAX_LENGTH
    from neural_config import MODELS_DIR


MODEL_PATH = MODELS_DIR / "neural_mean_embedding_v1.pt"
ALLOWED_QUEUES = {
    "FRAUD",
    "CARDS",
    "CHARGES",
    "TRANSFERS",
    "TOPUPS",
    "ACCOUNT",
    "CASH",
    HUMAN,
}


def load_predictor():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Saved model not found: " + str(MODEL_PATH))

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )
    required = {
        "architecture",
        "state_dict",
        "vocab",
        "label_to_index",
        "intent_to_queue",
        "settings",
    }
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(
            "Saved model is missing checkpoint fields: "
            + ", ".join(sorted(missing))
        )
    if checkpoint["architecture"] != "mean_embedding":
        raise ValueError("The saved predictor model must use Mean Embedding.")

    vocab = checkpoint["vocab"]
    label_to_index = checkpoint["label_to_index"]
    intent_to_queue = checkpoint["intent_to_queue"]
    settings = checkpoint["settings"]
    if not isinstance(vocab, dict) or not isinstance(label_to_index, dict):
        raise ValueError("The saved model vocabulary or label map is invalid.")
    if not isinstance(intent_to_queue, dict) or not isinstance(settings, dict):
        raise ValueError("The saved model queue map or settings are invalid.")
    if UNK not in vocab or OUT_OF_SCOPE not in label_to_index:
        raise ValueError("The saved model is missing required vocabulary labels.")

    max_length = int(settings.get("max_length", MAX_LENGTH))
    embedding_dim = int(settings.get("embedding_dim", EMBEDDING_DIM))
    threshold = MEAN_EMBEDDING_THRESHOLD
    if max_length < 1 or embedding_dim < 1:
        raise ValueError("The saved model has invalid input dimensions.")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError(
            "The selected operating threshold must be between 0 and 1."
        )

    model = MeanEmbeddingNet(
        len(vocab),
        len(label_to_index),
        embedding_dim,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, vocab, label_to_index, intent_to_queue, max_length, threshold


def predict_message(message, predictor):
    model, vocab, label_to_index, intent_to_queue, max_length, threshold = predictor
    if message is None or not str(message).strip():
        return HUMAN, 0.0

    tokens = tokenize(message)
    unknown_index = vocab[UNK]
    has_known_token = any(
        token in vocab and vocab[token] != unknown_index
        for token in tokens
    )
    if not has_known_token:
        return HUMAN, 0.0

    encoded = torch.tensor(
        [encode_text(message, vocab, max_length)],
        dtype=torch.long,
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(encoded), dim=1)[0]

    queue, confidence = route_from_probabilities(
        probabilities,
        label_to_index,
        intent_to_queue,
        threshold,
    )
    if queue not in ALLOWED_QUEUES:
        raise ValueError("The model returned an unsupported queue: " + str(queue))
    return queue, float(confidence)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Route one message with the saved Mean Embedding model."
    )
    parser.add_argument(
        "--message",
        required=True,
        help="Message text to route; quote the text if it contains spaces.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        predictor = load_predictor()
        queue, confidence = predict_message(args.message, predictor)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        pickle.UnpicklingError,
    ) as error:
        print("STOP: " + str(error), file=sys.stderr)
        return 1

    print(queue + " (confidence=" + format(confidence, ".4f") + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
