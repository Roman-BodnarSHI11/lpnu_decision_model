import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_split(name: str) -> list[dict]:
    with open(DATA_DIR / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def is_correct(example: dict, pred: dict) -> bool:
    """Чи правильна відповідь моделі (поріг 0.5 для noul, argmax для choice і score)."""
    if example["question"]["type"] == "noul":
        return (pred["p_yes"] >= 0.5) == example["label"]
    best = max(pred["probs"], key=pred["probs"].get)
    if example["question"]["type"] == "score":
        return int(best) == example["label"]
    return best == example["label"]


def score_errors(example: dict, pred: dict) -> tuple[float, float, int]:
    """Для score: (абсолютна похибка E[рівень], нормована на довжину шкали, |argmax - мітка|)."""
    n = len(example["question"]["criteria"])
    err = abs(pred["score"] - example["label"])
    best = int(max(pred["probs"], key=pred["probs"].get))
    return err, err / (n - 1), abs(best - example["label"])
