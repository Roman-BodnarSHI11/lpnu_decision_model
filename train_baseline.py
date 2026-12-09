"""Бейзлайн: замороджений енкодер + sklearn LogisticRegression (без fine-tuning).

    python train_baseline.py
"""
import argparse

from decision_model import pick_device
from decision_model.baselines import FrozenLRBaseline
from decision_model.data import is_correct, load_split

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="jhu-clsp/ettin-encoder-68m")
ap.add_argument("--out", default="checkpoints/frozen-lr")
ap.add_argument("--device", default=None)
args = ap.parse_args()

train, val = load_split("train"), load_split("val")
base = FrozenLRBaseline(args.encoder, device=args.device or pick_device()).fit(train)
preds = base.predict([(ex["state"], ex["question"]) for ex in val])
print(f"val accuracy: {sum(is_correct(e, p) for e, p in zip(val, preds)) / len(val):.3f}")
base.save(args.out)
print(f"збережено -> {args.out}")
