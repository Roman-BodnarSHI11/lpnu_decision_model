"""Дотреновування енкодера + голів логістичної регресії на data/train.jsonl.

    python train.py                          # Ettin-68M, 2 епохи
    python train.py --encoder jhu-clsp/ettin-encoder-150m --out checkpoints/mini-jev-150m
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from decision_model import DecisionModel, collate, encode, pick_device
from decision_model.data import is_correct, load_split


ORDINAL_WEIGHT = 1.0  # вага штрафу за відстань E[рівень] від правильного рівня (score)


def label_tensor(examples, encoded):
    """noul -> 0/1, choice -> індекс правильного варіанту, score -> номер рівня."""
    ys = []
    for ex, e in zip(examples, encoded):
        if e["type"] == "noul":
            ys.append(float(ex["label"]))
        elif e["type"] == "choice":
            ys.append(e["keys"].index(ex["label"]))
        else:
            ys.append(int(ex["label"]))
    return torch.tensor(ys)


def loss_fn(model, batch, examples, encoded, device):
    noul_logit, choice_logits, score_logits = model(batch)
    y = label_tensor(examples, encoded).to(device)
    types = [e["type"] for e in encoded]
    is_noul = torch.tensor([t == "noul" for t in types], device=device)
    is_choice = torch.tensor([t == "choice" for t in types], device=device)
    is_score = torch.tensor([t == "score" for t in types], device=device)
    loss = torch.zeros((), device=device)
    if is_noul.any():
        loss = loss + F.binary_cross_entropy_with_logits(noul_logit[is_noul], y[is_noul], reduction="sum")
    if is_choice.any():
        loss = loss + F.cross_entropy(choice_logits[is_choice], y[is_choice].long(), reduction="sum")
    if is_score.any():
        # score: CE по рівнях + штраф (E[рівень] - y)^2, нормований на довжину шкали.
        # CE вчить правильний рівень, а штраф робить помилку на сусідній рівень "дешевшою",
        # ніж помилку на протилежний кінець шкали (порядкова природа даних).
        logits, ys = score_logits[is_score], y[is_score]
        loss = loss + F.cross_entropy(logits, ys.long(), reduction="sum")
        probs = torch.softmax(logits, dim=-1)
        levels = torch.arange(logits.shape[1], device=device, dtype=probs.dtype)
        expected = (probs * levels).sum(-1)
        n_levels = batch["span_mask"][is_score].sum(-1).to(probs.dtype)
        loss = loss + ORDINAL_WEIGHT * (((expected - ys) / (n_levels - 1)) ** 2).sum()
    return loss / len(encoded)


def evaluate(model, examples):
    preds = model.predict([(ex["state"], ex["question"]) for ex in examples], batch_size=64)
    return sum(is_correct(ex, p) for ex, p in zip(examples, preds)) / len(examples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="jhu-clsp/ettin-encoder-68m")
    ap.add_argument("--out", default="checkpoints/mini-jev")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5, help="lr енкодера")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="lr голів логістичної регресії")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="обрізати train (для швидкої перевірки)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    train, val = load_split("train"), load_split("val")
    if args.limit:
        train = train[: args.limit]
    print(f"device={device}  train={len(train)}  val={len(val)}  encoder={args.encoder}")

    model = DecisionModel(args.encoder, max_len=args.max_len).to(device)
    tok = model.tokenizer
    encoded_train = [encode(tok, ex["state"], ex["question"], args.max_len) for ex in train]

    head_params = list(model.noul_head.parameters()) + list(model.choice_head.parameters())
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)

    print(f"val accuracy до навчання: {evaluate(model, val):.3f}")
    best, history = -1.0, []
    order = list(range(len(train)))
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(order)
        t0, running = time.time(), 0.0
        for step in range(steps_per_epoch):
            idx = order[step * args.batch_size:(step + 1) * args.batch_size]
            exs, enc = [train[i] for i in idx], [encoded_train[i] for i in idx]
            batch = {k: v.to(device) for k, v in collate(enc, tok.pad_token_id).items()}
            loss = loss_fn(model, batch, exs, enc, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            if (step + 1) % 100 == 0:
                print(f"  epoch {epoch} step {step + 1}/{steps_per_epoch} "
                      f"loss {running / 100:.4f}  {time.time() - t0:.0f}s", flush=True)
                running = 0.0
        acc = evaluate(model, val)
        history.append({"epoch": epoch, "val_accuracy": acc, "seconds": round(time.time() - t0)})
        print(f"epoch {epoch}: val accuracy {acc:.3f}")
        if acc > best:
            best = acc
            model.save(args.out)
            print(f"  збережено -> {args.out}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "train_log.json").write_text(json.dumps(
        {"args": vars(args), "history": history, "best_val_accuracy": best}, indent=2))


if __name__ == "__main__":
    main()
