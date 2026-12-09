"""Етап "Метрики та бенчмарки".

Порівнює на data/test.jsonl:
  * chance              – найчастіша відповідь / випадковий вибір
  * frozen_encoder_lr   – замороджений енкодер + LogisticRegression
  * mini-jev            – наша дотренована модель
  * llm_zero_shot       – qwen3.5:4b через Ollama (на підвибірці, бо повільно)

Метрики: accuracy (загальна, in-domain, held-out/zero-shot, noul, choice, score, по задачах),
кількість вхідних і згенерованих токенів, затримка, частка відповідей у правильному форматі.
Для score додатково: accuracy ±1 рівень і MAE очікуваного значення score (у рівнях і нормоване на шкалу).

    python evaluate.py                      # усе
    python evaluate.py --no-llm             # без Ollama
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from decision_model import DecisionModel, pick_device
from decision_model.baselines import ChanceBaseline, FrozenLRBaseline, OllamaLLMBaseline
from decision_model.data import is_correct, load_split, score_errors

RESULTS = Path(__file__).parent / "results"


def run(model, examples, batch_size=None):
    items = [(ex["state"], ex["question"]) for ex in examples]
    t0 = time.perf_counter()
    preds = model.predict(items, batch_size=batch_size) if batch_size else model.predict(items)
    elapsed = time.perf_counter() - t0
    return preds, elapsed * 1000 / len(items)


def metrics(examples, preds, ms_per_q, ms_batch1=None):
    groups = defaultdict(list)
    score_groups = defaultdict(list)  # (abs err, normalized err, |argmax - label|)
    for ex, p in zip(examples, preds):
        ok = is_correct(ex, p)
        t = ex["question"]["type"]
        groups["overall"].append(ok)
        groups["heldout" if ex["heldout"] else "in_domain"].append(ok)
        groups[t].append(ok)
        groups[f"task:{ex['task']}/{t}"].append(ok)
        if t == "score":
            errs = score_errors(ex, p)
            score_groups["score"].append(errs)
            score_groups["score_heldout" if ex["heldout"] else "score_in_domain"].append(errs)
            score_groups[f"{ex['task']}/score"].append(errs)
    acc = lambda xs: round(sum(xs) / len(xs), 4)
    mean = lambda xs: round(sum(xs) / len(xs), 4)
    m = {k: acc(v) for k, v in groups.items() if not k.startswith("task:")}
    m["per_task"] = {k[5:]: acc(v) for k, v in sorted(groups.items()) if k.startswith("task:")}
    if score_groups:
        m["score_within1"] = mean([e[2] <= 1 for e in score_groups["score"]])
        m["score_mae"] = mean([e[0] for e in score_groups["score"]])
        m["score_nmae"] = mean([e[1] for e in score_groups["score"]])
        m["score_detail"] = {k: {"n": len(v), "accuracy_within1": mean([e[2] <= 1 for e in v]),
                                 "mae": mean([e[0] for e in v]), "nmae": mean([e[1] for e in v])}
                             for k, v in sorted(score_groups.items()) if k != "score"}
    m["n"] = len(examples)
    m["avg_input_tokens"] = round(sum(p.get("input_tokens", 0) for p in preds) / len(preds), 1)
    m["avg_output_tokens"] = round(sum(p.get("output_tokens", 0) for p in preds) / len(preds), 2)
    m["ms_per_question"] = round(ms_per_q, 2)
    if ms_batch1 is not None:
        m["ms_per_question_batch1"] = round(ms_batch1, 2)
    m["format_valid"] = round(sum(p.get("valid", True) for p in preds) / len(preds), 4)
    return m


def save_preds(name, examples, preds):
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "predictions" / f"{name}.jsonl", "w") as f:
        for ex, p in zip(examples, preds):
            f.write(json.dumps({"id": ex["id"], "task": ex["task"], "correct": is_correct(ex, p),
                                "label": ex["label"], "pred": p}, ensure_ascii=False) + "\n")


def md_table(rows: dict, cols: list[tuple[str, str]]) -> str:
    lines = ["| model | " + " | ".join(c for _, c in cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for name, m in rows.items():
        cells = []
        for key, _ in cols:
            v = m.get(key, "")
            cells.append(f"{v:.3f}" if isinstance(v, float) and "ms" not in key and "tokens" not in key
                         else str(v))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/mini-jev")
    ap.add_argument("--frozen", default="checkpoints/frozen-lr")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--llm-model", default="qwen3.5:4b")
    ap.add_argument("--llm-per-group", type=int, default=50, help="прикладів на кожну задачу/тип для LLM")
    args = ap.parse_args()

    test, train = load_split("test"), load_split("train")
    device = pick_device()

    # спільна підвибірка для порівняння з LLM
    by_group = defaultdict(list)
    for ex in test:
        by_group[(ex["task"], ex["question"]["type"])].append(ex)
    rnd = random.Random(0)
    subset = [ex for g in sorted(by_group) for ex in rnd.sample(by_group[g], min(args.llm_per_group, len(by_group[g])))]
    subset_ids = {ex["id"] for ex in subset}

    full, sub, all_preds = {}, {}, {}

    models = [("chance", ChanceBaseline(train))]
    if Path(args.frozen).exists():
        models.append(("frozen_encoder_lr", FrozenLRBaseline.load(args.frozen, device=device)))
    models.append(("mini-jev", DecisionModel.load(args.checkpoint, device=device)))

    for name, model in models:
        print(f"== {name}")
        ms1 = None
        if isinstance(model, DecisionModel):
            run(model, test[:64], 32)  # прогрів
            preds, ms = run(model, test, batch_size=32)
            _, ms1 = run(model, test[:200], batch_size=1)  # затримка одного запитання (як у LLM)
        else:
            preds, ms = run(model, test)
        full[name] = metrics(test, preds, ms, ms1)
        all_preds[name] = preds
        save_preds(name, test, preds)
        sp = [(ex, p) for ex, p in zip(test, preds) if ex["id"] in subset_ids]
        sub[name] = metrics([e for e, _ in sp], [p for _, p in sp], ms, ms1)
        print(json.dumps(full[name], indent=1))

    if not args.no_llm:
        llm = OllamaLLMBaseline(args.llm_model)
        print(f"== {llm.name}  ({len(subset)} запитань)")
        preds, ms = run(llm, subset)
        sub[llm.name] = metrics(subset, preds, ms)
        save_preds("llm_zero_shot", subset, preds)
        print(json.dumps(sub[llm.name], indent=1))

    RESULTS.mkdir(exist_ok=True)
    report = {"full_test": full, "llm_subset": sub, "subset_size": len(subset), "test_size": len(test),
              "device": device}
    (RESULTS / "benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    cols = [("overall", "accuracy"), ("in_domain", "in-domain"), ("heldout", "held-out (zero-shot)"),
            ("noul", "noul"), ("choice", "choice"), ("score", "score"), ("format_valid", "valid format"),
            ("avg_input_tokens", "input tokens"), ("avg_output_tokens", "output tokens"),
            ("ms_per_question", "ms/question"), ("ms_per_question_batch1", "ms/question (batch=1)")]
    tasks = sorted({t for m in sub.values() for t in m["per_task"]})
    task_rows = {n: {t: m["per_task"].get(t, "") for t in tasks} for n, m in sub.items()}
    score_cols = [("score", "score accuracy"), ("score_within1", "accuracy ±1"), ("score_mae", "MAE (рівні)"),
                  ("score_nmae", "MAE / (n-1)")]
    score_detail_rows = {f"{n} · {k}": d for n, m in sub.items() for k, d in m.get("score_detail", {}).items()}
    md = [f"# Benchmark ({device})", "",
          f"## Повний тест ({len(test)} запитань)", "", md_table(full, cols), "",
          f"## Підвибірка для порівняння з LLM ({len(subset)} запитань)", "", md_table(sub, cols), "",
          "## Accuracy по задачах (підвибірка)", "", md_table(task_rows, [(t, t) for t in tasks]), "",
          f"## Score: повний тест", "", md_table(full, score_cols), "",
          f"## Score: підвибірка", "", md_table(sub, score_cols), "",
          "## Score по групах (підвибірка)", "",
          md_table(score_detail_rows, [("n", "n"), ("accuracy_within1", "accuracy ±1"), ("mae", "MAE"),
                                       ("nmae", "MAE / (n-1)")]), ""]
    (RESULTS / "benchmark.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
