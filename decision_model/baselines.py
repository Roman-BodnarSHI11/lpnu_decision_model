"""Бейзлайни для порівняння з Mini-Jev.

* ChanceBaseline – noul: завжди частіша відповідь з train; choice: рівномірний вибір;
  score: завжди середній рівень шкали.
* FrozenLRBaseline – "чистий" підхід 4: енкодер НЕ дотреновується, середні вектори
  span-ів подаються в sklearn LogisticRegression.
* OllamaLLMBaseline – підхід 1 (zero-shot промпт до локальної LLM через Ollama).
  Потрібен для метрики "кількість згенерованих токенів" і порівняння точності.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import requests
import torch
from sklearn.linear_model import LogisticRegression

from .model import DecisionModel, collate, encode


class ChanceBaseline:
    name = "chance"

    def __init__(self, train: list[dict]):
        noul = [ex["label"] for ex in train if ex["question"]["type"] == "noul"]
        self.p_yes = sum(noul) / len(noul)

    def predict(self, items):
        out = []
        for _, q in items:
            if q["type"] == "noul":
                out.append({"type": "noul", "p_yes": self.p_yes, "input_tokens": 0})
            elif q["type"] == "score":
                n, mid = len(q["criteria"]), len(q["criteria"]) // 2
                out.append({"type": "score", "probs": {str(i): float(i == mid) for i in range(n)},
                            "score": float(mid), "input_tokens": 0})
            else:
                n = len(q["criteria"])
                out.append({"type": "choice", "probs": {k: 1 / n for k in q["criteria"]}, "input_tokens": 0})
        return out


class FrozenLRBaseline:
    """Замороджений енкодер + логістична регресія (sklearn)."""

    name = "frozen_encoder_lr"

    def __init__(self, encoder_name: str, max_len: int = 256, device: str = "cpu"):
        self.dm = DecisionModel(encoder_name, max_len=max_len).to(device).eval()
        self.noul_lr = LogisticRegression(max_iter=2000, C=1.0)
        self.choice_lr = LogisticRegression(max_iter=2000, C=1.0)
        self.score_lr = LogisticRegression(max_iter=2000, C=1.0)

    @torch.no_grad()
    def _features(self, items, batch_size=64):
        """-> список масивів [n_spans, H] для кожного прикладу."""
        feats, encs = [], []
        tok = self.dm.tokenizer
        for i in range(0, len(items), batch_size):
            enc = [encode(tok, s, q, self.dm.max_len) for s, q in items[i:i + batch_size]]
            batch = {k: v.to(self.dm.device) for k, v in collate(enc, tok.pad_token_id).items()}
            pooled = self.dm.pooled(batch).float().cpu().numpy()
            for b, e in enumerate(enc):
                feats.append(pooled[b, : len(e["spans"])])
                encs.append(e)
        return feats, encs

    def fit(self, train: list[dict]):
        feats, encs = self._features([(ex["state"], ex["question"]) for ex in train])
        Xn, yn, Xc, yc, Xs, ys = [], [], [], [], [], []
        for ex, f, e in zip(train, feats, encs):
            if e["type"] == "noul":
                Xn.append(f[0])
                yn.append(int(ex["label"]))
            elif e["type"] == "choice":  # кожен варіант – окремий приклад "правильний / ні"
                for j, key in enumerate(e["keys"]):
                    Xc.append(f[j])
                    yc.append(int(key == ex["label"]))
            else:  # score: кожен рівень – приклад "правильний рівень / ні"
                for j in range(len(e["keys"])):
                    Xs.append(f[j])
                    ys.append(int(j == ex["label"]))
        self.noul_lr.fit(np.array(Xn), yn)
        self.choice_lr.fit(np.array(Xc), yc)
        if Xs:
            self.score_lr.fit(np.array(Xs), ys)
        return self

    def predict(self, items):
        feats, encs = self._features(items)
        out = []
        for f, e in zip(feats, encs):
            if e["type"] == "noul":
                p = float(self.noul_lr.predict_proba(f[:1])[0, 1])
                out.append({"type": "noul", "p_yes": p, "input_tokens": len(e["input_ids"])})
            else:  # логіти LR -> softmax по варіантах
                lr = self.choice_lr if e["type"] == "choice" else self.score_lr
                z = lr.decision_function(f)
                z = np.exp(z - z.max())
                p = z / z.sum()
                rec = {"type": e["type"], "probs": dict(zip(e["keys"], p.tolist())),
                       "input_tokens": len(e["input_ids"])}
                if e["type"] == "score":
                    rec["score"] = float((p * np.arange(len(p))).sum())
                out.append(rec)
        return out

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        with open(Path(path) / "lr.pkl", "wb") as f:
            pickle.dump({"encoder": self.dm.encoder_name, "max_len": self.dm.max_len,
                         "noul_lr": self.noul_lr, "choice_lr": self.choice_lr, "score_lr": self.score_lr}, f)

    @classmethod
    def load(cls, path, device="cpu"):
        with open(Path(path) / "lr.pkl", "rb") as f:
            d = pickle.load(f)
        obj = cls(d["encoder"], d["max_len"], device)
        obj.noul_lr, obj.choice_lr = d["noul_lr"], d["choice_lr"]
        obj.score_lr = d.get("score_lr", obj.score_lr)
        return obj


class OllamaLLMBaseline:
    """Zero-shot LLM: промпт -> згенерована відповідь -> парсинг."""

    SYSTEM = ("You are a precise text classifier. Read the text and answer the question. "
              "Reply with the answer only, without explanations.")

    def __init__(self, model: str = "qwen3.5:4b", host: str = "http://localhost:11434"):
        self.model, self.host = model, host
        self.name = f"llm_zero_shot ({model})"

    def _prompt(self, state, q):
        p = f"Text:\n{state}\n\nQuestion: {q['instructions']}\n"
        if q["type"] == "noul":
            return p + 'Answer "yes" or "no".'
        if q["type"] == "score":
            scale = "\n".join(f"{i}: {d}" for i, d in enumerate(q["criteria"]))
            return p + f"Scale:\n{scale}\nAnswer with the level number only."
        opts = "\n".join(f"- {k}: {d}" if d else f"- {k}" for k, d in q["criteria"].items())
        return p + f"Options:\n{opts}\nAnswer with exactly one option name."

    def _ask(self, state, q):
        r = requests.post(f"{self.host}/api/chat", timeout=120, json={
            "model": self.model, "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": 64},
            "messages": [{"role": "system", "content": self.SYSTEM},
                         {"role": "user", "content": self._prompt(state, q)}],
        })
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _normalize(raw: str) -> str:
        """Вивід LLM доводиться парсити: прибираємо лапки, крапки, markdown, JSON-обгортку."""
        s = raw.strip()
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and obj:
                s = str(next(iter(obj.values())))
        except json.JSONDecodeError:
            pass
        return s.strip().strip("`*\"'.:- ").lower()

    def predict(self, items):
        out = []
        for state, q in items:
            t0 = time.perf_counter()
            resp = self._ask(state, q)
            raw = resp["message"]["content"]
            ans = self._normalize(raw)
            rec = {"type": q["type"], "raw": raw,
                   "input_tokens": resp.get("prompt_eval_count", 0),
                   "output_tokens": resp.get("eval_count", 0),
                   "latency_ms": (time.perf_counter() - t0) * 1000}
            if q["type"] == "noul":
                rec["valid"] = ans in ("yes", "no")
                rec["p_yes"] = 1.0 if ans == "yes" else 0.0
            elif q["type"] == "score":
                n = len(q["criteria"])
                level = int(ans) if ans.isdigit() and int(ans) < n else None
                rec["valid"] = level is not None
                rec["probs"] = {str(i): float(i == level) for i in range(n)}
                # невалідна відповідь: для MAE беремо середину шкали
                rec["score"] = float(level) if level is not None else (n - 1) / 2
            else:
                keys = {k.lower(): k for k in q["criteria"]}
                key = keys.get(ans) or keys.get(ans.replace(" ", "_"))
                rec["valid"] = key is not None
                rec["probs"] = {k: float(k == key) for k in q["criteria"]}
            out.append(rec)
        return out
