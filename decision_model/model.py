"""Mini-Jev: encoder-only модель прийняття рішень (підхід 4 із завдання).

Вхід одного запитання серіалізується так:

    [CLS] <|input|> {текст} <|question|> {запитання} <|choice|> {варіант 1} <|choice|> {варіант 2} ... [SEP]

Для score варіанти – це рівні шкали з номером: "<|choice|> 0: Calm <|choice|> 1: Annoyed ...".

Енкодер (Ettin / ModernBERT) рахує контекстні вектори для кожного токена.
Далі беремо СЕРЕДНЄ векторів потрібного відрізка (span) і подаємо його на
логістичну регресію (лінійний шар + sigmoid/softmax):

  * noul   – span запитання          -> Linear -> sigmoid -> P(так)
  * choice – span кожного варіанту   -> Linear -> softmax по варіантах -> P(варіант)
  * score  – span кожного рівня шкали -> окремий Linear -> softmax по рівнях -> P(рівень);
             score = E[рівень] = sum(i * P(i)) – дробове значення на шкалі 0..n-1

Список варіантів передається у вхідних даних (zero-shot), тому модель не
привʼязана до фіксованого набору класів. Відповідь генерується за один
прохід енкодера: output_tokens = 0, формат відповіді гарантований кодом.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

SPECIAL_TOKENS = {"input": "<|input|>", "question": "<|question|>", "choice": "<|choice|>"}
MODEL_VERSION = "mini-jev-0.2"
DEFAULT_ENCODER = "jhu-clsp/ettin-encoder-68m"

MAX_QUESTION_TOKENS = 64
MAX_OPTION_TOKENS = 32
MIN_TEXT_TOKENS = 16


def option_text(key: str, description: str) -> str:
    """Текст варіанту: назва класу + (необовʼязковий) опис критерію."""
    key = key.replace("_", " ")
    return f"{key}: {description}" if description else key


# ----------------------------------------------------------------------------- кодування
def encode(tokenizer, state: str, question: dict, max_len: int) -> dict:
    """Перетворює (текст, запитання) у token ids + відрізки для усереднення."""
    sp = {k: tokenizer.convert_tokens_to_ids(v) for k, v in SPECIAL_TOKENS.items()}
    tok = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]

    q_ids = [sp["question"]] + tok(question["instructions"])[:MAX_QUESTION_TOKENS]
    keys: list[str] = []
    opt_ids: list[list[int]] = []
    if question["type"] == "choice":
        options = list(question["criteria"].items())
    elif question["type"] == "score":  # criteria – список описів рівнів 0..n-1
        options = [(str(i), desc) for i, desc in enumerate(question["criteria"])]
    else:
        options = []
    for key, desc in options:
        keys.append(key)
        opt_ids.append([sp["choice"]] + tok(option_text(key, desc or ""))[:MAX_OPTION_TOKENS])

    fixed = 3 + len(q_ids) + sum(map(len, opt_ids))  # [CLS] <|input|> ... [SEP]
    budget = max(MIN_TEXT_TOKENS, max_len - fixed)
    text_ids = tok(state)[:budget]

    ids = [tokenizer.cls_token_id, sp["input"]] + text_ids
    q_span = (len(ids), len(ids) + len(q_ids))
    ids += q_ids
    spans = []
    for o in opt_ids:
        spans.append((len(ids), len(ids) + len(o)))
        ids += o
    ids.append(tokenizer.sep_token_id)

    return {
        "input_ids": ids,
        "spans": [q_span] if question["type"] == "noul" else spans,
        "keys": keys,
        "type": question["type"],
        "text_tokens": len(text_ids),
    }


def collate(encoded: list[dict], pad_id: int) -> dict:
    """Батч: паддінг + матриця усереднення pool[b, s, t] = 1/len(span s)."""
    B = len(encoded)
    L = max(len(e["input_ids"]) for e in encoded)
    S = max(len(e["spans"]) for e in encoded)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attention = torch.zeros((B, L), dtype=torch.long)
    pool = torch.zeros((B, S, L))
    span_mask = torch.zeros((B, S), dtype=torch.bool)
    for b, e in enumerate(encoded):
        n = len(e["input_ids"])
        input_ids[b, :n] = torch.tensor(e["input_ids"])
        attention[b, :n] = 1
        for s, (lo, hi) in enumerate(e["spans"]):
            pool[b, s, lo:hi] = 1.0 / (hi - lo)
            span_mask[b, s] = True
    return {"input_ids": input_ids, "attention_mask": attention, "pool": pool, "span_mask": span_mask}


# ----------------------------------------------------------------------------- модель
class DecisionModel(nn.Module):
    def __init__(self, encoder_name: str = DEFAULT_ENCODER, max_len: int = 256, _tokenizer=None):
        super().__init__()
        self.encoder_name = encoder_name
        self.max_len = max_len
        self.tokenizer = _tokenizer or AutoTokenizer.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_pretrained(encoder_name)
        if _tokenizer is None:
            self._add_special_tokens()
        hidden = self.encoder.config.hidden_size
        self.noul_head = nn.Linear(hidden, 1)    # логістична регресія для так/ні
        self.choice_head = nn.Linear(hidden, 1)  # логістична регресія "цей варіант правильний"
        self.score_head = nn.Linear(hidden, 1)   # те саме для рівнів порядкової шкали

    def _add_special_tokens(self):
        """Додаємо <|input|>, <|question|>, <|choice|>; ініціалізуємо їх
        середнім ембедингом слів-підказок, а не випадковим шумом."""
        self.tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS.values())})
        self.encoder.resize_token_embeddings(len(self.tokenizer))
        emb = self.encoder.get_input_embeddings().weight
        hints = {"input": "text input", "question": "question", "choice": "option choice"}
        with torch.no_grad():
            for k, tok in SPECIAL_TOKENS.items():
                ids = self.tokenizer(hints[k], add_special_tokens=False)["input_ids"]
                emb[self.tokenizer.convert_tokens_to_ids(tok)] = emb[ids].mean(0)

    @property
    def device(self):
        return next(self.parameters()).device

    def pooled(self, batch: dict) -> torch.Tensor:
        """Середні вектори відрізків: [B, S, H]."""
        hs = self.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        return torch.bmm(batch["pool"].to(hs.dtype), hs)

    def forward(self, batch: dict):
        pooled = self.pooled(batch)
        mask = ~batch["span_mask"]
        noul_logit = self.noul_head(pooled[:, 0]).squeeze(-1)                                   # [B]
        choice_logits = self.choice_head(pooled).squeeze(-1).masked_fill(mask, float("-inf"))  # [B, S]
        score_logits = self.score_head(pooled).squeeze(-1).masked_fill(mask, float("-inf"))    # [B, S]
        return noul_logit, choice_logits, score_logits

    # ------------------------------------------------------------------ збереження
    def save(self, path: str | Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path / "encoder")
        self.tokenizer.save_pretrained(path / "encoder")
        torch.save({"noul_head": self.noul_head.state_dict(), "choice_head": self.choice_head.state_dict(),
                    "score_head": self.score_head.state_dict()}, path / "heads.pt")
        (path / "config.json").write_text(json.dumps(
            {"base_encoder": self.encoder_name, "max_len": self.max_len, "version": MODEL_VERSION}, indent=2))

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "DecisionModel":
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        tok = AutoTokenizer.from_pretrained(path / "encoder")
        model = cls(str(path / "encoder"), max_len=cfg["max_len"], _tokenizer=tok)
        model.encoder_name = cfg["base_encoder"]
        heads = torch.load(path / "heads.pt", map_location="cpu")
        model.noul_head.load_state_dict(heads["noul_head"])
        model.choice_head.load_state_dict(heads["choice_head"])
        if "score_head" in heads:  # старі чекпойнти без score
            model.score_head.load_state_dict(heads["score_head"])
        return model.to(device or pick_device()).eval()

    # ------------------------------------------------------------------ інференс
    @torch.no_grad()
    def predict(self, items: list[tuple[str, dict]], batch_size: int = 32) -> list[dict]:
        """items: [(state, question)] ->
        noul: {"p_yes"}; choice: {"probs": {key: p}}; score: {"probs": {"0": p, ...}, "score": E[рівень]}."""
        self.eval()
        out = []
        for i in range(0, len(items), batch_size):
            enc = [encode(self.tokenizer, s, q, self.max_len) for s, q in items[i:i + batch_size]]
            batch = {k: v.to(self.device) for k, v in collate(enc, self.tokenizer.pad_token_id).items()}
            noul_logit, choice_logits, score_logits = self(batch)
            p_yes = torch.sigmoid(noul_logit).float().cpu()
            p_choice = torch.softmax(choice_logits.float(), dim=-1).cpu()
            p_score = torch.softmax(score_logits.float(), dim=-1).cpu()
            for b, e in enumerate(enc):
                n_tok = len(e["input_ids"])
                if e["type"] == "noul":
                    out.append({"type": "noul", "p_yes": float(p_yes[b]), "input_tokens": n_tok})
                elif e["type"] == "choice":
                    probs = {k: float(p_choice[b, j]) for j, k in enumerate(e["keys"])}
                    out.append({"type": "choice", "probs": probs, "input_tokens": n_tok})
                else:
                    probs = {k: float(p_score[b, j]) for j, k in enumerate(e["keys"])}
                    expected = sum(j * p for j, p in enumerate(probs.values()))
                    out.append({"type": "score", "probs": probs, "score": expected, "input_tokens": n_tok})
        return out

    def answer(self, request: dict) -> dict:
        """Обробляє запит у форматі /v1/systemone і повертає відповідь у тому ж форматі."""
        t0 = time.perf_counter()
        state = request["state"]
        names, items, answers = [], [], {}
        for name, q in request["questions"].items():
            if q.get("type") in ("noul", "choice", "score"):
                names.append(name)
                items.append((state, q))
            else:
                answers[name] = {"type": q.get("type"), "error": f"question type '{q.get('type')}' is not supported"}

        preds = self.predict(items)
        input_tokens = 0
        for name, p in zip(names, preds):
            input_tokens += p["input_tokens"]
            if p["type"] == "noul":
                answers[name] = {"type": "noul", "noul": round(p["p_yes"], 4)}
            elif p["type"] == "score":
                levels = request["questions"][name]["criteria"]
                answers[name] = {
                    "type": "score",
                    "score": round(p["score"], 2),
                    "confidence": round(max(p["probs"].values()), 4),
                    "probabilities": {k: round(v, 4) for k, v in p["probs"].items()},
                    "legend": {str(i): desc for i, desc in enumerate(levels)},
                }
            else:
                probs = dict(sorted(p["probs"].items(), key=lambda kv: -kv[1]))
                best = next(iter(probs))
                answers[name] = {
                    "type": "choice",
                    "choice": best,
                    "probabilities": {k: round(v, 4) for k, v in probs.items()},
                    "confidence": round(probs[best], 4),
                }
        # зберігаємо порядок запитань із запиту
        answers = {name: answers[name] for name in request["questions"]}
        return {
            "model": MODEL_VERSION,
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
