"""Етап "Дані": збирає датасет для моделі рішень з готових датасетів HuggingFace.

Кожен класифікаційний датасет перетворюється на запитання трьох типів:
  * noul   – так/ні запитання ("Is this review positive?")
  * choice – вибір одного варіанту зі списку, який передається у вхідних даних
  * score  – оцінка за впорядкованою шкалою рівнів (0, 1, 2, ...), рівні описані у запиті

Формат одного прикладу (JSONL):
  {"task": "sst2", "heldout": false, "state": "...",
   "question": {"type": "noul", "instructions": "..."}, "label": true}
  {"task": "ag_news", "heldout": false, "state": "...",
   "question": {"type": "choice", "instructions": "...", "criteria": {"sports": "...", ...}},
   "label": "sports"}
  {"task": "sst5", "heldout": false, "state": "...",
   "question": {"type": "score", "instructions": "...", "criteria": ["Very negative", ..., "Very positive"]},
   "label": 3}

Запитання генеруються з кількох шаблонів-перефразувань (і з запереченнями),
щоб модель вчилась читати запитання, а не запамʼятовувати задачу.
Задачі з heldout=true потрапляють тільки в тест – це перевірка zero-shot.

Запуск:  python build_data.py  ->  data/train.jsonl, data/val.jsonl, data/test.jsonl
"""
import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset

SEED = 42
OUT = Path(__file__).parent / "data"

# Скільки прикладів брати: (train, val, test) для кожної пари задача/тип
SIZES = {
    ("sst2", "noul"): (2500, 100, 300),
    ("sst2", "choice"): (1500, 100, 300),
    ("ag_news", "noul"): (2500, 100, 300),
    ("ag_news", "choice"): (2500, 100, 300),
    ("emotion", "noul"): (3000, 100, 300),
    ("emotion", "choice"): (2500, 100, 300),
    ("banking77", "noul"): (3000, 100, 300),
    ("banking77", "choice"): (3000, 100, 300),
    ("boolq", "noul"): (5000, 100, 300),
    # held-out задачі: лише тест
    ("tweet_offensive", "noul"): (0, 0, 400),
    ("yelp", "noul"): (0, 0, 400),
    ("tweet_sentiment", "choice"): (0, 0, 400),
    # score (порядкова шкала)
    ("sst5", "score"): (3000, 100, 300),
    ("amazon", "score"): (3000, 100, 300),
    ("yelp", "score"): (0, 0, 400),             # held-out
    ("tweet_sentiment", "score"): (0, 0, 400),  # held-out
}

rng = random.Random(SEED)


# ----------------------------------------------------------------------------- шаблони
SST2_POS_Q = [
    "Is this review positive?",
    "Did the reviewer like the movie?",
    "Does the author express a favorable opinion?",
    "Would the reviewer recommend this film?",
    "Is the reviewer satisfied?",
]
SST2_NEG_Q = [
    "Is this review negative?",
    "Did the reviewer dislike the movie?",
    "Is the author disappointed?",
    "Does the reviewer criticize the film?",
]
SST2_CHOICE_Q = [
    "What is the sentiment of this review?",
    "How does the reviewer feel about the movie?",
    "What is the overall opinion of the author?",
]
SST2_CRITERIA = [
    {"positive": "The reviewer liked it", "negative": "The reviewer did not like it"},
    {"good": "Favorable, praising opinion", "bad": "Unfavorable, critical opinion"},
    {"liked": "", "disliked": ""},
    {"recommend": "The author would recommend it", "avoid": "The author would not recommend it"},
]

AG_LABELS = ["World", "Sports", "Business", "Sci/Tech"]
AG_TOPIC = {  # фрази для noul-запитань
    "World": ["international politics", "world affairs", "global news and diplomacy"],
    "Sports": ["sports", "a sports event", "athletes and games"],
    "Business": ["business", "the economy and companies", "finance and markets"],
    "Sci/Tech": ["science or technology", "technology companies and gadgets", "science and research"],
}
AG_NOUL_Q = [
    "Is this news article about {}?",
    "Does this text cover {}?",
    "Is the main topic of this story {}?",
]
AG_CHOICE_Q = [
    "What is the topic of this news article?",
    "Which section of a newspaper does this story belong to?",
    "What is this text mainly about?",
]
AG_CRITERIA = {  # ключ -> варіанти опису
    "World": ("world", ["World news, international politics", "Politics and world affairs", ""]),
    "Sports": ("sports", ["Sports, games, athletes", "Sport events and results", ""]),
    "Business": ("business", ["Business, economy, companies", "Markets, finance and trade", ""]),
    "Sci/Tech": ("science_tech", ["Science and technology", "Tech companies, software, research", ""]),
}

EMO_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
EMO_ADJ = {
    "sadness": ["sad", "unhappy", "down or depressed"],
    "joy": ["happy", "joyful", "cheerful"],
    "love": ["in love", "affectionate", "loving or caring"],
    "anger": ["angry", "irritated", "furious or annoyed"],
    "fear": ["afraid", "scared", "anxious or worried"],
    "surprise": ["surprised", "amazed", "astonished"],
}
EMO_NOUL_Q = ["Is the author {}?", "Does the writer feel {}?", "Does this text sound {}?"]
EMO_CHOICE_Q = [
    "What emotion does the author express?",
    "How does the writer feel?",
    "Which feeling best describes this text?",
]
EMO_DESC = {
    "sadness": "Sad, unhappy, hurt",
    "joy": "Happy, joyful, pleased",
    "love": "Love, affection, caring",
    "anger": "Angry, irritated, annoyed",
    "fear": "Afraid, anxious, nervous",
    "surprise": "Surprised, amazed, shocked",
}

BANK_NOUL_Q = [
    "Is the customer asking about {}?",
    "Does this message concern {}?",
    "Is this request related to {}?",
]
BANK_CHOICE_Q = [
    "What is the customer's request about?",
    "Which support topic fits this message best?",
    "Which category should this banking query be routed to?",
]

# held-out
OFF_POS_Q = ["Is this tweet offensive or insulting?", "Does this message contain offensive language?"]
OFF_NEG_Q = ["Is this tweet polite and non-offensive?"]
YELP_POS_Q = ["Is the customer satisfied with the business?", "Did the customer have a good experience?"]
YELP_NEG_Q = ["Is the customer unhappy with the service?", "Is this a complaint?"]
TWS_Q = ["What is the sentiment of this tweet?", "How does the author of this tweet feel?"]
TWS_CRITERIA = {"negative": "Negative, critical or upset", "neutral": "Neutral, factual, no clear emotion",
                "positive": "Positive, happy or approving"}

# score: шкали рівнів (від "найменше" до "найбільше" за змістом запитання).
# Кожна шкала задана для 5 рівнів; 3-рівневі версії отримуються злиттям 0-1 / 2 / 3-4.
SST5_UP_Q = ["How positive is this review?", "How much did the reviewer like the movie?",
             "Rate the reviewer's opinion of the film."]
SST5_UP_SCALES = [
    (["Very negative", "Negative", "Neutral or mixed", "Positive", "Very positive"],
     ["Negative", "Neutral or mixed", "Positive"]),
    (["Hated it", "Disliked it", "Mixed feelings", "Liked it", "Loved it"],
     ["Disliked it", "Mixed feelings", "Liked it"]),
]
SST5_DOWN_Q = ["How negative is this review?", "How disappointed is the reviewer?"]
SST5_DOWN_SCALES = [
    (["Very positive", "Positive", "Neutral or mixed", "Negative", "Very negative"],
     ["Positive", "Neutral or mixed", "Negative"]),
    (["Not disappointed at all, loved it", "Slightly disappointed", "Somewhat disappointed",
      "Disappointed", "Extremely disappointed"],
     ["Not disappointed", "Somewhat disappointed", "Very disappointed"]),
]
AMZ_UP_Q = ["How satisfied is the customer with the product?", "What rating would this customer give?",
            "Rate the customer's satisfaction."]
AMZ_UP_SCALES = [
    (["1 star: terrible", "2 stars: poor", "3 stars: average", "4 stars: good", "5 stars: excellent"],
     ["Bad", "Average", "Good"]),
    (["Very dissatisfied", "Dissatisfied", "Neutral", "Satisfied", "Very satisfied"],
     ["Unhappy", "Okay", "Happy"]),
]
AMZ_DOWN_Q = ["How unhappy is the customer?", "How serious is the customer's complaint?"]
AMZ_DOWN_SCALES = [
    (["No complaint, happy customer", "Minor remark", "Moderate complaint", "Serious complaint",
      "Very angry, product is useless"],
     ["No complaint", "Some complaints", "Strong complaint"]),
]
# held-out
YELP_SCORE_Q = ["How would the customer rate this business?", "How good was the customer's experience?"]
YELP_SCORE_SCALE = ["Awful experience", "Bad experience", "Average", "Good experience", "Excellent experience"]
TWS_SCORE_Q = ["How positive is this tweet?", "Rate the mood of the tweet."]
TWS_SCORE_SCALE = ["Negative", "Neutral", "Positive"]


def humanize_intent(name: str) -> str:
    return name.replace("_", " ").replace("?", "").strip().lower()


def noul(task, text, instructions, label, heldout=False):
    return {"task": task, "heldout": heldout, "state": text.strip(),
            "question": {"type": "noul", "instructions": instructions}, "label": bool(label)}


def choice(task, text, instructions, criteria: dict, label, heldout=False):
    items = list(criteria.items())
    rng.shuffle(items)  # порядок варіантів не має значення
    return {"task": task, "heldout": heldout, "state": text.strip(),
            "question": {"type": "choice", "instructions": instructions, "criteria": dict(items)},
            "label": label}


def score(task, text, instructions, levels: list, label: int, heldout=False):
    return {"task": task, "heldout": heldout, "state": text.strip(),
            "question": {"type": "score", "instructions": instructions, "criteria": list(levels)},
            "label": int(label)}


def five_to_three(level: int) -> int:
    return 0 if level <= 1 else (1 if level == 2 else 2)


def gen_score5(task, text, level, up_q, up_scales, down_q, down_scales):
    """level 0..4 (від найгіршого до найкращого). Випадково: 5 чи 3 рівні, пряма чи обернена шкала."""
    down = rng.random() < 0.35  # обернена шкала: "How negative ...", рівні йдуть від кращого до гіршого
    q = rng.choice(down_q if down else up_q)
    five, three = rng.choice(down_scales if down else up_scales)
    if down:
        level = 4 - level
    if rng.random() < 0.3:
        return score(task, text, q, three, five_to_three(level))
    return score(task, text, q, five, level)


# ----------------------------------------------------------------------------- генератори
def gen_sst2(row, kind):
    pos = row["label"] == 1
    if kind == "noul":
        if rng.random() < 0.6:
            return noul("sst2", row["text"], rng.choice(SST2_POS_Q), pos)
        return noul("sst2", row["text"], rng.choice(SST2_NEG_Q), not pos)
    crit = rng.choice(SST2_CRITERIA)
    keys = list(crit)
    return choice("sst2", row["text"], rng.choice(SST2_CHOICE_Q), crit, keys[0] if pos else keys[1])


def gen_ag(row, kind):
    gold = AG_LABELS[row["label"]]
    if kind == "noul":
        target = gold if rng.random() < 0.5 else rng.choice([l for l in AG_LABELS if l != gold])
        q = rng.choice(AG_NOUL_Q).format(rng.choice(AG_TOPIC[target]))
        return noul("ag_news", row["text"], q, target == gold)
    labels = [gold] + rng.sample([l for l in AG_LABELS if l != gold], k=rng.choice([2, 3]))
    crit = {AG_CRITERIA[l][0]: rng.choice(AG_CRITERIA[l][1]) for l in labels}
    return choice("ag_news", row["text"], rng.choice(AG_CHOICE_Q), crit, AG_CRITERIA[gold][0])


def gen_emotion(row, kind):
    gold = EMO_LABELS[row["label"]]
    if kind == "noul":
        target = gold if rng.random() < 0.5 else rng.choice([l for l in EMO_LABELS if l != gold])
        q = rng.choice(EMO_NOUL_Q).format(rng.choice(EMO_ADJ[target]))
        return noul("emotion", row["text"], q, target == gold)
    labels = [gold] + rng.sample([l for l in EMO_LABELS if l != gold], k=rng.randint(2, 5))
    crit = {l: (EMO_DESC[l] if rng.random() < 0.7 else "") for l in labels}
    return choice("emotion", row["text"], rng.choice(EMO_CHOICE_Q), crit, gold)


def gen_banking(row, kind, names):
    gold = names[row["label"]]
    if kind == "noul":
        target = gold if rng.random() < 0.5 else rng.choice([n for n in names if n != gold])
        q = rng.choice(BANK_NOUL_Q).format(humanize_intent(target))
        return noul("banking77", row["text"], q, target == gold)
    labels = [gold] + rng.sample([n for n in names if n != gold], k=rng.randint(3, 5))
    crit = {humanize_intent(l).replace(" ", "_"): humanize_intent(l) for l in labels}
    return choice("banking77", row["text"], rng.choice(BANK_CHOICE_Q), crit,
                  humanize_intent(gold).replace(" ", "_"))


def gen_boolq(row, kind):
    q = row["question"].strip()
    q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
    return noul("boolq", row["passage"], q, row["answer"])


def gen_offensive(row, kind):
    off = row["label"] == 1
    if rng.random() < 0.7:
        return noul("tweet_offensive", row["text"], rng.choice(OFF_POS_Q), off, heldout=True)
    return noul("tweet_offensive", row["text"], rng.choice(OFF_NEG_Q), not off, heldout=True)


def gen_yelp(row, kind):
    good = row["label"] >= 3  # 4-5 зірок; 1-2 зірки = погано (3 зірки відкидаємо)
    if rng.random() < 0.6:
        return noul("yelp", row["text"], rng.choice(YELP_POS_Q), good, heldout=True)
    return noul("yelp", row["text"], rng.choice(YELP_NEG_Q), not good, heldout=True)


def gen_tweet_sentiment(row, kind):
    gold = ["negative", "neutral", "positive"][row["label"]]
    return choice("tweet_sentiment", row["text"], rng.choice(TWS_Q), TWS_CRITERIA, gold, heldout=True)


def gen_sst5(row, kind):
    return gen_score5("sst5", row["text"], row["label"], SST5_UP_Q, SST5_UP_SCALES, SST5_DOWN_Q, SST5_DOWN_SCALES)


def gen_amazon(row, kind):
    return gen_score5("amazon", row["text"], row["label"], AMZ_UP_Q, AMZ_UP_SCALES, AMZ_DOWN_Q, AMZ_DOWN_SCALES)


def gen_yelp_any(row, kind):
    if kind == "score":
        return score("yelp", row["text"], rng.choice(YELP_SCORE_Q), YELP_SCORE_SCALE, row["label"], heldout=True)
    return gen_yelp(row, kind)


def gen_tweet_sentiment_any(row, kind):
    if kind == "score":
        return score("tweet_sentiment", row["text"], rng.choice(TWS_SCORE_Q), TWS_SCORE_SCALE, row["label"],
                     heldout=True)
    return gen_tweet_sentiment(row, kind)


# ----------------------------------------------------------------------------- збірка
def take(ds, n, offset=0):
    idx = list(range(len(ds)))
    random.Random(SEED + offset).shuffle(idx)
    return [ds[i] for i in idx[:n]]


def main():
    OUT.mkdir(exist_ok=True)
    splits = {"train": [], "val": [], "test": []}

    sst2 = load_dataset("SetFit/sst2")
    ag = load_dataset("fancyzhx/ag_news")
    emo = load_dataset("dair-ai/emotion", "split")
    bank = load_dataset("PolyAI/banking77")
    bank_names = bank["train"].features["label"].names
    boolq = load_dataset("google/boolq")
    off = load_dataset("cardiffnlp/tweet_eval", "offensive")
    tws = load_dataset("cardiffnlp/tweet_eval", "sentiment")
    yelp_all = load_dataset("SetFit/yelp_review_full", split="test").filter(lambda r: len(r["text"]) < 1200)
    yelp = yelp_all.filter(lambda r: r["label"] != 2)
    sst5 = load_dataset("SetFit/sst5")
    amazon = load_dataset("SetFit/amazon_reviews_multi_en")

    # (джерело train/val, джерело test, генератор)
    sources = {
        "sst2": (sst2["train"], sst2["test"], gen_sst2),
        "ag_news": (ag["train"], ag["test"], gen_ag),
        "emotion": (emo["train"], emo["test"], gen_emotion),
        "banking77": (bank["train"], bank["test"], lambda r, k: gen_banking(r, k, bank_names)),
        "boolq": (boolq["train"], boolq["validation"], gen_boolq),
        "tweet_offensive": (None, off["test"], gen_offensive),
        "yelp": (None, yelp, gen_yelp_any),
        "tweet_sentiment": (None, tws["test"], gen_tweet_sentiment_any),
        "sst5": (sst5["train"], sst5["test"], gen_sst5),
        "amazon": (amazon["train"], amazon["test"], gen_amazon),
    }
    score_sources = {"yelp": yelp_all}  # для score беруться всі 5 рівнів, включно з 3 зірками

    for i, ((task, kind), (n_tr, n_va, n_te)) in enumerate(SIZES.items()):
        src_train, src_test, gen = sources[task]
        if kind == "score":
            src_test = score_sources.get(task, src_test)
        if n_tr + n_va:
            rows = take(src_train, n_tr + n_va, offset=i)
            splits["train"] += [gen(r, kind) for r in rows[:n_tr]]
            splits["val"] += [gen(r, kind) for r in rows[n_tr:]]
        splits["test"] += [gen(r, kind) for r in take(src_test, n_te, offset=100 + i)]

    for name, rows in splits.items():
        rng.shuffle(rows)
        for j, r in enumerate(rows):
            r["id"] = f"{name}-{j}"
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats = Counter((r["task"], r["question"]["type"]) for r in rows)
        print(f"{name}: {len(rows)} прикладів")
        for (t, k), c in sorted(stats.items()):
            print(f"    {t:16s} {k:7s} {c}")


if __name__ == "__main__":
    main()
