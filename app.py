"""Streamlit UI для Mini-Jev.

    streamlit run app.py
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from decision_model import DecisionModel
from decision_model.data import DATA_DIR, load_split

ROOT = Path(__file__).parent
CHECKPOINT = ROOT / "checkpoints" / "mini-jev"
BENCH = ROOT / "results" / "benchmark.json"
BAR_COLOR = "#257de0"  # одна серія – один колір, легенда не потрібна

EXAMPLES = {
    "Звернення в підтримку (як у завданні)": {
        "state": "Hello! I was charged twice for my monthly subscription. Please refund the extra payment. "
                 "The account works fine, but I haven't been able to reach you by phone for three days.",
        "questions": {
            "department": {"type": "choice", "instructions": "Which team should handle this request?",
                           "criteria": {"billing": "Invoices, payments, refunds",
                                        "technical": "Bugs, outages, system errors",
                                        "sales": "Pricing, new contracts", "other": "Everything else"}},
            "wants_refund": {"type": "noul", "instructions": "Is the customer explicitly asking for a refund?"},
            "frustration": {"type": "score", "instructions": "How frustrated is the customer?",
                            "criteria": ["Calm, neutral tone", "Moderately unhappy",
                                         "Very angry or threatening to leave"]},
        },
    },
    "Відгук на товар (score)": {
        "state": "The blender works, but it's much louder than I expected and the lid started leaking after "
                 "a week. For this price I expected better.",
        "questions": {
            "rating": {"type": "score", "instructions": "What rating would this customer give?",
                       "criteria": ["1 star: terrible", "2 stars: poor", "3 stars: average", "4 stars: good",
                                    "5 stars: excellent"]},
            "complaint": {"type": "score", "instructions": "How serious is the customer's complaint?",
                          "criteria": ["No complaint", "Minor remark", "Serious complaint"]},
            "defect": {"type": "noul", "instructions": "Does the customer report a defect?"},
        },
    },
    "Відгук на фільм": {
        "state": "The plot was predictable and the acting wooden, but the soundtrack almost saved it. Almost.",
        "questions": {
            "positive": {"type": "noul", "instructions": "Did the reviewer like the movie?"},
            "rating": {"type": "score", "instructions": "How positive is this review?",
                       "criteria": ["Very negative", "Negative", "Neutral or mixed", "Positive", "Very positive"]},
            "aspect": {"type": "choice", "instructions": "What does the reviewer praise?",
                       "criteria": {"acting": "", "plot": "", "music": "Soundtrack, score", "nothing": ""}},
        },
    },
    "Банківський запит": {
        "state": "My card still hasn't arrived and it's been two weeks since I ordered it.",
        "questions": {
            "topic": {"type": "choice", "instructions": "Which support topic fits this message best?",
                      "criteria": {"card_arrival": "card arrival", "lost_or_stolen_card": "lost or stolen card",
                                   "exchange_rate": "exchange rate", "top_up_failed": "top up failed"}},
            "urgent": {"type": "noul", "instructions": "Is the customer worried about a delay?"},
        },
    },
    "Новина": {
        "state": "Apple shares rose 4% after the company reported record iPhone sales in the fourth quarter.",
        "questions": {
            "topic": {"type": "choice", "instructions": "What is the topic of this news article?",
                      "criteria": {"world": "", "sports": "", "business": "Markets, companies",
                                   "science_tech": "Science and technology"}},
            "good_news": {"type": "noul", "instructions": "Is this good news for the company?"},
        },
    },
}


@st.cache_resource
def get_model():
    return DecisionModel.load(CHECKPOINT)


def parse_criteria(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if line.strip():
            key, _, desc = line.partition(":")
            out[key.strip()] = desc.strip()
    return out


def criteria_to_text(criteria: dict) -> str:
    return "\n".join(f"{k}: {v}" if v else k for k, v in criteria.items())


def prob_chart(probs: dict, title: str, sort_by_prob: bool = True):
    df = pd.DataFrame({"варіант": list(probs), "ймовірність": list(probs.values())})
    st.vega_lite_chart(df, {
        "title": title,
        "mark": {"type": "bar", "color": BAR_COLOR, "cornerRadiusEnd": 4, "height": {"band": 0.7}},
        "encoding": {
            "y": {"field": "варіант", "type": "nominal", "sort": "-x" if sort_by_prob else None, "title": None,
                  "axis": {"labelLimit": 300}},
            "x": {"field": "ймовірність", "type": "quantitative", "scale": {"domain": [0, 1]},
                  "axis": {"format": ".0%", "grid": True, "gridOpacity": 0.3}},
            "tooltip": [{"field": "варіант"}, {"field": "ймовірність", "format": ".1%"}],
        },
    }, use_container_width=True)


# Сторінки
def page_try():
    if not CHECKPOINT.exists():
        st.error("Немає натренованої моделі. Запустіть `python train.py`.")
        return
    preset = st.selectbox("Приклад", list(EXAMPLES))
    ex = EXAMPLES[preset]
    mode = st.radio("Режим вводу", ["Форма", "JSON-запит"], horizontal=True)

    if mode == "JSON-запит":
        raw = st.text_area("Запит /v1/systemone", json.dumps({"model": "mini-jev", **ex}, indent=2,
                                                            ensure_ascii=False), height=420, key=f"json-{preset}")
        try:
            request = json.loads(raw)
        except json.JSONDecodeError as e:
            st.error(f"Невалідний JSON: {e}")
            return
    else:
        state = st.text_area("Текст (state)", ex["state"], height=100, key=f"state-{preset}")
        n = st.number_input("Кількість запитань", 1, 6, len(ex["questions"]), key=f"n-{preset}")
        preset_qs = list(ex["questions"].items())
        questions = {}
        for i in range(int(n)):
            name0, q0 = preset_qs[i] if i < len(preset_qs) else (f"q{i + 1}", {"type": "noul", "instructions": ""})
            with st.container(border=True):
                c1, c2 = st.columns([1, 1])
                name = c1.text_input("Назва", name0, key=f"name-{preset}-{i}")
                types = ["noul", "choice", "score"]
                qtype = c2.selectbox("Тип", types, index=types.index(q0["type"]), key=f"type-{preset}-{i}")
                instr = st.text_input("Запитання (instructions)", q0["instructions"], key=f"instr-{preset}-{i}")
                q = {"type": qtype, "instructions": instr}
                if qtype == "choice":
                    crit = st.text_area("Варіанти: по одному на рядок, `ключ: опис`",
                                        criteria_to_text(q0.get("criteria", {})), key=f"crit-{preset}-{i}")
                    q["criteria"] = parse_criteria(crit)
                elif qtype == "score":
                    levels0 = q0.get("criteria") if isinstance(q0.get("criteria"), list) else []
                    crit = st.text_area("Рівні шкали: по одному на рядок, від найменшого (0) до найбільшого",
                                        "\n".join(levels0), key=f"levels-{preset}-{i}")
                    q["criteria"] = [line.strip() for line in crit.splitlines() if line.strip()]
                questions[name] = q
        request = {"model": "mini-jev", "state": state, "questions": questions}

    if st.button("Отримати рішення", type="primary"):
        bad = [n for n, q in request["questions"].items()
               if q["type"] in ("choice", "score") and len(q.get("criteria", [])) < 2]
        if bad:
            st.error(f"Для choice і score потрібно щонайменше 2 варіанти / рівні: {', '.join(bad)}")
            return
        resp = get_model().answer(request)
        st.caption(f"{resp['model']} · input tokens: {resp['usage']['input_tokens']} · "
                   f"output tokens: {resp['usage']['output_tokens']} · {resp['latency_ms']} ms")
        for name, a in resp["answers"].items():
            q = request["questions"][name]
            with st.container(border=True):
                st.markdown(f"**{name}** — {q['instructions']}")
                if a["type"] == "noul":
                    p = a["noul"]
                    st.metric("P(так)", f"{p:.1%}", "так" if p >= 0.5 else "ні",
                              delta_color="normal" if p >= 0.5 else "inverse")
                    st.progress(p)
                elif a["type"] == "choice":
                    st.metric("Рішення", a["choice"], f"confidence {a['confidence']:.1%}", delta_color="off")
                    prob_chart(a["probabilities"], "")
                elif a["type"] == "score":
                    n = len(a["legend"])
                    best = max(a["probabilities"], key=a["probabilities"].get)
                    st.metric("Score", f"{a['score']:.2f} з {n - 1}",
                              f"найімовірніше: {best} · {a['legend'][best]} ({a['confidence']:.1%})",
                              delta_color="off")
                    st.progress(min(1.0, a["score"] / (n - 1)))
                    prob_chart({f"{k} · {a['legend'][k]}": v for k, v in a["probabilities"].items()}, "",
                               sort_by_prob=False)
                else:
                    st.warning(a.get("error"))
        with st.expander("JSON відповіді"):
            st.json(resp)


def page_bench():
    if not BENCH.exists():
        st.info("Ще немає результатів. Запустіть `python evaluate.py`.")
        return
    b = json.loads(BENCH.read_text())
    md = (ROOT / "results" / "benchmark.md")
    st.markdown(f"Тест: **{b['test_size']}** запитань; підвибірка для LLM: **{b['subset_size']}**; "
                f"пристрій: `{b['device']}`")

    cols = {"overall": "accuracy", "in_domain": "in-domain", "heldout": "held-out (zero-shot)", "noul": "noul",
            "choice": "choice", "score": "score", "format_valid": "valid format", "avg_input_tokens": "input tokens",
            "avg_output_tokens": "output tokens", "ms_per_question": "ms/question",
            "ms_per_question_batch1": "ms/question (batch=1)"}

    def table(d):
        return pd.DataFrame({n: {v: m.get(k) for k, v in cols.items()} for n, m in d.items()}).T

    st.subheader("Підвибірка: усі моделі, включно з LLM")
    sub = table(b["llm_subset"])
    acc = sub["accuracy"].astype(float).reset_index().rename(columns={"index": "модель"})
    st.vega_lite_chart(acc, {
        "mark": {"type": "bar", "color": BAR_COLOR, "cornerRadiusEnd": 4, "height": {"band": 0.6}},
        "encoding": {
            "y": {"field": "модель", "type": "nominal", "sort": "-x", "title": None,
                  "axis": {"labelLimit": 300}},
            "x": {"field": "accuracy", "type": "quantitative", "scale": {"domain": [0, 1]},
                  "axis": {"format": ".0%", "gridOpacity": 0.3}},
            "tooltip": [{"field": "модель"}, {"field": "accuracy", "format": ".1%"}],
        },
    }, use_container_width=True)
    st.dataframe(sub, use_container_width=True)

    st.subheader("Score: порядкова шкала (підвибірка)")
    st.caption("accuracy ±1 – argmax не далі одного рівня від правильного; MAE – середня похибка "
               "очікуваного значення score у рівнях; MAE/(n-1) – нормована на довжину шкали.")
    score_cols = {"score": "accuracy", "score_within1": "accuracy ±1", "score_mae": "MAE",
                  "score_nmae": "MAE / (n-1)"}
    st.dataframe(pd.DataFrame({n: {v: m.get(k) for k, v in score_cols.items()}
                               for n, m in b["llm_subset"].items()}).T, use_container_width=True)
    detail = {(n, g): d for n, m in b["llm_subset"].items() for g, d in m.get("score_detail", {}).items()}
    if detail:
        st.dataframe(pd.DataFrame(detail).T, use_container_width=True)

    st.subheader("Accuracy по задачах (підвибірка)")
    st.dataframe(pd.DataFrame({n: m["per_task"] for n, m in b["llm_subset"].items()}), use_container_width=True)

    st.subheader("Повний тест (моделі без LLM)")
    st.dataframe(table(b["full_test"]), use_container_width=True)
    if md.exists():
        with st.expander("benchmark.md"):
            st.markdown(md.read_text())


def page_data():
    if not (DATA_DIR / "train.jsonl").exists():
        st.info("Запустіть `python build_data.py`.")
        return
    rows = []
    for split in ("train", "val", "test"):
        for ex in load_split(split):
            rows.append({"split": split, "task": ex["task"], "type": ex["question"]["type"],
                         "heldout": ex["heldout"]})
    df = pd.DataFrame(rows)
    st.dataframe(df.groupby(["task", "type", "heldout", "split"]).size().unstack("split").fillna(0).astype(int),
                 use_container_width=True)

    split = st.selectbox("Спліт", ["train", "val", "test"], index=2)
    data = load_split(split)
    task = st.selectbox("Задача", sorted({e["task"] for e in data}))
    exs = [e for e in data if e["task"] == task]
    only_err = False
    preds = ROOT / "results" / "predictions" / "mini-jev.jsonl"
    if split == "test" and preds.exists():
        only_err = st.checkbox("Показати лише помилки Mini-Jev")
        p = {r["id"]: r for r in map(json.loads, preds.open())}
        if only_err:
            exs = [e for e in exs if not p[e["id"]]["correct"]]
        for e in exs:
            e["_pred"] = p[e["id"]]["pred"]
    st.caption(f"{len(exs)} прикладів")
    for e in exs[:15]:
        with st.container(border=True):
            st.markdown(f"**{e['question']['instructions']}** · правильна відповідь: `{e['label']}`")
            st.write(e["state"][:600])
            if e["question"]["type"] in ("choice", "score"):
                st.caption("Варіанти: " + ", ".join(e["question"]["criteria"]))
            if "_pred" in e:
                st.json(e["_pred"], expanded=False)


st.set_page_config(page_title="Mini-Jev", layout="wide")
st.title("Mini-Jev — модель прийняття рішень")
st.caption("Encoder-only (Ettin-68M) + логістична регресія над усередненими векторами варіантів. "
           "Модель навчена на англійських текстах.")
tab1, tab2, tab3 = st.tabs(["Спробувати", "Бенчмарки", "Дані"])
with tab1:
    page_try()
with tab2:
    page_bench()
with tab3:
    page_data()
