# Mini-Jev: власна модель прийняття рішень

Домашнє завдання «Будуємо власну модель рішень». Модель отримує **текст** і **список запитань**
(разом із варіантами відповідей) і повертає **ймовірності** для кожної відповіді у форматі
`/v1/systemone`. Класи не зашиті в модель, вони приходять у запиті (zero-shot).

**Тема:** аналіз коротких англомовних текстів: відгуки, звернення клієнтів банку, новини, емоційні
дописи. Модель відповідає на запитання на кшталт «Чи просить клієнт повернути кошти?» (noul),
«Яка команда має обробити запит?» (choice) або «Наскільки клієнт роздратований за шкалою 0–2?» (score).

**Підхід:** №4 з завдання, **encoder-only**. Fine-tuning енкодера
[Ettin-68M](https://huggingface.co/jhu-clsp/ettin-encoder-68m) (архітектура ModernBERT) разом із
головами логістичної регресії над усередненими векторами варіантів.

## Архітектура

```
[CLS] <|input|> {текст} <|question|> {запитання} <|choice|> {варіант 1} <|choice|> {варіант 2} ... [SEP]
                                   └──── span Q ────┘ └──── span 1 ───┘ └──── span 2 ───┘
                    │
              Ettin encoder (68M, fine-tuned)
                    │  контекстні вектори токенів
                    ▼
   mean(span) ──► Linear ──► sigmoid / softmax     (логістична регресія)
```

* **noul** (так/ні): усереднюємо вектори span-у запитання, далі `Linear → sigmoid` дає `P(так)`.
* **choice**: усереднюємо вектори кожного варіанту, далі спільний `Linear` дає логіт варіанту,
  а `softmax` по варіантах дає ймовірності. Кількість варіантів довільна.
* **score** (порядкова шкала): рівні шкали кодуються як варіанти з номером (`<|choice|> 0: Calm`,
  `<|choice|> 1: Annoyed`, ...). Окремий `Linear` (score-голова) дає логіт кожного рівня, `softmax` дає
  `P(рівень)`, а значення **score = Σ i·P(i)** є очікуваним рівнем, дробовим числом на шкалі `0..n-1`.
  Кількість рівнів довільна.
* Варіант кодується як `назва: опис критерію`. Опис необовʼязковий.
* Спецтокени `<|input|>`, `<|question|>` і `<|choice|>` додаються в токенізатор. Їхні ембединги
  ініціалізуються середнім ембедингом слів-підказок ("text input", "question", "option choice").
* Увесь запит обробляється за **один прохід енкодера**. Модель нічого не генерує
  (`output_tokens = 0`), а JSON-відповідь збирається кодом, тож її формат завжди правильний.

Код: [decision_model/model.py](decision_model/model.py).

## Дані

Синтетичний датасет зібрано з готових датасетів HuggingFace скриптом [build_data.py](build_data.py).
Кожен датасет перетворено на запитання трьох типів (noul, choice, score) за допомогою шаблонів-перефразувань.
Частина шаблонів має заперечення ("Is this review **negative**?"), щоб модель мусила читати запитання,
а не вгадувати задачу за текстом. Порядок варіантів перемішується, а їх кількість і опис варіюються.

| Задача | Джерело | noul | choice | score | Що питаємо |
|---|---|---|---|---|---|
| sst2 | SetFit/sst2 | ✓ | ✓ | | тональність відгуку на фільм |
| ag_news | fancyzhx/ag_news | ✓ | ✓ | | тема новини (3–4 варіанти) |
| emotion | dair-ai/emotion | ✓ | ✓ | | емоція автора (3–6 варіантів) |
| banking77 | PolyAI/banking77 | ✓ | ✓ | | тема банківського звернення (4–6 з 77 інтентів) |
| boolq | google/boolq | ✓ | | | довільне так/ні запитання до параграфа |
| sst5 | SetFit/sst5 | | | ✓ | наскільки позитивний / негативний відгук на фільм (5 або 3 рівні) |
| amazon | SetFit/amazon_reviews_multi_en | | | ✓ | рейтинг товару, задоволеність, серйозність скарги (5 або 3 рівні) |
| **tweet_offensive** *(held-out)* | cardiffnlp/tweet_eval | ✓ | | | чи образливий твіт |
| **yelp** *(held-out)* | SetFit/yelp_review_full | ✓ | | ✓ | чи задоволений клієнт закладу; оцінка закладу 1–5 |
| **tweet_sentiment** *(held-out)* | cardiffnlp/tweet_eval | | ✓ | ✓ | negative / **neutral** / positive, як вибір і як шкала 0–2 |

Розміри: **train 31 500**, **val 1 100**, **test 5 300** (з них score: 6 000 / 200 / 1 400). Held-out задачі
є лише в тесті, тому на них перевіряється **zero-shot** узагальнення: нові домени, нові запитання і новий
клас `neutral`.

Score-запитання варіюються, щоб модель читала саме шкалу, а не запамʼятовувала задачу:
* шкала має **5 або 3 рівні** (3-рівнева отримується злиттям рівнів 0–1 / 2 / 3–4);
* ~35% запитань мають **обернену шкалу** («How negative is this review?» або «How serious is the
  complaint?»), де рівень 0 означає найкращий відгук, і мітка перевертається відповідно;
* описи рівнів формулюються по-різному («Very negative … Very positive», «Hated it … Loved it»,
  «1 star: terrible … 5 stars: excellent»).

Приклад рядка `data/train.jsonl`:

```json
{"task": "ag_news", "heldout": false, "state": "Oil prices hit a record high ...",
 "question": {"type": "choice", "instructions": "Which section of a newspaper does this story belong to?",
              "criteria": {"business": "Markets, finance and trade", "sports": "", "world": "Politics and world affairs"}},
 "label": "business"}
{"task": "sst5", "heldout": false, "state": "these people are really going to love the piano teacher .",
 "question": {"type": "score", "instructions": "How positive is this review?",
              "criteria": ["Very negative", "Negative", "Neutral or mixed", "Positive", "Very positive"]},
 "label": 4}
```

### Навчання score

Score-голова навчається сумою двох доданків ([train.py](train.py)):

* **cross-entropy** по рівнях, яка вчить правильний рівень;
* **порядковий штраф** `((E[рівень] − y) / (n − 1))²`, через який помилка на сусідній рівень коштує
  менше, ніж помилка на протилежний кінець шкали. Так модель враховує, що рівні впорядковані.

## Метрики та бенчмарки

Скрипт [evaluate.py](evaluate.py) порівнює чотири моделі:

| Модель | Опис |
|---|---|
| `chance` | noul дає найчастішу відповідь з train, choice дає рівномірний розподіл, score завжди дає середній рівень шкали |
| `frozen_encoder_lr` | «чистий» підхід 4 **без** fine-tuning: замороджений Ettin + `sklearn.LogisticRegression` ([train_baseline.py](train_baseline.py)) |
| `mini-jev` | наша модель: fine-tuned Ettin-68M + LR-голови |
| `llm_zero_shot (qwen3.5:4b)` | підхід 1: zero-shot промпт до локальної LLM через Ollama; відповідь генерується текстом і парситься |

Метрики:

* **Accuracy**: загальна, in-domain, held-out (zero-shot), окремо для noul, choice і score, і по кожній задачі.
* Для **score** також рахуються **accuracy ±1** (argmax не далі одного рівня від правильного),
  **MAE** очікуваного значення score у рівнях і **MAE/(n−1)**, тобто MAE, нормована на довжину шкали,
  щоб порівнювати 3- і 5-рівневі шкали.
* **Кількість згенерованих токенів** (`output tokens`), а також вхідних токенів.
* Затримка на одне запитання і частка відповідей у **валідному форматі**.

LLM повільна, тому всі моделі порівнюються на спільній стратифікованій підвибірці
(по 50 запитань на кожну задачу і тип). Наші моделі додатково оцінено на повному тесті.

### Результати

Ettin-68M, 2 епохи, 31.5k прикладів, Apple M2 Max (MPS), близько 12.5 хв тренування.
Повні таблиці лежать у [results/benchmark.md](results/benchmark.md).

**Порівняння всіх моделей на спільній підвибірці (800 запитань, по 50 на кожну задачу і тип):**

| Модель | Accuracy | In-domain | Held-out (zero-shot) | noul | choice | score | Валідний формат | Вхідні токени | **Згенеровані токени** | мс/запитання |
|---|---|---|---|---|---|---|---|---|---|---|
| chance | 0.380 | 0.365 | 0.412 | 0.489 | 0.300 | 0.290 | 100% | – | 0 | – |
| frozen encoder + LR | 0.530 | 0.607 | 0.360 | 0.623 | 0.584 | 0.300 | 100% | 70 | **0** | 4 |
| **mini-jev** | **0.789** | **0.856** | 0.640 | **0.866** | **0.840** | **0.590** | **100%** | 70 | **0** | **4** (батч) / 34 (по одному) |
| qwen3.5:4b zero-shot | 0.730 | 0.756 | **0.672** | 0.843 | 0.732 | 0.530 | 96.8% | 124 | 1.42 | 191 |

**Повний тест (5 300 запитань)** для моделей без LLM:

| Модель | Accuracy | In-domain | Held-out | noul | choice | score |
|---|---|---|---|---|---|---|
| chance | 0.389 | 0.383 | 0.398 | 0.520 | 0.307 | 0.266 |
| frozen encoder + LR | 0.531 | 0.589 | 0.434 | 0.630 | 0.565 | 0.327 |
| **mini-jev** | **0.757** | **0.848** | **0.606** | **0.851** | **0.812** | **0.538** |

**Score (порядкова шкала):**

| Модель | Набір | Accuracy | Accuracy ±1 | MAE (рівні) | MAE / (n−1) |
|---|---|---|---|---|---|
| chance (середній рівень) | повний тест | 0.266 | 0.791 | 0.942 | 0.303 |
| frozen encoder + LR | повний тест | 0.327 | 0.704 | 0.935 | 0.304 |
| **mini-jev** | повний тест | **0.538** | **0.948** | **0.536** | **0.179** |
| mini-jev | підвибірка | 0.590 | 0.955 | 0.507 | 0.170 |
| qwen3.5:4b zero-shot | підвибірка | 0.530 | 0.955 | 0.510 | 0.175 |

Mini-jev на score-задачах, повний тест:

| Група | n | Accuracy | Accuracy ±1 | MAE / (n−1) |
|---|---|---|---|---|
| sst5 (in-domain) | 300 | 0.583 | 0.947 | 0.153 |
| amazon (in-domain) | 300 | 0.583 | 0.933 | 0.163 |
| yelp 1–5★ (held-out) | 400 | 0.450 | 0.935 | 0.155 |
| tweet_sentiment 0–2 (held-out) | 400 | 0.558 | 0.973 | 0.235 |
| пряма шкала, in-domain | 393 | 0.597 | 0.965 | 0.149 |
| обернена шкала («How negative…»), in-domain | 207 | 0.556 | 0.894 | 0.175 |

**Висновки:**

1. **Fine-tuning обовʼязковий.** Той самий енкодер без дотреновування з LR зверху дає лише 0.53,
   а на score майже не відрізняється від chance (MAE/(n−1) 0.304 проти 0.303). Після fine-tuning
   виходить 0.76 загалом і 0.179 для score.
2. **Mini-Jev точніша за LLM у 4B параметрів на знайомих задачах** (0.86 проти 0.76 in-domain). Вона
   при цьому в 60 разів менша (68M), у ~6 разів швидша на одному запитанні і в ~50 разів швидша в батчі.
3. **Score працює на рівні LLM.** Точний рівень модель вгадує в 54–59% випадків, а в 95% помиляється
   не більше ніж на один рівень. Середня похибка близько пів рівня (MAE 0.51 на підвибірці, у qwen3.5:4b
   0.51). На 5-рівневих шкалах точне влучання в рівень 0.51, на 3-рівневих 0.77 (in-domain). Для
   5-рівневих шкал це складно навіть для людей: SST-5 вважається важким бенчмарком, і великі
   fine-tuned моделі там дають близько 55–60%.
4. **Модель читає шкалу, а не лише текст.** На обернених шкалах, де рівень 0 означає «дуже позитивно»,
   похибка лише трохи вища, ніж на прямих (0.175 проти 0.149), і значно нижча за chance (~0.30).
   Якби модель ігнорувала напрям шкали, на обернених шкалах вона була б гіршою за chance.
5. **Zero-shot для score.** На Yelp, домені, якого не було в навчанні, нормована похибка 0.155, майже
   як in-domain. Найгірше на tweet_sentiment (0.235): нейтральний середній рівень для твітів важко
   відрізнити, і тут модель лише трохи краща за chance, який завжди ставить середній рівень (0.265).
6. **Згенеровані токени.** Mini-Jev не генерує нічого (`output_tokens = 0`): усі ймовірності, зокрема
   розподіл по рівнях шкали, виходять з одного проходу енкодера. LLM генерує в середньому 1.4 токена з
   вимкненим thinking і повертає лише один рівень без розподілу ймовірностей, а з увімкненим thinking
   (за замовчуванням у qwen3.5) таких токенів сотні.
7. **Формат.** 3.2% відповідей LLM довелося визнати невалідними. Здебільшого це ag_news: модель
   відповідала `business: Business, economy, companies` замість ключа варіанту. У Mini-Jev формат
   правильний за побудовою.
8. **Додавання score не зашкодило іншим типам.** На тих самих noul- і choice-запитаннях in-domain
   accuracy 0.907 (у v0.1 без score було 0.904), held-out 0.674 (було 0.663).
9. Найслабші задачі: `boolq` (0.77, довільні запитання до параграфа потребують reading comprehension)
   і held-out `tweet_offensive` / `tweet_sentiment` (0.49–0.62).

## Етапи

| Етап | Статус |
|---|---|
| **Noul** (yes/no запитання), обовʼязково | зроблено |
| **Multi-choice** запитання, бажано | зроблено (довільна кількість варіантів, опис критеріїв) |
| \* Score data type | зроблено (довільна кількість рівнів, `score` = очікуваний рівень, `probabilities`, `legend`) |
| \* Constrained decoding | не робив (encoder-only нічого не генерує, тож формат і так правильний) |
| \* Well-calibrated confidence / calibration metrics | не робив (`confidence` поки дорівнює максимальній ймовірності) |

## Як запустити

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python build_data.py        # 1. дані -> data/*.jsonl
python train.py             # 2. fine-tuning Mini-Jev -> checkpoints/mini-jev  (~15 хв на M2 Max)
python train_baseline.py    # 3. бейзлайн frozen encoder + LR -> checkpoints/frozen-lr
python evaluate.py          # 4. бенчмарк -> results/benchmark.{json,md}
                            #    (потрібна Ollama з qwen3.5:4b; або --no-llm)
streamlit run app.py        # 5. UI
```

Використання з Python:

```python
from decision_model import DecisionModel

model = DecisionModel.load("checkpoints/mini-jev")
model.answer({
    "state": "I was charged twice for my subscription, please refund the extra payment.",
    "questions": {
        "department": {"type": "choice", "instructions": "Which team should handle this request?",
                       "criteria": {"billing": "Payments, refunds", "technical": "Bugs, outages",
                                    "sales": "Pricing, new contracts", "other": "Everything else"}},
        "wants_refund": {"type": "noul", "instructions": "Is the customer explicitly asking for a refund?"},
        "frustration": {"type": "score", "instructions": "How frustrated is the customer?",
                        "criteria": ["Calm, neutral tone", "Moderately unhappy",
                                     "Very angry or threatening to leave"]},
    },
})
# -> "frustration": {"type": "score", "score": 1.38, "confidence": 0.5023,
#                    "probabilities": {"0": 0.1229, "1": 0.3748, "2": 0.5023},
#                    "legend": {"0": "Calm, neutral tone", "1": "Moderately unhappy", ...}}
```

## Структура

```
build_data.py              дані
decision_model/model.py    модель, кодування входу, answer() у форматі /v1/systemone
decision_model/baselines.py  chance / frozen encoder + LR / LLM через Ollama
decision_model/data.py     завантаження JSONL, перевірка правильності, похибки score
train.py                   fine-tuning
train_baseline.py          бейзлайн без fine-tuning
evaluate.py                метрики та бенчмарки
app.py                     Streamlit UI (спробувати модель, бенчмарки, перегляд даних і помилок)
results/                   benchmark.json, benchmark.md, predictions/*.jsonl
```

## Обмеження

* Ettin і всі датасети англомовні, тому модель розрахована на англійські тексти. Для української
  мови треба замінити енкодер на мультимовний (`--encoder`) і додати україномовні дані.
* `confidence` не калібрувався (це завдання із зірочкою). Для score `confidence` дорівнює ймовірності
  найімовірнішого рівня.
* Score вчився лише на шкалах тональності й задоволеності (відгуки). Для шкал іншої природи, як
  «frustration» із прикладу в завданні, модель переносить це розуміння: спокійний текст отримує 0.07,
  а лист із погрозою піти отримує 1.48 з 2. Проте сильно роздратований і помірно незадоволений клієнт
  розрізняються слабко. Тут допомогли б дані зі шкалами емоційної інтенсивності.
