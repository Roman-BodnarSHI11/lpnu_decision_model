# Benchmark (mps)

## Повний тест (5300 запитань)

| model | accuracy | in-domain | held-out (zero-shot) | noul | choice | score | valid format | input tokens | output tokens | ms/question | ms/question (batch=1) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chance | 0.389 | 0.383 | 0.398 | 0.520 | 0.307 | 0.266 | 1.000 | 0.0 | 0.0 | 0.0 |  |
| frozen_encoder_lr | 0.531 | 0.589 | 0.434 | 0.630 | 0.565 | 0.327 | 1.000 | 73.1 | 0.0 | 4.14 |  |
| mini-jev | 0.757 | 0.848 | 0.606 | 0.851 | 0.812 | 0.538 | 1.000 | 73.1 | 0.0 | 3.97 | 33.61 |

## Підвибірка для порівняння з LLM (800 запитань)

| model | accuracy | in-domain | held-out (zero-shot) | noul | choice | score | valid format | input tokens | output tokens | ms/question | ms/question (batch=1) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chance | 0.380 | 0.365 | 0.412 | 0.489 | 0.300 | 0.290 | 1.000 | 0.0 | 0.0 | 0.0 |  |
| frozen_encoder_lr | 0.530 | 0.607 | 0.360 | 0.623 | 0.584 | 0.300 | 1.000 | 69.7 | 0.0 | 4.14 |  |
| mini-jev | 0.789 | 0.856 | 0.640 | 0.866 | 0.840 | 0.590 | 1.000 | 69.7 | 0.0 | 3.97 | 33.61 |
| llm_zero_shot (qwen3.5:4b) | 0.730 | 0.756 | 0.672 | 0.843 | 0.732 | 0.530 | 0.968 | 123.8 | 1.42 | 190.95 |  |

## Accuracy по задачах (підвибірка)

| model | ag_news/choice | ag_news/noul | amazon/score | banking77/choice | banking77/noul | boolq/noul | emotion/choice | emotion/noul | sst2/choice | sst2/noul | sst5/score | tweet_offensive/noul | tweet_sentiment/choice | tweet_sentiment/score | yelp/noul | yelp/score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chance | 0.300 | 0.480 | 0.160 | 0.220 | 0.360 | 0.680 | 0.240 | 0.480 | 0.400 | 0.520 | 0.180 | 0.460 | 0.340 | 0.580 | 0.440 | 0.240 |
| frozen_encoder_lr | 0.640 | 0.740 | 0.340 | 0.760 | 0.740 | 0.620 | 0.600 | 0.800 | 0.540 | 0.480 | 0.420 | 0.500 | 0.380 | 0.200 | 0.480 | 0.240 |
| mini-jev | 0.960 | 0.960 | 0.700 | 0.920 | 0.980 | 0.740 | 0.900 | 0.940 | 0.860 | 0.920 | 0.540 | 0.560 | 0.560 | 0.540 | 0.960 | 0.580 |
| llm_zero_shot (qwen3.5:4b) | 0.740 | 0.780 | 0.620 | 0.820 | 0.780 | 0.920 | 0.620 | 0.820 | 0.880 | 0.900 | 0.440 | 0.720 | 0.600 | 0.540 | 0.980 | 0.520 |

## Score: повний тест

| model | score accuracy | accuracy ±1 | MAE (рівні) | MAE / (n-1) |
|---|---|---|---|---|
| chance | 0.266 | 0.791 | 0.942 | 0.303 |
| frozen_encoder_lr | 0.327 | 0.704 | 0.935 | 0.304 |
| mini-jev | 0.538 | 0.948 | 0.536 | 0.179 |

## Score: підвибірка

| model | score accuracy | accuracy ±1 | MAE (рівні) | MAE / (n-1) |
|---|---|---|---|---|
| chance | 0.290 | 0.780 | 0.930 | 0.295 |
| frozen_encoder_lr | 0.300 | 0.705 | 0.921 | 0.301 |
| mini-jev | 0.590 | 0.955 | 0.507 | 0.170 |
| llm_zero_shot (qwen3.5:4b) | 0.530 | 0.955 | 0.510 | 0.175 |

## Score по групах (підвибірка)

| model | n | accuracy ±1 | MAE | MAE / (n-1) |
|---|---|---|---|---|
| chance · amazon/score | 50 | 0.680 | 1.160 | 0.365 |
| chance · score_heldout | 100 | 0.800 | 0.790 | 0.250 |
| chance · score_in_domain | 100 | 0.760 | 1.070 | 0.340 |
| chance · sst5/score | 50 | 0.840 | 0.980 | 0.315 |
| chance · tweet_sentiment/score | 50 | 1.000 | 0.420 | 0.210 |
| chance · yelp/score | 50 | 0.600 | 1.160 | 0.290 |
| frozen_encoder_lr · amazon/score | 50 | 0.600 | 1.052 | 0.338 |
| frozen_encoder_lr · score_heldout | 100 | 0.740 | 0.852 | 0.284 |
| frozen_encoder_lr · score_in_domain | 100 | 0.670 | 0.990 | 0.318 |
| frozen_encoder_lr · sst5/score | 50 | 0.740 | 0.927 | 0.298 |
| frozen_encoder_lr · tweet_sentiment/score | 50 | 0.780 | 0.567 | 0.283 |
| frozen_encoder_lr · yelp/score | 50 | 0.700 | 1.137 | 0.284 |
| mini-jev · amazon/score | 50 | 0.960 | 0.444 | 0.144 |
| mini-jev · score_heldout | 100 | 0.940 | 0.542 | 0.196 |
| mini-jev · score_in_domain | 100 | 0.970 | 0.472 | 0.143 |
| mini-jev · sst5/score | 50 | 0.980 | 0.501 | 0.142 |
| mini-jev · tweet_sentiment/score | 50 | 0.960 | 0.484 | 0.242 |
| mini-jev · yelp/score | 50 | 0.920 | 0.600 | 0.150 |
| llm_zero_shot (qwen3.5:4b) · amazon/score | 50 | 0.940 | 0.400 | 0.135 |
| llm_zero_shot (qwen3.5:4b) · score_heldout | 100 | 0.980 | 0.490 | 0.185 |
| llm_zero_shot (qwen3.5:4b) · score_in_domain | 100 | 0.930 | 0.530 | 0.165 |
| llm_zero_shot (qwen3.5:4b) · sst5/score | 50 | 0.920 | 0.660 | 0.195 |
| llm_zero_shot (qwen3.5:4b) · tweet_sentiment/score | 50 | 0.960 | 0.500 | 0.250 |
| llm_zero_shot (qwen3.5:4b) · yelp/score | 50 | 1.000 | 0.480 | 0.120 |
