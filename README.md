# ⚡ Load Forecasting Service

Forecasts tomorrow's hourly electricity demand for the PJM East grid zone and serves it through a FastAPI service with Prometheus metrics and drift monitoring.

| | |
|---|---|
| **Accuracy** | 5.30% MAPE at 24 h ahead (best naive baseline: 6.93%) |
| **Tested on** | 6 consecutive out-of-sample years, 2012–2018 |
| **Latency** | 39 ms per 24-hour forecast |
| **Stack** | Python · scikit-learn HistGradientBoosting · FastAPI · Prometheus · Docker |

![fold MAPE](reports/fold_mape.png)

## Quick start

```bash
pip install -e ".[dev]"
make all          # download data, backtest, train, export artefacts (~15 min, 4 cores)
loadfc serve      # or: docker compose up --build   (brings up Prometheus too)
```

```bash
curl -s localhost:8000/forecast -H 'Content-Type: application/json' \
  -d '{"history": [{"timestamp": "2018-06-01 00:00:00", "load_mw": 31000}, ...], "steps": 24}'
```

| Endpoint | What it does |
|---|---|
| `POST /forecast` | send recent load, get the next hours back |
| `GET /health` | liveness + which model is loaded |
| `GET /drift` | PSI and KS of recent requests vs training data |
| `GET /metrics` | Prometheus metrics |

Bad input gets a **422** instead of a guess: history too short, gaps, duplicate timestamps, or asking for more steps than the model's horizon. The error says which rule was broken. I'd much rather the service fail loudly than return a plausible-looking number built on bad input.

## How good is it?

Six expanding-window folds: train on everything before a cut-off, test on the next unseen year. Horizon 24 h.

| Model | MAE (MW) | MAPE | MASE | Peak-hour MAE | MAPE spread |
|---|---:|---:|---:|---:|---:|
| **Gradient boosting** | **1695** | **5.30%** | **0.574** | **2010** | ±0.36 |
| Seasonal naive (1 day) | 2199 | 6.93% | 0.745 | 2507 | ±0.38 |
| Seasonal naive (1 week) | 3255 | 10.08% | 1.101 | 3939 | ±0.73 |

That's a 24% relative improvement over "same hour yesterday". Here it is per year, so you can see it isn't one lucky year:

| Test year | GBM | Naive (1d) | Naive (1w) |
|---|---:|---:|---:|
| 2012–13 | 4.82% | 6.50% | 9.14% |
| 2013–14 | 5.41% | 7.45% | 10.15% |
| 2014–15 | 5.28% | 6.99% | 9.76% |
| 2015–16 | 4.90% | 6.42% | 9.41% |
| 2016–17 | 5.48% | 6.92% | 10.77% |
| 2017–18 | 5.90% | 7.32% | 11.22% |

A few notes on the metrics:

- **MASE** is the one I'd judge on. It scales error by a seasonal-naive forecast's error on the *training* data, so 0.574 means about 43% less error than naive, and it doesn't depend on units or load level. MAPE is there because the industry uses it, but it blows up when load is low.
- **Peak-hour MAE** covers hours 17–20, the evening peak, which is when operators set reserves and buy spot power.
- **Spread across folds** is included because a mean over 6 folds without its spread only tells half the story.

![error by hour](reports/error_by_hour.png)

## Three ways to fool yourself (and what I did about them)

**1. The naive baseline is already strong.** "Same hour yesterday" gets 6.93%. Comparing against a mean or a linear trend makes any model look good.

**2. Lag leakage.** A day-ahead forecast is made before the day starts, so the freshest real value is at least 24 h old. If you give the model `lag_1`, you get an amazing MAPE and a model you can't deploy. The feature builder raises an error instead of warning:

```python
>>> FeatureSpec(horizon=24, lag_offsets=(0,), absolute_lags=(1,)).validate()
LeakageError: lags [1] are shorter than the 24 hour forecast horizon;
those values are not observable when the forecast is issued
```

**3. One test split = one year.** Demand grew through the 2000s and then flattened (efficiency, rooftop solar). That's why I use rolling-origin evaluation instead.

## Data

Real PJM East hourly metered load: **145,366 rows, Jan 2002 – Aug 2018, 14.5–62.0 GW**. Timestamps are naive local time, so both daylight-saving artefacts are in there:

```
145366 raw rows spanning 2002-01-01 to 2018-08-03;
4 duplicate timestamps averaged (DST fall-back),
30 hours absent from the grid, 30 interpolated, 0 left missing
```

If a row is missing or doubled, a lag computed by row offset stops being 24 hours. So the series is put onto a complete hourly grid and lags are taken by timestamp.

Gaps only get filled if the **whole run** is short. Watch out for `Series.interpolate(limit=n)` here: on a 10-hour outage it fills the first `n` hours and leaves the rest, so half the gap ends up invented. I measure each run first and only fill the short ones.

![load profile](reports/load_profile.png)

## Features & model

There are 27 features, all known at forecast time:

- lags at 24–26, 47–49, 168 and 336 h
- rolling mean / std / min / max over 24 h and 168 h windows
- week-on-week delta
- calendar: hour, weekday, month, day-of-year as sin/cos (so hour 23 sits next to hour 0), plus weekend and US federal holiday flags. These are allowed past the lag rule because holidays are known years in advance.

**Model:** gradient boosting with an absolute-error objective.

- *Why trees?* 145k rows × 27 tabular features is classic tree territory. It trains in seconds on a CPU, and permutation importance makes it explainable.
- *Why absolute error?* Heat waves and storms create extreme days, and with squared loss a few of them drag the whole fit. The reported metric is MAE anyway.

Permutation importance (extra MW of MAE when a feature is shuffled):

| Feature | MW |
|---|---:|
| `lag_24h` | 4895 |
| `dayofweek_sin` | 418 |
| `dayofweek_cos` | 395 |
| `lag_168h` | 336 |
| `roll_min_24h` | 322 |
| `dayofyear_cos` | 307 |

Yesterday's load dominates, which is a good sanity check (I'd be worried if `month_sin` came out on top). After that come weekday/weekend, last week and the yearly cycle.

![importance](reports/importance.png)

> **Note:** computing this importance takes **7 s** with native threads capped at 2 and **over 100 minutes** uncapped. Same work; the difference is OpenMP spin-wait across hundreds of tiny predictions. `importances()` caps the threads itself, because the uncapped version just looks like a hang.

## Drift monitoring

Every request goes into a ring buffer. `/drift` compares it with the training distribution using **PSI** and a **two-sample KS test**, and the worst PSI is exported as a Prometheus gauge. Bands: < 0.10 stable, 0.10–0.25 moderate, > 0.25 significant.

As a test I sent a history taken entirely from June to a model trained on all months:

```json
{"status": "significant", "worst_feature": "month_cos", "worst_psi": 12.97}
```

Drift can't tell you the model is *wrong*, only that the inputs no longer look like the training data. That's still a good reason to go and check.

## Load test

On 4 CPU cores against the running service (`scripts/loadtest.py`):

| | |
|---|---|
| Single request, 24 h forecast | **39 ms** |
| 200 requests @ concurrency 8 | 15.1 req/s, **p50 525 ms**, p95 645 ms, 0 failures |

The jump from 39 ms to 525 ms is the GIL. Feature building is CPU-bound, so concurrent requests queue up. In production you'd run one worker per core behind a load balancer.

## What I'd add next

- [ ] **Weather.** This is the big one. Load is driven mostly by temperature, and the dataset only has load. Adding a temperature feed would be the single biggest improvement.
- [ ] More horizons (1 h to 7 days), with multiple models or a direct multi-horizon setup
- [ ] Prediction intervals via quantile regression (reserve planning needs ranges)
- [ ] Data after 2018. It hasn't seen COVID-era demand, which is exactly what drift monitoring should catch.
- [ ] Monitor actual forecast error once real load comes in, not only input drift

## Project structure

```
src/loadfc/
  data.py       download, DST handling, gap policy
  features.py   leakage-safe features (raises, doesn't warn)
  baselines.py  seasonal naive with horizon guard
  model.py      gradient boosting + permutation importance
  backtest.py   rolling-origin evaluation
  metrics.py    MAE, RMSE, MAPE, MASE, peak-hour MAE
  drift.py      PSI + KS
  service.py    FastAPI, Prometheus, /drift
  plots.py      figures
  cli.py        `loadfc <stage>`
scripts/loadtest.py   latency percentiles against a live service
tests/                70 tests (leakage + refusal cases included)
```

Run `pytest` for the tests. MIT license.
