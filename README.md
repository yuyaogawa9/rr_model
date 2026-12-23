# rr_model: Return Rate Model

Forecasts how each auto lease ends: **return, payoff, default or loss** (total losses and other
terminations). It is a competing-risk model: each month a lease stays open or ends in one of the
four ways, so the chances always add up to 100%.

The main driver is **severity**, market value / contract residual - 1, with the market value from
[uvpm](https://github.com/yuyaogawa9/uvpm).

## Use it

The trained model comes with the package. This repo is private, so installing needs GitHub access.

```bash
pip install -e ".[dev]"
export MASTER_DATASET_PATH=/path/to/master_dataset.parquet   # built by auto_abs_lease

python -m rr_model.training train                          # backtest, release check, save (11 min)
python -m rr_model.training score --out scores.parquet     # lifetime chances, every active lease
python -m rr_model.training table --out return_rates.csv   # rates by severity, maker and term
pytest
```

```python
from rr_model.data import load_leases
from rr_model.model import ReturnRateModel

model = ReturnRateModel.load()
leases = load_leases().tail(1000)
model.score(leases)      # lifetime chance of each outcome, one row per lease
model.forecast(leases)   # the same by month, with severity
```

`lease-simulator` runs the model live through `new_lease_rates`. To release a new model, raise
`version` in `pyproject.toml`, commit it with the new `model.pkl`, and update the commit named in the
simulator's `requirements.txt`.

| Module | Contents |
|---|---|
| `rr_model/data.py` | One row per lease, how it ended, and the months it was observed |
| `rr_model/model.py` | `ReturnRateModel`: fit, score, forecast, new_lease_rates, save, load |
| `rr_model/training.py` | Backtest, release check, and the train, score and table commands |
| `rr_model/config.py` | Paths and settings |

## Model

| Part | What it does | Inputs |
|---|---|---|
| Timing (LightGBM) | Chance of a voluntary exit, default or loss this month | Severity, months to maturity, age, term, credit score, payment-to-income, residuals, incentives, MSRP, maker group, season |
| Choice (logistic + LightGBM) | Return or payoff, given a voluntary exit | A severity curve per maker group, the behavior index, and the inputs above except season |

The **behavior index** is one level per maker group and month: how willing customers are to return a
car at the same severity. In the forecast it closes 5% of the gap to its own average each month.

## Accuracy

The backtest stands at 12 past dates (every 6 months from January 2020), fits this model and uvpm on
what was known then, and forecasts how 12,000 open leases end. The benchmark is a table by maker from
the 36 months before. Averages over the 8 dates since January 2022:

| | 12 months ahead | | 36 months ahead | |
|---|---|---|---|---|
| | Model | Table | Model | Table |
| Miss in the overall share returned, points | **1.3** | 4.7 | **2.5** | 9.0 |
| Ranking returns, AUC | **0.90** | 0.88 | **0.84** | 0.82 |
| Ranking defaults, AUC | **0.76** | 0.62 | **0.79** | 0.68 |

**Including 2020-21, the 36-month miss is 11.3 points** (table: 16.0). Nothing here foresaw the 2021
price boom: from January 2021 the model forecast 48% returned and 11% were. Most of that error came
from the market value forecast, not from customer behavior.

The behavior settings were chosen on these same dates, so expect slightly larger errors. `train` saves
nothing unless the model beats the table on all of these measures.

## Limits

- **Sale prices exist only for returned cars.** The value of bought cars is an estimate, probably too
  low. If so, the true return rate at a given severity is higher than shown.
- **The return table assumes behavior goes back to its 2017-26 average.** This was the most accurate
  choice in testing, but matters for Toyota: at zero severity the table says 23% for a new 36-month
  lease, against 5% today. Toyota returns were over-forecast (5.9% against 2.7%).
- **Nissan is the reverse:** 25% for a new lease against 50% today, and returns were under-forecast
  (17% against 20%).
- **Electric vehicles** default more than forecast (1.5% against 0.8%), and uvpm has overvalued them.
- **Defaults have been rising** and recent forecasts were too low: 0.6-0.7% against 0.8-1.1% over 36
  months from the 2024-25 dates.
- **Severity uses uvpm's 12-month value for younger cars,** which uvpm does not cover.

## Data handling

- **Makers:** Ford, GM, Nissan and Toyota, with their electric vehicles as a fifth group.
  Mercedes-Benz never reports returns, and VW/Audi use the return code for some buyouts.
- **Leases still open when their trust closed count as open.** Trusts close about two years after they
  start, with 10-20% of leases left, mostly near maturity. Counting only leases with a recorded outcome
  would bias the return rate.
- **One row per lease.** Leases filed under two trusts are merged. Those with a single report were
  never followed and are left out.
- **Returns sold for exactly the contract residual are counted as payoffs.**
- **"Default" is the repossession code.** These customers have low credit scores, leave 11-17 months
  early, and most have charge-offs of around $20,000.
