"""
Backtests, checks and trains the model, and scores the active leases.

    python -m rr_model.training train
    python -m rr_model.training score --out scores.parquet
    python -m rr_model.training table --out return_rates.csv

The backtest stands at past dates, fits both this model and uvpm on what was known then, and
forecasts how the open leases end. The benchmark is a table by maker group from the 36 months
before: monthly exit rates by months to maturity, and return rates by severity.
"""

import argparse
import logging

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from uvpm.data import auction_sales, load_vehicles
from uvpm.model import RetentionModel

from rr_model.config import MASTER_DATASET_PATH, MONTHS_PAST_MATURITY, RANDOM_STATE
from rr_model.data import GROUPS, OUTCOMES, add_month_features, load_leases, sample_months
from rr_model.model import ReturnRateModel

FIRST_ORIGIN = 240               # January 2020, in months since January 2000
CHECK_FROM = 264                 # January 2022: the release check skips the 2020-21 price boom
ORIGIN_STEP = 6
HORIZONS = [12, 36]
MONTHS_PER_KIND = 300_000        # lease-months sampled for each fit
TEST_LEASES = 12_000
TABLE_MONTHS = 36
CHUNK = 20_000
TABLE_TERMS = [24, 36, 39, 48]   # almost no recent leases have other terms
TABLE_SEVERITIES = np.arange(-3, 4) / 10
TABLE_FIRST_ORIGINATION = "2025-01-01"
TABLE_LEASES = 1_000             # leases sampled per row; rows with fewer than MIN_LEASES are left out
MIN_LEASES = 100

log = logging.getLogger(__name__)


def benchmark_hazards(
    leases: pd.DataFrame, origin: int, uvpm: RetentionModel, rows: pd.DataFrame,
) -> pd.DataFrame:
    """Monthly chance of each outcome for `rows`, from tables by maker group."""
    start = origin - TABLE_MONTHS
    seen = leases[(leases["entry"] < origin) & (leases["exit"] >= start)]
    months = sample_months(seen.assign(entry=seen["entry"].clip(lower=start)), origin, 200_000)
    bucket = lambda df: (df["maturity"] - df["month"]).clip(-MONTHS_PAST_MATURITY, TABLE_MONTHS)
    keys = [months["group"], bucket(months).rename("bucket")]
    weight = months["weight"]
    exposure = weight.groupby(keys).sum()
    voluntary = months["outcome"].isin(["return", "payoff"])
    rate = lambda hit: (weight * hit).groupby(keys).sum() / exposure
    rates = pd.DataFrame({"voluntary": rate(voluntary), "default": rate(months["outcome"] == "default"),
                          "loss": rate(months["outcome"] == "loss")})

    nearest = lambda severity: (severity * 10).round().clip(-3, 3)
    exits = add_month_features(months[voluntary], uvpm)
    returned = (exits["outcome"] == "return").astype(float)
    share = returned.groupby([exits["group"], nearest(exits["severity"])]).mean()

    rows = rows.assign(bucket=bucket(rows), nearest=nearest(rows["severity"]))
    rates = rates.reindex(pd.MultiIndex.from_frame(rows[["group", "bucket"]])).fillna(0)
    chosen = share.reindex(pd.MultiIndex.from_frame(rows[["group", "nearest"]])).fillna(returned.mean())
    voluntary_rate = rates["voluntary"].to_numpy()
    return pd.DataFrame({
        "return": voluntary_rate * chosen.to_numpy(), "payoff": voluntary_rate * (1 - chosen.to_numpy()),
        "default": rates["default"].to_numpy(), "loss": rates["loss"].to_numpy(),
    }, index=rows.index)


def chain(rows: pd.DataFrame, hazards: pd.DataFrame, last: pd.Series) -> pd.DataFrame:
    """Chance of each outcome up to month `last` of each lease."""
    still_open = (1 - hazards.sum(axis=1)).groupby(rows["lease"]).cumprod()
    before = still_open.groupby(rows["lease"]).shift(fill_value=1.0)
    in_window = rows["month"].to_numpy() <= last.loc[rows["lease"]].to_numpy()
    return hazards.mul(before * in_window, axis=0).groupby(rows["lease"]).sum().reindex(last.index)


def backtest(leases: pd.DataFrame, sales: pd.DataFrame, data_end: int) -> pd.DataFrame:
    """One row per origin, horizon, model and test lease: forecast chances and what happened."""
    results = []
    for origin in range(FIRST_ORIGIN, data_end - min(HORIZONS) + 2, ORIGIN_STEP):
        uvpm = RetentionModel().fit(sales[sales["sale_month"] < origin])
        model = ReturnRateModel().fit(sample_months(leases, origin, MONTHS_PER_KIND), uvpm)
        test = leases[(leases["entry"] < origin) & (leases["exit"] >= origin)]
        test = test.sample(min(TEST_LEASES, len(test)), random_state=RANDOM_STATE)
        months = model.months(test, origin)
        hazards = {"model": model.hazards(months),
                   "table by maker": benchmark_hazards(leases, origin, uvpm, months)}
        for horizon in HORIZONS:
            # Compare only over the months each lease could be observed
            last = test["trust_end"].clip(upper=min(origin + horizon - 1, data_end))
            last = np.minimum(last, test["maturity"] + MONTHS_PAST_MATURITY)
            actual = test["outcome"].where(test["exit"] <= last)
            for name, hazard in hazards.items():
                results.append(chain(months, hazard, last).assign(
                    actual=actual, group=test["group"], origin=origin, horizon=horizon, model=name))
        log.info("Forecast from %s", pd.Period("2000-01", freq="M") + origin)
    return pd.concat(results, ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """
    By horizon and model, averaged over origins:
      return_level_error   average miss in the share of leases returned
      return_brier         average squared error of each lease's chance of return
      return_auc, default_auc   how well leases are ranked (0.5 is random, 1 is perfect)
    """
    def measure(df: pd.DataFrame) -> pd.Series:
        returned, defaulted = df["actual"] == "return", df["actual"] == "default"
        return pd.Series({
            "return_level_error": abs(df["return"].mean() - returned.mean()),
            "return_brier": ((df["return"] - returned) ** 2).mean(),
            "return_auc": roc_auc_score(returned, df["return"]),
            "default_auc": roc_auc_score(defaulted, df["default"]),
        })
    columns = [*OUTCOMES, "actual"]
    by_origin = results.groupby(["horizon", "model", "origin"])[columns].apply(measure)
    return by_origin.groupby(["horizon", "model"]).mean()


def levels(results: pd.DataFrame, by: str) -> pd.DataFrame:
    """Forecast and actual share of each outcome."""
    df = results[results["model"] == "model"]
    forecast = df.groupby(["horizon", by])[OUTCOMES].mean()
    actual = pd.get_dummies(df["actual"])[OUTCOMES].groupby([df["horizon"], df[by]]).mean()
    return pd.concat({"forecast": forecast, "actual": actual}, axis=1).swaplevel(axis=1)[OUTCOMES]


def check_release(summary: pd.DataFrame) -> None:
    """Stop the release unless the model beats the table on both ranking and level."""
    model, table = summary.xs("model", level="model"), summary.xs("table by maker", level="model")
    problems = []
    for column in ["return_level_error", "return_brier"]:
        if (model[column] >= table[column]).any():
            problems.append(f"{column} is not better than the table by maker")
    for column in ["return_auc", "default_auc"]:
        if (model[column] <= table[column]).any():
            problems.append(f"{column} is not better than the table by maker")
    if problems:
        raise SystemExit("Not released: " + "; ".join(problems))


def train(path: str) -> None:
    leases = load_leases(path)
    sales = auction_sales(load_vehicles(path))
    data_end = int(sales["sale_month"].max())     # the last month with complete postings
    log.info("%s leases", f"{len(leases):,}")
    results = backtest(leases, sales, data_end)
    recent = results[results["origin"] >= CHECK_FROM]
    summary = summarize(recent)
    print("All origins\n", summarize(results).round(4).to_string())
    print("\nSince 2022\n", summary.round(4).to_string())
    print("\nShares by origin\n", levels(results, "origin").round(3).to_string())
    print("\nShares by maker group since 2022\n", levels(recent, "group").round(3).to_string())
    check_release(summary)
    model = ReturnRateModel().fit(
        sample_months(leases, data_end + 1, MONTHS_PER_KIND), RetentionModel.load())
    print(f"\nSaved {model.save()}")


def score(path: str, out: str) -> None:
    """Chance of each outcome for every lease still reporting."""
    model = ReturnRateModel.load()
    leases = load_leases(path)
    active = leases[(leases["status"] == "active") & (leases["exit"] >= model.last_month)]
    active = active.reset_index(drop=True)
    writer = None
    for first in range(0, len(active), CHUNK):
        part = active.iloc[first:first + CHUNK]
        columns = ["assetNumber", "make_model", "group", "originationDate", "originalLoanTerm"]
        table = pa.Table.from_pandas(part[columns].join(model.score(part)), preserve_index=False)
        writer = writer or pq.ParquetWriter(out, table.schema)
        writer.write_table(table)
    writer.close()
    log.info("Scored %s active leases to %s", f"{len(active):,}", out)


def new_lease_table(model: ReturnRateModel, leases: pd.DataFrame) -> pd.DataFrame:
    """
    Rates for a lease written now, by maker group ("ALL" is every maker) and term.

    The columns named by severity are the return rate of leases that reach maturity. default and
    loss are lifetime rates before any early return or payoff. Typical recent leases are used,
    as if they started the month after the data ends.
    """
    start = model.last_month + 1
    recent = leases[leases["originationDate"] >= TABLE_FIRST_ORIGINATION]
    rows = []
    for term in TABLE_TERMS:
        for group in [*GROUPS, "ALL"]:
            typical = recent[(recent["originalLoanTerm"] == term)
                             & ((recent["group"] == group) | (group == "ALL"))]
            if len(typical) < MIN_LEASES:
                continue
            typical = typical.sample(min(TABLE_LEASES, len(typical)), random_state=RANDOM_STATE)
            typical = typical.reset_index(drop=True).assign(start_month=start, maturity=start + term)
            months = model.months(typical, start)
            months = months[months["to_maturity"] >= 0]
            survived = (1 - model.hazards(months)[["default", "loss"]]).groupby(months["lease"]).prod()
            curve = model.return_curve(typical, start + term, TABLE_SEVERITIES)
            rows.append({"group": group, "term": term, **curve, **(1 - survived.mean())})
    return pd.DataFrame(rows).round(4)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "score", "table"])
    parser.add_argument("--master-dataset-path", default=MASTER_DATASET_PATH)
    parser.add_argument("--out", help="output file for score and table")
    args = parser.parse_args()
    if args.command == "train":
        train(args.master_dataset_path)
    elif args.command == "score":
        score(args.master_dataset_path, args.out or "scores.parquet")
    else:
        table = new_lease_table(ReturnRateModel.load(), load_leases(args.master_dataset_path))
        table.to_csv(args.out or "return_rates.csv", index=False)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
