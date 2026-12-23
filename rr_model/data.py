"""
Prepares master_dataset.parquet for the model.

  load_leases()    one row per lease: features, months observed, and how it ended
  sample_months()  one row per lease and month, for fitting
  lease_months()   every month from a start date to the end of the forecast, for scoring
"""

import duckdb
import numpy as np
import pandas as pd
from uvpm.config import MAX_AGE, MIN_AGE
from uvpm.data import STATUS_PRIORITY, add_features, month_number
from uvpm.model import RetentionModel

from rr_model.config import MASTER_DATASET_PATH, MONTHS_PAST_MATURITY, RANDOM_STATE

# Mercedes-Benz never uses the return code, VW/Audi use it for some buyouts too
MAKERS = ["CHEVROLET", "GMC", "BUICK", "CADILLAC", "NISSAN", "INFINITI", "FORD", "LINC", "LINCOLN",
          "TOYOTA"]
GROUPS = ["EV", "FORD", "GM", "NISSAN", "TOYOTA"]
OUTCOMES = ["return", "payoff", "default", "loss"]   # loss: total losses and other terminations
STATUS_TO_OUTCOME = {"returned": "return", "payoff": "payoff", "repossessed": "default",
                     "other_termination": "loss"}

# As in uvpm, a vehicle filed under two trusts is one row. Rows with a single report were never
# followed, so they are left out. The earliest closing date of its trusts ends the observation.
LEASE_SQL = f"""
WITH filed AS (
    SELECT *, max(latestReportingDate) OVER (PARTITION BY cik) AS trustEnd
    FROM (SELECT cik, assetNumber, vehicleManufacturerName, vehicleModelName, vehicleModelYear,
                 vehicleValueAmount, originalLoanTerm, originationDate, status, terminationDate,
                 firstReportingDate, latestReportingDate, baseResidualAmount,
                 contractResidualAmount, originalLoanAmount, totalLiquidationProceeds,
                 obligorCreditScore, paymentToIncomePercentage
          FROM read_parquet(?)
          WHERE upper(trim(vehicleManufacturerName)) IN ({", ".join(f"'{m}'" for m in MAKERS)}))
)
SELECT assetNumber, vehicleManufacturerName, vehicleModelName, vehicleModelYear,
       vehicleValueAmount, originalLoanTerm,
       date_trunc('month', originationDate) AS originationDate,
       arg_min(status, list_position({STATUS_PRIORITY}, status)) AS status,
       min(terminationDate) AS terminationDate,
       min(firstReportingDate) AS firstReportingDate,
       max(latestReportingDate) AS latestReportingDate,
       min(trustEnd) AS trustEnd,
       max(baseResidualAmount) AS baseResidualAmount,
       max(contractResidualAmount) AS contractResidualAmount,
       max(originalLoanAmount) AS originalLoanAmount,
       max(totalLiquidationProceeds) AS totalLiquidationProceeds,
       max(obligorCreditScore) AS credit_score,
       max(paymentToIncomePercentage) AS payment_to_income
FROM filed
WHERE status <> 'pool_artifact'
  AND vehicleValueAmount BETWEEN 10000 AND 200000
  AND originationDate IS NOT NULL AND originalLoanTerm > 0
GROUP BY ALL
ORDER BY ALL
"""


def add_lease_features(df: pd.DataFrame) -> pd.DataFrame:
    """uvpm's vehicle features plus maturity, contract residual and cleaned credit fields."""
    df = add_features(df)
    df["maturity"] = (df["start_month"] + df["originalLoanTerm"]).astype(int)
    df["contract_residual"] = df["contractResidualAmount"] / df["vehicleValueAmount"]
    df["credit_score"] = df["credit_score"].where(df["credit_score"].between(300, 900))
    df["payment_to_income"] = df["payment_to_income"].where(df["payment_to_income"].between(0, 1))
    return df


def load_leases(path: str = MASTER_DATASET_PATH) -> pd.DataFrame:
    """
    One row per lease. `entry` and `exit` are the first and last month observed. `outcome` is
    empty if the lease was still open then, usually because its trust was closed.
    """
    df = add_lease_features(duckdb.execute(LEASE_SQL, [path]).df())
    df["outcome"] = df["status"].map(STATUS_TO_OUTCOME)
    # A return "sold" for exactly the contract residual is a buyout
    is_buyout = ((df["outcome"] == "return")
                 & ((df["totalLiquidationProceeds"] - df["contractResidualAmount"]).abs() < 1))
    df["outcome"] = df["outcome"].mask(is_buyout, "payoff")
    ended = df["outcome"].notna()
    df["entry"] = month_number(df["firstReportingDate"])
    df["exit"] = month_number(df["terminationDate"].where(ended, df["latestReportingDate"]))
    df["trust_end"] = month_number(df["trustEnd"])
    keep = ((df["exit"] >= df["entry"]) & df["contract_residual"].between(0.2, 1)
            & df["group"].isin(GROUPS))
    df = df[keep].reset_index(drop=True)
    return df.astype({"entry": int, "exit": int, "trust_end": int})


def add_month_features(rows: pd.DataFrame, uvpm: RetentionModel) -> pd.DataFrame:
    """Add severity and timing to lease rows that have a `month`."""
    age = rows["month"] - rows["start_month"]
    value = uvpm.predict(rows.assign(age=age.clip(MIN_AGE, MAX_AGE), sale_month=rows["month"]))
    return rows.assign(
        age=age,
        to_maturity=rows["maturity"] - rows["month"],
        season=rows["month"] % 12,
        market_value=value["retention"],
        severity=value["retention"] / rows["contract_residual"] - 1,
    )


def sample_months(leases: pd.DataFrame, before: int, count: int) -> pd.DataFrame:
    """
    Lease-months before month `before`, about `count` of each kind, with weights that undo the
    sampling: months with no event, voluntary exits (return or payoff), and all defaults and losses.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    leases = leases[leases["entry"] < before]
    ended = leases["outcome"].notna() & (leases["exit"] < before)
    events = leases[ended].assign(month=leases["exit"], weight=1.0)
    voluntary = events["outcome"].isin(["return", "payoff"])
    share = min(1.0, count / voluntary.sum())
    kept = events[voluntary].sample(frac=share, random_state=RANDOM_STATE).assign(weight=1 / share)

    last_open = np.where(ended, leases["exit"] - 1, leases["exit"].clip(upper=before - 1))
    open_months = np.maximum(last_open - leases["entry"] + 1, 0)
    ends = np.cumsum(open_months)
    draws = np.sort(rng.integers(0, ends.iloc[-1], count))
    lease = np.searchsorted(ends, draws, side="right")
    quiet = leases.iloc[lease].copy()
    quiet["month"] = last_open[lease] - (ends.to_numpy()[lease] - 1 - draws)
    quiet["outcome"] = None
    quiet["weight"] = ends.iloc[-1] / count
    return pd.concat([quiet, kept, events[~voluntary]], ignore_index=True)


def lease_months(leases: pd.DataFrame, start: int) -> pd.DataFrame:
    """Every month from `start` (or the lease's start) until MONTHS_PAST_MATURITY after maturity."""
    first = leases["start_month"].clip(lower=start).to_numpy()
    last = np.maximum(leases["maturity"].to_numpy(), first) + MONTHS_PAST_MATURITY
    counts = last - first + 1
    rows = leases.loc[leases.index.repeat(counts)]
    offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    return rows.assign(lease=rows.index, month=np.repeat(first, counts) + offset).reset_index(drop=True)
