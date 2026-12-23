"""Tests for the model on synthetic leases where a low severity causes returns."""

import warnings

import numpy as np
import pandas as pd
import pytest
from uvpm.model import RetentionModel

from rr_model.data import (
    OUTCOMES,
    add_lease_features,
    add_month_features,
    lease_months,
    load_leases,
    sample_months,
)
from rr_model.model import ReturnRateModel
from rr_model.training import check_release, new_lease_table

BEFORE = 310


def raw_leases(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    msrp = rng.uniform(25_000, 45_000, n)
    contract = rng.uniform(0.45, 0.80, n)
    start = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), unit="D")
    return pd.DataFrame({
        "assetNumber": [f"a{i}" for i in range(n)],
        "vehicleManufacturerName": "NISSAN", "vehicleModelName": "ROGUE AWD",
        "vehicleModelYear": 2022.0, "vehicleValueAmount": msrp, "originalLoanTerm": 36.0,
        "originationDate": start.to_numpy().astype("datetime64[M]").astype("datetime64[ns]"),
        "baseResidualAmount": (contract - 0.05) * msrp, "contractResidualAmount": contract * msrp,
        "originalLoanAmount": 0.95 * msrp, "credit_score": rng.uniform(550, 850, n),
        "payment_to_income": 0.08,
    })


@pytest.fixture(scope="module")
def leases() -> pd.DataFrame:
    """Everyone leaves in the last three months, returning the car if it is worth less."""
    df = add_lease_features(raw_leases(6000))
    rng = np.random.default_rng(1)
    df["exit"] = df["maturity"] - rng.integers(0, 3, len(df))
    df["entry"] = df["start_month"] + 5
    severity = add_month_features(df.assign(month=df["exit"]), RetentionModel.load())["severity"]
    returned = rng.random(len(df)) < 1 / (1 + np.exp(15 * severity))
    df["outcome"] = np.where(returned, "return", "payoff")
    defaulted = (rng.random(len(df)) < 0.05) & (df["credit_score"] < 650)
    df.loc[defaulted, "outcome"] = "default"
    df.loc[defaulted, "exit"] = df["start_month"] + rng.integers(6, 30, len(df))
    lost = (rng.random(len(df)) < 0.02) & ~defaulted
    df.loc[lost, "outcome"] = "loss"
    df.loc[lost, "exit"] = df["start_month"] + rng.integers(6, 30, len(df))
    df["trust_end"] = 400
    return df


@pytest.fixture(scope="module")
def model(leases) -> ReturnRateModel:
    return ReturnRateModel().fit(sample_months(leases, BEFORE, 30_000), RetentionModel.load())


def test_chances_add_up_to_one(model, leases):
    scores = model.score(leases.head(200))
    assert np.allclose(scores[[*OUTCOMES, "open"]].sum(axis=1), 1)
    assert (scores >= 0).all().all()


def test_still_open_falls_every_month(model, leases):
    months = model.forecast(leases.head(50), BEFORE)
    assert (months.groupby("lease")["open"].diff().dropna() <= 0).all()


def test_return_rate_falls_with_severity(model, leases):
    severities = np.arange(-3, 4) / 10
    curve = model.new_lease_rates(leases.head(300), severities)[severities].mean()
    assert curve.is_monotonic_decreasing
    assert curve.iloc[0] > 0.8 and curve.iloc[-1] < 0.2


def test_behavior_moves_back_to_its_average(model):
    path = model.behavior_path(np.arange(BEFORE, BEFORE + 200))["NISSAN"]
    average = model.behavior_average["NISSAN"]
    gap = (path - average).abs()
    assert gap.iloc[-1] < 0.001
    assert gap.is_monotonic_decreasing


def test_fit_ignores_what_happens_later(leases):
    later = leases.assign(outcome=leases["outcome"].where(leases["exit"] < BEFORE, "default"))
    first, second = (sample_months(df, BEFORE, 5_000) for df in [leases, later])
    pd.testing.assert_frame_equal(first, second)


def test_sampled_months_stand_for_all_months(leases):
    months = sample_months(leases, 400, 20_000)
    assert months["weight"].sum() == pytest.approx((leases["exit"] - leases["entry"] + 1).sum(), rel=0.01)
    assert months["month"].between(months["entry"], months["exit"]).all()
    # An event is only ever recorded in the month the lease ended
    ended = months[months["outcome"].notna()]
    assert (ended["month"] == ended["exit"]).all()
    assert (months.loc[months["outcome"].isna(), "month"] < months["exit"][months["outcome"].isna()]).all()


def test_lease_months_run_to_six_months_after_maturity(leases):
    start = int(leases["maturity"].iloc[0]) - 4
    months = lease_months(leases.head(1), start)
    assert months["month"].tolist() == list(range(start, start + 11))


def test_load_leases_from_two_trusts(tmp_path):
    """One vehicle in two trusts is one lease; a closed trust leaves it open; a buyout is a payoff."""
    raw = raw_leases(3).rename(columns={
        "credit_score": "obligorCreditScore", "payment_to_income": "paymentToIncomePercentage"})
    raw["originationDate"] = pd.Timestamp("2022-01-01")
    raw = raw.assign(
        cik="1", status=["returned", "active", "returned"], firstReportingDate=pd.Timestamp("2022-06-01"),
        terminationDate=[pd.Timestamp("2024-12-01"), pd.NaT, pd.Timestamp("2024-11-01")],
        latestReportingDate=[pd.Timestamp("2024-12-01"), pd.Timestamp("2025-01-01"), pd.Timestamp("2024-11-01")],
        totalLiquidationProceeds=[15_000.0, np.nan, raw["contractResidualAmount"].iloc[2]])
    copy = raw.head(1).assign(cik="2", status="pool_artifact", terminationDate=pd.NaT)
    path = str(tmp_path / "master.parquet")
    pd.concat([raw, copy]).to_parquet(path)
    loaded = load_leases(path).set_index("assetNumber")
    assert len(loaded) == 3
    assert loaded["outcome"].fillna("open").to_dict() == {"a0": "return", "a1": "open", "a2": "payoff"}
    assert loaded.loc["a1", "exit"] == loaded.loc["a1", "trust_end"] == 300


def test_new_lease_table(model, leases):
    recent = leases.assign(originationDate=pd.Timestamp("2025-06-01"))
    table = new_lease_table(model, recent)
    assert table[["group", "term"]].to_numpy().tolist() == [["NISSAN", 36], ["ALL", 36]]
    assert (table[0.3] < table[-0.3]).all()
    assert table[["default", "loss"]].stack().between(0, 0.2).all()


def test_release_check_stops_a_worse_model():
    index = pd.MultiIndex.from_product([[12, 36], ["model", "table by maker"]], names=["horizon", "model"])
    good = pd.DataFrame({"return_level_error": [0.01, 0.05] * 2, "return_brier": [0.05, 0.06] * 2,
                         "return_auc": [0.9, 0.8] * 2, "default_auc": [0.8, 0.7] * 2}, index=index)
    check_release(good)
    with pytest.raises(SystemExit, match="return_auc"):
        check_release(good.assign(return_auc=[0.7, 0.8] * 2))


def test_shipped_model_loads_and_scores(leases):
    """Fails if scikit-learn does not match the version the model was trained with."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        released = ReturnRateModel.load()
    scores = released.score(leases.head(20))
    assert np.allclose(scores[[*OUTCOMES, "open"]].sum(axis=1), 1)
