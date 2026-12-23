"""
Forecasts how each lease ends: return, payoff, default or loss (competing risks).

Each month a lease stays open or ends in one of the four ways. Two models give the chances:

  Timing     LightGBM: stay open, voluntary exit, default or loss this month.
  Choice     given a voluntary exit, return or payoff:
             logit(return) = severity curve per maker group + behavior index + LightGBM correction

Severity is market value / contract residual - 1, with the market value from uvpm. The behavior
index is one level per maker group and month: customers' willingness to return a car at the same
severity. In the forecast it closes 5% of the gap to its own average each month.

The monthly chances are chained, so the four outcomes and "still open" always add up to 1.

Usage
-----
    model = ReturnRateModel.load()
    model.score(leases)                       # one row per lease, from rr_model.data.load_leases()
    model.new_lease_rates(leases, severities) # rates for leases written now, one row per lease
"""

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from uvpm.model import RetentionModel

from rr_model.config import BEHAVIOR_REVERSION, MODEL_PATH, RANDOM_STATE
from rr_model.data import GROUPS, OUTCOMES, add_month_features, lease_months

SEVERITY_LIMIT = 0.4                     # the severity curve is flat beyond this
SEVERITY_BENDS = [-0.1, 0.0, 0.1, 0.2]    # none lower: few cars there, and Nissan's curve turned back
LEVEL_MONTHS = 3                         # months averaged to set the latest behavior level
FEATURES = ["severity", "to_maturity", "age", "originalLoanTerm", "credit_score",
            "payment_to_income", "contract_residual", "residual_support", "price_to_msrp",
            "log_msrp"]
TIMING_CLASSES = ["open", "voluntary", "default", "loss"]
TREES = {"learning_rate": 0.08, "num_leaves": 31, "min_child_samples": 300, "subsample": 0.7,
         "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 5, "random_state": RANDOM_STATE,
         "verbose": -1}


class ReturnRateModel:
    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, months: pd.DataFrame, uvpm: RetentionModel) -> "ReturnRateModel":
        """months: output of rr_model.data.sample_months(). uvpm: the market value model."""
        self.uvpm = uvpm
        self.last_month = int(months["month"].max())
        rows = add_month_features(months, uvpm)

        voluntary = rows["outcome"].isin(["return", "payoff"])
        timing = rows["outcome"].mask(voluntary, "voluntary").fillna("open")
        self._timing = lgb.LGBMClassifier(n_estimators=200, **TREES).fit(
            self._features(rows, season=True), timing.map(TIMING_CLASSES.index),
            sample_weight=rows["weight"] / rows["weight"].mean())

        exits = rows[voluntary]
        returned = (exits["outcome"] == "return").to_numpy()
        cells = pd.MultiIndex.from_frame(exits[["group", "month"]])
        codes, index = cells.factorize()
        behavior = sp.csr_matrix((np.ones(len(exits)), (np.arange(len(exits)), codes)))
        design = self._severity_design(exits)
        fitted = LogisticRegression(C=1.0, max_iter=300).fit(sp.hstack([design, behavior]), returned)
        split = design.shape[1]
        self._severity_coef = fitted.coef_[0][:split]
        self._intercept = fitted.intercept_[0]
        self._set_behavior(pd.Series(fitted.coef_[0][split:], index=index), exits)
        base = self._intercept + design @ self._severity_coef + fitted.coef_[0][split:][codes]
        X = self._features(exits)
        falls_with_severity = [-1 if column == "severity" else 0 for column in X]
        self._choice = lgb.LGBMClassifier(
            n_estimators=100, monotone_constraints=falls_with_severity, **TREES,
        ).fit(X, returned, init_score=base)
        return self

    def _features(self, rows: pd.DataFrame, season: bool = False) -> pd.DataFrame:
        X = rows[FEATURES + ["season"] * season].astype(float)
        X["group"] = pd.Categorical(rows["group"], categories=GROUPS)
        return X

    def _severity_design(self, rows: pd.DataFrame) -> sp.csr_matrix:
        """A level and a bending severity curve for each maker group."""
        severity = rows["severity"].clip(-SEVERITY_LIMIT, SEVERITY_LIMIT).to_numpy()
        curve = [np.ones(len(rows)), severity * 10]
        curve += [(severity - bend).clip(min=0) * 10 for bend in SEVERITY_BENDS]
        curve = np.column_stack(curve)
        return sp.hstack([
            sp.csr_matrix(curve * (rows["group"] == group).to_numpy()[:, None]) for group in GROUPS
        ]).tocsr()

    def _set_behavior(self, effect: pd.Series, exits: pd.DataFrame) -> None:
        """Store the index history, latest level and long-run average of each maker group."""
        self.behavior_history = effect.unstack(0).sort_index()
        recent = self.behavior_history.loc[self.last_month - LEVEL_MONTHS + 1:]
        self.behavior_average = self.behavior_history.mean()
        self.behavior_level = recent.mean().fillna(self.behavior_average)

    # ── Predict ───────────────────────────────────────────────────────────────

    def behavior_path(self, months: np.ndarray) -> pd.DataFrame:
        """Behavior index by month (rows) and maker group (columns)."""
        ahead = np.asarray(months) - self.last_month
        gap = self.behavior_level - self.behavior_average
        path = pd.DataFrame(
            np.outer(BEHAVIOR_REVERSION ** ahead.clip(min=0), gap) + self.behavior_average.to_numpy(),
            index=months, columns=gap.index)
        history = self.behavior_history.loc[:self.last_month].reindex(months)
        return history.combine_first(path).reindex(columns=GROUPS).fillna(0)

    def return_share(self, rows: pd.DataFrame) -> np.ndarray:
        """Chance of a return, given a voluntary exit that month."""
        path = self.behavior_path(np.sort(rows["month"].unique()))
        behavior = path.to_numpy()[path.index.get_indexer(rows["month"]),
                                   path.columns.get_indexer(rows["group"])]
        correction = self._choice.predict(self._features(rows), raw_score=True)
        return expit(self._intercept + self._severity_design(rows) @ self._severity_coef
                     + behavior + correction)

    def hazards(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Chance of each outcome in a month, for a lease open at its start."""
        timing = self._timing.predict_proba(self._features(rows, season=True))
        share = self.return_share(rows)
        return pd.DataFrame({
            "return": timing[:, 1] * share, "payoff": timing[:, 1] * (1 - share),
            "default": timing[:, 2], "loss": timing[:, 3],
        }, index=rows.index)

    def months(self, leases: pd.DataFrame, start: int | None = None) -> pd.DataFrame:
        """Every month to forecast for each lease, with severity from uvpm."""
        start = self.last_month + 1 if start is None else start
        return add_month_features(lease_months(leases, start), self.uvpm)

    def forecast(self, leases: pd.DataFrame, start: int | None = None) -> pd.DataFrame:
        """
        One row per lease and month, from `start` (default: the month after the data ends) to six
        months after maturity. `open` is the chance the lease is still open at the month's end,
        and return, payoff, default and loss the chance that it ends that way in that month.
        """
        rows = self.months(leases, start)
        hazards = self.hazards(rows)
        still_open = (1 - hazards.sum(axis=1)).groupby(rows["lease"]).cumprod()
        before = still_open.groupby(rows["lease"]).shift(fill_value=1.0)
        return pd.concat([
            rows[["lease", "assetNumber", "month", "severity", "to_maturity"]],
            hazards.mul(before, axis=0), still_open.rename("open"),
        ], axis=1)

    def score(self, leases: pd.DataFrame, start: int | None = None) -> pd.DataFrame:
        """Lifetime chance of each outcome, one row per lease; `open` is six months past maturity."""
        months = self.forecast(leases, start)
        grouped = months.groupby("lease")
        return grouped[OUTCOMES].sum().assign(open=grouped["open"].last())

    def new_lease_rates(self, leases: pd.DataFrame, severities: np.ndarray) -> pd.DataFrame:
        """
        Rates for these leases as if they started the month after the data ends, one row per lease.

        The columns named by severity are the chance of a return if the lease reaches maturity at
        that severity. default and loss are lifetime chances before any early return or payoff.
        leases: output of rr_model.data.add_lease_features().
        """
        start = self.last_month + 1
        maturity = start + leases["originalLoanTerm"].astype(int)
        leases = leases.reset_index(drop=True).assign(start_month=start, maturity=maturity.to_numpy())
        months = self.months(leases, start)
        months = months[months["to_maturity"] >= 0]
        survived = (1 - self.hazards(months)[["default", "loss"]]).groupby(months["lease"]).prod()
        at_maturity = months[months["to_maturity"] == 0].set_index("lease")
        returned = {s: self.return_share(at_maturity.assign(severity=s)) for s in severities}
        return pd.DataFrame(returned, index=at_maturity.index).join(1 - survived)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = MODEL_PATH) -> str:
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: str = MODEL_PATH) -> "ReturnRateModel":
        return joblib.load(path)
