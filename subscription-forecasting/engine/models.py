"""
The three learned building blocks of demand:

1. AcquisitionModel   ad spend -> new subscribers (diminishing returns, recency-weighted,
                      new SKUs borrow strength from the hero SKU via Bayesian pooling)
2. RetentionModel     shifted-beta-geometric (sBG) churn curve per SKU, fitted by
                      maximum likelihood on cohort data, with a pooled prior for new SKUs
3. OneTimeModel       gradient-boosted trees for one-time orders per new subscriber
                      (trees learn the mix; the response curve handles scale, because
                      trees cannot extrapolate beyond spend levels they have seen)
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln
from sklearn.ensemble import HistGradientBoostingRegressor

from config import RECENCY_HALF_LIFE_DAYS


def recency_weights(dates: pd.Series, as_of: pd.Timestamp) -> np.ndarray:
    age = (as_of - pd.to_datetime(dates)).dt.days.values
    return 0.5 ** (age / RECENCY_HALF_LIFE_DAYS)


# --------------------------------------------------------------------------- acquisition
@dataclass
class AcquisitionFit:
    intercept: float
    beta: float
    weekend: float
    sigma: float          # daily log-noise
    se_intercept: float
    se_beta: float
    n_days: int
    max_spend_seen: float
    center: float = 0.0   # log-spend is centred so level and slope are estimated independently
    pooled: bool = False

    def log_subs(self, spend, intercept=None, beta=None):
        a = self.intercept if intercept is None else intercept
        b = self.beta if beta is None else beta
        return a + b * (np.log(np.maximum(spend, 1)) - self.center)

    def cac_at(self, spend: float) -> float:
        subs = np.exp(self.log_subs(spend) + self.sigma ** 2 / 2)
        return spend / subs


class AcquisitionModel:
    """log(new_subs) = a + beta*(log(spend) - c) + g*weekend + e,  fitted by weighted least squares."""

    def __init__(self, prior: AcquisitionFit | None = None, prior_sd_beta: float = 0.08):
        self.prior = prior
        self.prior_sd_beta = prior_sd_beta

    def fit(self, df: pd.DataFrame, as_of: pd.Timestamp) -> AcquisitionFit:
        d = df[(df.spend_usd >= 100) & (df.new_sub_orders > 0)]
        y = np.log(d.new_sub_orders.values)
        w = recency_weights(d.date, as_of)
        center = float(np.sum(w * np.log(d.spend_usd.values)) / np.sum(w))
        X = np.column_stack([np.ones(len(d)), np.log(d.spend_usd.values) - center,
                             (pd.to_datetime(d.date).dt.dayofweek >= 5).astype(float)])
        W = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(X * W, y * W[:, 0], rcond=None)
        resid = y - X @ coef
        sigma = np.sqrt(np.sum(w * resid ** 2) / (np.sum(w) - 3))
        cov = sigma ** 2 * np.linalg.inv((X * W).T @ (X * W))
        a, b, g = coef
        se_a, se_b = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
        pooled = False
        if self.prior is not None:
            # precision-weighted blend of this SKU's slope with the hero SKU's slope
            prec_d, prec_p = 1 / se_b ** 2, 1 / self.prior_sd_beta ** 2
            b_post = (b * prec_d + self.prior.beta * prec_p) / (prec_d + prec_p)
            se_b = np.sqrt(1 / (prec_d + prec_p))
            # refit the level given the pooled slope
            a = np.sum(w * (y - b_post * X[:, 1] - g * X[:, 2])) / np.sum(w)
            b, pooled = b_post, True
        return AcquisitionFit(a, b, g, sigma, se_a, se_b, len(d), float(d.spend_usd.max()),
                              center, pooled)


# --------------------------------------------------------------------------- retention
def sbg_survival(k: np.ndarray, a, b) -> np.ndarray:
    """P(still subscribed after k renewals). Works with scalar or array a, b."""
    return np.exp(betaln(a, b + k) - betaln(a, b))


@dataclass
class RetentionFit:
    a: float
    b: float
    cov_log: np.ndarray = field(repr=False)   # covariance of (log a, log b)
    n_cohorts: int = 0
    max_renewals_seen: int = 0
    pooled: bool = False

    def churn_at(self, k: int) -> float:
        return self.a / (self.a + self.b + k - 1)

    def sample(self, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
        z = rng.multivariate_normal([np.log(self.a), np.log(self.b)], self.cov_log, n)
        return np.exp(z[:, 0]), np.exp(z[:, 1])


def cohort_counts(cohorts: pd.DataFrame, as_of: pd.Timestamp):
    """Churn events and right-censored survivors per renewal number, using only what was
    observable on `as_of`."""
    c = cohorts.copy()
    c["obs_date"] = pd.to_datetime(c.cohort_date) + pd.to_timedelta(30 * c.renewals_completed, "D")
    c = c[c.obs_date <= as_of].sort_values(["cohort_date", "renewals_completed"])
    c["prev"] = c.groupby("cohort_date").active.shift(1)
    churn = (c.dropna(subset=["prev"]).assign(d=lambda x: x.prev - x.active)
             .groupby("renewals_completed").d.sum())
    last = c.groupby("cohort_date").tail(1)
    censored = last[last.active > 0].groupby("renewals_completed").active.sum()
    return churn, censored, last


class RetentionModel:
    def __init__(self, prior: RetentionFit | None = None, prior_sd_log: float = 0.35):
        self.prior = prior
        self.prior_sd_log = prior_sd_log

    def fit(self, cohorts: pd.DataFrame, as_of: pd.Timestamp) -> RetentionFit:
        churn, censored, last = cohort_counts(cohorts, as_of)

        def nll(theta):
            a, b = np.exp(theta)
            ll = 0.0
            for k, d in churn.items():
                p = sbg_survival(k - 1, a, b) - sbg_survival(k, a, b)
                ll += d * np.log(max(p, 1e-300))
            for k, s in censored.items():
                ll += s * np.log(sbg_survival(k, a, b))
            if self.prior is not None:
                mu = np.log([self.prior.a, self.prior.b])
                ll -= np.sum((theta - mu) ** 2) / (2 * self.prior_sd_log ** 2)
            return -ll

        x0 = np.log([self.prior.a, self.prior.b]) if self.prior else np.log([1.0, 3.0])
        res = minimize(nll, x0, method="BFGS")
        a, b = np.exp(res.x)
        return RetentionFit(a, b, np.atleast_2d(res.hess_inv), len(last),
                            int(churn.index.max()) if len(churn) else 0, self.prior is not None)


def estimate_skip_rate(cohorts, orders, as_of, window=90) -> float:
    """Share of due renewals that did not ship (skips, failed payments)."""
    c = cohorts[cohorts.renewals_completed >= 1].copy()
    c["due"] = pd.to_datetime(c.cohort_date) + pd.to_timedelta(30 * c.renewals_completed, "D")
    lo = as_of - pd.Timedelta(days=window)
    due = c[(c.due > lo) & (c.due <= as_of - pd.Timedelta(days=3))].active.sum()
    o = orders[(pd.to_datetime(orders.date) > lo) & (pd.to_datetime(orders.date) <= as_of - pd.Timedelta(days=3))]
    if due < 200:
        return 0.06
    return float(np.clip(1 - o.renewal_orders.sum() / due, 0, 0.3))


# --------------------------------------------------------------------------- one-time orders
FEATURES = ["sku_code", "log_spend", "log_spend_7d", "weekend", "month", "age_days"]


def onetime_features(df: pd.DataFrame, launch: dict) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    d = pd.to_datetime(df.date)
    f["sku_code"] = df.sku.map({s: i for i, s in enumerate(sorted(launch))})
    f["log_spend"] = np.log1p(df.spend_usd)
    f["log_spend_7d"] = np.log1p(df.groupby("sku").spend_usd.transform(lambda s: s.rolling(7, 1).mean()))
    f["weekend"] = (d.dt.dayofweek >= 5).astype(int)
    f["month"] = d.dt.month
    f["age_days"] = (d - df.sku.map(launch)).dt.days.clip(0, 365)
    return f


class OneTimeModel:
    """Predicts one-time orders per new subscriber with gradient boosting."""

    def fit(self, df: pd.DataFrame, launch: dict):
        d = df[df.new_sub_orders > 0]
        X = onetime_features(d, launch)
        y = d.one_time_orders / d.new_sub_orders
        self.model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                   max_leaf_nodes=15, l2_regularization=1.0,
                                                   random_state=0)
        self.model.fit(X[FEATURES], y.clip(0, 3))
        resid = np.log((d.one_time_orders + 1) / (self.model.predict(X[FEATURES]) * d.new_sub_orders + 1))
        self.sigma = float(np.std(resid))
        self.launch = launch
        return self

    def ratio(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(onetime_features(df, self.launch)[FEATURES]), 0, 3)
