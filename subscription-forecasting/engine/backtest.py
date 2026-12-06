"""
Walk-forward backtest: refit everything using only data available on each cut-off date,
forecast the next 28 days with the spend that was actually run, and compare to actual
demand. Baseline = what most brands do: trailing 28-day average.
"""
import numpy as np
import pandas as pd

from forecast import fit_all, load, simulate_demand

WINDOW = 28
ORIGINS = {
    "KD-GREENS": pd.date_range("2026-05-10", "2026-11-01", freq="28D"),
    # new product: forecast during the ramp (19 days of data) and after it (33 days)
    "KD-SLEEP": [pd.Timestamp("2026-10-19"), pd.Timestamp("2026-11-02")],
}


def wape(actual, pred):
    return float(np.abs(actual - pred).sum() / actual.sum())


def run_backtest(d=None):
    d = d or load()
    rows = []
    for sku, origins in ORIGINS.items():
        for o in origins:
            fits, onetime = fit_all(d, o)
            hist = d["df"][(d["df"].sku == sku) & (d["df"].date <= o)]
            fut = d["df"][(d["df"].sku == sku) & (d["df"].date > o)].head(WINDOW)
            sim = simulate_demand(sku, fut[["date", "sku", "spend_usd"]].reset_index(drop=True),
                                  fits, onetime, d["cohorts"], o, n_paths=400, history=hist)
            actual = fut.units_demanded.values
            p10, p50, p90 = (np.quantile(sim["units"], q, axis=0) for q in (0.1, 0.5, 0.9))
            naive = np.full(WINDOW, hist.units_demanded.tail(28).mean())
            rows.append(dict(
                sku=sku, origin=str(o.date()), days_of_history=len(hist),
                actual_units=int(actual.sum()), model_p50_units=int(p50.sum()),
                naive_units=int(naive.sum()),
                model_wape=round(wape(actual, p50), 3), naive_wape=round(wape(actual, naive), 3),
                total_error_model=round(p50.sum() / actual.sum() - 1, 3),
                total_error_naive=round(naive.sum() / actual.sum() - 1, 3),
                band_coverage=round(float(np.mean((actual >= p10) & (actual <= p90))), 2),
            ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(run_backtest())
