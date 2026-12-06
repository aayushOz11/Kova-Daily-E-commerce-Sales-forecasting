"""
Simulate two years of data for a fictional subscription DTC brand ("Kova Daily").

Every table mirrors what you would export from a real stack:
  Meta Ads            -> ad_spend_daily.csv
  Shopify             -> orders_daily.csv
  Recharge / Skio     -> cohort_retention.csv, active_subscriptions.csv
  Inventory / 3PL     -> inventory_daily.csv
  Manufacturer POs    -> purchase_orders.csv

The data is SIMULATED. It is calibrated to the scale in a real job posting:
hero product ~$300-400K/month, a new product scaled from $100 to $10K/day of
ad spend in 11 days, selling ~30,000 units/month.

Usage:  python engine/simulate.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
DATA = Path(__file__).resolve().parents[1] / "data"
END = pd.Timestamp("2026-11-30")
START = pd.Timestamp("2024-12-01")
CYCLE_DAYS = 30
SKIP_RATE = 0.06  # share of active subscribers who skip a given shipment

# True (hidden) parameters. The forecasting engine never sees these;
# it has to learn them from the exported tables.
SKUS = {
    "KD-GREENS": dict(
        name="Daily Greens (hero)", launch=START, price=35.0,
        alpha=0.16, beta=0.78, organic=4,            # acquisition response
        a=1.6, b=3.5,                                # sBG retention
        onetime_ratio=0.45, units_per_onetime=1.3,
        lead_mu=40, lead_sd=5, moq=5000, unit_cost=7.5,
        start_stock=8000,
    ),
    "KD-SLEEP": dict(
        name="Sleep Gummies (new)", launch=pd.Timestamp("2026-10-01"), price=30.0,
        alpha=0.50, beta=0.75, organic=5,
        a=1.4, b=3.0,
        onetime_ratio=0.30, units_per_onetime=1.2,
        lead_mu=35, lead_sd=6, moq=10000, unit_cost=5.0,
        start_stock=20000,
    ),
}


def sbg_churn(k, a, b):
    """Probability a subscriber who has renewed k-1 times churns at renewal k (k>=1)."""
    return a / (a + b + k - 1)


def season(d: pd.Timestamp) -> float:
    """Spend seasonality: BFCM push in late November, January slowdown."""
    f = 1.0
    if d.month == 11 and d.day >= 20:
        f *= 1.6
    if d.month == 1:
        f *= 0.8
    return f


def spend_path(sku, dates):
    p = SKUS[sku]
    out = []
    for d in dates:
        if d < p["launch"]:
            out.append(0.0)
            continue
        age = (d - p["launch"]).days
        if sku == "KD-GREENS":
            base = 1500 + 900 * age / 730          # steady growth $1.5K -> $2.4K/day
        else:
            # $100 -> $10K/day in 11 days, then hold around $10K
            base = 100 * (100 ** (min(age, 11) / 11))
        dow = 1.08 if d.dayofweek in (0, 1) else (0.92 if d.dayofweek in (5, 6) else 1.0)
        out.append(base * season(d) * dow * RNG.lognormal(0, 0.08))
    return np.array(out)


def simulate():
    dates = pd.date_range(START, END, freq="D")
    n = len(dates)
    spend_rows, order_rows, inv_rows, po_rows, cohort_rows, active_rows = [], [], [], [], [], []

    for sku, p in SKUS.items():
        spend = spend_path(sku, dates)
        live = dates >= p["launch"]

        # --- acquisition: diminishing returns on spend + organic + noise
        new_subs = np.zeros(n, dtype=int)
        dow_eff = np.where(dates.dayofweek >= 5, 0.9, 1.0)
        lam = (p["alpha"] * np.power(spend, p["beta"]) + p["organic"]) * dow_eff
        lam = lam * RNG.lognormal(0, 0.10, n)
        new_subs[live] = RNG.poisson(lam[live])
        onetime = np.zeros(n, dtype=int)
        onetime[live] = RNG.poisson(p["onetime_ratio"] * lam[live] + 3)

        # --- retention: each daily cohort renews every 30 days, churn follows sBG
        renewals = np.zeros(n + 400, dtype=int)
        for i in np.where(live)[0]:
            alive, k = new_subs[i], 0
            history = [alive]
            while True:
                k += 1
                day = i + k * CYCLE_DAYS
                if day >= n or alive == 0:
                    break
                alive = RNG.binomial(alive, 1 - sbg_churn(k, p["a"], p["b"]))
                shipped = RNG.binomial(alive, 1 - SKIP_RATE)
                # spread shipments over +/-2 days (failed payments, retries)
                for off, w in zip((-1, 0, 1, 2), (0.15, 0.6, 0.15, 0.1)):
                    renewals[day + off] += int(round(shipped * w))
                history.append(alive)
            for kk, a_k in enumerate(history):
                cohort_rows.append((sku, dates[i].date(), kk, new_subs[i], a_k))
            if alive > 0:
                next_day = dates[i] + pd.Timedelta(days=k * CYCLE_DAYS)
                active_rows.append((sku, dates[i].date(), new_subs[i], alive, k - 1, next_day.date()))
        renewals = renewals[:n]

        # --- inventory with a naive human reorder rule (what most brands do)
        on_hand = p["start_stock"]
        pipeline = []  # (arrival_index, qty, po_id)
        backlog = 0
        demand_hist = []
        if sku == "KD-SLEEP":
            i0 = int(np.where(live)[0][0])
            lt = int(round(RNG.normal(p["lead_mu"], p["lead_sd"])))
            pipeline.append((i0 + lt, 40000, f"PO-{sku}-001"))
            po_rows.append((f"PO-{sku}-001", sku, dates[i0].date(), 40000, (dates[i0] + pd.Timedelta(days=lt)).date(), lt))
        po_n = sum(1 for r in po_rows if r[1] == sku) + 1
        for i, d in enumerate(dates):
            if not live[i]:
                continue
            for arr in [x for x in pipeline if x[0] == i]:
                on_hand += arr[1]
                pipeline.remove(arr)
            sub_units = new_subs[i] + renewals[i] + backlog
            ot_units = int(round(onetime[i] * p["units_per_onetime"]))
            demand = new_subs[i] + renewals[i] + ot_units
            demand_hist.append(demand)
            ship_sub = min(on_hand, sub_units)
            on_hand -= ship_sub
            backlog = sub_units - ship_sub              # subscriptions are backordered
            ship_ot = min(on_hand, ot_units)            # one-time sales are lost
            on_hand -= ship_ot
            lost = ot_units - ship_ot
            # weekly review: reorder when position < 60 days of trailing-28 demand
            if d.dayofweek == 0:
                avg = np.mean(demand_hist[-28:])
                position = on_hand + sum(x[1] for x in pipeline)
                if position < 60 * avg:
                    qty = int(max(p["moq"], round((75 * avg - position) / 500) * 500))
                    lt = int(round(RNG.normal(p["lead_mu"], p["lead_sd"])))
                    pid = f"PO-{sku}-{po_n:03d}"
                    po_n += 1
                    pipeline.append((i + lt, qty, pid))
                    po_rows.append((pid, sku, d.date(), qty, (d + pd.Timedelta(days=lt)).date(), lt))
            inv_rows.append((d.date(), sku, on_hand, sum(x[1] for x in pipeline), backlog, lost,
                             int(on_hand == 0)))
            units = ship_sub + ship_ot
            order_rows.append((d.date(), sku, int(new_subs[i]), int(renewals[i]), int(onetime[i]),
                               int(demand), int(units), round(units * p["price"], 2)))
            spend_rows.append((d.date(), sku, round(spend[i], 2)))

    # mark POs that have not arrived by END as open
    po = pd.DataFrame(po_rows, columns=["po_id", "sku", "order_date", "qty", "eta", "lead_time_days"])
    po["status"] = np.where(pd.to_datetime(po["eta"]) > END, "open", "received")
    po.loc[po["status"] == "open", "lead_time_days"] = np.nan  # actual unknown until arrival

    DATA.mkdir(exist_ok=True)
    pd.DataFrame(spend_rows, columns=["date", "sku", "spend_usd"]).to_csv(DATA / "ad_spend_daily.csv", index=False)
    pd.DataFrame(order_rows, columns=["date", "sku", "new_sub_orders", "renewal_orders", "one_time_orders",
                                      "units_demanded", "units_shipped", "revenue_usd"]).to_csv(DATA / "orders_daily.csv", index=False)
    pd.DataFrame(inv_rows, columns=["date", "sku", "on_hand", "on_order", "sub_backorder", "lost_units", "stockout"]).to_csv(DATA / "inventory_daily.csv", index=False)
    po.to_csv(DATA / "purchase_orders.csv", index=False)
    pd.DataFrame(cohort_rows, columns=["sku", "cohort_date", "renewals_completed", "cohort_size", "active"]).to_csv(DATA / "cohort_retention.csv", index=False)
    pd.DataFrame(active_rows, columns=["sku", "cohort_date", "cohort_size", "active", "renewals_completed",
                                       "next_renewal_date"]).to_csv(DATA / "active_subscriptions.csv", index=False)
    pd.DataFrame([dict(sku=s, name=p["name"], launch_date=p["launch"].date(), price_usd=p["price"],
                       unit_cost_usd=p["unit_cost"], moq=p["moq"], cycle_days=CYCLE_DAYS)
                  for s, p in SKUS.items()]).to_csv(DATA / "products.csv", index=False)


if __name__ == "__main__":
    simulate()
    o = pd.read_csv(DATA / "orders_daily.csv", parse_dates=["date"])
    s = pd.read_csv(DATA / "ad_spend_daily.csv", parse_dates=["date"])
    m = o.groupby([o.date.dt.to_period("M"), "sku"])[["units_demanded", "units_shipped", "revenue_usd"]].sum()
    print(m.tail(10))
    print(s[s.sku == "KD-SLEEP"].head(14))
    print(pd.read_csv(DATA / "inventory_daily.csv").groupby("sku")[["stockout", "lost_units"]].sum())
