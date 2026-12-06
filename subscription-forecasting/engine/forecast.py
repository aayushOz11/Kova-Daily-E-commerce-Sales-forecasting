"""
Monte Carlo demand forecast and inventory plan.

Demand on any future day = first orders from new subscribers (driven by ad spend)
                         + renewals from the EXISTING subscriber base
                         + renewals from subscribers we have not acquired yet
                         + one-time orders
Every path draws its own model parameters, so the P10-P90 bands include
model uncertainty, not just day-to-day noise.
"""
from dataclasses import asdict

import numpy as np
import pandas as pd

from config import (AS_OF, BASE_SPEND, DATA, HORIZON_DAYS, MAX_COVER_DAYS, N_PATHS,
                    REVIEW_DAYS, SCENARIOS, SEED, SERVICE_LEVEL)
from models import (AcquisitionModel, OneTimeModel, RetentionModel, cohort_counts,
                    estimate_skip_rate, sbg_survival)

HERO = "KD-GREENS"
SPREAD = ((-1, 0.15), (0, 0.60), (1, 0.15), (2, 0.10))   # renewal timing (payment retries)


# --------------------------------------------------------------------------- data
def load():
    orders = pd.read_csv(DATA / "orders_daily.csv", parse_dates=["date"])
    spend = pd.read_csv(DATA / "ad_spend_daily.csv", parse_dates=["date"])
    df = orders.merge(spend, on=["date", "sku"], how="left").fillna({"spend_usd": 0})
    cohorts = pd.read_csv(DATA / "cohort_retention.csv", parse_dates=["cohort_date"])
    products = pd.read_csv(DATA / "products.csv", parse_dates=["launch_date"]).set_index("sku")
    inventory = pd.read_csv(DATA / "inventory_daily.csv", parse_dates=["date"])
    pos = pd.read_csv(DATA / "purchase_orders.csv", parse_dates=["order_date", "eta"])
    return dict(df=df, cohorts=cohorts, products=products, inventory=inventory, pos=pos)


# --------------------------------------------------------------------------- fitting
def fit_all(d, as_of=AS_OF):
    df = d["df"][d["df"].date <= as_of]
    launch = d["products"].launch_date.to_dict()
    skus = [HERO] + [s for s in d["products"].index if s != HERO]
    fits = {}
    for s in skus:
        if launch[s] > as_of - pd.Timedelta(days=7):   # not enough history yet
            continue
        prior = fits.get(HERO)
        part = df[df.sku == s]
        coh = d["cohorts"][d["cohorts"].sku == s]
        acq = AcquisitionModel(prior=prior["acq"] if prior else None).fit(part, as_of)
        ret = RetentionModel(prior=prior["ret"] if prior else None).fit(coh, as_of)
        upo = ((part.units_demanded - part.new_sub_orders - part.renewal_orders).sum()
               / max(part.one_time_orders.sum(), 1))
        fits[s] = dict(acq=acq, ret=ret, skip=estimate_skip_rate(coh, part, as_of),
                       units_per_onetime=float(upo))
    onetime = OneTimeModel().fit(df, launch)
    return fits, onetime


# --------------------------------------------------------------------------- spend plans
def spend_plan(sku, plan, as_of=AS_OF, horizon=HORIZON_DAYS):
    start = BASE_SPEND[sku]["target"]
    target, ramp = plan["target"], plan["ramp_days"]
    t = np.arange(1, horizon + 1)
    level = np.where(t <= ramp, start + (target - start) * t / max(ramp, 1), target) if ramp else np.full(horizon, target)
    dates = pd.date_range(as_of + pd.Timedelta(days=1), periods=horizon)
    return pd.DataFrame({"date": dates, "sku": sku, "spend_usd": level.astype(float)})


# --------------------------------------------------------------------------- simulation
def simulate_demand(sku, plan_df, fits, onetime, cohorts, as_of, n_paths=N_PATHS, seed=SEED,
                    history=None):
    rng = np.random.default_rng(seed)
    f = fits[sku]
    acq, ret = f["acq"], f["ret"]
    H = len(plan_df)
    spend = plan_df.spend_usd.values
    weekend = (plan_df.date.dt.dayofweek >= 5).values.astype(float)

    # 1. new subscribers: parameter uncertainty + daily noise
    a = rng.normal(acq.intercept, acq.se_intercept, (n_paths, 1))
    b = rng.normal(acq.beta, acq.se_beta, (n_paths, 1))
    eps = rng.normal(0, acq.sigma, (n_paths, H))
    new = np.exp(acq.log_subs(spend, a, b) + acq.weekend * weekend + eps)
    new = rng.poisson(new)

    # 2. retention curve draws
    ra, rb = ret.sample(n_paths, rng)
    ra, rb = ra[:, None], rb[:, None]
    keep = 1 - f["skip"]

    renew = np.zeros((n_paths, H))

    def add(idx, amount):
        for off, w in SPREAD:
            j = idx + off
            ok = (j >= 0) & (j < H)
            np.add.at(renew, (slice(None), j[ok]), amount[:, ok] * w)

    # 2a. existing subscribers (what Recharge says is active today)
    _, _, last = cohort_counts(cohorts[cohorts.sku == sku], as_of)
    base = last[last.active > 0]
    if len(base):
        k0 = base.renewals_completed.values
        act = base.active.values.astype(float)
        cdate = pd.to_datetime(base.cohort_date).values
        for j in range(1, H // 30 + 3):
            due = cdate + np.timedelta64(1, "D") * (30 * (k0 + j))
            idx = ((due - np.datetime64(as_of)) / np.timedelta64(1, "D")).astype(int) - 1
            surv = sbg_survival(k0 + j, ra, rb) / sbg_survival(k0, ra, rb)   # (paths, cohorts)
            add(idx, act * surv * keep)

    # 2b. subscribers we will acquire inside the horizon
    for j in range(1, H // 30 + 1):
        s_j = sbg_survival(j, ra, rb) * keep                                  # (paths, 1)
        idx = np.arange(H) + 30 * j
        add(idx, new * s_j)
    renew = rng.poisson(renew)

    # 3. one-time orders: ML ratio x new subscribers
    feat = plan_df.copy()
    if history is not None:   # rolling features need recent actual spend
        feat = pd.concat([history[["date", "sku", "spend_usd"]].tail(7), feat], ignore_index=True)
    ratio = onetime.ratio(feat)[-H:]
    ot = new * ratio * np.exp(rng.normal(-onetime.sigma ** 2 / 2, onetime.sigma, (n_paths, H)))
    ot = rng.poisson(ot)

    units = new + renew + np.round(ot * f["units_per_onetime"])
    return dict(new=new, renew=renew, onetime=ot, units=units)


# --------------------------------------------------------------------------- inventory
def lead_time_stats(pos, sku):
    lt = pos[(pos.sku == sku) & (pos.status == "received")].lead_time_days.dropna()
    if len(lt) < 3:   # new SKU: fall back to all received POs
        lt = pos[pos.status == "received"].lead_time_days.dropna()
    return float(lt.mean()), float(lt.std()), int(np.ceil(lt.quantile(0.9)))


def plan_inventory(sku, sim, d, as_of=AS_OF, seed=SEED):
    rng = np.random.default_rng(seed + 1)
    units = sim["units"]
    P, H = units.shape
    inv0 = int(d["inventory"].query("sku == @sku and date == @as_of").on_hand.iloc[0])
    pos = d["pos"]
    open_pos = pos[(pos.sku == sku) & (pos.status == "open")]
    lt_mu, lt_sd, lt_p90 = lead_time_stats(pos, sku)
    unit_cost = float(d["products"].loc[sku, "unit_cost_usd"])
    moq = int(d["products"].loc[sku, "moq"])

    # arrivals of open POs, with supplier slippage
    arrivals = np.zeros((P, H))
    for _, po in open_pos.iterrows():
        day = (po.eta - as_of).days - 1 + np.round(rng.normal(0, lt_sd / 2, P)).astype(int)
        day = np.clip(day, 0, H - 1)
        arrivals[np.arange(P), day] += po.qty
    inv = inv0 + np.cumsum(arrivals - units, axis=1)
    p_stockout = (inv < 0).mean(axis=0)

    breach = p_stockout > 1 - SERVICE_LEVEL
    # risk a new PO cannot fix in time (arrives too late) -> expedite an open PO
    near = np.where(breach[:lt_p90])[0]
    near_risk = int(near[0]) if len(near) else None
    # first risk a new PO CAN fix -> latest safe order date
    later = np.where(breach[lt_p90:])[0]
    plan_risk = int(later[0]) + lt_p90 if len(later) else None
    order_day = None if plan_risk is None else max(plan_risk - lt_p90, 0)

    # order-up-to quantity for a PO placed on order_day, covering lead time + one review cycle
    qty = 0
    if order_day is not None:
        L = np.clip(np.round(rng.normal(lt_mu, lt_sd, P)).astype(int), 1, H - REVIEW_DAYS - order_day - 1)
        cover = order_day + L + REVIEW_DAYS
        cum_d = np.cumsum(units, axis=1)[np.arange(P), cover - 1]
        cum_arr = np.cumsum(arrivals, axis=1)[np.arange(P), cover - 1]
        need = cum_d - (inv0 + cum_arr)
        raw_qty = float(np.quantile(need, SERVICE_LEVEL))
        qty = 0 if raw_qty <= 0 else int(max(moq, np.ceil(raw_qty / 500) * 500))

    # cover once that PO lands (median path) -> cash check
    med_daily = float(np.median(units[:, -30:].mean(axis=1)))
    land_day = min((order_day or 0) + lt_p90, H - 1)
    landed = float(np.median(inv, axis=0)[land_day]) + qty
    cover_days = landed / max(med_daily, 1)

    exp_po = None
    if near_risk is not None and len(open_pos):
        exp_po = open_pos.sort_values("eta").iloc[0]
    actions = []
    if near_risk is not None:
        actions.append(f"Expedite {exp_po.po_id} (ETA {exp_po.eta.date()})" if exp_po is not None
                       else "Stockout risk inside lead time: air-freight or cut spend")
    if order_day is not None and qty > 0:
        when = "today" if order_day == 0 else f"by {(as_of + pd.Timedelta(days=order_day)).date()}"
        actions.append(f"Place PO for {qty:,} units {when}")
    if not actions:
        actions.append("No action: stock and open POs cover the horizon")
    first_risk = near_risk if near_risk is not None else plan_risk
    expedite = near_risk is not None

    rec = dict(
        sku=sku, on_hand=inv0, on_order=int(open_pos.qty.sum()),
        open_pos=len(open_pos),
        days_of_cover_today=round(inv0 / max(float(units[:, :14].mean()), 1), 1),
        first_stockout_risk_date=None if first_risk is None else str((as_of + pd.Timedelta(days=first_risk + 1)).date()),
        p_stockout_30d_no_action=round(float((inv[:, :30] < 0).any(axis=1).mean()), 3),
        p_stockout_60d_no_action=round(float((inv[:, :60] < 0).any(axis=1).mean()), 3),
        action="; ".join(actions),
        order_date=None if order_day is None or qty == 0 else str((as_of + pd.Timedelta(days=order_day)).date()),
        recommended_qty=qty,
        cash_usd=round(qty * unit_cost),
        cover_after_arrival_days=round(cover_days, 0),
        overstock_flag=bool(cover_days > MAX_COVER_DAYS),
        expedite=bool(expedite),
        expedite_po=None if exp_po is None else exp_po.po_id,
        expedite_po_eta=None if exp_po is None else str(exp_po.eta.date()),
        lead_time_mean=round(lt_mu, 1), lead_time_p90=lt_p90, moq=moq,
    )
    return rec, inv, p_stockout


def band(x, q=(0.1, 0.5, 0.9)):
    return [np.quantile(x, qq, axis=0) for qq in q]


def run_forecast(d=None, as_of=AS_OF):
    d = d or load()
    fits, onetime = fit_all(d, as_of)
    rows, recs = [], []
    hist = d["df"][d["df"].date <= as_of]
    for scen_key, scen in SCENARIOS.items():
        for sku in d["products"].index:
            plan = scen.get(sku, BASE_SPEND[sku])
            pdf = spend_plan(sku, plan, as_of)
            sim = simulate_demand(sku, pdf, fits, onetime, d["cohorts"], as_of,
                                  history=hist[hist.sku == sku])
            rec, inv, p_so = plan_inventory(sku, sim, d, as_of)
            rec["scenario"] = scen_key
            recs.append(rec)
            u10, u50, u90 = band(sim["units"])
            i10, i50, i90 = band(inv)
            for t in range(len(pdf)):
                rows.append(dict(scenario=scen_key, sku=sku, date=pdf.date.iloc[t].date(),
                                 spend_usd=round(pdf.spend_usd.iloc[t]),
                                 units_p10=u10[t], units_p50=u50[t], units_p90=u90[t],
                                 new_subs_p50=np.median(sim["new"][:, t]),
                                 renewals_p50=np.median(sim["renew"][:, t]),
                                 one_time_p50=np.median(sim["onetime"][:, t]),
                                 inventory_p10=i10[t], inventory_p50=i50[t], inventory_p90=i90[t],
                                 p_stockout=round(float(p_so[t]), 3)))
    return fits, onetime, pd.DataFrame(rows), pd.DataFrame(recs)


def params_table(fits):
    out = {}
    for s, f in fits.items():
        acq, ret = f["acq"], f["ret"]
        out[s] = dict(
            acquisition=dict(beta=round(acq.beta, 3), se_beta=round(acq.se_beta, 3),
                             sigma=round(acq.sigma, 3), pooled_with_hero=acq.pooled,
                             days_used=acq.n_days, max_spend_seen=round(acq.max_spend_seen),
                             cac_at_10k=round(acq.cac_at(10_000), 2),
                             cac_at_20k=round(acq.cac_at(20_000), 2),
                             cac_at_30k=round(acq.cac_at(30_000), 2),
                             cac_at_2_4k=round(acq.cac_at(2_400), 2)),
            retention=dict(a=round(ret.a, 3), b=round(ret.b, 3), pooled_with_hero=ret.pooled,
                           renewals_observed=ret.max_renewals_seen,
                           churn_first_renewal=round(ret.churn_at(1), 3),
                           churn_sixth_renewal=round(ret.churn_at(6), 3),
                           still_active_after_6=round(float(sbg_survival(6, ret.a, ret.b)), 3)),
            skip_rate=round(f["skip"], 3),
            units_per_one_time_order=round(f["units_per_onetime"], 2),
        )
    return out
