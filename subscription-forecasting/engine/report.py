"""
Daily brief for the founder and head of ops.

Two layers:
  1. facts()     -> a JSON of numbers computed by the engine (the single source of truth)
  2. narrative   -> either a deterministic template (always available) or an LLM that turns
                    the same facts into a Loom script / Slack message. The LLM is told to use
                    only numbers present in the facts, so it cannot invent stock levels.
"""
import json
import os

import numpy as np
import pandas as pd

from config import AS_OF, SCENARIOS

NAMES = {"KD-GREENS": "Daily Greens", "KD-SLEEP": "Sleep Gummies"}


def facts(d, fc, rec, params, backtest, as_of=AS_OF, base="hold_10k"):
    df = d["df"]
    out = {"as_of": str(as_of.date()), "base_scenario": SCENARIOS[base]["label"], "skus": {}, "scaling": {}}
    for sku in d["products"].index:
        h = df[(df.sku == sku) & (df.date <= as_of)]
        y = h.iloc[-1]
        f30 = fc[(fc.scenario == base) & (fc.sku == sku)].head(30)
        r = rec[(rec.scenario == base) & (rec.sku == sku)].iloc[0]
        out["skus"][sku] = dict(
            name=NAMES[sku],
            yesterday=dict(units=int(y.units_demanded), new_subs=int(y.new_sub_orders),
                           renewals=int(y.renewal_orders), one_time=int(y.one_time_orders),
                           spend_usd=round(float(y.spend_usd))),
            last_7d_avg_units=round(float(h.units_demanded.tail(7).mean())),
            next_30d_units=dict(p10=int(f30.units_p10.sum()), p50=int(f30.units_p50.sum()),
                                p90=int(f30.units_p90.sum())),
            inventory={k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()
                       if k not in ("scenario", "sku")},
            cac_now=params[sku]["acquisition"]["cac_at_10k" if sku == "KD-SLEEP" else "cac_at_2_4k"],
        )
    for key in SCENARIOS:
        r = rec[(rec.scenario == key) & (rec.sku == "KD-SLEEP")].iloc[0]
        f60 = fc[(fc.scenario == key) & (fc.sku == "KD-SLEEP")].head(60)
        out["scaling"][key] = dict(
            label=SCENARIOS[key]["label"],
            units_next_60d_p50=int(f60.units_p50.sum()),
            monthly_run_rate_day60=int(f60.units_p50.tail(7).mean() * 30),
            p_stockout_30d_no_action=float(r.p_stockout_30d_no_action),
            first_stockout_risk_date=r.first_stockout_risk_date,
            action=r.action, cash_usd=int(r.cash_usd),
            cac=params["KD-SLEEP"]["acquisition"][f"cac_at_{key.split('_')[1]}"],
        )
    bt = backtest.groupby("sku")[["model_wape", "naive_wape"]].mean().round(3)
    out["model_accuracy_28d_wape"] = bt.to_dict(orient="index")
    return out


def template_report(F):
    L = [f"# Daily inventory brief: {F['as_of']}", ""]
    urgent = [s for s, v in F["skus"].items() if v["inventory"]["expedite"]]
    if urgent:
        L += ["**Top priority:** " + "; ".join(
            f"{F['skus'][s]['name']}: {F['skus'][s]['inventory']['action'].split(';')[0]}" for s in urgent), ""]
    for sku, v in F["skus"].items():
        inv, y, n = v["inventory"], v["yesterday"], v["next_30d_units"]
        L += [f"## {v['name']} ({sku})",
              f"- **Yesterday:** {y['units']:,} units ({y['new_subs']:,} new subscribers, "
              f"{y['renewals']:,} renewals, {y['one_time']:,} one-time orders) on ${y['spend_usd']:,} of ad spend. "
              f"7-day average: {v['last_7d_avg_units']:,}/day.",
              f"- **Stock:** {inv['on_hand']:,} on hand ({inv['days_of_cover_today']} days of cover), "
              f"{inv['on_order']:,} on order across {inv['open_pos']} POs.",
              f"- **Next 30 days:** {n['p50']:,} units expected (likely range {n['p10']:,}–{n['p90']:,}).",
              f"- **Risk:** {inv['p_stockout_30d_no_action']:.0%} chance of a stockout in the next 30 days if we do nothing"
              + (f"; first risk date {inv['first_stockout_risk_date']}." if inv['first_stockout_risk_date'] else "."),
              f"- **Action:** {inv['action']}." + (f" Cash needed: ${inv['cash_usd']:,}." if inv['cash_usd'] else ""),
              ""]
    L += ["## If we scale Sleep Gummies", "",
          "| Plan | Units next 60 days | Monthly run-rate by day 60 | CAC | Stockout risk (30d, no action) | Action |",
          "|---|---|---|---|---|---|"]
    for v in F["scaling"].values():
        L.append(f"| {v['label']} | {v['units_next_60d_p50']:,} | {v['monthly_run_rate_day60']:,} | ${v['cac']} | "
                 f"{v['p_stockout_30d_no_action']:.0%} | {v['action']} (${v['cash_usd']:,}) |")
    s30 = F["scaling"].get("scale_30k")
    if s30 and s30["p_stockout_30d_no_action"] > 0.5:
        L += ["", f"**Recommendation:** don't ramp Sleep Gummies past $10K/day until "
              f"{F['skus']['KD-SLEEP']['inventory']['expedite_po'] or 'the next PO'} has landed. At $30K/day we would "
              f"most likely sell out by {s30['first_stockout_risk_date']}, and a new PO placed today cannot arrive in time. "
              "Sync the ramp with PO arrivals, or ask the manufacturer to split and pull in the open POs."]
    acc = F["model_accuracy_28d_wape"]
    L += ["", "_Model check: average 28-day error (WAPE) in backtests: " + ", ".join(
        f"{NAMES[s]} {v['model_wape']:.0%} vs {v['naive_wape']:.0%} for a trailing-average forecast" for s, v in acc.items()) + "._"]
    return "\n".join(L)


SYSTEM = """You are the supply chain and inventory manager for a subscription DTC brand.
Write today's brief for the founder and head of operations, to be read aloud on a Loom.
Rules: use ONLY numbers that appear in the JSON facts; never invent or round them differently.
Lead with what needs a decision today. Then stock position per product, demand outlook,
and what changes if ad spend scales. Under 250 words. Plain, direct sentences."""


def llm_report(F, model=None):
    """Optional: needs `pip install anthropic` and ANTHROPIC_API_KEY. Falls back to the template."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model or os.getenv("REPORT_MODEL", "claude-sonnet-5-5"), max_tokens=1200, system=SYSTEM,
        messages=[{"role": "user", "content": "Facts:\n" + json.dumps(F, indent=1, default=str)}])
    return msg.content[0].text
