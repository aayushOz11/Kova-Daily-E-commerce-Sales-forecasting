"""
One command for the daily run:  python run_pipeline.py

  load exports -> fit models -> simulate demand per spend scenario -> plan inventory
  -> backtest -> write outputs/ and the daily brief
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "engine"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest import run_backtest  # noqa: E402
from config import AS_OF, OUT, SCENARIOS  # noqa: E402
from forecast import load, params_table, run_forecast  # noqa: E402
from models import sbg_survival  # noqa: E402
from report import facts, llm_report, template_report  # noqa: E402


def to_builtin(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    fits, onetime, fc, rec = run_forecast(d)
    params = params_table(fits)
    bt = run_backtest(d)

    num = fc.select_dtypes("number").columns
    fc[num] = fc[num].round(1)
    fc.to_csv(OUT / "forecast_daily.csv", index=False)
    rec.to_csv(OUT / "recommendations.csv", index=False)
    bt.to_csv(OUT / "backtest.csv", index=False)
    (OUT / "model_params.json").write_text(json.dumps(params, indent=2, default=to_builtin))

    F = facts(d, fc, rec, params, bt)
    (OUT / "daily_facts.json").write_text(json.dumps(F, indent=2, default=to_builtin))
    text = llm_report(F) or template_report(F)
    (OUT / "daily_report.md").write_text(text)

    # compact bundle for the dashboard
    hist = d["df"][d["df"].date > AS_OF - pd.Timedelta(days=120)]
    inv = d["inventory"][d["inventory"].date > AS_OF - pd.Timedelta(days=120)]
    curves = {}
    for s, f in fits.items():
        k = np.arange(0, 13)
        curves[s] = [round(float(v), 4) for v in sbg_survival(k, f["ret"].a, f["ret"].b)]
    spend_grid = list(range(1000, 40001, 1000))
    resp = {s: [round(float(np.exp(f["acq"].log_subs(x) + f["acq"].sigma ** 2 / 2)), 1) for x in spend_grid]
            for s, f in fits.items()}
    bundle = dict(
        as_of=str(AS_OF.date()),
        scenarios={k: v["label"] for k, v in SCENARIOS.items()},
        history=hist[["date", "sku", "spend_usd", "new_sub_orders", "renewal_orders", "one_time_orders",
                      "units_demanded"]].assign(date=lambda x: x.date.dt.strftime("%Y-%m-%d")).to_dict("records"),
        inventory_history=inv[["date", "sku", "on_hand"]].assign(date=lambda x: x.date.dt.strftime("%Y-%m-%d")).to_dict("records"),
        forecast=fc.assign(date=lambda x: x.date.astype(str)).to_dict("records"),
        recommendations=rec.to_dict("records"),
        backtest=bt.to_dict("records"),
        params=params, retention_curves=curves,
        response_curve=dict(spend=spend_grid, new_subs=resp),
        open_pos=d["pos"][d["pos"].status == "open"].assign(
            order_date=lambda x: x.order_date.dt.strftime("%Y-%m-%d"),
            eta=lambda x: x.eta.dt.strftime("%Y-%m-%d")).drop(columns=["lead_time_days"]).to_dict("records"),
        report_md=text,
    )
    (OUT / "dashboard_data.json").write_text(json.dumps(bundle, default=to_builtin))
    print(text)


if __name__ == "__main__":
    main()
