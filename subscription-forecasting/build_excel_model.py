"""
Build the founder-facing Excel model:  python build_excel_model.py
Inputs are filled from the fitted Python engine; every projection is an Excel formula,
so a founder can change spend, churn or lead time and see the plan move.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "engine"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.chart import BarChart, LineChart, Reference  # noqa: E402
from openpyxl.comments import Comment  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter as L  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

from config import AS_OF, BASE_SPEND, OUT, SCENARIOS  # noqa: E402
from forecast import fit_all, load, spend_plan  # noqa: E402
from models import cohort_counts  # noqa: E402

MONTHS = 12
SKUS = ["KD-GREENS", "KD-SLEEP"]
NAMES = {"KD-GREENS": "Daily Greens", "KD-SLEEP": "Sleep Gummies"}
FONT = "Arial"
BLUE = Font(name=FONT, color="0000FF")
BLACK = Font(name=FONT)
GREEN = Font(name=FONT, color="008000")
BOLD = Font(name=FONT, bold=True)
TITLE = Font(name=FONT, bold=True, size=14)
YELLOW = PatternFill("solid", fgColor="FFFF00")
HEAD = PatternFill("solid", fgColor="DDE4EE")
THIN = Border(bottom=Side(style="thin", color="BBBBBB"))
USD = '$#,##0;($#,##0);"-"'
USD2 = '$#,##0.00;($#,##0.00);"-"'
NUM = '#,##0;(#,##0);"-"'
PCT = '0.0%;(0.0%);"-"'


def style_row(ws, row, c1, c2, font=None, fmt=None, fill=None):
    for c in range(c1, c2 + 1):
        cell = ws.cell(row, c)
        if font:
            cell.font = font
        if fmt:
            cell.number_format = fmt
        if fill:
            cell.fill = fill


def header(ws, row, labels, start=1):
    for i, t in enumerate(labels):
        c = ws.cell(row, start + i, t)
        c.font, c.fill, c.alignment = BOLD, HEAD, Alignment(wrap_text=True, vertical="center")


def gather():
    d = load()
    fits, _ = fit_all(d)
    df = d["df"]
    p = {}
    for s in SKUS:
        acq, ret = fits[s]["acq"], fits[s]["ret"]
        wk = (5 + 2 * np.exp(acq.weekend)) / 7
        A = float(np.exp(acq.intercept - acq.beta * acq.center + acq.sigma ** 2 / 2) * wk)
        last = df[(df.sku == s) & (df.date > AS_OF - pd.Timedelta(days=30)) & (df.date <= AS_OF)]
        _, _, lastc = cohort_counts(d["cohorts"][d["cohorts"].sku == s], AS_OF)
        lastc = lastc[lastc.active > 0].assign(k=lambda x: x.renewals_completed.clip(upper=12))
        buckets = lastc.groupby("k").active.sum().reindex(range(13), fill_value=0)
        lt = d["pos"][(d["pos"].status == "received")].lead_time_days
        prod = d["products"].loc[s]
        p[s] = dict(
            price=float(prod.price_usd), cost=float(prod.unit_cost_usd), moq=int(prod.moq),
            lead=round(float(lt.mean()), 0), A=round(A, 4), beta=round(acq.beta, 4),
            a=round(ret.a, 4), b=round(ret.b, 4), skip=round(fits[s]["skip"], 4),
            ot_ratio=round(float(last.one_time_orders.sum() / last.new_sub_orders.sum()), 3),
            upo=round(fits[s]["units_per_onetime"], 2),
            on_hand=int(d["inventory"].query("sku == @s and date == @AS_OF").on_hand.iloc[0]),
            buckets=[int(v) for v in buckets.values],
        )
    # monthly average daily spend for each plan
    months = pd.date_range(AS_OF + pd.Timedelta(days=1), periods=MONTHS, freq="MS")
    plans = []
    g = spend_plan("KD-GREENS", BASE_SPEND["KD-GREENS"], horizon=400)
    plans.append(("Daily Greens plan", "Daily Greens",
                  [round(g[g.date.dt.to_period("M") == m.to_period("M")].spend_usd.mean()) for m in months]))
    for key, sc in SCENARIOS.items():
        sp = spend_plan("KD-SLEEP", sc["KD-SLEEP"], horizon=400)
        lab = sc["label"].replace("Sleep ", "").replace("Hold at", "Hold at").replace("Scale to", "Scale to")
        plans.append((lab, "Sleep Gummies",
                      [round(sp[sp.date.dt.to_period("M") == m.to_period("M")].spend_usd.mean()) for m in months]))
    plans.append(("Custom", "Sleep Gummies", [10000] * MONTHS))
    pos = d["pos"][d["pos"].status == "open"].copy()
    return p, plans, pos


def build(path):
    p, plans, pos = gather()
    wb = Workbook()

    # ------------------------------------------------------------------ README
    rd = wb.active
    rd.title = "README"
    lines = [
        ("Kova Daily: subscription demand & inventory model", TITLE),
        ("Portfolio project. All data is simulated for a fictional brand; parameters were fitted by the Python engine.", BLACK),
        ("", BLACK),
        ("How to use", BOLD),
        ("1. On Inputs, pick the product (B3) and the ad spend plan (B4). Yellow cells are the levers.", BLACK),
        ("2. Edit any blue number (spend per day, churn, lead time, MOQ, stock) to test a what-if.", BLACK),
        ("3. Summary shows demand, cost per subscriber, the first stockout month and the next purchase order.", BLACK),
        ("4. Model has the month-by-month build; Cohorts and Curves show the renewal maths.", BLACK),
        ("", BLACK),
        ("Colour code", BOLD),
        ("Blue text = input you can change. Black = formula. Green = pulled from another sheet. Yellow fill = key lever.", BLACK),
        ("", BLACK),
        ("How demand is built", BOLD),
        ("New subscribers per day = A x (ad spend per day)^beta. beta below 1 means each extra dollar buys fewer subscribers.", BLACK),
        ("Survival after k renewals S(k) = B(a, b+k) / B(a, b): the shifted-beta-geometric churn model.", BLACK),
        ("Renewals = existing subscribers rolled forward through S(k), plus each new monthly cohort, less skips.", BLACK),
        ("One-time units = new subscribers x one-time orders per new subscriber x units per one-time order.", BLACK),
        ("", BLACK),
        ("Ordering logic", BOLD),
        ("Stock is projected with open POs only. Wherever month-end stock falls below the safety stock target, the model", BLACK),
        ("plans a new PO arriving that month (rounded up to the MOQ) and shows when it must be placed, given the lead time.", BLACK),
        ("A place-by date before the first forecast month means it is already too late: expedite an open PO or cut spend.", BLACK),
        ("", BLACK),
        ("Limits", BOLD),
        ("This workbook is a monthly, median-case view. The Python engine runs daily with 1,000 Monte Carlo paths for", BLACK),
        ("risk ranges; use it for stockout probabilities and use this workbook for quick what-ifs.", BLACK),
    ]
    for i, (t, f) in enumerate(lines, 1):
        rd.cell(i, 1, t).font = f
    rd.column_dimensions["A"].width = 120

    # ------------------------------------------------------------------ Inputs
    ws = wb.create_sheet("Inputs")
    ws["A1"], ws["A1"].font = "Inputs", TITLE
    ws["A3"], ws["A4"], ws["A5"], ws["A6"], ws["A7"] = ("Product to model", "Sleep Gummies spend plan",
                                                        "First forecast month", "Safety stock (days of demand)",
                                                        "Selected product column (1 or 2)")
    for r in range(3, 8):
        ws.cell(r, 1).font = BOLD
    ws["B3"], ws["B4"] = "Sleep Gummies", plans[1][0]
    ws["B5"] = pd.Timestamp("2026-12-01").to_pydatetime()
    ws["B5"].number_format = "mmm yyyy"
    ws["B6"] = 14
    ws["B7"] = '=MATCH(B3,$B$10:$C$10,0)'
    for c in ("B3", "B4"):
        ws[c].font, ws[c].fill = BLUE, YELLOW
    for c in ("B5", "B6"):
        ws[c].font = BLUE
    ws["B6"].fill = YELLOW
    ws["C6"] = "Days of next month's demand to hold as a buffer against forecast error and supplier delay."
    ws["C3"] = "Choose from the list."
    ws["C4"] = "Applies to Sleep Gummies only. Choose Custom and edit row 32 for your own plan."
    dv1 = DataValidation(type="list", formula1='"Daily Greens,Sleep Gummies"', allow_blank=False)
    dv2 = DataValidation(type="list", formula1='"' + ",".join(pl[0] for pl in plans[1:]) + '"', allow_blank=False)
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add("B3")
    dv2.add("B4")

    header(ws, 9, ["Product parameters", "", "", "Selected", "Source / note"])
    ws.cell(10, 1, "Parameter").font = BOLD
    ws.cell(10, 2, "Daily Greens").font = BOLD
    ws.cell(10, 3, "Sleep Gummies").font = BOLD
    params = [
        ("Price ($ per unit)", "price", USD2, "Product master (simulated)."),
        ("Unit cost ($ per unit)", "cost", USD2, "Manufacturer quote (simulated)."),
        ("Minimum order quantity (units)", "moq", NUM, "Manufacturer MOQ (simulated)."),
        ("Lead time (days)", "lead", NUM, "Average of received POs, engine fit."),
        ("Response level A (new subs/day)", "A", "0.0000", "Engine fit: log-log regression of daily new subscribers on Meta spend, weekday-averaged."),
        ("Response slope beta", "beta", "0.000", "Engine fit. Sleep Gummies is pooled toward Daily Greens because it has little history."),
        ("Churn shape a (sBG)", "a", "0.000", "Engine fit: maximum likelihood on cohort data."),
        ("Churn shape b (sBG)", "b", "0.000", "Engine fit: maximum likelihood on cohort data."),
        ("Skip / failed payment rate", "skip", PCT, "Engine estimate: renewals due vs renewals shipped, last 90 days."),
        ("One-time orders per new subscriber", "ot_ratio", "0.000", "Last 30 days of actuals."),
        ("Units per one-time order", "upo", "0.00", "History."),
        ("Stock on hand at start (units)", "on_hand", NUM, "Inventory snapshot on 30 Nov 2026."),
    ]
    prow = {}
    for i, (lab, key, fmt, note) in enumerate(params):
        r = 11 + i
        prow[key] = r
        ws.cell(r, 1, lab).font = BLACK
        for j, s in enumerate(SKUS):
            c = ws.cell(r, 2 + j, p[s][key])
            c.font, c.number_format = BLUE, fmt
        c = ws.cell(r, 4, f"=INDEX(B{r}:C{r},$B$7)")
        c.number_format = fmt
        ws.cell(r, 5, note).font = BLACK
    ws.cell(prow["beta"], 2).comment = Comment("beta < 1: doubling spend gives less than double the new subscribers.", "Model")

    r0 = 25
    header(ws, r0, ["Ad spend plans ($ per day, monthly average)", "Product"] +
           [f"M{m}" for m in range(1, MONTHS + 1)])
    for i, (lab, prod, vals) in enumerate(plans):
        r = r0 + 1 + i
        ws.cell(r, 1, lab).font = BLACK
        ws.cell(r, 2, prod).font = BLACK
        for m, v in enumerate(vals):
            c = ws.cell(r, 3 + m, v)
            c.font, c.number_format = BLUE, USD
        if lab == "Custom":
            style_row(ws, r, 3, 2 + MONTHS, fill=YELLOW)
    plan_first, plan_last = r0 + 2, r0 + len(plans)    # Sleep plans incl. Custom
    greens_row = r0 + 1
    ws.cell(r0 + len(plans) + 1, 1, "Ramps from the engine's spend plans: linear from $10K/day to the target over 10-14 days starting 1 Dec.").font = Font(name=FONT, italic=True, color="666666")

    r1 = 36
    header(ws, r1, ["Active subscribers today, by renewals completed", "Daily Greens", "Sleep Gummies", "Selected"])
    for k in range(13):
        r = r1 + 1 + k
        ws.cell(r, 1, k if k < 12 else 12).number_format = "0"
        if k == 12:
            ws.cell(r, 1).comment = Comment("12 or more renewals, treated as 12.", "Model")
        for j, s in enumerate(SKUS):
            c = ws.cell(r, 2 + j, p[s]["buckets"][k])
            c.font, c.number_format = BLUE, NUM
        ws.cell(r, 4, f"=INDEX(B{r}:C{r},$B$7)").number_format = NUM
    base_first, base_last = r1 + 1, r1 + 13
    ws.cell(base_last + 1, 1, "Source: subscription platform export (simulated), active subscribers on 30 Nov 2026.").font = Font(name=FONT, italic=True, color="666666")

    r2 = 53
    header(ws, r2, ["Open purchase orders", "Product", "ETA", "Quantity", "Arrival month #"])
    for i, po in enumerate(pos.itertuples()):
        r = r2 + 1 + i
        ws.cell(r, 1, po.po_id).font = BLUE
        ws.cell(r, 2, NAMES[po.sku]).font = BLUE
        c = ws.cell(r, 3, po.eta.to_pydatetime())
        c.font, c.number_format = BLUE, "d mmm yyyy"
        c = ws.cell(r, 4, int(po.qty))
        c.font, c.number_format = BLUE, NUM
        ws.cell(r, 5, f"=(YEAR(C{r})-YEAR($B$5))*12+MONTH(C{r})-MONTH($B$5)+1").number_format = "0"
    po_first, po_last = r2 + 1, r2 + 12   # room to add POs
    ws.cell(po_last + 1, 1, "Add new POs in the empty rows above (up to row %d)." % po_last).font = Font(name=FONT, italic=True, color="666666")
    for r in range(r2 + 1 + len(pos), po_last + 1):
        for c in range(1, 5):
            ws.cell(r, c).font = BLUE
        ws.cell(r, 3).number_format = "d mmm yyyy"
        ws.cell(r, 4).number_format = NUM
        ws.cell(r, 5, f'=IF(C{r}="","",(YEAR(C{r})-YEAR($B$5))*12+MONTH(C{r})-MONTH($B$5)+1)').number_format = "0"
    ws.column_dimensions["A"].width = 44
    for col in range(2, 3 + MONTHS):
        ws.column_dimensions[L(col)].width = 14
    ws.column_dimensions["E"].width = 16

    # ------------------------------------------------------------------ Curves
    cv = wb.create_sheet("Curves")
    cv["A1"], cv["A1"].font = "Retention curve for the selected product", TITLE
    header(cv, 3, ["Renewals completed k", "Still active S(k)", "Churn at renewal k"])
    for k in range(0, 31):
        r = 4 + k
        cv.cell(r, 1, k)
        cv.cell(r, 2, f"=EXP(GAMMALN(Inputs!$D${prow['b']}+A{r})+GAMMALN(Inputs!$D${prow['a']}+Inputs!$D${prow['b']})"
                      f"-GAMMALN(Inputs!$D${prow['b']})-GAMMALN(Inputs!$D${prow['a']}+Inputs!$D${prow['b']}+A{r}))").number_format = PCT
        if k >= 1:
            cv.cell(r, 3, f"=1-B{r}/B{r-1}").number_format = PCT
    cv.column_dimensions["A"].width = 22
    cv.column_dimensions["B"].width = 18
    cv.column_dimensions["C"].width = 20
    S = lambda expr: f"INDEX(Curves!$B$4:$B$34,{expr}+1)"  # noqa: E731

    # ------------------------------------------------------------------ Model (needs row refs for cohorts)
    md = wb.create_sheet("Model")
    co = wb.create_sheet("Cohorts")
    FC = 3  # first month column
    R = dict(month=4, days=5, spend=6, spend_m=7, new=8, cac=9, ren_old=10, ren_new=11, ot_orders=12,
             ot_units=13, units=14, revenue=15, open=18, arrivals=19, close=20, cover=21, stockout=22,
             ss=23, order=24, place_by=25, late=26, close_plan=27, cash=28, order_flag=29)

    # Cohorts sheet
    co["A1"], co["A1"].font = "Renewal cohorts for the selected product", TITLE
    co["A3"] = "Existing subscribers: renewals shipped each month (active x survival ratio x (1 - skip))"
    co["A3"].font = BOLD
    header(co, 4, ["Renewals completed today", "Active today"] + [f"M{m}" for m in range(1, MONTHS + 1)])
    for k in range(13):
        r = 5 + k
        co.cell(r, 1, k)
        c = co.cell(r, 2, f"=Inputs!D{base_first + k}")
        c.font, c.number_format = GREEN, NUM
        for m in range(1, MONTHS + 1):
            co.cell(r, 2 + m, f"=$B{r}*{S(f'$A{r}+{m}')}/{S(f'$A{r}')}*(1-Inputs!$D${prow['skip']})").number_format = NUM
    old_total = 18
    co.cell(old_total, 1, "Total").font = BOLD
    for m in range(1, MONTHS + 1):
        c = co.cell(old_total, 2 + m, f"=SUM({L(2+m)}5:{L(2+m)}17)")
        c.font, c.number_format = BOLD, NUM

    co["A21"] = "New subscribers: renewals shipped from each month's new cohort"
    co["A21"].font = BOLD
    header(co, 22, ["Cohort month #", "New subscribers"] + [f"M{m}" for m in range(1, MONTHS + 1)])
    for j in range(1, MONTHS + 1):
        r = 22 + j
        co.cell(r, 1, j)
        c = co.cell(r, 2, f"=INDEX(Model!$C${R['new']}:${L(FC+MONTHS-1)}${R['new']},$A{r})")
        c.font, c.number_format = GREEN, NUM
        for m in range(1, MONTHS + 1):
            co.cell(r, 2 + m, f"=IF({m}>$A{r},$B{r}*{S(f'{m}-$A{r}')}*(1-Inputs!$D${prow['skip']}),0)").number_format = NUM
    new_total = 22 + MONTHS + 1
    co.cell(new_total, 1, "Total").font = BOLD
    for m in range(1, MONTHS + 1):
        c = co.cell(new_total, 2 + m, f"=SUM({L(2+m)}23:{L(2+m)}{22+MONTHS})")
        c.font, c.number_format = BOLD, NUM
    co.column_dimensions["A"].width = 26
    co.column_dimensions["B"].width = 16

    # Model sheet
    md["A1"], md["A1"].font = "Monthly demand and inventory plan", TITLE
    md["A2"] = '="Product: "&Inputs!B3&"   |   Spend plan: "&IF(Inputs!B3="Daily Greens","Daily Greens plan",Inputs!B4)'
    labels = {
        "month": "Month", "days": "Days in month", "spend": "Ad spend per day ($)", "spend_m": "Ad spend in month ($)",
        "new": "New subscribers (first orders)", "cac": "Cost per new subscriber ($)",
        "ren_old": "Renewals from today's subscribers", "ren_new": "Renewals from new subscribers",
        "ot_orders": "One-time orders", "ot_units": "One-time units", "units": "Total units demanded",
        "revenue": "Revenue ($)", "open": "Opening stock", "arrivals": "Arrivals from open POs",
        "close": "Closing stock, no new orders", "cover": "Days of cover at month end (no new orders)",
        "stockout": "Stockout this month? (1 = yes)", "ss": "Safety stock target",
        "order": "New PO arriving this month (planned)", "place_by": "PO must be placed by",
        "late": "Too late to order? (1 = yes)", "close_plan": "Closing stock with planned POs",
        "cash": "Cash for planned PO ($)", "order_flag": "Planned PO this month? (1 = yes)",
    }
    md.cell(R["month"] - 1, 1, "Demand").font = BOLD
    md.cell(R["open"] - 1, 1, "Inventory").font = BOLD
    for k, r in R.items():
        md.cell(r, 1, labels[k]).font = BLACK
    sel_plan = (f"IF(Inputs!$B$3=\"Daily Greens\",Inputs!{{c}}{greens_row},"
                f"INDEX(Inputs!{{c}}{plan_first}:{{c}}{plan_last},MATCH(Inputs!$B$4,Inputs!$A${plan_first}:$A${plan_last},0)))")
    for i in range(MONTHS):
        c = FC + i
        col, prev = L(c), L(c - 1)
        icol = L(3 + i)            # matching month column on Inputs
        ccol = L(3 + i)            # matching month column on Cohorts
        m = i + 1
        md.cell(R["month"], c, f"=EDATE(Inputs!$B$5,{i})").number_format = "mmm yyyy"
        md.cell(R["days"], c, f"=DAY(EOMONTH({col}{R['month']},0))")
        cell = md.cell(R["spend"], c, "=" + sel_plan.format(c=icol))
        cell.font, cell.number_format = GREEN, USD
        md.cell(R["spend_m"], c, f"={col}{R['spend']}*{col}{R['days']}").number_format = USD
        md.cell(R["new"], c, f"=Inputs!$D${prow['A']}*{col}{R['spend']}^Inputs!$D${prow['beta']}*{col}{R['days']}").number_format = NUM
        md.cell(R["cac"], c, f"=IF({col}{R['new']}>0,{col}{R['spend_m']}/{col}{R['new']},0)").number_format = USD2
        cell = md.cell(R["ren_old"], c, f"=Cohorts!{ccol}{old_total}")
        cell.font, cell.number_format = GREEN, NUM
        cell = md.cell(R["ren_new"], c, f"=Cohorts!{ccol}{new_total}")
        cell.font, cell.number_format = GREEN, NUM
        md.cell(R["ot_orders"], c, f"={col}{R['new']}*Inputs!$D${prow['ot_ratio']}").number_format = NUM
        md.cell(R["ot_units"], c, f"={col}{R['ot_orders']}*Inputs!$D${prow['upo']}").number_format = NUM
        cell = md.cell(R["units"], c, f"={col}{R['new']}+{col}{R['ren_old']}+{col}{R['ren_new']}+{col}{R['ot_units']}")
        cell.number_format, cell.font = NUM, BOLD
        md.cell(R["revenue"], c, f"={col}{R['units']}*Inputs!$D${prow['price']}").number_format = USD
        md.cell(R["open"], c, f"=Inputs!$D${prow['on_hand']}" if i == 0 else f"={prev}{R['close']}").number_format = NUM
        if i == 0:
            md.cell(R["open"], c).font = GREEN
        md.cell(R["arrivals"], c, f"=SUMIFS(Inputs!$D${po_first}:$D${po_last},Inputs!$B${po_first}:$B${po_last},Inputs!$B$3,"
                                  f"Inputs!$E${po_first}:$E${po_last},{m})").number_format = NUM
        cell = md.cell(R["close"], c, f"={col}{R['open']}+{col}{R['arrivals']}-{col}{R['units']}")
        cell.number_format, cell.font = NUM, BOLD
        md.cell(R["cover"], c, f"=IF({col}{R['units']}>0,MAX(0,{col}{R['close']})/({col}{R['units']}/{col}{R['days']}),0)").number_format = "0"
        md.cell(R["stockout"], c, f"=IF({col}{R['close']}<0,1,0)")
        md.cell(R["ss"], c, f"=Inputs!$B$6*{col}{R['units']}/{col}{R['days']}").number_format = NUM
        prev_orders = f"SUM(${L(FC)}${R['order']}:{prev}{R['order']})" if i else "0"
        md.cell(R["order"], c, f"=IF({col}{R['ss']}-{col}{R['close']}-{prev_orders}>0,"
                               f"CEILING({col}{R['ss']}-{col}{R['close']}-{prev_orders},Inputs!$D${prow['moq']}),0)").number_format = NUM
        md.cell(R["place_by"], c, f"=IF({col}{R['order']}>0,{col}{R['month']}-Inputs!$D${prow['lead']},\"\")").number_format = "d mmm yyyy"
        md.cell(R["late"], c, f"=IF(AND({col}{R['order']}>0,{col}{R['place_by']}<Inputs!$B$5),1,0)")
        md.cell(R["close_plan"], c, f"={col}{R['close']}+SUM(${L(FC)}${R['order']}:{col}{R['order']})").number_format = NUM
        md.cell(R["cash"], c, f"={col}{R['order']}*Inputs!$D${prow['cost']}").number_format = USD
        md.cell(R["order_flag"], c, f"=IF({col}{R['order']}>0,1,0)")
    md.column_dimensions["A"].width = 44
    md.column_dimensions["B"].width = 2
    for i in range(MONTHS):
        md.column_dimensions[L(FC + i)].width = 13
    for r in (R["units"], R["close"]):
        style_row(md, r, 1, FC + MONTHS - 1, fill=PatternFill("solid", fgColor="F2F2F2"))
    md.freeze_panes = "C5"

    # ------------------------------------------------------------------ Summary
    sm = wb.create_sheet("Summary", 1)
    sm["A1"], sm["A1"].font = "Summary", TITLE
    sm["A2"] = '="Product: "&Inputs!B3&"   |   Spend plan: "&IF(Inputs!B3="Daily Greens","Daily Greens plan",Inputs!B4)'
    rng = lambda key, n=MONTHS: f"Model!${L(FC)}${R[key]}:${L(FC+n-1)}${R[key]}"  # noqa: E731
    rows = [
        ("Units demanded, next 3 months", f"=SUM({rng('units', 3)})", NUM),
        ("Units demanded, next 12 months", f"=SUM({rng('units')})", NUM),
        ("Units demanded in month 3", f"=Model!{L(FC+2)}{R['units']}", NUM),
        ("Revenue, next 12 months ($)", f"=SUM({rng('revenue')})", USD),
        ("Ad spend, next 12 months ($)", f"=SUM({rng('spend_m')})", USD),
        ("Average cost per new subscriber ($)", f"=IF(SUM({rng('new')})>0,SUM({rng('spend_m')})/SUM({rng('new')}),0)", USD2),
        ("Renewals as share of units, month 3", f"=IF(Model!{L(FC+2)}{R['units']}>0,(Model!{L(FC+2)}{R['ren_old']}+Model!{L(FC+2)}{R['ren_new']})/Model!{L(FC+2)}{R['units']},0)", PCT),
        ("First stockout month with open POs only", f"=IFERROR(INDEX({rng('month')},MATCH(1,{rng('stockout')},0)),\"None in 12 months\")", "mmm yyyy"),
        ("Next planned PO arrives in", f"=IFERROR(INDEX({rng('month')},MATCH(1,{rng('order_flag')},0)),\"None needed\")", "mmm yyyy"),
        ("Next planned PO quantity (units)", f"=IFERROR(INDEX({rng('order')},MATCH(1,{rng('order_flag')},0)),0)", NUM),
        ("Next planned PO must be placed by", f"=IFERROR(INDEX({rng('place_by')},MATCH(1,{rng('order_flag')},0)),\"-\")", "d mmm yyyy"),
        ("Cash for next planned PO ($)", f"=IFERROR(INDEX({rng('cash')},MATCH(1,{rng('order_flag')},0)),0)", USD),
        ("Months where ordering is already too late", f"=SUM({rng('late')})", "0"),
    ]
    header(sm, 4, ["Metric", "Value"])
    for i, (lab, f, fmt) in enumerate(rows):
        r = 5 + i
        sm.cell(r, 1, lab).font = BLACK
        c = sm.cell(r, 2, f)
        c.number_format, c.font = fmt, BOLD
        c.alignment = Alignment(horizontal="right")
    sm.cell(5 + len(rows) + 1, 1,
            '=IF(B17>0,"Action: at least one needed PO cannot arrive in time. Expedite an open PO, air-freight, or delay the spend increase.",'
            '"Action: place the next PO by the date above.")').font = Font(name=FONT, bold=True, color="C00000")
    sm.column_dimensions["A"].width = 46
    sm.column_dimensions["B"].width = 22

    # charts
    bar = BarChart()
    bar.type, bar.grouping, bar.overlap = "col", "stacked", 100
    bar.title = "Units demanded by source"
    bar.y_axis.title = "Units"
    cats = Reference(md, min_col=FC, max_col=FC + MONTHS - 1, min_row=R["month"])
    for key in ("new", "ren_old", "ren_new", "ot_units"):
        ref = Reference(md, min_col=1, max_col=FC + MONTHS - 1, min_row=R[key])
        bar.add_data(ref, from_rows=True, titles_from_data=True)
    # drop the spacer column B from each series
    for s in bar.series:
        s.val.numRef.f = s.val.numRef.f.replace("$B$", "$C$")
    bar.set_categories(cats)
    bar.x_axis.number_format = "mmm yy"
    bar.height, bar.width = 8, 18
    line = LineChart()
    line.title = "Month-end stock: open POs only vs with planned POs"
    line.y_axis.title = "Units"
    for key in ("close", "close_plan"):
        ref = Reference(md, min_col=1, max_col=FC + MONTHS - 1, min_row=R[key])
        line.add_data(ref, from_rows=True, titles_from_data=True)
    for s in line.series:
        s.val.numRef.f = s.val.numRef.f.replace("$B$", "$C$")
    line.set_categories(cats)
    line.x_axis.number_format = "mmm yy"
    line.height, line.width = 8, 18
    for ch in (bar, line):
        ch.roundedCorners = False
        ch.legend.position = "b"
        ch.legend.overlay = False
        ch.x_axis.delete = False
        ch.y_axis.delete = False
    sm.add_chart(bar, "D4")
    sm.add_chart(line, "D21")

    for sheet in wb.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.font and cell.font.name != FONT:
                    f = cell.font
                    cell.font = Font(name=FONT, bold=f.bold, italic=f.italic, color=f.color, size=f.size)
    wb.save(path)
    return path


if __name__ == "__main__":
    out = OUT / "Kova Daily Inventory Model.xlsx"
    print(build(out))
