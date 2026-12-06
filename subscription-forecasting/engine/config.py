"""Settings a planner would change. Everything else is learned from data."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

AS_OF = pd.Timestamp("2026-11-30")   # last day of actuals
HORIZON_DAYS = 120
N_PATHS = 1000                       # Monte Carlo simulations
SEED = 7

SERVICE_LEVEL = 0.95                 # target: <5% chance of a stockout
REVIEW_DAYS = 7                      # how often we place orders
MAX_COVER_DAYS = 100                 # above this, flag cash tied up in stock
RECENCY_HALF_LIFE_DAYS = 90          # newer days count more when fitting

# Daily Meta spend plans. Ramps are linear over `ramp_days` starting the day after AS_OF.
SCENARIOS = {
    "hold_10k": {"label": "Hold Sleep at $10K/day",
                 "KD-SLEEP": {"target": 10_000, "ramp_days": 0}},
    "scale_20k": {"label": "Scale Sleep to $20K/day",
                  "KD-SLEEP": {"target": 20_000, "ramp_days": 10}},
    "scale_30k": {"label": "Scale Sleep to $30K/day",
                  "KD-SLEEP": {"target": 30_000, "ramp_days": 14}},
}
# hero product plan, same in every scenario
BASE_SPEND = {"KD-GREENS": {"target": 2_400, "ramp_days": 0},
              "KD-SLEEP": {"target": 10_000, "ramp_days": 0}}
