"""
Curiosity check: does plain ORB (already tested + failed on AAPL/MSFT/NVDA/SPY
in round 1) do any better on higher-beta names? Using TSLA/AMD (data already
fetched for the earlier mean_reversion curiosity check). Two views:
  1. Raw, matching round 1's exact methodology (position_frac=1.0, no cost,
     stop_pct=0.01) -- directly comparable to the original AAPL/MSFT/NVDA/SPY
     numbers in data/intraday_summary_*_stop0.01.csv.
  2. Realistic, matching the live bot's actual sizing/cost assumptions
     (position_frac=0.2, 1bp round-trip cost) -- directly comparable to the
     mean_reversion TSLA/AMD numbers from the earlier curiosity check.
"""
import pandas as pd
from data_utils import load_1min
from intraday_strategies import generate_signals_orb
from backtest_intraday import run_backtest, split_period

SYMBOLS = ["TSLA", "AMD"]
STOP_PCT = 0.01

CONFIGS = [
    {"label": "raw (matches round 1 methodology)", "position_frac": 1.0, "cost_pct": 0.0},
    {"label": "realistic (matches live bot sizing + 1bp cost)", "position_frac": 0.2, "cost_pct": 0.0001},
]

rows = []
for symbol in SYMBOLS:
    raw = load_1min(symbol)
    df = generate_signals_orb(raw.copy())  # defaults: or_minutes=15, trend_rule="1h"
    if "session_date" not in df.columns:
        df["session_date"] = df.index.date
    for period in ["in_sample", "out_of_sample"]:
        split = split_period(df, period, 0.8)
        if split.empty:
            continue
        for cfg in CONFIGS:
            result = run_backtest(split, stop_pct=STOP_PCT, position_frac=cfg["position_frac"], cost_pct=cfg["cost_pct"])
            result.pop("trades_df", None)
            result.pop("exit_reasons", None)
            rows.append({"symbol": symbol, "period": period, "config": cfg["label"], **result})

summary = pd.DataFrame(rows)
summary.to_csv("../data/orb_highbeta_test.csv", index=False)
print(summary[["symbol", "period", "config", "num_trades", "total_return_pct", "win_rate_pct", "sharpe_per_trade", "max_dd_pct"]].to_string(index=False))
print("\nsaved -> ../data/orb_highbeta_test.csv")
