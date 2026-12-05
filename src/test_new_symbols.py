"""
One-off, round-14-style curiosity check: how does the surviving mean_reversion
strategy (round 3/5 default params, same as what's actually running live on
MSFT) do on TSLA, NVDA, AMZN and AMD? Mirrors round 6's cost-sweep table
exactly (same stop_pct, same cost grid, same 80/20 IS/OOS split) so the
numbers are directly comparable to MSFT/AAPL's round 6 results.
"""
import pandas as pd
from data_utils import load_1min
from intraday_strategies import generate_signals_mean_reversion
from backtest_intraday import run_backtest, split_period

SYMBOLS = ["TSLA", "NVDA", "AMZN", "AMD"]
STRATEGY_PARAMS = dict(entry_z=2.0, exit_z=0.3, window=20, trend_rule="1h")
STOP_PCT = 0.01
COSTS = [0.0, 0.0001, 0.0002]  # 0bp, 1bp, 2bp round-trip

rows = []
for symbol in SYMBOLS:
    raw = load_1min(symbol)
    df = generate_signals_mean_reversion(raw.copy(), **STRATEGY_PARAMS)
    if "session_date" not in df.columns:
        df["session_date"] = df.index.date
    for period in ["in_sample", "out_of_sample"]:
        split = split_period(df, period, 0.8)
        if split.empty:
            continue
        for cost in COSTS:
            result = run_backtest(split, stop_pct=STOP_PCT, position_frac=0.2, cost_pct=cost)
            result.pop("trades_df", None)
            result.pop("exit_reasons", None)
            rows.append({"symbol": symbol, "period": period, "cost_bp": cost * 10000, **result})

summary = pd.DataFrame(rows)
summary.to_csv("../data/new_symbols_mean_reversion.csv", index=False)

print(summary[["symbol", "period", "cost_bp", "num_trades", "total_return_pct", "win_rate_pct", "sharpe_per_trade", "max_dd_pct"]].to_string(index=False))
print("\nsaved -> ../data/new_symbols_mean_reversion.csv")
