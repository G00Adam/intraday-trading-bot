"""
One-off driver: runs every standalone strategy against every symbol,
in-sample, and prints a summary table. Loads each symbol's data once and
reuses it across strategies (same reasoning as the swing bot's
tune_combo.py - avoid re-reading disk per run).

Usage:
    python3 run_all_intraday.py
    python3 run_all_intraday.py --period out_of_sample
"""
import argparse

import pandas as pd

from backtest_intraday import BENCHMARK_STRATEGIES, STRATEGIES, run_backtest, split_period
from data_utils import load_1min

SYMBOLS = ["AAPL", "MSFT", "NVDA", "SPY"]
BENCHMARK_SYMBOL = "SPY"  # rs_rw is tested against SPY, so it's skipped for SPY itself


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", default="in_sample", choices=["in_sample", "out_of_sample", "full"])
    parser.add_argument("--stop-pct", type=float, default=0.005)
    args = parser.parse_args()

    benchmark_raw = load_1min(BENCHMARK_SYMBOL)

    rows = []
    for symbol in SYMBOLS:
        raw = load_1min(symbol)
        for strat_name, strat_fn in STRATEGIES.items():
            df = strat_fn(raw.copy())
            if "session_date" not in df.columns:
                df["session_date"] = df.index.date
            df = split_period(df, args.period, 0.8)
            if df.empty:
                continue
            result = run_backtest(df, stop_pct=args.stop_pct)
            result.pop("trades_df", None)
            result.pop("exit_reasons", None)
            rows.append({"symbol": symbol, "strategy": strat_name, **result})
            print(f"{symbol:6s} {strat_name:16s} done")

        if symbol != BENCHMARK_SYMBOL:
            for strat_name, strat_fn in BENCHMARK_STRATEGIES.items():
                df = strat_fn(raw.copy(), benchmark_raw.copy())
                if "session_date" not in df.columns:
                    df["session_date"] = df.index.date
                df = split_period(df, args.period, 0.8)
                if df.empty:
                    continue
                result = run_backtest(df, stop_pct=args.stop_pct)
                result.pop("trades_df", None)
                result.pop("exit_reasons", None)
                rows.append({"symbol": symbol, "strategy": strat_name, **result})
                print(f"{symbol:6s} {strat_name:16s} done")

    summary = pd.DataFrame(rows)
    print("\n" + summary.to_string(index=False))
    summary.to_csv(f"../data/intraday_summary_{args.period}_stop{args.stop_pct}.csv", index=False)
    print(f"\nsaved -> ../data/intraday_summary_{args.period}_stop{args.stop_pct}.csv")

    print("\n--- Averaged across symbols, by strategy ---")
    print(summary.groupby("strategy")[["num_trades", "total_return_pct", "win_rate_pct", "sharpe_per_trade", "max_dd_pct"]].mean().round(3))


if __name__ == "__main__":
    main()
