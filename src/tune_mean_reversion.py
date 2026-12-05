"""
Coordinate-descent parameter sweep for mean_reversion, on AAPL and MSFT
in-sample only (same discipline as the swing bot's tune_combo.py: vary one
parameter at a time around a trusted baseline, accept the single best
change, verify with a targeted stacking test before combining - out-of-
sample stays a rare final check, not a tuning tool).

Baseline (round 3): entry_z=2.0, exit_z=0.3, window=20, stop_pct=0.005.
"""
import pandas as pd

from backtest_intraday import run_backtest, split_period
from data_utils import load_1min
from intraday_strategies import generate_signals_mean_reversion

SYMBOLS = ["AAPL", "MSFT"]
BASELINE = {"entry_z": 2.0, "exit_z": 0.3, "window": 20}
STOP_PCT = 0.005

RAW = {s: load_1min(s) for s in SYMBOLS}


def run_variant(params: dict) -> dict:
    per_symbol = {}
    for symbol in SYMBOLS:
        df = generate_signals_mean_reversion(RAW[symbol].copy(), **params)
        if "session_date" not in df.columns:
            df["session_date"] = df.index.date
        df_is = split_period(df, "in_sample", 0.8)
        r = run_backtest(df_is, stop_pct=STOP_PCT)
        r.pop("trades_df", None)
        r.pop("exit_reasons", None)
        per_symbol[symbol] = r
    avg_return = sum(per_symbol[s]["total_return_pct"] for s in SYMBOLS) / len(SYMBOLS)
    avg_sharpe = sum(per_symbol[s]["sharpe_per_trade"] for s in SYMBOLS if per_symbol[s]["sharpe_per_trade"] == per_symbol[s]["sharpe_per_trade"]) / len(SYMBOLS)
    return {"avg_return_pct": round(avg_return, 2), "avg_sharpe": round(avg_sharpe, 3), "per_symbol": per_symbol}


def main():
    rows = []

    base_result = run_variant(BASELINE)
    rows.append({"variant": "baseline", **BASELINE, "avg_return_pct": base_result["avg_return_pct"], "avg_sharpe": base_result["avg_sharpe"]})
    print(f"baseline {BASELINE}: avg_return={base_result['avg_return_pct']}%  avg_sharpe={base_result['avg_sharpe']}  ({base_result['per_symbol']['AAPL']['total_return_pct']}% AAPL / {base_result['per_symbol']['MSFT']['total_return_pct']}% MSFT)")

    variants = {
        "entry_z": [1.5, 2.5, 3.0],
        "exit_z": [0.0, 0.5, 0.75],
        "window": [10, 30, 40],
    }

    best_per_param = {}
    for param, values in variants.items():
        best = None
        for v in values:
            params = dict(BASELINE)
            params[param] = v
            result = run_variant(params)
            rows.append({"variant": f"{param}={v}", **params, "avg_return_pct": result["avg_return_pct"], "avg_sharpe": result["avg_sharpe"]})
            print(f"{param}={v}: avg_return={result['avg_return_pct']}%  avg_sharpe={result['avg_sharpe']}  ({result['per_symbol']['AAPL']['total_return_pct']}% AAPL / {result['per_symbol']['MSFT']['total_return_pct']}% MSFT)")
            if best is None or result["avg_sharpe"] > best[1]:
                best = (v, result["avg_sharpe"])
        best_per_param[param] = best[0]

    print(f"\nBest single-parameter values (by avg Sharpe): {best_per_param}")

    # Stacking check: combine the best single-parameter changes, see if they compound
    stacked_params = dict(BASELINE)
    stacked_params.update(best_per_param)
    stacked_result = run_variant(stacked_params)
    rows.append({"variant": "stacked_best", **stacked_params, "avg_return_pct": stacked_result["avg_return_pct"], "avg_sharpe": stacked_result["avg_sharpe"]})
    print(f"\nstacked {stacked_params}: avg_return={stacked_result['avg_return_pct']}%  avg_sharpe={stacked_result['avg_sharpe']}  ({stacked_result['per_symbol']['AAPL']['total_return_pct']}% AAPL / {stacked_result['per_symbol']['MSFT']['total_return_pct']}% MSFT)")

    pd.DataFrame(rows).to_csv("../data/mean_reversion_tuning.csv", index=False)
    print("\nsaved -> ../data/mean_reversion_tuning.csv")


if __name__ == "__main__":
    main()
