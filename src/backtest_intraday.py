"""
Intraday backtesting engine. Structurally mirrors the swing bot's
backtest.py (strategy-agnostic, in-sample/out-of-sample split, one shared
engine every strategy plugs into) but adapted for day trading:
    - many trades per day are possible (vs. the swing bot's days/weeks holds)
    - every position is forced flat by end of session - no overnight holds,
      that's the whole point of "day" trading and it also removes overnight
      gap risk from the picture entirely
    - a per-trade stop-loss is applied even at this early strategy-research
      stage (tighter than the swing bot's 10%, since intraday moves are much
      smaller) - a stand-in for the full Step 4 risk-management layer that
      comes later, just enough to stop one bad trade from dominating results
    - no commission/slippage modeled yet (same caveat as the swing bot
      started with) - worth revisiting given trade counts here can be higher

Usage:
    python3 backtest_intraday.py --symbol AAPL --strategy orb --period in_sample
    python3 backtest_intraday.py --symbol AAPL --strategy orb_vwap --period out_of_sample --stop-pct 0.007
"""
import argparse

import numpy as np
import pandas as pd

from data_utils import load_1min
from intraday_strategies import (
    generate_signals_liquidity_sweep,
    generate_signals_gap_fill,
    generate_signals_momentum_gap,
    generate_signals_orb,
    generate_signals_mean_reversion,
    generate_signals_orb_vwap,
    generate_signals_rs_mean_reversion,
    generate_signals_rs_rw,
    generate_signals_vol_regime_confluence,
    generate_signals_vwap,
)

STRATEGIES = {
    "orb": generate_signals_orb,
    "vwap": generate_signals_vwap,
    "momentum_gap": generate_signals_momentum_gap,
    "liquidity_sweep": generate_signals_liquidity_sweep,
    "orb_vwap": generate_signals_orb_vwap,
    "mean_reversion": generate_signals_mean_reversion,
    "gap_fill": generate_signals_gap_fill,
}
# rs_rw needs a benchmark symbol's data too, so it's kept separate from the
# uniform (df, trend_rule) signature the others share - callers special-case it.
BENCHMARK_STRATEGIES = {"rs_rw": generate_signals_rs_rw, "rs_mean_reversion": generate_signals_rs_mean_reversion, "vol_regime_confluence": generate_signals_vol_regime_confluence}

FORCE_FLAT_TIME = pd.Timestamp("15:55").time()  # ET - clear of the 4pm close, avoids closing-auction noise


def split_period(df: pd.DataFrame, period: str, in_sample_frac: float) -> pd.DataFrame:
    days = sorted(df["session_date"].unique())
    split_idx = int(len(days) * in_sample_frac)
    split_day = days[split_idx]
    if period == "in_sample":
        return df[df["session_date"] < split_day]
    elif period == "out_of_sample":
        return df[df["session_date"] >= split_day]
    return df


def run_backtest(
    df: pd.DataFrame,
    stop_pct: float,
    starting_capital: float = 10000.0,
    position_frac: float = 1.0,
    cost_pct: float = 0.0,
) -> dict:
    """
    position_frac: fraction of current capital risked per trade (1.0 = all-in
    every trade, the original assumption). Needed for any strategy that
    trades often - compounding 100% of capital on thousands of sequential
    trades produces returns no real account could achieve (position_frac
    lets a strategy like pair_reversion, which trades ~10-14x/day, be sized
    the way a real account actually would be: a fixed slice of capital per
    trade, not all of it).
    cost_pct: round-trip transaction cost (spread/slippage) deducted from
    every trade's pnl_pct, e.g. 0.0002 = 2 basis points. Default 0 keeps
    every prior single-stock result unchanged; only strategies with much
    higher trade frequency (pair_reversion) need this modeled to be
    trustworthy, per the swing bot's own flagged caveat that trade count
    matters for whether ignoring costs is a safe simplification.
    """
    position = None  # None, 'long', 'short'
    entry_price = None
    entry_time = None
    capital = starting_capital
    trades = []

    rows = df[["close", "signal", "session_date"]].itertuples()
    prev_day = None

    for row in rows:
        ts, close, signal, day = row.Index, row.close, row.signal, row.session_date
        t = ts.time()

        def close_position(exit_price, reason):
            nonlocal position, entry_price, entry_time, capital
            raw_pnl_pct = (exit_price - entry_price) / entry_price if position == "long" else (entry_price - exit_price) / entry_price
            pnl_pct = raw_pnl_pct - cost_pct
            capital *= 1 + pnl_pct * position_frac
            trades.append(
                {
                    "entry_time": entry_time,
                    "exit_time": ts,
                    "side": position,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl_pct": pnl_pct,
                    "exit_reason": reason,
                }
            )
            position, entry_price, entry_time = None, None, None

        # New day started while still holding (shouldn't happen given forced
        # flatten below, but guards against edge-of-data truncation)
        if prev_day is not None and day != prev_day and position is not None:
            close_position(close, "forced_eod_gap")
        prev_day = day

        if position is not None:
            # Stop-loss check first
            if position == "long" and close <= entry_price * (1 - stop_pct):
                close_position(close, "stop_loss")
            elif position == "short" and close >= entry_price * (1 + stop_pct):
                close_position(close, "stop_loss")
            elif t >= FORCE_FLAT_TIME:
                close_position(close, "forced_eod")
            elif signal == "flat" or (position == "long" and signal == "short") or (position == "short" and signal == "long"):
                close_position(close, "signal_exit")
                if signal in ("long", "short") and t < FORCE_FLAT_TIME:
                    position, entry_price, entry_time = signal, close, ts

        if position is None and signal in ("long", "short") and t < FORCE_FLAT_TIME:
            position, entry_price, entry_time = signal, close, ts

    trades_df = pd.DataFrame(trades)
    return summarize(trades_df, starting_capital, capital, position_frac)


def summarize(trades_df: pd.DataFrame, starting_capital: float, ending_capital: float, position_frac: float = 1.0) -> dict:
    if trades_df.empty:
        return {"num_trades": 0, "total_return_pct": 0.0, "win_rate_pct": 0.0, "sharpe": np.nan, "max_dd_pct": 0.0}

    total_return_pct = (ending_capital / starting_capital - 1) * 100
    win_rate_pct = (trades_df["pnl_pct"] > 0).mean() * 100

    equity = starting_capital * (1 + trades_df["pnl_pct"] * position_frac).cumprod()
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_dd_pct = drawdown.min() * 100

    # Per-trade Sharpe proxy (not annualized to a fixed calendar since trade
    # frequency varies a lot by strategy - comparable across strategies on
    # the same symbol/window, not meant as a universal annualized figure).
    sharpe = trades_df["pnl_pct"].mean() / trades_df["pnl_pct"].std() if trades_df["pnl_pct"].std() > 0 else np.nan

    exit_reasons = trades_df["exit_reason"].value_counts().to_dict()

    return {
        "num_trades": len(trades_df),
        "total_return_pct": round(total_return_pct, 2),
        "win_rate_pct": round(win_rate_pct, 2),
        "avg_trade_pct": round(trades_df["pnl_pct"].mean() * 100, 3),
        "sharpe_per_trade": round(sharpe, 3) if not np.isnan(sharpe) else np.nan,
        "max_dd_pct": round(max_dd_pct, 2),
        "exit_reasons": exit_reasons,
        "trades_df": trades_df,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--strategy", required=True, choices=list(STRATEGIES.keys()) + list(BENCHMARK_STRATEGIES.keys()))
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--rs-threshold", type=float, default=0.005)
    parser.add_argument("--period", default="full", choices=["in_sample", "out_of_sample", "full"])
    parser.add_argument("--in-sample-frac", type=float, default=0.8)
    parser.add_argument("--stop-pct", type=float, default=0.005, help="Per-trade stop-loss, default 0.5%%")
    parser.add_argument("--trend-rule", default="1h", help="Higher timeframe for trend filter, e.g. 15min, 1h")
    parser.add_argument("--save-trades", action="store_true")
    args = parser.parse_args()

    df = load_1min(args.symbol)
    if args.strategy in BENCHMARK_STRATEGIES:
        benchmark_df = load_1min(args.benchmark)
        df = BENCHMARK_STRATEGIES[args.strategy](df, benchmark_df, threshold=args.rs_threshold, trend_rule=args.trend_rule)
    else:
        strategy_fn = STRATEGIES[args.strategy]
        df = strategy_fn(df, trend_rule=args.trend_rule)

    if "session_date" not in df.columns:
        df["session_date"] = df.index.date

    df = split_period(df, args.period, args.in_sample_frac)
    if df.empty:
        print("No data in selected period.")
        return

    result = run_backtest(df, stop_pct=args.stop_pct)
    trades_df = result.pop("trades_df")

    print(f"\n=== {args.symbol} | {args.strategy} | {args.period} | trend_rule={args.trend_rule} | stop={args.stop_pct*100:.2f}% ===")
    print(f"Window: {df.index.min()} -> {df.index.max()}  ({len(df['session_date'].unique())} sessions)")
    for k, v in result.items():
        print(f"  {k}: {v}")

    if args.save_trades and not trades_df.empty:
        out_path = f"data/trades_{args.symbol}_{args.strategy}_{args.period}.csv"
        trades_df.to_csv(out_path, index=False)
        print(f"  trades saved -> {out_path}")


if __name__ == "__main__":
    main()
