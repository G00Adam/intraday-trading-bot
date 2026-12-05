"""
Sneaky Pivot: a rules-based first-45-minutes intraday reversal/continuation
strategy, given to us with exact mechanics (unlike Dark Pool Pivots / NYSE
TICK Fade earlier in this project, which had to be declined for lack of a
real rule set). Documented here as literally as possible from the spec so
the backtest is actually testing the described system, not a guess at it.

Deliberately NOT bolted onto backtest_intraday.run_backtest, because its
trade lifecycle is structurally different from every other strategy here:
- one setup window per day (first 45 minutes only, 3x 15-min candles)
- entry at a fixed point (close of the 3rd candle), not a continuously
  re-evaluated signal
- exit at a fixed PRICE TARGET (next pivot line) or a fixed stop (beyond
  the setup's wick), not a signal flip or a blanket %-stop
Forcing that into the shared engine's "signal per bar" contract would
either lose the target-exit behaviour or require changing the engine for
every other strategy. Kept self-contained instead; reuses summarize() from
backtest_intraday for report-format consistency.

Unmodeled by design (disclosed, not faked): the spec's news-day filter
(skip CPI/FOMC open) needs an economic calendar we don't have - trades on
those days are left in, which is a known optimistic bias, not a fabricated
input.
"""
import numpy as np
import pandas as pd

from data_utils import add_daily_pivots, add_session_date

FORCE_FLAT_TIME = pd.Timestamp("15:55").time()
CANDLE_MINUTES = 15
PIVOT_LADDER = ["s3", "s2", "s1", "pp", "r1", "r2", "r3"]


def _candle_ohlc(day_df: pd.DataFrame, bucket: int) -> dict | None:
    window = day_df[day_df["quarter_bucket"] == bucket]
    if window.empty:
        return None
    return {
        "open": window["open"].iloc[0],
        "high": window["high"].max(),
        "low": window["low"].min(),
        "close": window["close"].iloc[-1],
        "close_ts": window.index[-1],
        "close_idx": window["_pos"].iloc[-1],
    }


def _next_target(entry_price: float, side: str, levels: dict) -> float | None:
    ladder_vals = sorted(levels[k] for k in PIVOT_LADDER if pd.notna(levels[k]))
    if side == "long":
        above = [v for v in ladder_vals if v > entry_price]
        return min(above) if above else None
    else:
        below = [v for v in ladder_vals if v < entry_price]
        return max(below) if below else None


def _find_setup(c1: dict, c2: dict, c3: dict, levels: dict, min_rr: float, stop_buffer_pct: float):
    """
    Checks the bullish support levels (pdl, s1, pp) and bearish resistance
    levels (pp, r1, pdh) per the spec. If more than one candidate level was
    genuinely tested this window, picks the one whose wick came closest to
    the line (the "cleanest" test) rather than an arbitrary priority order.
    Returns None if nothing qualifies ("trading in the air" - skip the day).
    """
    candidates = []

    for lvl_name in ["pdl", "s1", "pp"]:
        L = levels.get(lvl_name)
        if pd.isna(L):
            continue
        if c2["low"] < L and c2["close"] > L and c3["close"] > L:
            entry = c3["close"]
            stop = min(c2["low"], c3["low"]) * (1 - stop_buffer_pct)
            target = _next_target(entry, "long", levels)
            if target is None:
                continue
            risk = entry - stop
            reward = target - entry
            if risk <= 0 or reward / risk < min_rr:
                continue
            candidates.append({
                "side": "long", "level": lvl_name, "entry": entry, "stop": stop,
                "target": target, "test_dist": abs(c2["low"] - L),
            })

    for lvl_name in ["pdh", "r1", "pp"]:
        L = levels.get(lvl_name)
        if pd.isna(L):
            continue
        if c2["high"] > L and c2["close"] < L and c3["close"] < L:
            entry = c3["close"]
            stop = max(c2["high"], c3["high"]) * (1 + stop_buffer_pct)
            target = _next_target(entry, "short", levels)
            if target is None:
                continue
            risk = stop - entry
            reward = entry - target
            if risk <= 0 or reward / risk < min_rr:
                continue
            candidates.append({
                "side": "short", "level": lvl_name, "entry": entry, "stop": stop,
                "target": target, "test_dist": abs(c2["high"] - L),
            })

    if not candidates:
        return None
    candidates.sort(key=lambda c: c["test_dist"])
    return candidates[0]


def run_sneaky_pivot(df: pd.DataFrame, min_rr: float = 1.5, stop_buffer_pct: float = 0.0005, cost_pct: float = 0.0, position_frac: float = 1.0, starting_capital: float = 10000.0) -> dict:
    df = add_daily_pivots(df)
    df = add_session_date(df)
    df["minutes_since_open"] = df.groupby("session_date").cumcount()
    df["quarter_bucket"] = df["minutes_since_open"] // CANDLE_MINUTES
    df["_pos"] = np.arange(len(df))

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    times = df.index

    trades = []
    capital = starting_capital

    for day, day_df in df.groupby("session_date"):
        levels = {k: day_df[k].iloc[0] for k in PIVOT_LADDER + ["pdh", "pdl"]}
        if any(pd.isna(v) for v in levels.values()):
            continue

        c1 = _candle_ohlc(day_df, 0)
        c2 = _candle_ohlc(day_df, 1)
        c3 = _candle_ohlc(day_df, 2)
        if c1 is None or c2 is None or c3 is None:
            continue

        setup = _find_setup(c1, c2, c3, levels, min_rr, stop_buffer_pct)
        if setup is None:
            continue

        entry_idx = int(c3["close_idx"])
        entry_time = c3["close_ts"]
        side = setup["side"]
        entry_price = setup["entry"]
        stop_price = setup["stop"]
        target_price = setup["target"]

        exit_price, exit_reason, exit_time = None, None, None
        day_end_idx = day_df["_pos"].iloc[-1]

        for j in range(entry_idx + 1, day_end_idx + 1):
            t = times[j].time()
            hi, lo = highs[j], lows[j]
            if side == "long":
                hit_stop = lo <= stop_price
                hit_target = hi >= target_price
            else:
                hit_stop = hi >= stop_price
                hit_target = lo <= target_price

            if hit_stop and hit_target:
                # Conservative: assume the adverse level was touched first
                # within the bar when both are in range (can't tell from
                # OHLC alone which came first).
                exit_price, exit_reason = stop_price, "stop_loss"
            elif hit_stop:
                exit_price, exit_reason = stop_price, "stop_loss"
            elif hit_target:
                exit_price, exit_reason = target_price, "target_hit"
            elif t >= FORCE_FLAT_TIME:
                exit_price, exit_reason = closes[j], "forced_eod"
            else:
                continue
            exit_time = times[j]
            break

        if exit_price is None:
            exit_price, exit_reason, exit_time = closes[day_end_idx], "forced_eod_gap", times[day_end_idx]

        raw_pnl_pct = (exit_price - entry_price) / entry_price if side == "long" else (entry_price - exit_price) / entry_price
        pnl_pct = raw_pnl_pct - cost_pct
        capital *= 1 + pnl_pct * position_frac

        trades.append({
            "entry_time": entry_time, "exit_time": exit_time, "side": side,
            "level": setup["level"], "entry_price": entry_price, "exit_price": exit_price,
            "stop_price": stop_price, "target_price": target_price,
            "pnl_pct": pnl_pct, "exit_reason": exit_reason,
        })

    trades_df = pd.DataFrame(trades)

    from backtest_intraday import summarize
    return summarize(trades_df, starting_capital, capital, position_frac)
