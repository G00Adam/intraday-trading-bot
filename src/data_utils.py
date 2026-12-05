"""
Shared data utilities for the intraday project: loading 1-min bars, deriving
higher timeframes from them, session VWAP, opening range, and swing pivots
for liquidity-sweep detection.

Kept as one shared module (not duplicated per-strategy) since every strategy
needs some subset of these and they must behave identically across strategies
to be comparable.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ET = "America/New_York"


def load_1min(symbol: str) -> pd.DataFrame:
    path = DATA_DIR / f"{symbol}_1Min.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    df.index = df.index.tz_convert(ET)
    return df


def add_session_date(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["session_date"] = df.index.date
    return df


def resample_higher_tf(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    Resample 1-min bars to a higher timeframe (e.g. '15min', '1h'). Bars are
    labeled at their CLOSE time (label='right') so that merge_asof(direction=
    'backward') onto the 1-min index below never lets a 1-min bar see a
    higher-TF bar that hadn't actually closed yet.
    """
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    out = df.resample(rule, label="right", closed="right").agg(agg).dropna(subset=["open"])
    return out


def add_higher_tf_trend(df: pd.DataFrame, rule: str, ema_period: int = 20, col_prefix: str = None) -> pd.DataFrame:
    """
    Adds a boolean trend column derived from a higher timeframe: True = uptrend
    (higher-TF close > higher-TF EMA), False = downtrend. Merged onto the 1-min
    index via merge_asof(direction='backward') so each 1-min bar only ever sees
    the most recently CLOSED higher-TF bar's trend, never the still-forming one
    (same look-ahead discipline as the swing bot's pivot-confirmation delay).
    """
    prefix = col_prefix or rule
    higher = resample_higher_tf(df, rule)
    higher[f"{prefix}_ema"] = higher["close"].ewm(span=ema_period, adjust=False).mean()
    higher[f"{prefix}_trend_up"] = higher["close"] > higher[f"{prefix}_ema"]

    merged = pd.merge_asof(
        df.reset_index(),
        higher[[f"{prefix}_trend_up"]].reset_index(),
        on="timestamp",
        direction="backward",
    ).set_index("timestamp")
    out = df.copy()
    out[f"{prefix}_trend_up"] = merged[f"{prefix}_trend_up"]
    return out


def add_session_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative volume-weighted average price, reset at the start of each session date."""
    df = add_session_date(df)
    typical_price = df["vwap"]  # per-bar vwap from Alpaca, already volume-weighted within the minute
    pv = typical_price * df["volume"]
    cum_pv = pv.groupby(df["session_date"]).cumsum()
    cum_vol = df["volume"].groupby(df["session_date"]).cumsum()
    df["session_vwap"] = cum_pv / cum_vol
    return df


def add_opening_range(df: pd.DataFrame, minutes: int = 15) -> pd.DataFrame:
    """
    Adds `or_high`/`or_low`: the high/low of the first `minutes` of each
    session, broadcast across every bar of that session (so a breakout check
    at any point in the day can compare against it). Bars inside the opening
    range window itself get NaN (nothing to break out of yet).
    """
    df = add_session_date(df)
    df["minutes_since_open"] = df.groupby("session_date").cumcount()

    or_window = df[df["minutes_since_open"] < minutes]
    or_stats = or_window.groupby("session_date").agg(or_high=("high", "max"), or_low=("low", "min"))

    df = df.join(or_stats, on="session_date")
    # Only valid once the opening range window itself has closed
    df.loc[df["minutes_since_open"] < minutes, ["or_high", "or_low"]] = np.nan
    return df


def find_pivots(series: pd.Series, order: int = 5) -> pd.Series:
    """
    Centered rolling-window pivot detector (same approach as the swing bot's
    rsi_divergence pivot finder): a bar is a pivot low/high if it's the
    min/max within `order` bars on each side. Returns +1 at pivot highs, -1 at
    pivot lows, 0 elsewhere. NOT shifted for look-ahead here — callers must
    shift by `order` bars before using a pivot in a signal, same as the swing
    bot does, since a pivot can't be confirmed until `order` bars after it.
    """
    highs = series.values
    n = len(highs)
    out = np.zeros(n)
    for i in range(order, n - order):
        window = highs[i - order : i + order + 1]
        if highs[i] == window.max() and highs[i] == window[order]:
            out[i] = 1
        elif highs[i] == window.min() and highs[i] == window[order]:
            out[i] = -1
    return pd.Series(out, index=series.index)


def add_pct_from_open(df: pd.DataFrame) -> pd.DataFrame:
    """Adds pct_from_open: cumulative % change from each session's first open."""
    df = add_session_date(df)
    first_open = df.groupby("session_date")["open"].transform("first")
    df["pct_from_open"] = (df["close"] / first_open) - 1
    return df


def add_relative_strength(df: pd.DataFrame, benchmark_df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds rel_strength: this symbol's % move from today's open MINUS the
    benchmark's (e.g. SPY) % move from today's open, aligned by timestamp.
    Positive = outperforming the benchmark today (relative strength),
    negative = underperforming (relative weakness).
    """
    df = add_pct_from_open(df)
    bench = add_pct_from_open(benchmark_df.copy())
    bench_pct = bench["pct_from_open"].reindex(df.index)
    df["rel_strength"] = df["pct_from_open"] - bench_pct
    return df


def add_vwap_zscore(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Adds vwap_zscore: how many rolling standard deviations price currently
    sits away from session VWAP. Rolling mean/std of (close - session_vwap)
    is computed PER SESSION (grouped by session_date) so the window never
    leaks across day boundaries - the first `window` bars of each session
    have NaN until enough bars exist.
    """
    if "session_vwap" not in df.columns:
        df = add_session_vwap(df)
    dev = df["close"] - df["session_vwap"]
    roll_std = dev.groupby(df["session_date"]).transform(
        lambda s: s.rolling(window, min_periods=max(5, window // 2)).std()
    )
    df["vwap_zscore"] = dev / roll_std
    return df


def add_volume_zscore(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Per-session rolling z-score of volume: how unusual the current bar's
    volume is compared to the recent pace of trading THIS session (not a
    multi-day time-of-day baseline - simpler, and avoids any risk of
    leaking future days into an early-history baseline).
    """
    df = add_session_date(df)
    roll_mean = df["volume"].groupby(df["session_date"]).transform(
        lambda s: s.rolling(window, min_periods=max(5, window // 2)).mean()
    )
    roll_std = df["volume"].groupby(df["session_date"]).transform(
        lambda s: s.rolling(window, min_periods=max(5, window // 2)).std()
    )
    df["volume_zscore"] = (df["volume"] - roll_mean) / roll_std
    return df


def build_pair_spread(df_a: pd.DataFrame, df_b: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Builds a synthetic single-instrument DataFrame representing the
    market-neutral spread between two symbols (e.g. AAPL vs MSFT): long the
    spread = long A / short B in equal notional, reset to 100 at the start
    of each session (day-trading only, no overnight spread risk carried).
    The resulting 'close' column can be fed straight into the existing
    single-instrument backtest engine (run_backtest only needs a 'close'
    series to compute pnl_pct - it doesn't know or care this is a synthetic
    two-leg instrument rather than a real tradeable one).
    """
    a = add_pct_from_open(df_a.copy())
    b = add_pct_from_open(df_b.copy())
    spread_pct = (a["pct_from_open"] - b["pct_from_open"]).reindex(a.index)

    out = pd.DataFrame(index=a.index)
    out["session_date"] = a["session_date"]
    out["close"] = 100 * (1 + spread_pct)

    roll_mean = out["close"].groupby(out["session_date"]).transform(
        lambda s: s.rolling(window, min_periods=max(5, window // 2)).mean()
    )
    roll_std = out["close"].groupby(out["session_date"]).transform(
        lambda s: s.rolling(window, min_periods=max(5, window // 2)).std()
    )
    out["spread_zscore"] = (out["close"] - roll_mean) / roll_std
    return out


def add_volatility_regime(df: pd.DataFrame, or_minutes: int = 15, lookback_days: int = 20, percentile: float = 0.66) -> pd.DataFrame:
    """
    Adds vol_regime_high: True on sessions whose opening-range width (as a %
    of that day's open) ranks at or above `percentile` among the trailing
    `lookback_days` sessions (including today - no future days involved, so
    this is not look-ahead: by the time or_minutes has elapsed intraday,
    today's own opening-range width is already known, exactly like ORB's own
    trigger). This is a REGIME filter, not a directional one - it answers
    "is today the kind of day worth trading breakouts on" independently of
    which way price ends up breaking, unlike stacking two directional
    signals (which is what made orb_vwap and rs_mean_reversion redundant/
    counterproductive).
    """
    if "or_high" not in df.columns or "or_low" not in df.columns:
        df = add_opening_range(df, minutes=or_minutes)
    else:
        df = add_session_date(df)

    daily_open = df.groupby("session_date")["open"].first()
    daily_range = df.dropna(subset=["or_high", "or_low"]).groupby("session_date")[["or_high", "or_low"]].first()
    width_pct = ((daily_range["or_high"] - daily_range["or_low"]) / daily_open.reindex(daily_range.index)).sort_index()

    min_p = max(5, lookback_days // 2)
    rank_pct = width_pct.rolling(lookback_days, min_periods=min_p).apply(lambda w: (w <= w[-1]).mean(), raw=True)
    high_vol_day = rank_pct >= percentile

    df = df.copy()
    df["vol_regime_high"] = df["session_date"].map(high_vol_day)
    return df


def add_daily_pivots(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds standard floor/classic pivot levels - pp, r1, r2, r3, s1, s2, s3 -
    plus pdh/pdl (previous day's high/low), computed from the PREVIOUS
    session's high/low/close only and broadcast across every bar of the
    CURRENT session. No look-ahead: only a fully-completed prior day is ever
    used (same principle as add_higher_tf_trend's backward-only merge, just
    at daily granularity). The first session in the dataset gets NaN levels
    (no prior day to compute from) and is naturally skipped by any strategy
    checking for valid levels.
    """
    df = add_session_date(df)
    daily = df.groupby("session_date").agg(day_high=("high", "max"), day_low=("low", "min"), day_close=("close", "last"))
    daily = daily.sort_index()
    prev = daily.shift(1)

    pp = (prev["day_high"] + prev["day_low"] + prev["day_close"]) / 3
    r1 = 2 * pp - prev["day_low"]
    s1 = 2 * pp - prev["day_high"]
    r2 = pp + (prev["day_high"] - prev["day_low"])
    s2 = pp - (prev["day_high"] - prev["day_low"])
    r3 = prev["day_high"] + 2 * (pp - prev["day_low"])
    s3 = prev["day_low"] - 2 * (prev["day_high"] - pp)

    levels = pd.DataFrame({
        "pp": pp, "r1": r1, "r2": r2, "r3": r3,
        "s1": s1, "s2": s2, "s3": s3,
        "pdh": prev["day_high"], "pdl": prev["day_low"],
    })
    df = df.join(levels, on="session_date")
    return df
