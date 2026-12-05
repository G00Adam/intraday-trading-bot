"""
Intraday strategy signal generators. Every function takes a 1-min bars
DataFrame (already carrying whatever helper columns it needs — added by the
backtest driver before calling) and returns it with a 'signal' column:
    'long'  - open a long position (or flip from short to long)
    'short' - open a short position (or flip from long to short)
    'flat'  - close any open position, take no new one
    'hold'  - do nothing
The backtest engine (backtest_intraday.py) owns position state, stop-loss,
and the forced end-of-day flatten — strategies only emit intent, same
separation of concerns as the swing bot's strategy.py / backtest.py split.

All four are deliberately parameterized to use a HIGHER timeframe (default
1-hour) for trend direction and the 1-min bars themselves for precise entry
timing, per the layered approach requested: higher TF = "should I even be
looking for longs or shorts today", lower TF = "exactly when do I pull the
trigger".
"""
import numpy as np
import pandas as pd

from data_utils import add_higher_tf_trend, add_opening_range, add_relative_strength, add_session_date, add_session_vwap, add_volatility_regime, add_volume_zscore, add_vwap_zscore, build_pair_spread, find_pivots


def generate_signals_orb(df: pd.DataFrame, or_minutes: int = 15, trend_rule: str = "1h") -> pd.DataFrame:
    """
    Opening Range Breakout. First `or_minutes` of the session sets the range;
    the first breakout above/below it, in the direction of the higher-TF
    trend, is the day's one entry. No re-entry after that same day (keeps the
    standalone test simple and comparable to the swing bot's one-trade-per-
    setup discipline) - the merged/combo variant can revisit this later.
    """
    df = add_opening_range(df, minutes=or_minutes)
    df = add_higher_tf_trend(df, trend_rule)
    trend_col = f"{trend_rule}_trend_up"

    signal = pd.Series("hold", index=df.index)
    traded_today = {}

    for i, (ts, row) in enumerate(df.iterrows()):
        day = row["session_date"]
        if traded_today.get(day):
            continue
        if pd.isna(row["or_high"]) or pd.isna(row[trend_col]):
            continue
        if row["close"] > row["or_high"] and row[trend_col]:
            signal.iloc[i] = "long"
            traded_today[day] = True
        elif row["close"] < row["or_low"] and not row[trend_col]:
            signal.iloc[i] = "short"
            traded_today[day] = True

    df["signal"] = signal
    return df


def generate_signals_vwap(df: pd.DataFrame, trend_rule: str = "1h") -> pd.DataFrame:
    """
    VWAP reclaim/loss with trend. Long when price crosses back above session
    VWAP while the higher-TF trend is up; short on crossing below while the
    higher-TF trend is down. Unlike ORB, this can fire more than once a day -
    VWAP is a moving reference level, not a one-shot range.
    """
    df = add_session_vwap(df)
    df = add_higher_tf_trend(df, trend_rule)
    trend_col = f"{trend_rule}_trend_up"

    above_vwap = df["close"] > df["session_vwap"]
    crossed_up = above_vwap & ~above_vwap.shift(1).fillna(False)
    crossed_down = (~above_vwap) & above_vwap.shift(1).fillna(False)

    signal = pd.Series("hold", index=df.index)
    signal[crossed_up & df[trend_col].fillna(False)] = "long"
    signal[crossed_down & ~df[trend_col].fillna(True)] = "short"

    # A cross against an open position should still flatten it even when the
    # trend filter blocks a fresh entry in that direction.
    signal[crossed_down & (signal != "short")] = signal.where(~crossed_down, "flat")[crossed_down & (signal != "short")]
    signal[crossed_up & (signal != "long")] = signal.where(~crossed_up, "flat")[crossed_up & (signal != "long")]

    df["signal"] = signal
    return df


def generate_signals_momentum_gap(
    df: pd.DataFrame, gap_threshold: float = 0.005, confirm_minutes: int = 5, trend_rule: str = "1h"
) -> pd.DataFrame:
    """
    Gap-and-go momentum. At the open, compare today's first print to
    yesterday's last close; if the gap exceeds `gap_threshold` (default 0.5%)
    in the direction of the higher-TF trend, and the first `confirm_minutes`
    continue in that direction (net green/red), enter once at that
    confirmation point. One trade per day, same reasoning as ORB.
    """
    df = add_session_date(df)
    df = add_higher_tf_trend(df, trend_rule)
    trend_col = f"{trend_rule}_trend_up"
    df["minutes_since_open"] = df.groupby("session_date").cumcount()

    prev_close_by_day = df.groupby("session_date")["close"].last().shift(1)
    first_open_by_day = df.groupby("session_date")["open"].first()
    gap_pct = (first_open_by_day - prev_close_by_day) / prev_close_by_day

    signal = pd.Series("hold", index=df.index)
    traded_today = {}

    for day, day_df in df.groupby("session_date"):
        if day not in gap_pct.index or pd.isna(gap_pct.loc[day]):
            continue
        gap = gap_pct.loc[day]
        confirm_bar = day_df[day_df["minutes_since_open"] == confirm_minutes]
        if confirm_bar.empty:
            continue
        ts = confirm_bar.index[0]
        row = confirm_bar.iloc[0]
        if pd.isna(row[trend_col]):
            continue

        window = day_df[day_df["minutes_since_open"] <= confirm_minutes]
        net_move_up = window["close"].iloc[-1] > window["open"].iloc[0]

        if gap >= gap_threshold and row[trend_col] and net_move_up:
            signal.loc[ts] = "long"
            traded_today[day] = True
        elif gap <= -gap_threshold and not row[trend_col] and not net_move_up:
            signal.loc[ts] = "short"
            traded_today[day] = True

    df["signal"] = signal
    return df


def generate_signals_liquidity_sweep(
    df: pd.DataFrame, pivot_order: int = 5, sweep_lookback: int = 60, reversal_confirm: int = 3, trend_rule: str = "1h"
) -> pd.DataFrame:
    """
    Liquidity sweep / stop-hunt reversal. Tracks the most recent CONFIRMED
    swing low/high (pivot detection, confirmed `pivot_order` bars later - same
    look-ahead discipline as the swing bot's rsi_divergence). When price dips
    below a recent swing low then closes back above it within
    `reversal_confirm` bars, that's a long reversal signal (the sweep trapped
    late shorts / stopped-out longs and reversed). Mirrored for swing highs.

    Higher-TF trend is still attached and applied as requested, but this is
    fundamentally a short-term reversal pattern - worth checking in results
    whether the trend filter helps or hurts here, same as the swing bot found
    the VIX filter didn't help its own reversal-adjacent `combo` strategy.
    """
    df = add_higher_tf_trend(df, trend_rule)
    trend_col = f"{trend_rule}_trend_up"

    pivots = find_pivots(df["low"], order=pivot_order)
    pivot_highs = find_pivots(df["high"], order=pivot_order)
    # Confirm each pivot only `pivot_order` bars after it actually happened.
    confirmed_low = pivots.shift(pivot_order).fillna(0)
    confirmed_high = pivot_highs.shift(pivot_order).fillna(0)

    recent_swing_low = df["low"].where(confirmed_low == -1).ffill()
    recent_swing_high = df["high"].where(confirmed_high == 1).ffill()

    swept_low = df["low"] < recent_swing_low
    swept_high = df["high"] > recent_swing_high

    signal = pd.Series("hold", index=df.index)
    n = len(df)
    closes = df["close"].values
    trend_vals = df[trend_col].values
    swept_low_idx = np.where(swept_low.values)[0]
    swept_high_idx = np.where(swept_high.values)[0]

    taken = set()
    for i in swept_low_idx:
        for j in range(i + 1, min(i + 1 + reversal_confirm, n)):
            if j in taken:
                continue
            if closes[j] > recent_swing_low.values[i] and (trend_vals[j] if not pd.isna(trend_vals[j]) else False):
                signal.iloc[j] = "long"
                taken.add(j)
                break

    for i in swept_high_idx:
        for j in range(i + 1, min(i + 1 + reversal_confirm, n)):
            if j in taken:
                continue
            if closes[j] < recent_swing_high.values[i] and not (trend_vals[j] if not pd.isna(trend_vals[j]) else True):
                signal.iloc[j] = "short"
                taken.add(j)
                break

    df["signal"] = signal
    return df


def generate_signals_orb_vwap(df: pd.DataFrame, or_minutes: int = 15, trend_rule: str = "1h") -> pd.DataFrame:
    """
    Merge: ORB is the trigger, VWAP is an extra bias filter on top of the
    existing higher-TF trend filter (filter -> filter -> trigger, same
    layered pattern as the swing bot's `combo` = VIX filter + RSI-divergence
    setup + Bollinger trigger). A long breakout only counts if price is ALSO
    above session VWAP at that moment (not just above the opening range and
    in a higher-TF uptrend); short breakout must be below VWAP too.
    """
    df = add_opening_range(df, minutes=or_minutes)
    df = add_higher_tf_trend(df, trend_rule)
    df = add_session_vwap(df)
    trend_col = f"{trend_rule}_trend_up"

    signal = pd.Series("hold", index=df.index)
    traded_today = {}

    for i, (ts, row) in enumerate(df.iterrows()):
        day = row["session_date"]
        if traded_today.get(day):
            continue
        if pd.isna(row["or_high"]) or pd.isna(row[trend_col]) or pd.isna(row["session_vwap"]):
            continue
        if row["close"] > row["or_high"] and row[trend_col] and row["close"] > row["session_vwap"]:
            signal.iloc[i] = "long"
            traded_today[day] = True
        elif row["close"] < row["or_low"] and not row[trend_col] and row["close"] < row["session_vwap"]:
            signal.iloc[i] = "short"
            traded_today[day] = True

    df["signal"] = signal
    return df


def generate_signals_rs_rw(
    df: pd.DataFrame, benchmark_df: pd.DataFrame, threshold: float = 0.005, trend_rule: str = "1h"
) -> pd.DataFrame:
    """
    Relative Strength / Relative Weakness vs. a benchmark (SPY). Long when
    this symbol's move-from-open first pulls at least `threshold` (default
    0.5 percentage points) ahead of the benchmark's move-from-open AND the
    higher-TF trend agrees; short on the mirror case (relative weakness).
    One trade per day, same reasoning as ORB - this tests RS/RW as a single
    daily leadership signal rather than a continuously-reacting filter.
    """
    df = add_relative_strength(df, benchmark_df)
    df = add_higher_tf_trend(df, trend_rule)
    trend_col = f"{trend_rule}_trend_up"

    signal = pd.Series("hold", index=df.index)
    traded_today = {}

    for i, (ts, row) in enumerate(df.iterrows()):
        day = row["session_date"]
        if traded_today.get(day):
            continue
        if pd.isna(row["rel_strength"]) or pd.isna(row[trend_col]):
            continue
        if row["rel_strength"] >= threshold and row[trend_col]:
            signal.iloc[i] = "long"
            traded_today[day] = True
        elif row["rel_strength"] <= -threshold and not row[trend_col]:
            signal.iloc[i] = "short"
            traded_today[day] = True

    df["signal"] = signal
    return df


def generate_signals_mean_reversion(
    df: pd.DataFrame, entry_z: float = 2.0, exit_z: float = 0.3, window: int = 20, trend_rule: str = "1h"
) -> pd.DataFrame:
    """
    Trend-aligned mean reversion: fade a short-term overextension away from
    session VWAP, but only in the direction that ALIGNS with the higher-TF
    trend - i.e. buy dips in an uptrend, short rallies in a downtrend, not
    blind counter-trend fading against the larger move. This is the one
    genuinely different family tried so far - every other strategy in this
    project is a "keep going" bet; this is a "snap back to the mean" bet,
    timed to only fire as a pullback WITHIN the higher-TF trend rather than
    a full reversal call.

    Entry: vwap_zscore <= -entry_z (oversold dip) AND 1h trend up -> long;
           vwap_zscore >= +entry_z (overbought rally) AND 1h trend down -> short.
    Exit: vwap_zscore reverts inside +/-exit_z of VWAP (the reversion
    target) -> flat. Engine still applies its stop-loss and forced EOD flat
    on top of this. Can fire multiple times a day, like vwap/liquidity_sweep.
    """
    df = add_vwap_zscore(df, window=window)
    df = add_higher_tf_trend(df, trend_rule)
    trend_col = f"{trend_rule}_trend_up"

    z = df["vwap_zscore"]
    trend_up = df[trend_col]

    signal = pd.Series("hold", index=df.index)
    long_entry = (z <= -entry_z) & trend_up.fillna(False)
    short_entry = (z >= entry_z) & (~trend_up.fillna(True))
    reverted = z.abs() <= exit_z

    signal[long_entry] = "long"
    signal[short_entry] = "short"
    # 'flat' only overrides when not simultaneously a fresh entry bar (entries above already set)
    signal[reverted & ~long_entry & ~short_entry] = "flat"

    df["signal"] = signal
    return df


def generate_signals_rs_mean_reversion(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    threshold: float = 0.005,
    trend_rule: str = "1h",  # accepted for CLI/driver compatibility with rs_rw; unused by design (see docstring)
    entry_z: float = 2.0,
    exit_z: float = 0.3,
    window: int = 20,
) -> pd.DataFrame:
    rs_threshold = threshold
    """
    Merge: RS/RW sets the day's directional bias (is this symbol currently
    outperforming/underperforming the benchmark), mean reversion supplies the
    entry TIMING (wait for a pullback to an oversold/overbought level vs.
    session VWAP within that bias, rather than chasing the RS move itself).

    Unlike orb_vwap (which failed because ORB and VWAP were checking the same
    thing), RS/RW and mean-reversion answer genuinely different questions -
    "which direction" vs. "exactly when" - so this isn't testing for
    redundancy the way that merge was, it's testing whether combining them
    finds a better-timed version of RS/RW's edge (if RS/RW has one).

    No separate higher-TF trend filter here - RS/RW's relative-strength
    reading IS the directional filter for this merge, deliberately not
    stacking a third filter on top (same three-way-redundancy risk orb_vwap
    already illustrated with two).

    Long: rel_strength >= rs_threshold (RS bias) AND vwap_zscore <= -entry_z
          (pullback trigger).
    Short: rel_strength <= -rs_threshold (RW bias) AND vwap_zscore >= entry_z
           (bounce-fade trigger).
    Exit: vwap_zscore reverts inside +/-exit_z -> flat (same as standalone
    mean_reversion). Engine still applies stop-loss + forced EOD on top.
    """
    df = add_relative_strength(df, benchmark_df)
    df = add_vwap_zscore(df, window=window)

    rel_strength = df["rel_strength"]
    z = df["vwap_zscore"]

    signal = pd.Series("hold", index=df.index)
    long_entry = (rel_strength >= rs_threshold) & (z <= -entry_z)
    short_entry = (rel_strength <= -rs_threshold) & (z >= entry_z)
    reverted = z.abs() <= exit_z

    signal[long_entry] = "long"
    signal[short_entry] = "short"
    signal[reverted & ~long_entry & ~short_entry] = "flat"

    df["signal"] = signal
    return df


def apply_time_of_day_filter(df: pd.DataFrame, exclude_start: str = "11:30", exclude_end: str = "14:00") -> pd.DataFrame:
    """
    Suppresses NEW entries (long/short signals) during a time-of-day window
    (default 11:30am-2pm ET, the well-known midday chop window) without
    touching 'flat' exits - a position already open when the window starts
    can still exit normally, this only blocks fresh entries during it.
    Applied AFTER a strategy's own generate_signals_* call.
    """
    df = df.copy()
    t = df.index.tz_convert("America/New_York").time
    start_t = pd.Timestamp(exclude_start).time()
    end_t = pd.Timestamp(exclude_end).time()
    in_window = (t >= start_t) & (t < end_t)
    entry_mask = in_window & df["signal"].isin(["long", "short"])
    df.loc[entry_mask, "signal"] = "hold"
    return df


def generate_signals_gap_fill(
    df: pd.DataFrame, gap_threshold: float = 0.005, trend_rule: str = "1h"
) -> pd.DataFrame:
    """
    Gap fill: the reversion counterpart to momentum_gap (which bet gap
    CONTINUATION and failed). Here the bet is that the gap reverts back
    toward yesterday's close. Entry only when the gap runs AGAINST the
    higher-TF trend - the standard justification for fading a gap is that a
    move opening against the larger trend is less likely to hold, whereas a
    gap WITH the trend is more likely to be the continuation momentum_gap
    was already testing (and which didn't hold up either, but that's a
    separate, already-tested bet, not duplicated here).

    Long (betting the gap UP into a downtrend fills back down... wait: a gap
    DOWN against an uptrend is bet to fill back UP) - see code: gap direction
    and trend direction must DISAGREE for a fade entry.
    Exit: price reaches back to yesterday's close (the fill target) -> flat.
    One entry per day, right after the open (2nd bar, to skip the noisiest
    first print) rather than immediately at bar 0.
    """
    df = add_higher_tf_trend(df, trend_rule)
    trend_col = f"{trend_rule}_trend_up"
    df = add_session_date(df)
    df["minutes_since_open"] = df.groupby("session_date").cumcount()

    prev_close_by_day = df.groupby("session_date")["close"].last().shift(1)
    first_open_by_day = df.groupby("session_date")["open"].first()
    gap_pct = (first_open_by_day - prev_close_by_day) / prev_close_by_day

    signal = pd.Series("hold", index=df.index)
    position_target = {}  # day -> prior close (fill target) for open gap-fill trades
    taken = {}

    for day, day_df in df.groupby("session_date"):
        if day not in gap_pct.index or pd.isna(gap_pct.loc[day]):
            continue
        gap = gap_pct.loc[day]
        target = prev_close_by_day.loc[day]
        entry_bar = day_df[day_df["minutes_since_open"] == 1]
        if entry_bar.empty:
            continue
        ts = entry_bar.index[0]
        row = entry_bar.iloc[0]
        if pd.isna(row[trend_col]):
            continue

        # gap direction vs trend direction must DISAGREE (fade setup)
        if gap >= gap_threshold and not row[trend_col]:
            signal.loc[ts] = "short"  # gapped up against a downtrend -> fade back down toward prior close
            position_target[day] = target
            taken[day] = "short"
        elif gap <= -gap_threshold and row[trend_col]:
            signal.loc[ts] = "long"  # gapped down against an uptrend -> fade back up toward prior close
            position_target[day] = target
            taken[day] = "long"

    # Exit when price reaches the fill target
    for day, side in taken.items():
        target = position_target[day]
        day_mask = df["session_date"] == day
        day_bars = df[day_mask]
        after_entry = day_bars[day_bars["minutes_since_open"] > 1]
        if side == "short":
            hit = after_entry[after_entry["close"] <= target]
        else:
            hit = after_entry[after_entry["close"] >= target]
        if not hit.empty:
            signal.loc[hit.index[0]] = "flat"

    df["signal"] = signal
    return df


def generate_signals_orb_volume(
    df: pd.DataFrame, or_minutes: int = 15, vol_z_threshold: float = 1.0, trend_rule: str = "1h"
) -> pd.DataFrame:
    """
    Volume-confirmed ORB: identical to plain orb, but the breakout only
    counts if it's accompanied by unusually high volume for this point in
    the session (volume_zscore >= vol_z_threshold). Round 1 found plain ORB
    looked best in-sample but collapsed out-of-sample - the working theory
    was that price-only breakouts without volume confirmation are prone to
    false signals. This tests that theory directly.
    """
    df = add_opening_range(df, minutes=or_minutes)
    df = add_higher_tf_trend(df, trend_rule)
    df = add_volume_zscore(df)
    trend_col = f"{trend_rule}_trend_up"

    signal = pd.Series("hold", index=df.index)
    traded_today = {}

    for i, (ts, row) in enumerate(df.iterrows()):
        day = row["session_date"]
        if traded_today.get(day):
            continue
        if pd.isna(row["or_high"]) or pd.isna(row[trend_col]) or pd.isna(row["volume_zscore"]):
            continue
        if row["volume_zscore"] < vol_z_threshold:
            continue
        if row["close"] > row["or_high"] and row[trend_col]:
            signal.iloc[i] = "long"
            traded_today[day] = True
        elif row["close"] < row["or_low"] and not row[trend_col]:
            signal.iloc[i] = "short"
            traded_today[day] = True

    df["signal"] = signal
    return df


def generate_signals_pair_reversion(
    df_a: pd.DataFrame, df_b: pd.DataFrame, entry_z: float = 2.0, exit_z: float = 0.3, window: int = 20
) -> pd.DataFrame:
    """
    Market-neutral pairs mean reversion between two symbols (e.g. AAPL vs
    MSFT): builds a synthetic spread instrument (build_pair_spread) and
    trades ITS reversion the same way standalone mean_reversion trades
    price-vs-VWAP reversion. No higher-TF trend filter here - the entire
    point of a pairs trade is that it doesn't take a view on which
    direction the broader market goes, only on the two symbols' relative
    move reverting - stacking a directional filter on top would defeat
    that purpose.

    Returned df has 'close' as the synthetic spread level (not a real
    price) - feed it straight into run_backtest, which only needs 'close'
    to compute pnl_pct.
    """
    df = build_pair_spread(df_a, df_b, window=window)
    z = df["spread_zscore"]

    signal = pd.Series("hold", index=df.index)
    long_entry = z <= -entry_z
    short_entry = z >= entry_z
    reverted = z.abs() <= exit_z

    signal[long_entry] = "long"
    signal[short_entry] = "short"
    signal[reverted & ~long_entry & ~short_entry] = "flat"

    df["signal"] = signal
    return df


def generate_signals_vol_regime_confluence(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    or_minutes: int = 15,
    trend_rule: str = "1h",
    threshold: float = 0.005,
    lookback_days: int = 20,
    vol_percentile: float = 0.66,
) -> pd.DataFrame:
    """
    High-conviction confluence setup, built directly in response to this
    project's core finding: every strategy that traded often (mean_reversion,
    pair_reversion) had a per-trade edge thinner than realistic transaction
    costs, while research on retail vs. professional day traders consistently
    finds low-frequency, multi-confirmation trading outperforms chasing every
    signal. Rather than one more single indicator, this stacks THREE
    independent conditions and only trades when all agree - deliberately
    trading far less often than anything else tried here:

      1. Volatility-regime filter (add_volatility_regime) - NOT directional,
         a gate on WHEN: only trade on days whose opening range is
         unusually wide vs. the trailing `lookback_days` sessions. Skips
         chop days where breakouts are more likely to be noise.
      2. Higher-TF trend (as in every other strategy here) - WHICH way.
      3. Relative strength/weakness vs. the benchmark (the one standalone
         signal that came out OOS-positive on its own, round 2) - the
         breakout must also be backed by the stock actually leading/lagging
         the benchmark that day.

    Unlike orb_vwap (redundant - VWAP position added nothing ORB's own
    trigger didn't already imply) and rs_mean_reversion (RS/RW as bias made
    mean_reversion's entries worse, not better), the volatility-regime piece
    here is orthogonal to direction by construction, so it isn't at risk of
    the same double-counting failure - though whether it helps at all is
    exactly what this test is for. ORB supplies the entry trigger; trend and
    RS/RW must both agree with the breakout direction; the vol-regime gate
    must pass before any of that is even checked. One trade per day.
    """
    df = add_opening_range(df, minutes=or_minutes)
    df = add_higher_tf_trend(df, trend_rule)
    df = add_relative_strength(df, benchmark_df)
    df = add_volatility_regime(df, or_minutes=or_minutes, lookback_days=lookback_days, percentile=vol_percentile)
    trend_col = f"{trend_rule}_trend_up"

    signal = pd.Series("hold", index=df.index)
    traded_today = {}

    for i, (ts, row) in enumerate(df.iterrows()):
        day = row["session_date"]
        if traded_today.get(day):
            continue
        if pd.isna(row["vol_regime_high"]) or not row["vol_regime_high"]:
            continue
        if pd.isna(row["or_high"]) or pd.isna(row[trend_col]) or pd.isna(row["rel_strength"]):
            continue
        if row["close"] > row["or_high"] and row[trend_col] and row["rel_strength"] >= threshold:
            signal.iloc[i] = "long"
            traded_today[day] = True
        elif row["close"] < row["or_low"] and not row[trend_col] and row["rel_strength"] <= -threshold:
            signal.iloc[i] = "short"
            traded_today[day] = True

    df["signal"] = signal
    return df
