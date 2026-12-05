"""
execution_engine.py

Step 6 -- the automated execution loop. Wires together everything built so
far: live minute-bar data -> `generate_signals_mean_reversion` (the one
strategy that survived rounds 1-9, MSFT specifically, ~1bp realistic cost)
-> `risk_manager.py` (every entry gated, every result recorded, kill switch
respected) -> `broker.py` (the only place that actually talks to Alpaca's
trading API, on this project's own dedicated paper account).

Design choice: SINGLE-SHOT by default, not a long-running loop.
------------------------------------------------------------------
This bot is meant to run unattended, overnight, AEST, with nobody watching
(see risk_manager.py's docstring and Will's original brief). A long-lived
`while True` process is fragile for that: if it crashes, hangs, or the
laptop sleeps mid-loop, nothing resumes it until someone notices. Running
`python3 execution_engine.py` ONCE per invocation and relying on an
external scheduler (cron / launchd, one job every 1 minute during US
market hours) to re-invoke it is much more robust -- a crash just means
one missed minute, not a dead bot until manual intervention. All state
that needs to survive between invocations (current position, whether
today's new_trading_day() has run, the last bar already reacted to) is
persisted to data/engine_state.json.

`--loop` is provided for manual/interactive testing (watch it work without
setting up a scheduler yet) but is NOT the intended production mode.

Reconciliation timing, worth calling out explicitly: under cron/launchd
EVERY invocation is technically "process start" (there's no persistent
process to distinguish a fresh start from a routine tick), so a flag meant
to mean "just once, not every minute" can't be driven by process lifetime.
Instead reconciliation runs automatically once per ET CALENDAR DAY, folded
into the same daily-boundary check as new_trading_day() (and BEFORE it, so
a bad reconciliation can halt the day before starting-equity bookkeeping
runs). `--reconcile-on-start` still exists as a manual override to force a
reconciliation check on THIS invocation regardless of the daily boundary --
useful for testing or after manually intervening on the account -- but
production/cron usage doesn't need to pass it.

Every invocation, in order:
  1. Kill-switch check. If killed: flatten any open position immediately
     (the kill switch's whole point is "stop and get flat", not just
     "stop opening new positions") and do nothing else.
  2. New-trading-day boundary (ET calendar date), once per day: runs
     reconciliation first (broker position vs. this project's last known
     state -- trusts the broker over stale local state on any mismatch),
     then risk_manager.new_trading_day(), which can itself trip the kill
     switch (catastrophic drawdown check) -- handled immediately if so.
  3. If the market is closed: nothing to do, exit.
  4. Fetch recent 1-min bars, compute the mean_reversion signal for the
     latest completed bar.
  5. If holding a position: check stop-loss / forced-flat-time / signal
     exit, in that order (mirrors backtest_intraday.run_backtest's own
     precedence exactly, so live behaviour matches what was backtested).
  6. If flat and a fresh entry signal fired before the force-flat time:
     check risk_manager.check_before_entry(), size the position via
     RiskLimits.max_position_frac, submit the order.
  7. Persist engine_state.json.

Usage:
    python3 execution_engine.py                    # one invocation, live orders (intended: via cron/launchd, once/minute during market hours)
    python3 execution_engine.py --dry-run           # one invocation, no orders/state writes
    python3 execution_engine.py --reconcile-on-start   # force a reconciliation check this invocation (manual/testing)
    python3 execution_engine.py --loop --poll-seconds 60   # manual/testing only, not the production mode
"""
import argparse
import json
import os
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed
from dotenv import load_dotenv

import broker
import risk_manager as rm
from intraday_strategies import generate_signals_mean_reversion
from daily_summary import regenerate_summary

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

ET = "America/New_York"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ENGINE_STATE_PATH = DATA_DIR / "engine_state.json"
ENGINE_LOG_PATH = DATA_DIR / "engine_log.log"

SYMBOL = "MSFT"  # the one surviving candidate (round 9): mean_reversion, ~1bp realistic cost, +8.9% OOS
STRATEGY_PARAMS = dict(entry_z=2.0, exit_z=0.3, window=20, trend_rule="1h")  # round 3/5 defaults - tuning found no improvement
FORCE_FLAT_TIME = pd.Timestamp("15:55").time()  # matches backtest_intraday.FORCE_FLAT_TIME exactly

LIMITS = rm.RiskLimits(
    per_trade_stop_pct=0.01,  # matches the stop_pct mean_reversion was actually backtested/validated with (round 6)
)

LOOKBACK_DAYS = 6  # enough calendar days to cover the 1h-trend EMA(20) and vwap_zscore window(20) warmup even across a weekend


def log(message: str) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    line = f"{datetime.now().isoformat()}  {message}"
    print(line)
    with open(ENGINE_LOG_PATH, "a") as f:
        f.write(line + "\n")


def _load_engine_state() -> dict:
    if ENGINE_STATE_PATH.exists():
        return json.loads(ENGINE_STATE_PATH.read_text())
    return {"position": None, "last_date_initialized": None, "last_bar_processed": None}


def _save_engine_state(state: dict) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    ENGINE_STATE_PATH.write_text(json.dumps(state, indent=2, default=str))


def fetch_recent_bars(symbol: str) -> pd.DataFrame:
    """Live equivalent of data_utils.load_1min -- same IEX feed, same
    regular-session filtering, just pulled fresh for a short recent window
    instead of read from a static historical CSV."""
    api_key = os.environ["APCA_API_KEY_ID"]
    secret_key = os.environ["APCA_API_SECRET_KEY"]
    client = StockHistoricalDataClient(api_key, secret_key)

    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(days=LOOKBACK_DAYS)
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=start,
        end=end,
        feed=DataFeed.IEX,
    )
    bars = client.get_stock_bars(request)
    df = bars.df
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol, level="symbol")
    if df.empty:
        return df
    df.index = df.index.tz_convert(ET)
    idx_et = df.index
    mask = (idx_et.time >= pd.Timestamp("09:30").time()) & (idx_et.time < pd.Timestamp("16:00").time())
    return df[mask]


def compute_latest_signal(symbol: str):
    """Returns (signal_str, close_price, bar_timestamp) for the most
    recently completed bar, or (None, None, None) if there's not enough
    data yet (e.g. first few minutes of the session, before the
    vwap_zscore/trend warmup windows have filled)."""
    df = fetch_recent_bars(symbol)
    if df.empty:
        return None, None, None
    df["session_date"] = df.index.date
    df = generate_signals_mean_reversion(df, **STRATEGY_PARAMS)
    last = df.iloc[-1]
    if pd.isna(last.get("signal")):
        return None, None, None
    return last["signal"], float(last["close"]), df.index[-1]


def size_position(equity: float, price: float) -> int:
    qty = int((equity * LIMITS.max_position_frac) // price)
    return max(qty, 0)


def close_and_record(symbol: str, engine_state: dict, exit_price: float, exit_reason: str, dry_run: bool) -> None:
    """The one exit path used everywhere (stop-loss, forced-EOD, signal
    exit, and kill-switch flatten) -- exit_price is always the caller's own
    latest mark (a fresh bar close, or the broker's live current_price for
    a kill-switch flatten), since Alpaca's close_position() doesn't return
    a fill price synchronously and equity-delta is unreliable as a pnl
    proxy (it reflects ALL account activity, not just this one trade)."""
    pos = engine_state["position"]
    side, qty, entry_price = pos["side"], pos["qty"], pos["entry_price"]
    raw_pnl_pct = (exit_price - entry_price) / entry_price if side == "long" else (entry_price - exit_price) / entry_price
    pnl_abs = raw_pnl_pct * entry_price * qty

    log(f"EXIT ({exit_reason}): {side} {qty} {symbol} @ {exit_price:.2f} (entry {entry_price:.2f}), pnl ~${pnl_abs:,.2f}")

    if dry_run:
        log("  [dry-run] no order submitted, no state changed")
        return

    broker.close_position(symbol)
    acct = broker.get_account()
    rm.record_trade_result(date.today(), pnl_abs=pnl_abs, account_equity_after=acct.equity, limits=LIMITS)
    engine_state["position"] = None
    _save_engine_state(engine_state)


def enter(symbol: str, engine_state: dict, side: str, price: float, bar_ts, dry_run: bool) -> None:
    acct = broker.get_account()
    allowed, reason = rm.check_before_entry(acct.equity, LIMITS)
    if not allowed:
        log(f"ENTRY SKIPPED ({side} {symbol} @ {price:.2f}): {reason}")
        return

    qty = size_position(acct.equity, price)
    if qty <= 0:
        log(f"ENTRY SKIPPED ({side} {symbol} @ {price:.2f}): sized quantity is 0 (equity ${acct.equity:,.2f} too small for max_position_frac={LIMITS.max_position_frac})")
        return

    log(f"ENTER: {side} {qty} {symbol} @ ~{price:.2f} (bar {bar_ts})")
    if dry_run:
        log("  [dry-run] no order submitted, no state changed")
        return

    broker.submit_market_order(symbol, qty, side="buy" if side == "long" else "sell")
    engine_state["position"] = {
        "side": side,
        "qty": qty,
        "entry_price": price,
        "entry_time": str(bar_ts),
    }
    _save_engine_state(engine_state)


def _reconcile(engine_state: dict, dry_run: bool) -> bool:
    """Returns True if reconciled cleanly, False on a mismatch (which
    itself triggers the kill switch inside check_reconciliation)."""
    expected = SYMBOL if engine_state.get("position") else None
    actual = list(broker.get_positions().keys())
    ok, reason = rm.check_reconciliation(expected, actual)
    log(f"RECONCILIATION: {'ok' if ok else 'MISMATCH -- ' + reason}")
    if not ok and engine_state.get("position") is not None:
        # Our local record no longer matches reality - trust the broker, not our stale state,
        # so a restart-after-crash doesn't keep trying to manage a position from memory that
        # isn't the position actually on the account.
        engine_state["position"] = None
        if not dry_run:
            _save_engine_state(engine_state)
    return ok


def run_once(dry_run: bool = False, reconcile_on_start: bool = False) -> None:
    engine_state = _load_engine_state()
    today = pd.Timestamp.now(tz=ET).date()

    if reconcile_on_start:
        _reconcile(engine_state, dry_run)

    killed, why = rm.is_killed()
    if killed:
        log(f"KILL SWITCH ACTIVE: {why}")
        if engine_state.get("position") is not None:
            live_pos = broker.get_position(SYMBOL)
            if live_pos is not None:
                exit_price = live_pos["current_price"]
                close_and_record(SYMBOL, engine_state, exit_price, "kill_switch_flatten", dry_run)
            else:
                engine_state["position"] = None
                if not dry_run:
                    _save_engine_state(engine_state)
        return

    if engine_state.get("last_date_initialized") != today.isoformat():
        # Daily boundary - reconcile FIRST (catches a stuck/unexpected position before the day's
        # starting-equity bookkeeping runs), then start the new day.
        if not reconcile_on_start:  # avoid reconciling twice if the flag already forced it above
            _reconcile(engine_state, dry_run)
        killed, why = rm.is_killed()
        if killed:
            log(f"KILL SWITCH ACTIVE after reconciliation: {why}")
            if engine_state.get("position") is not None:
                live_pos = broker.get_position(SYMBOL)
                if live_pos is not None:
                    close_and_record(SYMBOL, engine_state, live_pos["current_price"], "kill_switch_flatten", dry_run)
            return

        acct = broker.get_account()
        rm.new_trading_day(today, starting_equity=acct.equity, limits=LIMITS)
        log(f"NEW TRADING DAY {today}: starting equity ${acct.equity:,.2f}")

        # Refresh data/daily_results.log with yesterday's results, so Will never has to
        # run daily_summary.py himself. Wrapped in try/except -- a summary bug must never
        # block actual trading logic, this is a reporting nicety, not part of the engine.
        try:
            regenerate_summary()
        except Exception as e:
            log(f"daily_summary regeneration failed (non-fatal): {e}")

        engine_state["last_date_initialized"] = today.isoformat()
        if not dry_run:
            _save_engine_state(engine_state)
        killed, why = rm.is_killed()  # new_trading_day() can itself trigger the kill switch (drawdown check)
        if killed:
            log(f"KILL SWITCH ACTIVE after new_trading_day(): {why}")
            if engine_state.get("position") is not None:
                live_pos = broker.get_position(SYMBOL)
                if live_pos is not None:
                    close_and_record(SYMBOL, engine_state, live_pos["current_price"], "kill_switch_flatten", dry_run)
            return

    clock = broker.get_market_clock()
    if not clock["is_open"]:
        log(f"Market closed (next open {clock['next_open']}) -- nothing to do")
        return

    signal, price, bar_ts = compute_latest_signal(SYMBOL)
    if signal is None:
        log(f"No usable signal yet for {SYMBOL} (insufficient warmup data this early in the session)")
        return

    t = bar_ts.time()
    position = engine_state.get("position")

    if position is not None:
        side, entry_price = position["side"], position["entry_price"]
        if side == "long" and price <= entry_price * (1 - LIMITS.per_trade_stop_pct):
            close_and_record(SYMBOL, engine_state, price, "stop_loss", dry_run)
        elif side == "short" and price >= entry_price * (1 + LIMITS.per_trade_stop_pct):
            close_and_record(SYMBOL, engine_state, price, "stop_loss", dry_run)
        elif t >= FORCE_FLAT_TIME:
            close_and_record(SYMBOL, engine_state, price, "forced_eod", dry_run)
        elif signal == "flat" or (side == "long" and signal == "short") or (side == "short" and signal == "long"):
            close_and_record(SYMBOL, engine_state, price, "signal_exit", dry_run)
            if signal in ("long", "short") and t < FORCE_FLAT_TIME:
                enter(SYMBOL, engine_state, signal, price, bar_ts, dry_run)
        else:
            log(f"HOLD: {side} {SYMBOL} @ {entry_price:.2f}, mark {price:.2f}")
    else:
        if signal in ("long", "short") and t < FORCE_FLAT_TIME:
            enter(SYMBOL, engine_state, signal, price, bar_ts, dry_run)
        else:
            log(f"FLAT, no entry signal ({SYMBOL} signal={signal})")

    if not dry_run:
        engine_state["last_bar_processed"] = str(bar_ts)
        _save_engine_state(engine_state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Compute everything, log what would happen, submit no orders and write no state")
    parser.add_argument("--reconcile-on-start", action="store_true", help="Force a reconciliation check on this invocation regardless of the daily boundary (manual/testing; not needed for normal cron usage, which reconciles automatically once per day)")
    parser.add_argument("--loop", action="store_true", help="Manual/testing mode only -- see module docstring for why single-shot + cron/launchd is the intended production mode")
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()

    if args.loop:
        log("Starting in --loop mode (manual/testing only, see module docstring)")
        reconciled_once = False
        while True:
            run_once(dry_run=args.dry_run, reconcile_on_start=args.reconcile_on_start and not reconciled_once)
            reconciled_once = True
            time.sleep(args.poll_seconds)
    else:
        run_once(dry_run=args.dry_run, reconcile_on_start=args.reconcile_on_start)


if __name__ == "__main__":
    main()
