"""
Risk management layer for the intraday bot. Built assuming UNSUPERVISED
operation - this bot is meant to eventually run with real money, overnight
AEST while Will is asleep, with nobody watching each trade. Every guard
here is designed around that assumption: fail closed (deny/halt) on
anything ambiguous, and never auto-resume from a serious problem without a
human explicitly clearing it.

No broker calls in this file by design - it's pure decision logic,
testable now even though Step 5 (broker integration) hasn't started yet.
The execution engine (Step 6) calls into this before placing any order and
after every trade closes.

State persists to disk (data/risk_state.json) since the bot process
restarts between sessions - none of this can live in memory only.

Two distinct halt mechanisms, deliberately different in severity:
  - DAILY HALT: trips for the rest of TODAY only (daily loss limit,
    consecutive losses, max trades/day). Auto-clears at the next
    new_trading_day() call - a bad day isn't assumed to mean the bot is
    broken.
  - KILL SWITCH: trips indefinitely, persists across restarts and days,
    and ONLY clears via an explicit manual reset_kill_switch() call. Used
    for anything that suggests something is actually wrong (catastrophic
    equity drop, reconciliation mismatch, anomalous trade-rate spike) -
    exactly the situation where auto-resuming tomorrow would be dangerous
    for an unsupervised account trading real money.

The kill switch has two independent triggers, and either one being true
halts everything:
  1. A KILL_SWITCH sentinel file in the project root - the simplest
     possible manual override. Touch it from anywhere (SSH, Finder, a
     phone via any remote-file app) and the bot stops opening new
     positions and flattens what's open, no code changes needed.
  2. The kill_switch_active flag in risk_state.json, set automatically by
     trigger_kill_switch() when an automatic guard fires.
Both are written together by trigger_kill_switch() and both are cleared
together by reset_kill_switch(), so checking either alone is still safe.
"""
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

STATE_DIR = Path(__file__).resolve().parent.parent / "data"
STATE_PATH = STATE_DIR / "risk_state.json"
KILL_SWITCH_PATH = Path(__file__).resolve().parent.parent / "KILL_SWITCH"
ALERT_LOG_PATH = STATE_DIR / "risk_alerts.log"


@dataclass
class RiskLimits:
    # Per-trade (mirrors the stop-loss already validated in backtesting)
    per_trade_stop_pct: float = 0.01
    max_position_frac: float = 0.2  # fraction of equity risked per trade

    # Daily circuit breaker (auto-clears next session)
    max_daily_loss_pct: float = 0.02          # 2% of the day's starting equity
    max_daily_loss_abs: float = None           # optional hard $ cap, e.g. 500.0
    max_trades_per_day: int = 10
    max_consecutive_losses: int = 4

    # PDT (Pattern Day Trader) protection - every intraday round-trip here
    # is a day trade by definition. FINRA/Alpaca restrict accounts under
    # $25k equity to 3 day trades per rolling 5 business days on margin.
    pdt_equity_threshold: float = 25000.0
    pdt_max_day_trades_5day: int = 3

    # Kill-switch triggers (catastrophic / "something is actually wrong")
    kill_switch_equity_drawdown_pct: float = 0.10   # vs. account's recorded peak equity
    kill_switch_equity_floor_abs: float = None       # optional absolute $ floor
    kill_switch_trade_rate_anomaly: int = 20         # hard ceiling on trades/session, independent of max_trades_per_day - belt & suspenders against a runaway loop


def _load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {
        "today": None,
        "starting_equity_today": None,
        "peak_equity_ever": None,
        "trades_today": 0,
        "consecutive_losses": 0,
        "realized_pnl_today": 0.0,
        "halted_today": False,
        "halted_today_reason": None,
        "day_trade_dates": [],
        "kill_switch_active": False,
        "kill_switch_reason": None,
        "kill_switch_triggered_at": None,
    }


def _save_state(state: dict) -> None:
    STATE_DIR.mkdir(exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, default=str))


def _log_alert(message: str) -> None:
    STATE_DIR.mkdir(exist_ok=True)
    with open(ALERT_LOG_PATH, "a") as f:
        f.write(f"{datetime.now().isoformat()}  {message}\n")


def is_killed() -> tuple:
    """Checks BOTH kill-switch mechanisms. Fail-closed: any error reading
    state is treated as killed - never silently keep trading if we can't
    even confirm it's safe to."""
    if KILL_SWITCH_PATH.exists():
        return True, "KILL_SWITCH file present"
    try:
        state = _load_state()
    except Exception as e:
        return True, f"could not read risk_state.json ({e}) - failing closed"
    if state.get("kill_switch_active"):
        return True, state.get("kill_switch_reason", "kill switch active (reason not recorded)")
    return False, None


def trigger_kill_switch(reason: str) -> None:
    """Sets BOTH mechanisms so the halt is visible and effective even if
    only one is being checked somewhere. Requires an explicit
    reset_kill_switch() call to clear - never called automatically."""
    state = _load_state()
    state["kill_switch_active"] = True
    state["kill_switch_reason"] = reason
    state["kill_switch_triggered_at"] = datetime.now().isoformat()
    _save_state(state)
    KILL_SWITCH_PATH.write_text(
        f"AUTO-TRIGGERED {datetime.now().isoformat()}\nReason: {reason}\n\n"
        f"To resume: delete this file AND run\n"
        f"  python3 risk_manager.py --clear-kill-switch --note \"why you're clearing it\"\n"
    )
    _log_alert(f"KILL SWITCH TRIGGERED: {reason}")


def reset_kill_switch(note: str = "") -> None:
    """Manual-only. Never called automatically anywhere in this module."""
    state = _load_state()
    state["kill_switch_active"] = False
    state["kill_switch_reason"] = None
    state["kill_switch_triggered_at"] = None
    _save_state(state)
    if KILL_SWITCH_PATH.exists():
        KILL_SWITCH_PATH.unlink()
    _log_alert(f"Kill switch manually cleared. {note}".strip())


def new_trading_day(today: date, starting_equity: float, limits: RiskLimits) -> dict:
    """Call once at the start of each session, before any entry checks.
    Resets the DAILY counters only - never touches the kill switch.
    Also checks the catastrophic-drawdown kill trigger right here, so a bad
    overnight/weekend move is caught by the very first scheduled run of the
    day, before it would need a live trade to be noticed."""
    state = _load_state()
    state["today"] = today.isoformat()
    state["starting_equity_today"] = starting_equity
    state["trades_today"] = 0
    state["consecutive_losses"] = 0
    state["realized_pnl_today"] = 0.0
    state["halted_today"] = False
    state["halted_today_reason"] = None

    peak = state.get("peak_equity_ever")
    if peak is None or starting_equity > peak:
        state["peak_equity_ever"] = starting_equity
    _save_state(state)

    peak = state["peak_equity_ever"]
    if peak and starting_equity <= peak * (1 - limits.kill_switch_equity_drawdown_pct):
        trigger_kill_switch(
            f"Equity ${starting_equity:,.2f} is down {(1 - starting_equity/peak)*100:.1f}% "
            f"from recorded peak ${peak:,.2f} (limit {limits.kill_switch_equity_drawdown_pct*100:.0f}%)"
        )
    if limits.kill_switch_equity_floor_abs and starting_equity <= limits.kill_switch_equity_floor_abs:
        trigger_kill_switch(
            f"Equity ${starting_equity:,.2f} at/below absolute floor ${limits.kill_switch_equity_floor_abs:,.2f}"
        )
    return _load_state()


def check_before_entry(account_equity: float, limits: RiskLimits) -> tuple:
    """Call before every prospective new entry. Returns (allowed, reason).
    Fail-closed on every branch."""
    killed, why = is_killed()
    if killed:
        return False, f"kill switch active: {why}"

    state = _load_state()

    if state.get("halted_today"):
        return False, f"daily halt already active: {state.get('halted_today_reason')}"

    if state.get("trades_today", 0) >= limits.max_trades_per_day:
        return False, f"max trades/day reached ({limits.max_trades_per_day})"

    if state.get("consecutive_losses", 0) >= limits.max_consecutive_losses:
        return False, f"max consecutive losses reached ({limits.max_consecutive_losses})"

    if state.get("trades_today", 0) + 1 > limits.kill_switch_trade_rate_anomaly:
        trigger_kill_switch(
            f"Trade-rate anomaly: {state.get('trades_today', 0) + 1} entries attempted in one "
            f"session (hard ceiling {limits.kill_switch_trade_rate_anomaly}) - looks like a "
            f"runaway loop, not normal trading. Halting for manual review."
        )
        return False, "trade-rate anomaly - kill switch just triggered"

    if account_equity < limits.pdt_equity_threshold:
        cutoff = date.today() - timedelta(days=7)  # 5 business days ~= 7 calendar days, conservative
        recent = [d for d in state.get("day_trade_dates", []) if date.fromisoformat(d) >= cutoff]
        if len(recent) >= limits.pdt_max_day_trades_5day:
            return False, (
                f"PDT guard: {len(recent)} day trades already in the trailing window on an account "
                f"(${account_equity:,.2f}) under the ${limits.pdt_equity_threshold:,.0f} threshold"
            )

    return True, "ok"


def record_trade_result(today: date, pnl_abs: float, account_equity_after: float, limits: RiskLimits) -> None:
    """Call once after every trade closes (win or loss)."""
    state = _load_state()
    state["trades_today"] = state.get("trades_today", 0) + 1
    state["realized_pnl_today"] = state.get("realized_pnl_today", 0.0) + pnl_abs
    state["consecutive_losses"] = (state.get("consecutive_losses", 0) + 1) if pnl_abs < 0 else 0

    today_str = today.isoformat()
    if today_str not in state.get("day_trade_dates", []):
        state.setdefault("day_trade_dates", []).append(today_str)
        state["day_trade_dates"] = state["day_trade_dates"][-30:]  # don't grow forever

    if account_equity_after > (state.get("peak_equity_ever") or 0):
        state["peak_equity_ever"] = account_equity_after

    _save_state(state)

    starting_equity = state.get("starting_equity_today") or account_equity_after
    loss_pct_today = (-state["realized_pnl_today"] / starting_equity) if starting_equity else 0
    daily_loss_breached = loss_pct_today >= limits.max_daily_loss_pct
    daily_loss_abs_breached = (
        limits.max_daily_loss_abs is not None and -state["realized_pnl_today"] >= limits.max_daily_loss_abs
    )

    if daily_loss_breached or daily_loss_abs_breached:
        state = _load_state()
        state["halted_today"] = True
        state["halted_today_reason"] = (
            f"daily loss limit hit: realized P&L ${state['realized_pnl_today']:,.2f} "
            f"({loss_pct_today*100:.2f}% of starting equity ${starting_equity:,.2f})"
        )
        _save_state(state)
        _log_alert(f"DAILY HALT: {state['halted_today_reason']}")
        return

    if state["consecutive_losses"] >= limits.max_consecutive_losses:
        state = _load_state()
        state["halted_today"] = True
        state["halted_today_reason"] = f"{state['consecutive_losses']} consecutive losses"
        _save_state(state)
        _log_alert(f"DAILY HALT: {state['halted_today_reason']}")


def check_reconciliation(expected_open_position, actual_broker_positions) -> tuple:
    """Call at startup, before doing anything else. Catches the case where
    the broker account holds a position this bot didn't expect - a stuck
    position from a crashed prior run, manual intervention, or (this
    account is currently SHARED with the swing trading-bot project - see
    project notes) a position belonging to that other bot. Any mismatch
    triggers the kill switch rather than guessing what to do about a
    position this bot didn't open."""
    actual_set = set(actual_broker_positions)
    expected_set = {expected_open_position} if expected_open_position else set()
    if actual_set != expected_set:
        reason = (
            f"reconciliation mismatch at startup: expected open position(s) {expected_set or '(none)'}, "
            f"broker reports {actual_set or '(none)'}"
        )
        trigger_kill_switch(reason)
        return False, reason
    return True, "reconciled"


def _cli():
    import argparse
    parser = argparse.ArgumentParser(description="Risk manager state inspection/control")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--clear-kill-switch", action="store_true")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    if args.clear_kill_switch:
        reset_kill_switch(args.note or "cleared via CLI")
        print("Kill switch cleared.")
        return

    killed, why = is_killed()
    state = _load_state()
    print(f"Kill switch active: {killed}" + (f" ({why})" if killed else ""))
    print(json.dumps(state, indent=2, default=str))


if __name__ == "__main__":
    _cli()
