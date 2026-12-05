"""
Self-test for risk_manager.py, run against a throwaway state directory so
it never touches the real data/risk_state.json or the real KILL_SWITCH
file. Same "don't trust untested logic" discipline as everything else in
this project - the risk layer is the one piece of this bot that MUST work
correctly before it's ever allowed near real money, so it gets its own
proof rather than just being trusted on read-through.
"""
import shutil
import tempfile
from datetime import date, timedelta
from pathlib import Path

import risk_manager as rm

tmp = Path(tempfile.mkdtemp())
rm.STATE_DIR = tmp
rm.STATE_PATH = tmp / "risk_state.json"
rm.KILL_SWITCH_PATH = tmp / "KILL_SWITCH"
rm.ALERT_LOG_PATH = tmp / "risk_alerts.log"

passed, failed = 0, 0


def check(label, condition):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS: {label}")
    else:
        failed += 1
        print(f"  FAIL: {label}")


def reset():
    if rm.STATE_PATH.exists():
        rm.STATE_PATH.unlink()
    if rm.KILL_SWITCH_PATH.exists():
        rm.KILL_SWITCH_PATH.unlink()


limits = rm.RiskLimits(
    max_daily_loss_pct=0.02,
    max_trades_per_day=10,
    max_consecutive_losses=4,
    pdt_equity_threshold=25000.0,
    pdt_max_day_trades_5day=3,
    kill_switch_equity_drawdown_pct=0.10,
    kill_switch_trade_rate_anomaly=20,
)

today = date(2026, 9, 16)

print("1. Normal day, a couple of small trades - should stay allowed")
reset()
rm.new_trading_day(today, starting_equity=10000.0, limits=limits)
allowed, reason = rm.check_before_entry(10000.0, limits)
check("first entry allowed", allowed)
rm.record_trade_result(today, pnl_abs=+30.0, account_equity_after=10030.0, limits=limits)
allowed, reason = rm.check_before_entry(10030.0, limits)
check("second entry allowed after a small win", allowed)

print("\n2. Daily loss limit (2% of $10,000 = $200) trips mid-day")
reset()
rm.new_trading_day(today, starting_equity=10000.0, limits=limits)
rm.record_trade_result(today, pnl_abs=-120.0, account_equity_after=9880.0, limits=limits)
allowed, reason = rm.check_before_entry(9880.0, limits)
check("still allowed after -1.2% (under 2% limit)", allowed)
rm.record_trade_result(today, pnl_abs=-90.0, account_equity_after=9790.0, limits=limits)  # cumulative -2.1%
allowed, reason = rm.check_before_entry(9790.0, limits)
check("denied after cumulative -2.1% breaches 2% daily limit", not allowed)
check("kill switch NOT triggered by a daily loss alone", not rm.is_killed()[0])
rm.new_trading_day(today + timedelta(days=1), starting_equity=9790.0, limits=limits)
allowed, reason = rm.check_before_entry(9790.0, limits)
check("daily halt auto-clears on the next new_trading_day()", allowed)

print("\n3. Consecutive losses (limit 4) trips the daily halt")
reset()
rm.new_trading_day(today, starting_equity=10000.0, limits=limits)
for i in range(4):
    rm.record_trade_result(today, pnl_abs=-5.0, account_equity_after=10000.0 - 5.0 * (i + 1), limits=limits)
allowed, reason = rm.check_before_entry(9980.0, limits)
check("denied after 4 consecutive losses", not allowed)
check("reason mentions consecutive losses", "consecutive" in reason)

print("\n4. Max trades/day (limit 10) trips")
reset()
rm.new_trading_day(today, starting_equity=10000.0, limits=limits)
for i in range(10):
    rm.record_trade_result(today, pnl_abs=+1.0, account_equity_after=10000.0 + i, limits=limits)
allowed, reason = rm.check_before_entry(10010.0, limits)
check("denied after 10 trades hits max_trades_per_day", not allowed)

print("\n5. Manual kill switch (file-based) blocks entries until explicitly cleared")
reset()
rm.new_trading_day(today, starting_equity=10000.0, limits=limits)
rm.KILL_SWITCH_PATH.write_text("manual test halt")
allowed, reason = rm.check_before_entry(10000.0, limits)
check("denied while KILL_SWITCH file exists", not allowed)
rm.new_trading_day(today + timedelta(days=1), starting_equity=10000.0, limits=limits)  # a new day should NOT clear it
allowed, reason = rm.check_before_entry(10000.0, limits)
check("still denied next day - new_trading_day() never clears the kill switch", not allowed)
rm.reset_kill_switch("test cleanup")
allowed, reason = rm.check_before_entry(10000.0, limits)
check("allowed again only after explicit reset_kill_switch()", allowed)

print("\n6. Catastrophic drawdown vs. peak equity auto-triggers the kill switch")
reset()
rm.new_trading_day(today, starting_equity=10000.0, limits=limits)  # sets peak_equity_ever = 10000
rm.new_trading_day(today + timedelta(days=5), starting_equity=8900.0, limits=limits)  # -11% from peak, limit is 10%
killed, why = rm.is_killed()
check("11% drawdown from peak equity triggers the kill switch", killed)
allowed, reason = rm.check_before_entry(8900.0, limits)
check("entries denied after catastrophic-drawdown kill trigger", not allowed)
rm.reset_kill_switch("test cleanup")

print("\n7. PDT guard blocks a 4th day-trade in the trailing window on a sub-$25k account")
reset()
rm.new_trading_day(today, starting_equity=5000.0, limits=limits)
for i in range(3):
    rm.record_trade_result(today - timedelta(days=i), pnl_abs=+1.0, account_equity_after=5000.0 + i, limits=limits)
allowed, reason = rm.check_before_entry(5001.0, limits)
check("4th day-trade denied on a $5,000 account (3 already in window)", not allowed)
check("reason mentions PDT", "PDT" in reason)
allowed, reason = rm.check_before_entry(30000.0, limits)
check("same situation allowed on a $30,000 account (above PDT threshold)", allowed)

print("\n8. Reconciliation mismatch at startup triggers the kill switch")
reset()
ok, reason = rm.check_reconciliation(expected_open_position=None, actual_broker_positions=["MSFT"])
check("unexpected broker position triggers kill switch", not ok)
check("kill switch is now active", rm.is_killed()[0])
rm.reset_kill_switch("test cleanup")
ok, reason = rm.check_reconciliation(expected_open_position="MSFT", actual_broker_positions=["MSFT"])
check("matching position reconciles cleanly", ok)

print("\n9. Trade-rate anomaly (independent hard ceiling) triggers the kill switch")
reset()
loose_limits = rm.RiskLimits(max_trades_per_day=1000, kill_switch_trade_rate_anomaly=5)  # max_trades_per_day deliberately disabled to isolate this guard
rm.new_trading_day(today, starting_equity=10000.0, limits=loose_limits)
for i in range(5):
    rm.record_trade_result(today, pnl_abs=+0.01, account_equity_after=10000.0, limits=loose_limits)
allowed, reason = rm.check_before_entry(10000.0, loose_limits)
check("6th entry attempt trips the rate-anomaly kill switch even though max_trades_per_day wasn't hit", not allowed)
check("kill switch now active", rm.is_killed()[0])
rm.reset_kill_switch("test cleanup")

shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
if failed:
    raise SystemExit(1)
