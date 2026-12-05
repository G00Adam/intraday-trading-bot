"""
daily_summary.py

Turns the raw engine_log.log into a human-readable, per-trading-day results
log (data/daily_results.log) -- one block per day: trade count, win rate,
total $ and % P&L, plus the individual trades. Filters out [dry-run] test
entries automatically (any ENTER/EXIT immediately followed by a
"[dry-run]" line is excluded, along with the leftover test trades from
before this bot went live), so it only ever reports real executed trades.

Robustness note (added after a real incident on 2026-09-18/19): the engine
only ever holds ONE position at a time by design, so if a new real ENTER
shows up while a previous entry is still "open" (no EXIT seen for it yet),
that previous entry's exit must have been lost -- most likely a state race
between two overlapping execution_engine.py invocations clobbering
engine_state.json (the same failure mode as the launchd reliability issues
already chased down). Left unhandled, a single lost exit corrupts every
trade's day-label from that point onward, because the old FIFO pairing
just keeps matching each new EXIT to the wrong ENTER forever after. Such
an entry is now detected and excluded from the stats (with a note in the
output) instead of silently poisoning everything downstream of it.

Regenerates the whole file fresh from engine_log.log every time it runs --
simpler and safer than appending incrementally, and cheap since the log
isn't huge. execution_engine.py calls this automatically once per day at
the daily boundary, so data/daily_results.log always reflects yesterday's
results without Will needing to run anything himself. Can also be run
standalone any time:

    python3 daily_summary.py
"""
import re
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ENGINE_LOG_PATH = DATA_DIR / "engine_log.log"
SUMMARY_PATH = DATA_DIR / "daily_results.log"

ENTER_RE = re.compile(r"ENTER: (long|short) (\d+) (\w+) @ ~([\d.]+) \(bar (\d{4}-\d{2}-\d{2})")
EXIT_RE = re.compile(r"EXIT \((\w+)\): (long|short) (\d+) (\w+) @ ([\d.]+) \(entry ([\d.]+)\), pnl ~\$(-?[\d,.]+)")
NEW_DAY_RE = re.compile(r"NEW TRADING DAY (\d{4}-\d{2}-\d{2}): starting equity \$([\d,.]+)")


def parse_trades():
    """Returns (trades, starting_equity_by_date, orphaned_entries). trades
    excludes anything tagged [dry-run] on the line right after it -- that's
    how execution_engine.py marks a simulated (non-order-submitting)
    entry/exit, so it's the reliable signal for "this wasn't a real trade",
    not just a date/time heuristic.

    orphaned_entries holds real entries that never got a matching EXIT
    logged before either a new real ENTER or the end of the log arrived --
    see the module docstring. These are excluded from `trades` and from
    the day-by-day/total stats, and reported separately so the gap is
    visible rather than silently absorbed."""
    if not ENGINE_LOG_PATH.exists():
        return [], {}, []

    lines = ENGINE_LOG_PATH.read_text().splitlines()
    starting_equity = {}
    trades = []
    orphaned = []
    pending = []  # holds at most one open real entry at a time (single-position engine)

    for i, line in enumerate(lines):
        m = NEW_DAY_RE.search(line)
        if m:
            date, equity = m.group(1), float(m.group(2).replace(",", ""))
            starting_equity[date] = equity
            continue

        m = ENTER_RE.search(line)
        if m:
            is_dry_run = i + 1 < len(lines) and "[dry-run]" in lines[i + 1]
            if not is_dry_run:
                if pending:
                    # A new real entry arrived while a previous one was still open.
                    # The engine only ever holds one position, so the previous
                    # entry's exit must have been lost (e.g. an overlapping-
                    # invocation state race). Pull it out now rather than let it
                    # silently mispair with every EXIT from here on.
                    lost = pending.pop(0)
                    lost["log_line"] = i + 1
                    orphaned.append(lost)
                side, qty, symbol, price, bar_date = m.groups()
                pending.append(
                    {"date": bar_date, "side": side, "qty": int(qty), "symbol": symbol, "entry_price": float(price)}
                )
            continue

        m = EXIT_RE.search(line)
        if m:
            is_dry_run = i + 1 < len(lines) and "[dry-run]" in lines[i + 1]
            reason, side, qty, symbol, exit_price, entry_price, pnl = m.groups()
            if is_dry_run:
                continue  # the matching dry-run ENTER above was never queued, nothing to pop
            if pending:
                entry = pending.pop(0)
                trades.append(
                    {
                        "date": entry["date"],
                        "symbol": symbol,
                        "side": side,
                        "qty": int(qty),
                        "entry_price": float(entry_price),
                        "exit_price": float(exit_price),
                        "reason": reason,
                        "pnl": float(pnl.replace(",", "")),
                    }
                )
            continue

    # Anything still pending at the very end of the log is just the current
    # open position (if any) -- not an error, so it's NOT reported as orphaned.

    return trades, starting_equity, orphaned


def regenerate_summary() -> Path:
    trades, starting_equity, orphaned = parse_trades()
    by_date = defaultdict(list)
    for t in trades:
        by_date[t["date"]].append(t)

    lines = ["Daily paper-trading results (auto-generated from engine_log.log)", "=" * 60, ""]
    if not by_date:
        lines.append("No completed real trades yet.")

    for day_date in sorted(by_date.keys()):
        day_trades = by_date[day_date]
        total_pnl = sum(t["pnl"] for t in day_trades)
        wins = sum(1 for t in day_trades if t["pnl"] > 0)
        n = len(day_trades)
        equity = starting_equity.get(day_date)
        pct = (total_pnl / equity * 100) if equity else None
        header = f"{day_date}  |  {n} trade{'s' if n != 1 else ''}  |  {wins}/{n} wins ({wins/n*100:.0f}%)  |  P&L: ${total_pnl:+,.2f}"
        if pct is not None:
            header += f"  ({pct:+.3f}%)"
        lines.append(header)
        for t in day_trades:
            lines.append(
                f"    {t['side']:>5} {t['qty']} {t['symbol']} @ {t['entry_price']:.2f} -> "
                f"{t['exit_price']:.2f}  ({t['reason']})  ${t['pnl']:+,.2f}"
            )
        lines.append("")

    if by_date:
        all_pnl = [t["pnl"] for t in trades]
        total = sum(all_pnl)
        wins_total = sum(1 for p in all_pnl if p > 0)
        lines.append("-" * 60)
        lines.append(
            f"TOTAL: {len(trades)} trades across {len(by_date)} day(s)  |  "
            f"{wins_total}/{len(trades)} wins ({wins_total/len(trades)*100:.0f}%)  |  "
            f"cumulative P&L: ${total:+,.2f}"
        )

    if orphaned:
        lines.append("")
        lines.append("-" * 60)
        lines.append(
            f"NOTE: {len(orphaned)} entry/entries never had an exit logged (most likely lost to a "
            f"state race between overlapping engine runs, not a real open-ended trade) -- excluded "
            f"from the stats above:"
        )
        for o in orphaned:
            lines.append(
                f"    {o['side']:>5} {o['qty']} {o['symbol']} @ {o['entry_price']:.2f}  "
                f"(bar {o['date']}, engine_log.log line {o['log_line']})"
            )

    SUMMARY_PATH.write_text("\n".join(lines) + "\n")
    return SUMMARY_PATH


if __name__ == "__main__":
    out_path = regenerate_summary()
    print(f"Wrote {out_path}\n")
    print(out_path.read_text())
