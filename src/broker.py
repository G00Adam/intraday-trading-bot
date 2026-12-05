"""
broker.py

Step 5 -- Broker API integration.

Thin wrapper around Alpaca's *trading* API (alpaca-py's TradingClient), as
opposed to the market-data API used everywhere else in src/ (fetch_minute_
data.py). This is the only file in this project that talks to the account/
orders endpoints -- signal generation and backtesting stay pure, with no
notion of a real account. Mirrors ~/PycharmProjects/trading-bot/src/
broker.py's structure/conventions on purpose, adapted for day trading.

Always points at the PAPER trading URL -- paper=True is hard-coded (not
just via .env's base URL) so this project can never place a real order
before Step 9, regardless of what .env says. There is no live-trading path
in this file yet.

**Shared-account note**: this uses the SAME Alpaca paper keys as the
trading-bot project (copied into .env when this project started). That's
an accepted, understood risk for PAPER trading (see project notes) -- it
must be resolved with a separate account before either bot touches real
money at the same time. get_position() below is deliberately scoped to a
single symbol rather than "all positions" specifically so the risk-manager
reconciliation check only ever compares against what THIS bot expects for
the symbol IT trades, not the swing bot's much wider universe.

Day-trading-specific additions vs. the swing bot's broker.py:
- get_position(symbol) -- single-symbol lookup (None if flat), used by
  risk_manager.check_reconciliation() so it only ever cares about the one
  symbol this bot trades, not whatever else the shared account holds.
- close_position(symbol) -- flattens via Alpaca's own close-position
  endpoint (submits the appropriate market order itself) rather than this
  code computing side/qty from scratch -- one less place to get a stop-
  loss/target/forced-EOD exit wrong.
- get_market_clock() -- next_open/next_close, so the execution engine
  (Step 6) can know when to force-flatten without hand-rolling ET time
  math on top of what backtest_intraday.py's FORCE_FLAT_TIME already
  encodes for the backtest side.

Usage (smoke test, read-only -- places no orders):
    python3 broker.py
"""
import os
from dataclasses import dataclass
from pathlib import Path

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

API_KEY = os.environ["APCA_API_KEY_ID"]
API_SECRET = os.environ["APCA_API_SECRET_KEY"]

# paper=True forces alpaca-py to hit paper-api.alpaca.markets regardless of
# what APCA_API_BASE_URL says -- belt and suspenders, matching trading-bot's
# broker.py convention. No live-trading path exists in this file.
_client = TradingClient(API_KEY, API_SECRET, paper=True)


@dataclass
class AccountSnapshot:
    cash: float
    equity: float
    buying_power: float
    portfolio_value: float
    pattern_day_trader: bool
    daytrade_count: int


def get_account() -> AccountSnapshot:
    acct = _client.get_account()
    return AccountSnapshot(
        cash=float(acct.cash),
        equity=float(acct.equity),
        buying_power=float(acct.buying_power),
        portfolio_value=float(acct.portfolio_value),
        pattern_day_trader=bool(acct.pattern_day_trader),
        daytrade_count=int(acct.daytrade_count or 0),
    )


def get_positions() -> dict:
    """Returns {symbol: {...}} for EVERY open position on the account --
    on a shared account this includes the swing bot's holdings too. Use
    get_position(symbol) instead when you only care about this bot's own
    symbol (e.g. for reconciliation)."""
    positions = {}
    for p in _client.get_all_positions():
        positions[p.symbol] = {
            "qty": int(float(p.qty)),
            "side": p.side.value,
            "avg_entry_price": float(p.avg_entry_price),
            "current_price": float(p.current_price),
            "market_value": float(p.market_value),
            "unrealized_pl": float(p.unrealized_pl),
        }
    return positions


def get_position(symbol: str):
    """Single-symbol lookup. Returns None if flat, else the same dict shape
    as one entry of get_positions(). This is what risk_manager.
    check_reconciliation() should be called with -- deliberately scoped to
    one symbol so a shared account's other holdings never look like an
    unexpected position to this bot."""
    try:
        p = _client.get_open_position(symbol)
    except Exception:
        return None
    return {
        "qty": int(float(p.qty)),
        "side": p.side.value,
        "avg_entry_price": float(p.avg_entry_price),
        "current_price": float(p.current_price),
        "market_value": float(p.market_value),
        "unrealized_pl": float(p.unrealized_pl),
    }


def submit_market_order(symbol: str, qty: int, side: str) -> str:
    """side: 'buy' or 'sell'. Returns the broker order id. Day order,
    market price -- simplest order type, matching backtest_intraday.py's
    own no-slippage-modeling simplification."""
    if qty <= 0:
        raise ValueError(f"qty must be positive, got {qty}")
    order_side = OrderSide.BUY if side == "buy" else OrderSide.SELL
    req = MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=order_side,
        time_in_force=TimeInForce.DAY,
    )
    order = _client.submit_order(req)
    return str(order.id)


def close_position(symbol: str) -> str:
    """Flattens an open position via Alpaca's own close-position endpoint
    (it works out buy-to-cover vs. sell-to-close itself). Used for
    stop-loss, target-hit, and forced-EOD exits -- one call, no local
    side/qty bookkeeping to get wrong."""
    order = _client.close_position(symbol)
    return str(order.id)


def is_market_open() -> bool:
    return bool(_client.get_clock().is_open)


def get_market_clock() -> dict:
    """next_open/next_close as timezone-aware datetimes, plus is_open --
    for the execution engine to know when to force-flatten without
    re-deriving ET market hours from scratch."""
    clock = _client.get_clock()
    return {
        "is_open": bool(clock.is_open),
        "timestamp": clock.timestamp,
        "next_open": clock.next_open,
        "next_close": clock.next_close,
    }


def main():
    print("Connecting to Alpaca paper account...")
    acct = get_account()
    print(
        f"  cash=${acct.cash:,.2f}  equity=${acct.equity:,.2f}  "
        f"buying_power=${acct.buying_power:,.2f}  portfolio_value=${acct.portfolio_value:,.2f}"
    )
    print(f"  pattern_day_trader={acct.pattern_day_trader}  daytrade_count={acct.daytrade_count}")

    clock = get_market_clock()
    print(f"  market_open={clock['is_open']}  next_open={clock['next_open']}  next_close={clock['next_close']}")

    positions = get_positions()
    print(f"\nAll open positions on this account ({len(positions)}):")
    if not positions:
        print("  (none)")
    for symbol, p in positions.items():
        print(f"  {symbol}: {p['side']} {p['qty']} @ avg ${p['avg_entry_price']:.2f}, unrealized P&L ${p['unrealized_pl']:.2f}")

    msft = get_position("MSFT")
    print(f"\nMSFT specifically (the symbol this bot trades): {msft if msft else '(flat)'}")


if __name__ == "__main__":
    main()
