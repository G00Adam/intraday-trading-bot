"""
Fetch historical minute-bar OHLCV data from Alpaca for one or more symbols.

Separate from trading-bot's fetch_data.py (which fetches daily bars) — this
is the intraday project's own data pipeline, kept independent on purpose.

Usage:
    python3 fetch_minute_data.py --symbols AAPL,MSFT,NVDA --start 2026-06-01 --end 2026-09-12
    python3 fetch_minute_data.py --symbols AAPL --start 2016-01-01 --end 2026-09-12
    python3 fetch_minute_data.py --symbols AAPL --start 2024-01-01 --end 2026-09-12 --include-extended-hours

Notes:
    - IEX (free-tier Alpaca) minute-bar history starts around early 2016 —
      requests before that return no data.
    - Long ranges are fetched one calendar year at a time and concatenated,
      to avoid holding a huge multi-million-row response in memory at once
      (a full ~10-year single request has been observed to crash with an
      out-of-memory kill).
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TIMEFRAME_MAP = {
    "1Min": TimeFrame(1, TimeFrameUnit.Minute),
    "5Min": TimeFrame(5, TimeFrameUnit.Minute),
    "15Min": TimeFrame(15, TimeFrameUnit.Minute),
}

# Regular US equity session, Eastern time. Alpaca returns bars in UTC;
# everything is converted to America/New_York before filtering so this is
# correct across DST transitions.
REGULAR_SESSION_START = "09:30"
REGULAR_SESSION_END = "16:00"


def year_chunks(start: str, end: str):
    """Yield (chunk_start, chunk_end) ISO date strings, split on calendar-year boundaries."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    cur = start_ts
    while cur <= end_ts:
        year_end = pd.Timestamp(year=cur.year, month=12, day=31)
        chunk_end = min(year_end, end_ts)
        yield cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        cur = chunk_end + pd.Timedelta(days=1)


def fetch_chunk(client: StockHistoricalDataClient, symbol: str, start: str, end: str, timeframe: str) -> pd.DataFrame:
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TIMEFRAME_MAP[timeframe],
        start=pd.Timestamp(start, tz="UTC"),
        end=pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1),
        feed=DataFeed.IEX,  # free-tier accounts only have IEX access; SIP requests get rejected
    )
    bars = client.get_stock_bars(request)
    df = bars.df
    if df.empty:
        return df
    # bars.df has a MultiIndex (symbol, timestamp) when fetching multiple symbols;
    # normalize to a flat frame indexed by timestamp for a single symbol.
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol, level="symbol")
    return df


def fetch_symbol(client: StockHistoricalDataClient, symbol: str, start: str, end: str, timeframe: str) -> pd.DataFrame:
    chunks = []
    for chunk_start, chunk_end in year_chunks(start, end):
        df = fetch_chunk(client, symbol, chunk_start, chunk_end, timeframe)
        if not df.empty:
            chunks.append(df)
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks).sort_index()


def filter_regular_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only bars falling in the 9:30am-4:00pm ET regular session."""
    if df.empty:
        return df
    idx_et = df.index.tz_convert("America/New_York")
    mask = (idx_et.time >= pd.Timestamp(REGULAR_SESSION_START).time()) & (
        idx_et.time < pd.Timestamp(REGULAR_SESSION_END).time()
    )
    return df[mask]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", required=True, help="Comma-separated list, e.g. AAPL,MSFT,NVDA")
    parser.add_argument("--start", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD")
    parser.add_argument("--timeframe", default="1Min", choices=list(TIMEFRAME_MAP.keys()))
    parser.add_argument("--force", action="store_true", help="Refetch even if a CSV already exists")
    parser.add_argument(
        "--include-extended-hours",
        action="store_true",
        help="Keep pre-market/after-hours bars too (default: regular session only, 9:30am-4pm ET)",
    )
    args = parser.parse_args()

    api_key = os.environ["APCA_API_KEY_ID"]
    secret_key = os.environ["APCA_API_SECRET_KEY"]
    client = StockHistoricalDataClient(api_key, secret_key)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    symbols = [s.strip().upper() for s in args.symbols.split(",")]

    for symbol in symbols:
        out_path = DATA_DIR / f"{symbol}_{args.timeframe}.csv"
        if out_path.exists() and not args.force:
            print(f"{symbol}: {out_path.name} already exists, skipping (use --force to refetch)")
            continue

        print(f"{symbol}: fetching {args.timeframe} bars {args.start} -> {args.end} (chunked by year) ...")
        try:
            df = fetch_symbol(client, symbol, args.start, args.end, args.timeframe)
        except Exception as e:
            print(f"{symbol}: FAILED - {e}")
            continue

        if df.empty:
            print(f"{symbol}: no data returned (check symbol / date range / market hours coverage)")
            continue

        raw_count = len(df)
        if not args.include_extended_hours:
            df = filter_regular_hours(df)

        if df.empty:
            print(f"{symbol}: {raw_count} raw bars but none fell in the regular session — check data")
            continue

        df.to_csv(out_path)
        first_ts = df.index.min()
        last_ts = df.index.max()
        note = "" if args.include_extended_hours else f" (filtered from {raw_count} raw bars incl. extended hours)"
        print(f"{symbol}: saved {len(df)} bars -> {out_path.name}  (coverage: {first_ts} -> {last_ts}){note}")


if __name__ == "__main__":
    main()
