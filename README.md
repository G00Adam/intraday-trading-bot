# Intraday Trading Bot

An end-to-end research and paper-trading system for intraday (1-minute bar) US equity strategies, written in Python against the Alpaca API. It covers the full loop: data pipeline, strategy research, cost-aware backtesting, risk management, broker integration, and an unattended execution engine.

> **Paper trading only.** This is a research project, not financial advice. The broker wrapper hard-codes `paper=True`.

## What it does

- **Data pipeline** (`src/fetch_minute_data.py`, `src/data_utils.py`): pulls ~6 years of 1-min bars (IEX feed), filters to regular hours, and builds features (session VWAP, opening range, higher-timeframe trend, z-scores, pivots).
- **Strategy research** (`src/intraday_strategies.py`): a dozen intraday families tested (ORB, VWAP, momentum/gap, liquidity sweep, RS/RW, mean reversion, gap fill, pair reversion, volatility-regime confluence, and more).
- **Backtesting** (`src/backtest_intraday.py`): single-position engine with per-trade stop-loss, forced end-of-day flat, position sizing, and round-trip transaction costs. Results are split 80/20 in-sample / out-of-sample.
- **Batch scanner** (`src/scan_symbols.py`): runs strategies across many symbols with out-of-sample t-stats, a Bonferroni multiple-testing adjustment, and a year-by-year consistency check.
- **Risk management** (`src/risk_manager.py`): daily loss limit, consecutive-loss halt, trade-rate ceiling, catastrophic-drawdown kill switch, broker reconciliation. Covered by a 22-scenario self-test (`src/test_risk_manager.py`).
- **Execution engine** (`src/execution_engine.py`): single-shot script re-invoked every minute by a scheduler (launchd), so a crash costs one missed minute instead of a dead bot. State persists between runs; a daily summary log is auto-generated (`src/daily_summary.py`).

## Key results

- Screened a dozen intraday strategy families with an in-sample / out-of-sample split and realistic transaction costs. This filtered out several strategies that looked strong before costs (e.g. pair reversion).
- Trend-aligned **VWAP mean reversion on MSFT** was the standout candidate: positive out-of-sample at live-matching sizing (20% of equity, 1% stop, 1bp cost), with a ~72% win rate in backtests. It is currently being validated with forward paper trading.
- A batch scan across 12 symbols and two strategies gave a clear picture of where edges do and don't appear, and the multiple-testing adjustment keeps conclusions conservative.
- Methodology built into the workflow: costs modelled from the start, out-of-sample treated as a limited resource, no tuning on small live samples, and forward confirmation before any conclusion.

## Setup

```
pip install -r requirements.txt
cp .env.example .env   # then add your Alpaca PAPER keys
```

```
# download data
python3 src/fetch_minute_data.py --symbols MSFT,AAPL --start 2020-07-27 --end 2026-09-11

# scan strategies across symbols
python3 src/scan_symbols.py --symbols MSFT,AAPL,QQQ --strategies mean_reversion,orb

# one engine tick without placing orders
python3 src/execution_engine.py --dry-run
```

## Tech

Python, pandas, NumPy, alpaca-py, launchd for scheduling.
