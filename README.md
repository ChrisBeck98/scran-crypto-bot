# Crypto Trading Bot

Personal-use crypto trading bot for BTC, ETH, and SOL on Kraken using GBP.

**Current phase: Phase 1 — Paper trading with manual signals**

---

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy .env.example to .env (no API keys needed for paper trading)
copy .env.example .env

# 4. Add a test signal
# Edit data/signals/manual_signals.json — add an entry to "pending":
# {"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75, "reason": "Test"}
# Then set mock prices in your .env or the bot will need Phase 4 live data

# 5. Run
python -m app.main

# 6. Run tests
pytest tests/
```

---

## Architecture

```
Signal Source → Risk Manager → Exchange → Position Tracker → CGT Tracker
                                    ↓
                             Portfolio Manager → State Writer → bot_state.json
```

Two-process design (Phase 7+):
- **This bot**: reads signals, manages positions, logs CGT
- **Wallet scanner** (separate repo): monitors on-chain wallets, writes to `shared/scanner.db`

---

## Phase Roadmap

| Phase | Status | Description |
|-------|--------|-------------|
| 0 | ✅ Done | Foundation — clock, config, DB, logging |
| 1 | ✅ Done | Paper exchange, portfolio, CGT tracker, manual signals |
| 2 | 🔜 Next | Full risk manager (kill switch, daily limits, exposure caps) |
| 3 | 📋 Planned | CoreCryptoEngine + TechnicalSignalSource (EMA/RSI) |
| 4 | 📋 Planned | Live market data via CCXT (read-only) |
| 5 | 📋 Planned | Discord notifications + React dashboard |
| 6 | 📋 Planned | Live Kraken trading via CCXT |
| 7 | 📋 Planned | On-chain signal source (wallet scanner integration) |
| 8 | 📋 Planned | Backtesting engine |
| 9 | 📋 Planned | Optional Claude AI review layer |

---

## Signal Sources

### Manual (Phase 1)
Edit `data/signals/manual_signals.json`:
```json
{
  "pending": [
    {
      "symbol": "BTC/GBP",
      "side": "buy",
      "confidence": 0.75,
      "reason": "Manual test"
    }
  ],
  "processed": []
}
```
Signals in `pending` are consumed on the next loop and moved to `processed`.

### Technical (Phase 3)
Set `SIGNAL_SOURCE=technical` in `.env`. Generates buy/sell signals from:
- **Buy**: EMA 12 crosses above EMA 26 AND RSI(14) < 35 (both required)
- **Sell**: EMA 12 crosses below EMA 26 OR RSI(14) > 65 (either sufficient)

### On-chain (Phase 7)
Set `SIGNAL_SOURCE=onchain`. Reads from `shared/scanner.db` written by the
wallet scanner process.

---

## Configuration

All config is in `.env`. Key settings:

| Setting | Default | Description |
|---------|---------|-------------|
| `BOT_MODE` | `paper` | `paper` or `live` |
| `PAPER_STARTING_BALANCE_GBP` | `500` | Starting balance for paper trading |
| `CORE_ALLOCATION_PCT` | `0.70` | Fraction of balance for core engine |
| `CORE_MAX_TRADE_GBP` | `50` | Max size per trade |
| `EXIT_STOP_LOSS_PCT` | `0.04` | Stop loss (4% below entry) |
| `EXIT_TAKE_PROFIT_PCT` | `0.08` | Take profit (8% above entry) |
| `EXIT_TRAILING_STOP_PCT` | `0.03` | Trailing stop distance |
| `EXIT_MAX_HOLD_HOURS` | `72` | Force-exit after 72 hours |
| `KILL_SWITCH` | `false` | Set to `true` to halt all trading |
| `SIGNAL_SOURCE` | `manual` | `manual`, `technical`, or `onchain` |

---

## Data Files

| File | Description |
|------|-------------|
| `data/trades.db` | SQLite — all trades, positions, CGT events |
| `data/bot_state.json` | Current bot state (written every loop) |
| `data/trade_log.jsonl` | Append-only trade event log |
| `data/cgt_events.jsonl` | Append-only CGT disposal log |
| `data/signals/manual_signals.json` | Manual signal input |
| `shared/scanner.db` | Shared with wallet scanner (Phase 7) |

---

## CGT (UK Tax)

All trades are logged with UK HMRC-compliant data from day one.

Matching rules applied in order:
1. **Same-day rule** (Phase 2): buy and sell same day → matched against same-day acquisition
2. **30-day rule** (Phase 2): sell then repurchase within 30 days → Bed & Breakfast matching
3. **Section 104 pool**: remaining acquisitions pooled at average cost

The `cgt_events` table and `data/cgt_events.jsonl` contain every disposal event
with allowable cost, proceeds, gain/loss, and the matching rule applied.

---

## Project Structure

```
crypto-bot/
├── app/
│   ├── config.py              # All settings from .env
│   ├── main.py                # Entry point
│   ├── logging_config.py      # Coloured console + rotating file log
│   ├── core/
│   │   ├── bot_runner.py      # Main async loop
│   │   ├── clock.py           # RealClock + SimulationClock
│   │   ├── db.py              # SQLite init (WAL mode)
│   │   ├── models.py          # All shared Pydantic models
│   │   ├── state_manager.py   # bot_state.json read/write
│   │   └── event_bus.py       # In-process pub/sub
│   ├── exchanges/
│   │   ├── paper_exchange.py  # ✅ Full paper trading simulation
│   │   └── ccxt_exchange.py   # Phase 6 stub
│   ├── portfolio/
│   │   ├── portfolio_manager.py  # Balance + allocation
│   │   ├── position_tracker.py   # Open/close positions
│   │   ├── pnl_calculator.py     # Unrealised + realised P&L
│   │   └── cgt_tracker.py        # UK Section 104 CGT
│   ├── signals/
│   │   ├── manual_signal_source.py    # ✅ JSON file signals
│   │   ├── technical_signal_source.py # Phase 3 stub
│   │   └── onchain_signal_source.py   # Phase 7 stub
│   ├── risk/
│   │   ├── risk_manager.py    # Phase 1 stub (approves all)
│   │   └── position_sizer.py  # Confidence-scaled sizing
│   └── ...
├── data/
│   ├── signals/manual_signals.json
│   ├── bot_state.json
│   └── trade_log.jsonl
├── tests/                     # Full pytest suite
└── shared/                    # scanner.db lives here (Phase 7)
```

---

## Safety

- **No live trading in Phase 1** — paper mode only, no Kraken API calls
- **Kill switch**: set `KILL_SWITCH=true` in `.env` to halt immediately
- **Live trading guard**: `LIVE_TRADING_ENABLED` must be `true` AND `BOT_MODE=live` before any real orders
- **No leverage, no futures, no margin** — spot only
- **No automatic withdrawals** — ever
