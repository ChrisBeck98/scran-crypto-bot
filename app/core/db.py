"""
SQLite database initialisation and connection management.

The database is at data/trades.db and uses WAL (Write-Ahead Logging) mode for
better concurrent read performance and crash safety.

Rules:
  - Never create the database implicitly. Call init_db() explicitly on startup.
  - All modules receive a connection from get_connection(), never open their own.
  - Every table is created with IF NOT EXISTS — safe to call init_db() on restart.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

log = logging.getLogger(__name__)

_DB_PATH = Path("data/trades.db")
_connection: sqlite3.Connection | None = None

# --------------------------------------------------------------------------- #
# Schema DDL
# --------------------------------------------------------------------------- #

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id                              TEXT PRIMARY KEY,
    timestamp                       TEXT NOT NULL,
    engine                          TEXT NOT NULL,
    mode                            TEXT NOT NULL,
    symbol                          TEXT NOT NULL,
    asset                           TEXT NOT NULL,
    side                            TEXT NOT NULL,
    requested_size_gbp              REAL,
    executed_size_gbp               REAL,
    quantity                        REAL,
    price_gbp                       REAL,
    fee_gbp                         REAL,
    slippage_gbp                    REAL,
    status                          TEXT NOT NULL,
    reason                          TEXT,
    signal_id                       TEXT,
    exit_reason                     TEXT,
    s104_qty_before                 REAL,
    s104_cost_before                REAL,
    s104_qty_after                  REAL,
    s104_cost_after                 REAL,
    cgt_matching_rule               TEXT,
    cgt_allowable_cost_gbp          REAL,
    cgt_gain_loss_gbp               REAL
);

CREATE TABLE IF NOT EXISTS positions (
    id                              TEXT PRIMARY KEY,
    symbol                          TEXT NOT NULL,
    asset                           TEXT NOT NULL,
    quantity                        REAL,
    average_entry_gbp               REAL,
    current_price_gbp               REAL,
    unrealised_pnl_gbp              REAL,
    realised_pnl_gbp                REAL,
    stop_loss_gbp                   REAL,
    take_profit_gbp                 REAL,
    trailing_stop_arm_gbp           REAL,
    trailing_stop_gbp               REAL,
    max_hold_until                  TEXT,
    opened_at                       TEXT NOT NULL,
    closed_at                       TEXT,
    status                          TEXT NOT NULL,
    close_reason                    TEXT,
    signal_id                       TEXT
);

CREATE TABLE IF NOT EXISTS signals (
    id                              TEXT PRIMARY KEY,
    timestamp                       TEXT NOT NULL,
    source                          TEXT NOT NULL,
    symbol                          TEXT NOT NULL,
    asset                           TEXT NOT NULL,
    side                            TEXT NOT NULL,
    confidence                      REAL,
    reason                          TEXT,
    accepted                        INTEGER,
    rejection_reason                TEXT,
    raw_payload                     TEXT
);

CREATE TABLE IF NOT EXISTS risk_events (
    id                              TEXT PRIMARY KEY,
    timestamp                       TEXT NOT NULL,
    severity                        TEXT,
    rule                            TEXT,
    symbol                          TEXT,
    context_json                    TEXT,
    action                          TEXT
);

CREATE TABLE IF NOT EXISTS cgt_events (
    id                              TEXT PRIMARY KEY,
    disposal_date                   TEXT NOT NULL,
    asset                           TEXT NOT NULL,
    quantity_disposed               REAL,
    disposal_proceeds_gbp           REAL,
    allowable_cost_gbp              REAL,
    gain_loss_gbp                   REAL,
    trade_id                        TEXT,
    matching_rule                   TEXT
);
"""


def init_db(db_path: Path | None = None) -> sqlite3.Connection:
    """
    Initialise the SQLite database, create all tables, and enable WAL mode.

    Must be called explicitly on startup — never called implicitly by modules.
    Safe to call on restart; all CREATE TABLE statements use IF NOT EXISTS.

    Args:
        db_path: Override the default database path. Used in tests to create
                 in-memory or temporary databases.

    Returns:
        An open sqlite3.Connection with WAL mode enabled and row_factory set
        to sqlite3.Row for dict-style row access.
    """
    global _connection

    path = db_path or _DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    log.info(f"Initialising database at {path}")
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row

    # WAL mode: better read concurrency and crash recovery
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")  # safe with WAL

    conn.executescript(_SCHEMA)
    conn.commit()

    if db_path is None:
        _connection = conn

    log.info("Database initialised — all tables ready")
    return conn


def get_connection() -> sqlite3.Connection:
    """
    Return the active database connection.

    Raises:
        RuntimeError: If init_db() has not been called yet.
    """
    if _connection is None:
        raise RuntimeError(
            "Database not initialised. Call init_db() on startup before get_connection()."
        )
    return _connection
