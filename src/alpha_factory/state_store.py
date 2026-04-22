from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RunSummary:
    run_id: int
    status: str
    factors_total: int
    factor_candidates: int
    strategies_total: int
    strategies_passed: int
    error: str | None = None


def _connect(db_path: str) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                trigger_type TEXT NOT NULL,
                status TEXT NOT NULL,
                factors_total INTEGER DEFAULT 0,
                factor_candidates INTEGER DEFAULT 0,
                strategies_total INTEGER DEFAULT 0,
                strategies_passed INTEGER DEFAULT 0,
                error_message TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS strategy_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                factor TEXT NOT NULL,
                style TEXT NOT NULL,
                total_return REAL,
                sharpe REAL,
                max_drawdown REAL,
                trades INTEGER,
                turnover REAL,
                pass_gate INTEGER NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(id)
            )
            """
        )
        conn.commit()


def start_run(db_path: str, trigger_type: str) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO runs (started_at, trigger_type, status)
            VALUES (?, ?, ?)
            """,
            (utc_now_iso(), trigger_type, "running"),
        )
        conn.commit()
        return int(cur.lastrowid)


def finish_run(db_path: str, summary: RunSummary) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE runs
            SET
                finished_at = ?,
                status = ?,
                factors_total = ?,
                factor_candidates = ?,
                strategies_total = ?,
                strategies_passed = ?,
                error_message = ?
            WHERE id = ?
            """,
            (
                utc_now_iso(),
                summary.status,
                summary.factors_total,
                summary.factor_candidates,
                summary.strategies_total,
                summary.strategies_passed,
                summary.error,
                summary.run_id,
            ),
        )
        conn.commit()


def insert_strategy_results(db_path: str, run_id: int, results: pd.DataFrame) -> None:
    if results.empty:
        return
    now = utc_now_iso()
    rows = [
        (
            run_id,
            str(r["name"]),
            str(r["factor"]),
            str(r["style"]),
            float(r["total_return"]),
            float(r["sharpe"]),
            float(r["max_drawdown"]),
            int(r["trades"]),
            float(r["turnover"]),
            int(bool(r["pass_gate"])),
            str(r["reason"]),
            now,
        )
        for _, r in results.iterrows()
    ]

    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO strategy_results (
                run_id, name, factor, style, total_return, sharpe, max_drawdown,
                trades, turnover, pass_gate, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

