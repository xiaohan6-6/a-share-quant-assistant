"""Local SQLite OHLCV cache for fast offline/incremental A-share research."""

from contextlib import contextmanager
import sqlite3
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

from config import CACHE_DB_PATH


class MarketCache:
    """Stores daily OHLCV bars per (symbol, source) in SQLite."""

    def __init__(self, db_path: Path = CACHE_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_bars (
                    symbol TEXT NOT NULL,
                    source TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    amount REAL DEFAULT 0.0,
                    pct_chg REAL DEFAULT 0.0,
                    PRIMARY KEY (symbol, source, date)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_bars_sym_src ON daily_bars(symbol, source, date)"
            )

    def save(self, symbol: str, source: str, df: pd.DataFrame) -> None:
        if df.empty:
            return
        rows = []
        for idx, row in df.iterrows():
            date_str = pd.Timestamp(idx).strftime("%Y-%m-%d")
            rows.append(
                (
                    symbol,
                    source,
                    date_str,
                    float(row["open"]),
                    float(row["high"]),
                    float(row["low"]),
                    float(row["close"]),
                    float(row["volume"]),
                    float(row.get("amount", 0.0)),
                    float(row.get("pct_chg", 0.0)),
                )
            )
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO daily_bars
                (symbol, source, date, open, high, low, close, volume, amount, pct_chg)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def load(
        self,
        symbol: str,
        source: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        query = (
            "SELECT date, open, high, low, close, volume, amount, pct_chg "
            "FROM daily_bars WHERE symbol = ? AND source = ?"
        )
        params = [symbol, source]
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
        query += " ORDER BY date ASC"

        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)

        if df.empty:
            return df
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        return df

    def latest_date(self, symbol: str, source: str) -> Optional[str]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT MAX(date) FROM daily_bars WHERE symbol = ? AND source = ?",
                (symbol, source),
            )
            row = cur.fetchone()
            return row[0] if row and row[0] else None
