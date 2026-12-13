"""SQLite-backed Paper Trading (模拟盘) ledger for live A-share signal tracking."""

from contextlib import contextmanager
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import AShareCostConfig, DEFAULT_INITIAL_CAPITAL, PAPER_DB_PATH
from quant.data.universe import get_asset_meta, normalize_symbol
from quant.engine.rules import calc_order_fee, round_lots


class PaperTradingAccount:
    """Tracks virtual cash, positions, and historical simulated orders in SQLite."""

    def __init__(
        self,
        db_path: Path = PAPER_DB_PATH,
        initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cost_cfg = AShareCostConfig()
        self._init_db(initial_capital)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self, initial_capital: float) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS account_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_capital REAL NOT NULL,
                    cash REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    avg_cost REAL NOT NULL,
                    last_price REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    name TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    price REAL NOT NULL,
                    amount REAL NOT NULL,
                    fee REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    note TEXT DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    symbol TEXT PRIMARY KEY,
                    added_at TEXT NOT NULL
                )
                """
            )
            cur = conn.execute("SELECT COUNT(*) FROM account_meta")
            if cur.fetchone()[0] == 0:
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn.execute(
                    "INSERT INTO account_meta (id, initial_capital, cash, updated_at) VALUES (1, ?, ?, ?)",
                    (float(initial_capital), float(initial_capital), now),
                )

    def get_watchlist(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT symbol FROM watchlist ORDER BY added_at ASC").fetchall()
        return [str(r["symbol"]) for r in rows]

    def set_watchlist(self, symbols: List[str]) -> List[str]:
        cleaned = []
        seen = set()
        for s in symbols:
            code = normalize_symbol(s)
            if code and code not in seen:
                seen.add(code)
                cleaned.append(code)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute("DELETE FROM watchlist")
            conn.executemany(
                "INSERT INTO watchlist (symbol, added_at) VALUES (?, ?)",
                [(c, now) for c in cleaned],
            )
        return cleaned

    def set_cash(self, cash: float) -> Dict[str, Any]:
        if cash < 0:
            raise ValueError("可用现金不能为负数")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                "UPDATE account_meta SET cash = ?, updated_at = ? WHERE id = 1",
                (float(cash), now),
            )
        return self.get_summary()

    def upsert_position(self, symbol: str, shares: int, avg_cost: float, last_price: Optional[float] = None) -> Dict[str, Any]:
        code = normalize_symbol(symbol)
        if shares < 0:
            raise ValueError("持股数量不能为负")
        if shares == 0:
            return self.delete_position(code)
        if avg_cost <= 0:
            raise ValueError("持仓成本价必须大于 0")
        meta = get_asset_meta(code)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        px = float(last_price) if (last_price and last_price > 0) else float(avg_cost)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO positions (symbol, name, shares, avg_cost, last_price, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    shares = excluded.shares,
                    avg_cost = excluded.avg_cost,
                    last_price = excluded.last_price,
                    updated_at = excluded.updated_at
                """,
                (code, meta.name, int(shares), float(avg_cost), px, now),
            )
        return self.get_summary()

    def delete_position(self, symbol: str) -> Dict[str, Any]:
        code = normalize_symbol(symbol)
        with self._connect() as conn:
            conn.execute("DELETE FROM positions WHERE symbol = ?", (code,))
        return self.get_summary()

    def reset(self, initial_capital: float = DEFAULT_INITIAL_CAPITAL) -> Dict[str, Any]:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute("DELETE FROM positions")
            conn.execute("DELETE FROM orders")
            conn.execute(
                "UPDATE account_meta SET initial_capital = ?, cash = ?, updated_at = ? WHERE id = 1",
                (float(initial_capital), float(initial_capital), now),
            )
        return self.get_summary()

    def place_order(
        self,
        symbol: str,
        side: str,
        shares: int,
        price: float,
        note: str = "",
    ) -> Dict[str, Any]:
        code = normalize_symbol(symbol)
        side_u = side.upper()
        if side_u not in ("BUY", "SELL"):
            raise ValueError("side 必须为 BUY 或 SELL")
        if price <= 0:
            raise ValueError("成交价格必须大于 0")
        lot_shares = round_lots(shares, 100)
        if lot_shares <= 0:
            raise ValueError("A 股委托数量需为 100 股的整数倍且至少 100 股")

        meta = get_asset_meta(code)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._connect() as conn:
            acct = conn.execute("SELECT cash FROM account_meta WHERE id = 1").fetchone()
            cash = float(acct["cash"])
            pos = conn.execute("SELECT * FROM positions WHERE symbol = ?", (code,)).fetchone()

            amount = lot_shares * float(price)
            fee = calc_order_fee(code, side_u, amount, self.cost_cfg)
            realized_pnl = 0.0

            if side_u == "BUY":
                total_cost = amount + fee
                if total_cost > cash + 1e-6:
                    raise ValueError(f"可用现金不足（需 ¥{total_cost:,.2f}，当前 ¥{cash:,.2f}）")
                new_cash = cash - total_cost
                if pos is None:
                    avg_cost = total_cost / lot_shares
                    conn.execute(
                        "INSERT INTO positions (symbol, name, shares, avg_cost, last_price, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (code, meta.name, lot_shares, avg_cost, float(price), now),
                    )
                else:
                    old_shares = int(pos["shares"])
                    old_cost = float(pos["avg_cost"])
                    new_shares = old_shares + lot_shares
                    avg_cost = (old_shares * old_cost + total_cost) / new_shares
                    conn.execute(
                        "UPDATE positions SET shares = ?, avg_cost = ?, last_price = ?, updated_at = ? "
                        "WHERE symbol = ?",
                        (new_shares, avg_cost, float(price), now, code),
                    )
            else:
                if pos is None or int(pos["shares"]) < lot_shares:
                    avail = int(pos["shares"]) if pos else 0
                    raise ValueError(f"持仓不足（欲卖 {lot_shares} 股，当前仅持 {avail} 股）")
                old_shares = int(pos["shares"])
                avg_cost = float(pos["avg_cost"])
                proceeds = amount - fee
                realized_pnl = (float(price) - avg_cost) * lot_shares - fee
                new_cash = cash + proceeds
                rem_shares = old_shares - lot_shares
                if rem_shares <= 0:
                    conn.execute("DELETE FROM positions WHERE symbol = ?", (code,))
                else:
                    conn.execute(
                        "UPDATE positions SET shares = ?, last_price = ?, updated_at = ? WHERE symbol = ?",
                        (rem_shares, float(price), now, code),
                    )

            conn.execute(
                "UPDATE account_meta SET cash = ?, updated_at = ? WHERE id = 1",
                (new_cash, now),
            )
            conn.execute(
                """
                INSERT INTO orders (created_at, symbol, name, side, shares, price, amount, fee, realized_pnl, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, code, meta.name, side_u, lot_shares, float(price), amount, fee, realized_pnl, note),
            )

        return self.get_summary()

    def apply_target_signals(self, signals: List[Dict[str, Any]], note: str = "按每日信号一键调仓") -> Dict[str, Any]:
        """Rebalance the paper account toward a scanned signal list."""
        summary = self.get_summary()
        total_equity = summary["total_equity"]
        price_map = {s["symbol"]: float(s["close"]) for s in signals if float(s.get("close", 0)) > 0}
        target_map = {s["symbol"]: float(s.get("target_weight", 0.0)) for s in signals}

        # Update latest prices first
        self.mark_to_market(price_map)

        # Sells first
        cur_positions = {p["symbol"]: p for p in self.get_summary()["positions"]}
        for sym, pos in cur_positions.items():
            px = price_map.get(sym, pos["last_price"])
            if px <= 0:
                continue
            target_w = target_map.get(sym, 0.0)
            target_val = total_equity * target_w
            cur_val = pos["shares"] * px
            if target_w <= 0.005:
                self.place_order(sym, "SELL", pos["shares"], px, note=note)
            elif cur_val - target_val > total_equity * 0.04:
                sell_shares = round_lots((cur_val - target_val) / px, 100)
                if sell_shares > 0:
                    self.place_order(sym, "SELL", min(sell_shares, pos["shares"]), px, note=note)

        # Buys second
        latest_summary = self.get_summary()
        cur_positions = {p["symbol"]: p for p in latest_summary["positions"]}
        for sym, target_w in target_map.items():
            if target_w <= 0.01 or sym not in price_map:
                continue
            px = price_map[sym]
            cur_shares = cur_positions.get(sym, {}).get("shares", 0)
            desired_val = total_equity * target_w - cur_shares * px
            if desired_val <= total_equity * 0.04:
                continue
            avail_cash = self.get_summary()["cash"] * 0.995
            buy_budget = min(desired_val, avail_cash)
            buy_shares = round_lots(buy_budget / px, 100)
            if buy_shares >= 100:
                try:
                    self.place_order(sym, "BUY", buy_shares, px, note=note)
                except ValueError:
                    pass

        return self.get_summary()

    def mark_to_market(self, prices: Dict[str, float]) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            for sym, px in prices.items():
                if px > 0:
                    conn.execute(
                        "UPDATE positions SET last_price = ?, updated_at = ? WHERE symbol = ?",
                        (float(px), now, normalize_symbol(sym)),
                    )

    def get_summary(self) -> Dict[str, Any]:
        with self._connect() as conn:
            acct = conn.execute("SELECT * FROM account_meta WHERE id = 1").fetchone()
            pos_rows = conn.execute("SELECT * FROM positions ORDER BY shares * last_price DESC").fetchall()
            ord_rows = conn.execute("SELECT * FROM orders ORDER BY id DESC LIMIT 60").fetchall()

        initial_capital = float(acct["initial_capital"])
        cash = float(acct["cash"])

        positions = []
        market_value = 0.0
        for row in pos_rows:
            shares = int(row["shares"])
            avg_cost = float(row["avg_cost"])
            last_px = float(row["last_price"])
            mv = shares * last_px
            pnl = (last_px - avg_cost) * shares
            pnl_pct = ((last_px / avg_cost) - 1.0) * 100.0 if avg_cost > 0 else 0.0
            market_value += mv
            positions.append(
                {
                    "symbol": row["symbol"],
                    "name": row["name"],
                    "shares": shares,
                    "avg_cost": round(avg_cost, 3),
                    "last_price": round(last_px, 3),
                    "market_value": round(mv, 2),
                    "unrealized_pnl": round(pnl, 2),
                    "unrealized_pnl_pct": round(pnl_pct, 2),
                }
            )

        total_equity = cash + market_value
        total_return_pct = ((total_equity / initial_capital) - 1.0) * 100.0 if initial_capital > 0 else 0.0
        orders = [dict(r) for r in ord_rows]

        return {
            "initial_capital": round(initial_capital, 2),
            "cash": round(cash, 2),
            "market_value": round(market_value, 2),
            "total_equity": round(total_equity, 2),
            "total_return_pct": round(total_return_pct, 2),
            "exposure_pct": round((market_value / total_equity) * 100.0, 1) if total_equity > 0 else 0.0,
            "updated_at": acct["updated_at"],
            "positions": positions,
            "orders": orders,
        }
