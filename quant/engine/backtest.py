"""Event-driven portfolio backtest engine tailored for China A-share rules.

Key anti-bias guarantees:
1. Signals generated at Close of Day T are executed at Open of Day T+1.
2. T+1 rule enforced: shares bought on Day T cannot be sold until Day T+1.
3. Price-limit checks enforced on T+1 open (limit-up blocks buy; limit-down blocks sell).
4. 100-share lot rounding, commission (with min fee), stamp duty (sell stocks only), slippage.
5. Optional ATR trailing stop & hard stop-loss risk overlay.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import AShareCostConfig, DEFAULT_INITIAL_CAPITAL
from quant.data.universe import get_asset_meta, is_etf_symbol
from quant.indicators import atr

from .metrics import compute_metrics
from .rules import calc_order_fee, check_price_limit, round_lots


@dataclass
class BacktestConfig:
    initial_capital: float = DEFAULT_INITIAL_CAPITAL
    cost: AShareCostConfig = field(default_factory=AShareCostConfig)
    enable_stop_loss: bool = True
    atr_stop_mult: float = 2.8
    hard_stop_loss_pct: float = 0.08
    min_rebalance_diff: float = 0.04  # Ignore tiny weight drifts < 4% to reduce churn


@dataclass
class TradeRecord:
    date: str
    symbol: str
    name: str
    side: str
    shares: int
    price: float
    amount: float
    fee: float
    realized_pnl: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "date": self.date,
            "symbol": self.symbol,
            "name": self.name,
            "side": self.side,
            "shares": self.shares,
            "price": round(self.price, 3),
            "amount": round(self.amount, 2),
            "fee": round(self.fee, 2),
            "realized_pnl": round(self.realized_pnl, 2),
            "reason": self.reason,
        }


@dataclass
class PositionState:
    symbol: str
    shares: int = 0
    avg_cost: float = 0.0
    bought_today: int = 0
    highest_close: float = 0.0
    entry_date: str = ""

    @property
    def sellable_shares(self) -> int:
        return max(0, self.shares - self.bought_today)


@dataclass
class BacktestResult:
    strategy_name: str
    strategy_label: str
    metrics: Dict[str, Any]
    equity_curve: pd.Series
    benchmark_curve: pd.Series
    drawdown_curve: pd.Series
    exposure_curve: pd.Series
    trades: List[TradeRecord]
    blocked_orders: List[Dict[str, Any]]
    data_sources: Dict[str, str]
    latest_weights: Dict[str, float]

    def to_api_dict(self) -> Dict[str, Any]:
        dates = [d.strftime("%Y-%m-%d") for d in self.equity_curve.index]
        bm_aligned = self.benchmark_curve.reindex(self.equity_curve.index).ffill().bfill()
        return {
            "strategy_name": self.strategy_name,
            "strategy_label": self.strategy_label,
            "metrics": self.metrics,
            "dates": dates,
            "equity": [round(float(v), 2) for v in self.equity_curve.values],
            "benchmark": [round(float(v), 2) for v in bm_aligned.values],
            "drawdown": [round(float(v) * 100.0, 2) for v in self.drawdown_curve.values],
            "exposure": [round(float(v) * 100.0, 1) for v in self.exposure_curve.values],
            "trades": [t.to_dict() for t in self.trades[-120:]],
            "total_trades_count": len(self.trades),
            "blocked_orders": self.blocked_orders[-40:],
            "data_sources": self.data_sources,
            "latest_weights": {k: round(v, 4) for k, v in self.latest_weights.items()},
        }


class BacktestEngine:
    """Executes strategy-generated daily target weights under realistic A-share rules."""

    def __init__(self, config: Optional[BacktestConfig] = None) -> None:
        self.cfg = config or BacktestConfig()

    def run(
        self,
        market_data: Dict[str, pd.DataFrame],
        target_weights_df: pd.DataFrame,
        strategy_name: str,
        strategy_label: str,
        benchmark_symbol: Optional[str] = None,
        data_sources: Optional[Dict[str, str]] = None,
        signal_reasons: Optional[Dict[pd.Timestamp, str]] = None,
    ) -> BacktestResult:
        if not market_data or target_weights_df.empty:
            raise ValueError("market_data 和 target_weights_df 不能为空")

        # Build unified trading calendar from intersection/union of available dates
        all_dates = sorted(target_weights_df.index.unique())
        dates = pd.DatetimeIndex(all_dates)

        # Precompute ATR and previous close per symbol
        aligned: Dict[str, pd.DataFrame] = {}
        for sym, df in market_data.items():
            sub = df.reindex(dates).copy()
            sub["prev_close"] = sub["close"].shift(1)
            sub["atr14"] = atr(df, 14).reindex(dates)
            aligned[sym] = sub

        # Benchmark curve normalized to initial capital
        bm_sym = benchmark_symbol if benchmark_symbol in aligned else next(iter(aligned.keys()))
        bm_close = aligned[bm_sym]["close"].ffill().bfill()
        benchmark_curve = (bm_close / bm_close.iloc[0]) * self.cfg.initial_capital

        cash = float(self.cfg.initial_capital)
        positions: Dict[str, PositionState] = {}
        trades: List[TradeRecord] = []
        blocked_orders: List[Dict[str, Any]] = []

        equity_vals: List[float] = []
        exposure_vals: List[float] = []

        # Pending orders generated at T close to execute at T+1 open
        pending_targets: Optional[Dict[str, float]] = None
        pending_reason: str = "策略调仓"
        pending_stop_exits: Dict[str, str] = {}

        for i, dt in enumerate(dates):
            dt_str = dt.strftime("%Y-%m-%d")

            # New trading day: reset T+1 bought_today lock
            for pos in positions.values():
                pos.bought_today = 0

            # 1. Execute pending orders at today's OPEN
            if pending_targets is not None or pending_stop_exits:
                # Compute portfolio value at today's open for target weight sizing
                open_equity = cash
                for sym, pos in positions.items():
                    if pos.shares > 0:
                        px = self._safe_price(aligned[sym], dt, "open", fallback_col="prev_close")
                        open_equity += pos.shares * px

                desired_weights: Dict[str, float] = {}
                if pending_targets is not None:
                    desired_weights = dict(pending_targets)
                else:
                    # Keep existing weights except stop-exited symbols
                    for sym, pos in positions.items():
                        if pos.shares > 0 and open_equity > 0:
                            px = self._safe_price(aligned[sym], dt, "open", fallback_col="prev_close")
                            desired_weights[sym] = (pos.shares * px) / open_equity

                for stop_sym in pending_stop_exits:
                    desired_weights[stop_sym] = 0.0

                # Normalize if sum > 1.0
                total_w = sum(max(0.0, w) for w in desired_weights.values())
                if total_w > 1.0:
                    desired_weights = {k: max(0.0, v) / total_w for k, v in desired_weights.items()}

                # Phase A: Execute SELLS first to free cash
                for sym in list(positions.keys()):
                    pos = positions[sym]
                    if pos.shares <= 0:
                        continue
                    row = aligned[sym].loc[dt]
                    open_px = row["open"]
                    prev_close = row["prev_close"]
                    if pd.isna(open_px) or open_px <= 0:
                        continue

                    target_w = desired_weights.get(sym, 0.0)
                    cur_val = pos.shares * float(open_px)
                    cur_w = cur_val / open_equity if open_equity > 0 else 0.0

                    is_stop = sym in pending_stop_exits
                    if not is_stop and target_w > 0 and (cur_w - target_w) < self.cfg.min_rebalance_diff:
                        continue
                    if target_w >= cur_w and not is_stop:
                        continue

                    target_val = open_equity * target_w
                    sell_val = max(0.0, cur_val - target_val)
                    raw_shares = pos.shares if target_w <= 1e-6 else round_lots(sell_val / float(open_px), self.cfg.cost.lot_size)
                    sell_shares = min(raw_shares, pos.sellable_shares if self.cfg.cost.enable_t_plus_1 else pos.shares)

                    if sell_shares <= 0:
                        if raw_shares > 0 and pos.sellable_shares == 0:
                            blocked_orders.append(
                                {"date": dt_str, "symbol": sym, "side": "SELL", "reason": "T+1锁仓限制"}
                            )
                        continue

                    allowed, block_reason = check_price_limit(
                        sym, "SELL", float(open_px), float(prev_close) if not pd.isna(prev_close) else 0.0,
                        self.cfg.cost.enable_price_limit,
                    )
                    if not allowed:
                        blocked_orders.append(
                            {"date": dt_str, "symbol": sym, "side": "SELL", "reason": block_reason}
                        )
                        continue

                    exec_px = float(open_px) * (1.0 - self.cfg.cost.slippage_rate)
                    proceeds = sell_shares * exec_px
                    fee = calc_order_fee(sym, "SELL", proceeds, self.cfg.cost)
                    realized_pnl = (exec_px - pos.avg_cost) * sell_shares - fee

                    cash += proceeds - fee
                    pos.shares -= sell_shares
                    if pos.shares <= 0:
                        del positions[sym]

                    reason = pending_stop_exits.get(sym, pending_reason)
                    meta = get_asset_meta(sym)
                    trades.append(
                        TradeRecord(
                            date=dt_str,
                            symbol=sym,
                            name=meta.name,
                            side="SELL",
                            shares=sell_shares,
                            price=exec_px,
                            amount=proceeds,
                            fee=fee,
                            realized_pnl=realized_pnl,
                            reason=reason,
                        )
                    )

                # Phase B: Execute BUYS with available cash
                for sym, target_w in desired_weights.items():
                    if target_w <= 0.005 or sym not in aligned:
                        continue
                    row = aligned[sym].loc[dt]
                    open_px = row["open"]
                    prev_close = row["prev_close"]
                    if pd.isna(open_px) or open_px <= 0:
                        continue

                    pos = positions.get(sym)
                    cur_shares = pos.shares if pos else 0
                    cur_w = (cur_shares * float(open_px)) / open_equity if open_equity > 0 else 0.0
                    if (target_w - cur_w) < self.cfg.min_rebalance_diff and cur_shares > 0:
                        continue
                    if target_w <= cur_w:
                        continue

                    allowed, block_reason = check_price_limit(
                        sym, "BUY", float(open_px), float(prev_close) if not pd.isna(prev_close) else 0.0,
                        self.cfg.cost.enable_price_limit,
                    )
                    if not allowed:
                        blocked_orders.append(
                            {"date": dt_str, "symbol": sym, "side": "BUY", "reason": block_reason}
                        )
                        continue

                    exec_px = float(open_px) * (1.0 + self.cfg.cost.slippage_rate)
                    desired_add_val = max(0.0, open_equity * target_w - cur_shares * float(open_px))
                    max_affordable = max(0.0, cash * 0.998)
                    buy_budget = min(desired_add_val, max_affordable)
                    buy_shares = round_lots(buy_budget / exec_px, self.cfg.cost.lot_size)
                    if buy_shares <= 0:
                        continue

                    # Ensure cash covers cost + fee
                    while buy_shares >= self.cfg.cost.lot_size:
                        amt = buy_shares * exec_px
                        fee = calc_order_fee(sym, "BUY", amt, self.cfg.cost)
                        if amt + fee <= cash:
                            break
                        buy_shares -= self.cfg.cost.lot_size
                    if buy_shares <= 0:
                        continue

                    amt = buy_shares * exec_px
                    fee = calc_order_fee(sym, "BUY", amt, self.cfg.cost)
                    cash -= amt + fee

                    if pos is None:
                        positions[sym] = PositionState(
                            symbol=sym,
                            shares=buy_shares,
                            avg_cost=(amt + fee) / buy_shares,
                            bought_today=buy_shares,
                            highest_close=float(open_px),
                            entry_date=dt_str,
                        )
                    else:
                        total_cost = pos.avg_cost * pos.shares + amt + fee
                        pos.shares += buy_shares
                        pos.avg_cost = total_cost / pos.shares
                        pos.bought_today += buy_shares

                    meta = get_asset_meta(sym)
                    trades.append(
                        TradeRecord(
                            date=dt_str,
                            symbol=sym,
                            name=meta.name,
                            side="BUY",
                            shares=buy_shares,
                            price=exec_px,
                            amount=amt,
                            fee=fee,
                            realized_pnl=0.0,
                            reason=pending_reason,
                        )
                    )

                pending_targets = None
                pending_stop_exits = {}

            # 2. End-of-day mark-to-market & stop-loss risk checks (for T+1 execution)
            market_val = 0.0
            next_stop_exits: Dict[str, str] = {}
            for sym, pos in positions.items():
                row = aligned[sym].loc[dt]
                close_px = self._safe_price(aligned[sym], dt, "close", fallback_col="prev_close")
                market_val += pos.shares * close_px
                pos.highest_close = max(pos.highest_close, close_px)

                # Apply stop-loss overlay on non-bond positions if enabled
                if self.cfg.enable_stop_loss and sym != "511010":
                    atr_val = row["atr14"]
                    hard_floor = pos.avg_cost * (1.0 - self.cfg.hard_stop_loss_pct)
                    atr_floor = (
                        pos.highest_close - self.cfg.atr_stop_mult * float(atr_val)
                        if not pd.isna(atr_val) and atr_val > 0
                        else 0.0
                    )
                    if close_px < hard_floor:
                        next_stop_exits[sym] = f"硬止损触发(跌破-{self.cfg.hard_stop_loss_pct*100:.0f}%)"
                    elif atr_floor > 0 and close_px < atr_floor and close_px < pos.highest_close * 0.96:
                        next_stop_exits[sym] = f"ATR移动止损(跌破{atr_floor:.2f})"

            total_equity = cash + market_val
            equity_vals.append(total_equity)
            exposure_vals.append(market_val / total_equity if total_equity > 0 else 0.0)

            # 3. Record strategy target weights at Day T close for Day T+1 open execution
            row_w = target_weights_df.loc[dt]
            today_targets = {
                sym: float(val) for sym, val in row_w.items() if not pd.isna(val) and float(val) > 0.0
            }
            if i == 0:
                pending_targets = today_targets
                pending_reason = (signal_reasons or {}).get(dt, "建仓信号")
            else:
                prev_row = target_weights_df.iloc[i - 1]
                prev_targets = {
                    sym: float(val) for sym, val in prev_row.items() if not pd.isna(val) and float(val) > 0.0
                }
                if self._weights_changed(prev_targets, today_targets, threshold=0.02):
                    pending_targets = today_targets
                    pending_reason = (signal_reasons or {}).get(dt, "策略调仓")

            if next_stop_exits:
                pending_stop_exits = next_stop_exits

        equity_curve = pd.Series(equity_vals, index=dates, name="equity")
        exposure_curve = pd.Series(exposure_vals, index=dates, name="exposure")
        drawdown_curve = equity_curve / equity_curve.cummax() - 1.0

        metrics = compute_metrics(equity_curve, benchmark_curve, trades)
        latest_row = target_weights_df.iloc[-1]
        latest_weights = {
            sym: float(val) for sym, val in latest_row.items() if not pd.isna(val) and float(val) > 0.0
        }

        return BacktestResult(
            strategy_name=strategy_name,
            strategy_label=strategy_label,
            metrics=metrics,
            equity_curve=equity_curve,
            benchmark_curve=benchmark_curve,
            drawdown_curve=drawdown_curve,
            exposure_curve=exposure_curve,
            trades=trades,
            blocked_orders=blocked_orders,
            data_sources=data_sources or {},
            latest_weights=latest_weights,
        )

    @staticmethod
    def _safe_price(df: pd.DataFrame, dt: pd.Timestamp, col: str, fallback_col: str) -> float:
        val = df.at[dt, col]
        if not pd.isna(val) and val > 0:
            return float(val)
        fb = df.at[dt, fallback_col]
        if not pd.isna(fb) and fb > 0:
            return float(fb)
        valid = df.loc[:dt, "close"].dropna()
        return float(valid.iloc[-1]) if not valid.empty else 0.0

    @staticmethod
    def _weights_changed(w1: Dict[str, float], w2: Dict[str, float], threshold: float = 0.02) -> bool:
        keys = set(w1.keys()) | set(w2.keys())
        return any(abs(w1.get(k, 0.0) - w2.get(k, 0.0)) >= threshold for k in keys)
