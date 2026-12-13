"""A-share execution engine package."""

from .backtest import BacktestConfig, BacktestEngine, BacktestResult, TradeRecord
from .metrics import compute_metrics
from .rules import calc_order_fee, check_price_limit, round_lots

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "TradeRecord",
    "calc_order_fee",
    "check_price_limit",
    "compute_metrics",
    "round_lots",
]
