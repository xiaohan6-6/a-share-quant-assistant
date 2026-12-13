"""A-share realistic trading rules: lot sizing, price limits, and fee calculation."""

from typing import Tuple

from config import AShareCostConfig
from quant.data.universe import get_asset_meta, get_price_limit_pct, is_etf_symbol


def round_lots(shares: float, lot_size: int = 100) -> int:
    """Round share count down to valid A-share 100-share lots."""
    if shares <= 0:
        return 0
    return int(shares // lot_size) * lot_size


def calc_order_fee(
    symbol: str,
    side: str,
    trade_amount: float,
    cost_cfg: AShareCostConfig,
) -> float:
    """Compute realistic A-share commission, transfer fee, and stamp duty."""
    if trade_amount <= 0:
        return 0.0
    etf = is_etf_symbol(symbol)
    min_comm = cost_cfg.etf_min_commission if etf else cost_cfg.min_commission
    commission = max(min_comm, trade_amount * cost_cfg.commission_rate)
    transfer_fee = 0.0 if etf else trade_amount * cost_cfg.transfer_fee_rate
    stamp_duty = 0.0
    if side.upper() == "SELL" and not etf:
        stamp_duty = trade_amount * cost_cfg.stamp_duty_rate
    return round(commission + transfer_fee + stamp_duty, 4)


def check_price_limit(
    symbol: str,
    side: str,
    exec_price: float,
    prev_close: float,
    enable_price_limit: bool = True,
) -> Tuple[bool, str]:
    """Return (allowed, reason) checking A-share limit-up / limit-down opening rules."""
    if not enable_price_limit or prev_close <= 0:
        return True, ""

    meta = get_asset_meta(symbol)
    limit_pct = get_price_limit_pct(symbol, meta.name)
    up_limit = prev_close * (1.0 + limit_pct - 0.002)
    down_limit = prev_close * (1.0 - limit_pct + 0.002)

    if side.upper() == "BUY" and exec_price >= up_limit:
        return False, f"涨停拦截(开盘{exec_price:.2f}触及+{limit_pct*100:.0f}%涨停)"
    if side.upper() == "SELL" and exec_price <= down_limit:
        return False, f"跌停拦截(开盘{exec_price:.2f}触及-{limit_pct*100:.0f}%跌停)"
    return True, ""
