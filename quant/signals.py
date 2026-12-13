"""Daily post-market signal scanner and actionable next-open trading plan."""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd

from config import DEFAULT_INITIAL_CAPITAL
from quant.data.providers import MarketDataService
from quant.data.universe import DEFAULT_ETF_POOL, DEFAULT_STOCK_POOL, get_asset_meta
from quant.engine.rules import round_lots
from quant.strategies import create_strategy


def resolve_pool(pool: str, custom_symbols: Optional[List[str]] = None) -> List[str]:
    if custom_symbols:
        return [s.strip() for s in custom_symbols if s.strip()]
    if pool == "stock":
        return [item.symbol for item in DEFAULT_STOCK_POOL]
    return [item.symbol for item in DEFAULT_ETF_POOL]


def generate_daily_signals(
    strategy_name: str = "etf_rotation",
    pool: str = "etf",
    custom_symbols: Optional[List[str]] = None,
    capital: float = DEFAULT_INITIAL_CAPITAL,
    source: str = "auto",
    refresh: bool = False,
    params: Optional[Dict[str, Any]] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan the selected A-share pool and output tomorrow's actionable trading signals."""
    end_dt = pd.Timestamp(end_date) if end_date else pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))
    start_str = (end_dt - timedelta(days=365)).strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    symbols = resolve_pool(pool, custom_symbols)
    svc = MarketDataService()
    market_data, data_sources = svc.get_universe_history(
        symbols, start_date=start_str, end_date=end_str, source=source, refresh=refresh
    )
    if not market_data:
        raise RuntimeError("未能获取到任何行情数据，请检查代码或网络连接。")

    strategy = create_strategy(strategy_name, params=params)
    output = strategy.generate(market_data)

    latest_date = output.target_weights.index[-1]
    latest_date_str = latest_date.strftime("%Y-%m-%d")

    # Compute market regime / breadth temperature across the pool
    above_count = sum(1 for d in output.diagnostics if d.get("trend_ok"))
    breadth_pct = round((above_count / max(1, len(output.diagnostics))) * 100.0, 1)
    if breadth_pct >= 65:
        market_regime = "偏强多头"
    elif breadth_pct >= 35:
        market_regime = "结构震荡"
    else:
        market_regime = "偏弱防御"

    total_target_weight = round(sum(d["target_weight"] for d in output.diagnostics) * 100.0, 1)
    cash_weight = round(max(0.0, 100.0 - total_target_weight), 1)

    signals: List[Dict[str, Any]] = []
    for diag in output.diagnostics:
        w = float(diag["target_weight"])
        close_px = float(diag["close"])
        target_amt = capital * w
        suggested_shares = round_lots(target_amt / close_px, 100) if close_px > 0 and w > 0 else 0

        if w > 0.01:
            action = "防御持有" if diag["symbol"] == "511010" else "买入/持有"
        elif diag.get("trend_ok"):
            action = "观察备选"
        else:
            action = "回避/卖出"

        # Recent 5-day and 20-day returns
        df_sym = market_data[diag["symbol"]]
        ret_5d = float(df_sym["close"].pct_change(5).iloc[-1] * 100.0) if len(df_sym) > 5 else 0.0
        ret_20d = float(df_sym["close"].pct_change(20).iloc[-1] * 100.0) if len(df_sym) > 20 else 0.0

        signals.append(
            {
                **diag,
                "action": action,
                "target_weight_pct": round(w * 100.0, 1),
                "target_amount": round(target_amt, 2),
                "suggested_shares": suggested_shares,
                "ret_5d": round(ret_5d, 2),
                "ret_20d": round(ret_20d, 2),
                "source": data_sources.get(diag["symbol"], "unknown"),
            }
        )

    latest_reason = output.reasons.get(latest_date, "")
    if not latest_reason and output.reasons:
        latest_reason = list(output.reasons.values())[-1]

    return {
        "as_of_date": latest_date_str,
        "strategy_name": strategy.name,
        "strategy_label": strategy.label,
        "capital": capital,
        "market_regime": market_regime,
        "breadth_pct": breadth_pct,
        "target_exposure_pct": total_target_weight,
        "cash_reserve_pct": cash_weight,
        "summary_reason": latest_reason or "按最新收盘数据生成次日开盘调仓计划",
        "signals": signals,
        "data_sources": data_sources,
    }
