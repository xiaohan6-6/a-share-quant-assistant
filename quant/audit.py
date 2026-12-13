"""Walk-forward out-of-sample and parameter-stability overfitting audit module."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from quant.data.providers import MarketDataService
from quant.engine.backtest import BacktestConfig, BacktestEngine
from quant.signals import resolve_pool
from quant.strategies import create_strategy


def run_overfitting_audit(
    strategy_name: str = "trend_following",
    pool: str = "stock",
    symbols: Optional[List[str]] = None,
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    source: str = "auto",
) -> Dict[str, Any]:
    """Audit a strategy across calendar years and perturbed parameters to gauge overfitting risk."""
    target_syms = resolve_pool(pool, symbols)
    svc = MarketDataService()
    data, sources = svc.get_universe_history(
        target_syms, start_date=start_date, end_date=end_date, source=source
    )
    if not data:
        raise RuntimeError("未能获取到审计所需的历史行情数据")

    bm_sym = "510300" if "510300" in data else target_syms[0]
    base_strat = create_strategy(strategy_name)
    base_out = base_strat.generate(data)
    engine = BacktestEngine(BacktestConfig(initial_capital=100_000.0, enable_stop_loss=True))
    full_res = engine.run(
        data,
        base_out.target_weights,
        strategy_name=base_strat.name,
        strategy_label=base_strat.label,
        benchmark_symbol=bm_sym,
        data_sources=sources,
        signal_reasons=base_out.reasons,
    )

    # 1) Year-by-year out-of-sample breakdown
    all_dates = base_out.target_weights.index
    years = sorted({d.year for d in all_dates})
    yearly_rows: List[Dict[str, Any]] = []
    for yr in years:
        sub_dates = all_dates[all_dates.year == yr]
        if len(sub_dates) < 35:
            continue
        sub_data = {s: df.loc[df.index.year == yr] for s, df in data.items() if not df.loc[df.index.year == yr].empty}
        if not sub_data:
            continue
        sub_w = base_out.target_weights.loc[sub_dates]
        bm_yr = bm_sym if bm_sym in sub_data else next(iter(sub_data.keys()))
        r_yr = engine.run(sub_data, sub_w, base_strat.name, base_strat.label, benchmark_symbol=bm_yr)
        yearly_rows.append(
            {
                "year": yr,
                "days": len(sub_dates),
                "strategy_return": r_yr.metrics["total_return"],
                "benchmark_return": r_yr.metrics["benchmark_return"],
                "max_drawdown": r_yr.metrics["max_drawdown"],
                "sharpe": r_yr.metrics["sharpe_ratio"],
                "trades": r_yr.metrics["trade_count"],
            }
        )

    # 2) Parameter perturbation stability sweep
    if strategy_name == "trend_following":
        param_key, grid = "trend_ma", [15, 18, 20, 22, 25]
    elif strategy_name == "etf_rotation":
        param_key, grid = "lookback", [15, 20, 25, 30, 35]
    elif strategy_name == "mean_reversion":
        param_key, grid = "rsi_buy", [30.0, 33.0, 36.0, 39.0, 42.0]
    else:
        param_key, grid = "rebalance_days", [5, 8, 10, 15, 20]

    param_rows: List[Dict[str, Any]] = []
    for val in grid:
        st = create_strategy(strategy_name, params={param_key: val})
        out = st.generate(data)
        res = engine.run(data, out.target_weights, st.name, st.label, benchmark_symbol=bm_sym)
        param_rows.append(
            {
                "param": f"{param_key}={val}",
                "total_return": res.metrics["total_return"],
                "max_drawdown": res.metrics["max_drawdown"],
                "sharpe": res.metrics["sharpe_ratio"],
                "win_rate": res.metrics["win_rate"],
            }
        )

    pos_params = sum(1 for p in param_rows if p["total_return"] > 0)
    sharpe_std = float(np.std([p["sharpe"] for p in param_rows])) if param_rows else 0.0
    pos_years = sum(1 for y in yearly_rows if y["strategy_return"] > 0)

    if pos_params >= 4 and sharpe_std <= 0.35 and pos_years >= max(1, len(yearly_rows) - 1):
        overfit_risk = "低（参数邻域稳健，跨年份表现一致）"
    elif pos_params >= 3 and sharpe_std <= 0.60:
        overfit_risk = "中（部分参数/年份表现分化，建议配合分散组合使用）"
    else:
        overfit_risk = "高（对参数敏感或单股波动过大，切勿重仓单一标的）"

    return {
        "strategy_name": strategy_name,
        "strategy_label": base_strat.label,
        "symbols": target_syms,
        "full_metrics": full_res.metrics,
        "yearly": yearly_rows,
        "param_sensitivity": param_rows,
        "overfit_risk": overfit_risk,
        "positive_param_ratio": f"{pos_params}/{len(param_rows)}",
        "sharpe_std": round(sharpe_std, 2),
    }
