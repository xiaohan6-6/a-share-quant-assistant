"""Quantitative performance metrics and monthly return attribution."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def compute_metrics(
    equity_curve: pd.Series,
    benchmark_curve: pd.Series,
    trades: List[Any],
    risk_free_rate: float = 0.02,
) -> Dict[str, Any]:
    """Compute standard institutional backtest metrics."""
    if equity_curve.empty or len(equity_curve) < 2:
        return {}

    eq = equity_curve.astype(float)
    daily_ret = eq.pct_change().dropna()
    n_days = len(daily_ret)
    years = max(n_days / 242.0, 1.0 / 242.0)

    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) if eq.iloc[-1] > 0 else -1.0

    # Benchmark
    bm_total_return = 0.0
    bm_cagr = 0.0
    if not benchmark_curve.empty and len(benchmark_curve) >= 2 and benchmark_curve.iloc[0] > 0:
        bm = benchmark_curve.reindex(eq.index).ffill().bfill()
        bm_total_return = float(bm.iloc[-1] / bm.iloc[0] - 1.0)
        bm_cagr = float((bm.iloc[-1] / bm.iloc[0]) ** (1.0 / years) - 1.0)

    ann_vol = float(daily_ret.std() * np.sqrt(242.0)) if n_days > 1 else 0.0
    excess_daily = daily_ret - (risk_free_rate / 242.0)
    sharpe = float((excess_daily.mean() / daily_ret.std()) * np.sqrt(242.0)) if daily_ret.std() > 1e-12 else 0.0

    downside = daily_ret[daily_ret < 0]
    downside_std = float(downside.std() * np.sqrt(242.0)) if len(downside) > 1 else 0.0
    sortino = float((cagr - risk_free_rate) / downside_std) if downside_std > 1e-12 else 0.0

    rolling_max = eq.cummax()
    drawdown = eq / rolling_max - 1.0
    max_drawdown = float(drawdown.min())
    calmar = float(cagr / abs(max_drawdown)) if abs(max_drawdown) > 1e-12 else 0.0

    # Max drawdown recovery duration in trading days
    underwater = drawdown < 0
    max_dd_days = 0
    cur_days = 0
    for flag in underwater:
        if flag:
            cur_days += 1
            max_dd_days = max(max_dd_days, cur_days)
        else:
            cur_days = 0

    # Trade-level stats (on closed sell trades)
    sell_trades = [t for t in trades if getattr(t, "side", "") == "SELL"]
    wins = [t for t in sell_trades if getattr(t, "realized_pnl", 0.0) > 0]
    losses = [t for t in sell_trades if getattr(t, "realized_pnl", 0.0) < 0]
    win_rate = float(len(wins) / len(sell_trades)) if sell_trades else 0.0
    gross_profit = sum(t.realized_pnl for t in wins)
    gross_loss = abs(sum(t.realized_pnl for t in losses))
    profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-9 else (9.99 if gross_profit > 0 else 0.0)
    avg_win = float(gross_profit / len(wins)) if wins else 0.0
    avg_loss = float(gross_loss / len(losses)) if losses else 0.0
    payoff_ratio = float(avg_win / avg_loss) if avg_loss > 1e-9 else 0.0
    total_fees = float(sum(getattr(t, "fee", 0.0) for t in trades))

    # Monthly returns matrix
    monthly_eq = eq.resample("ME").last()
    monthly_ret = monthly_eq.pct_change().dropna()
    monthly_table: Dict[str, Dict[str, float]] = {}
    for dt, val in monthly_ret.items():
        yr = str(dt.year)
        mo = f"{dt.month:02d}"
        monthly_table.setdefault(yr, {})[mo] = round(float(val) * 100.0, 2)

    return {
        "total_return": round(total_return * 100.0, 2),
        "cagr": round(cagr * 100.0, 2),
        "benchmark_return": round(bm_total_return * 100.0, 2),
        "benchmark_cagr": round(bm_cagr * 100.0, 2),
        "excess_return": round((total_return - bm_total_return) * 100.0, 2),
        "annual_volatility": round(ann_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "calmar_ratio": round(calmar, 2),
        "max_drawdown": round(max_drawdown * 100.0, 2),
        "max_dd_days": int(max_dd_days),
        "win_rate": round(win_rate * 100.0, 2),
        "profit_factor": round(profit_factor, 2),
        "payoff_ratio": round(payoff_ratio, 2),
        "trade_count": len(trades),
        "closed_trades": len(sell_trades),
        "total_fees": round(total_fees, 2),
        "final_equity": round(float(eq.iloc[-1]), 2),
        "initial_capital": round(float(eq.iloc[0]), 2),
        "trading_days": int(len(eq)),
        "monthly_returns": monthly_table,
    }
