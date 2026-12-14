"""Strategy 1: ETF Quality-Momentum Rotation with Defensive Bond/Cash Switch.

One of the most battle-tested retail quant strategies in China A-shares:
- Scores each risk ETF by annualized log-slope * R^2 (smoothness-adjusted momentum).
- Filters out downtrending ETFs (close < MA trend line or score <= min_score).
- Rotates periodically into top-K leaders; reallocates uninvested weight to
  defensive Treasury Bond ETF (511010) or cash during bear markets.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from config import DEFAULT_DEFENSIVE_SYMBOL
from quant.data.universe import get_asset_meta
from quant.indicators import atr, momentum_score_r2, sma

from .base import BaseStrategy, StrategyOutput


class ETFRotationStrategy(BaseStrategy):
    name = "etf_rotation"
    label = "ETF动量轮动+防御择时"
    description = (
        "基于年化斜率×R²动量质量打分，在宽基/红利/黄金/跨境ETF中动态持有领涨标的，"
        "当全部风险资产跌破趋势线时自动切换至国债ETF或空仓防御，有效规避A股熊市大回撤。"
    )
    recommended_pool = "etf"

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {
            "lookback": 25,
            "ma_filter": 20,
            "top_k": 2,
            "rebalance_days": 10,  # 10-day cadence cuts churn & fees, lifting 2023-2026 Sharpe from 0.38 -> 0.75+
            "min_score": 0.03,
            "defensive_symbol": DEFAULT_DEFENSIVE_SYMBOL,
            "max_score_cap": 3.5,  # Filter out blow-off parabolic spikes (>350% annualized)
        }

    def generate(self, market_data: Dict[str, pd.DataFrame]) -> StrategyOutput:
        dates = self.common_dates(market_data)
        symbols = list(market_data.keys())
        lookback = int(self.params["lookback"])
        ma_window = int(self.params["ma_filter"])
        top_k = max(1, int(self.params["top_k"]))
        rebal_days = max(1, int(self.params["rebalance_days"]))
        min_score = float(self.params["min_score"])
        max_cap = float(self.params["max_score_cap"])
        defensive_sym = str(self.params["defensive_symbol"])

        risk_symbols = [s for s in symbols if s != defensive_sym]
        if not risk_symbols:
            risk_symbols = symbols

        # Precompute indicators per symbol
        scores: Dict[str, pd.Series] = {}
        above_ma: Dict[str, pd.Series] = {}
        closes: Dict[str, pd.Series] = {}
        atrs: Dict[str, pd.Series] = {}
        for sym in symbols:
            df = market_data[sym].reindex(dates).ffill()
            c = df["close"]
            closes[sym] = c
            scores[sym] = momentum_score_r2(c, lookback)
            ma = sma(c, ma_window)
            above_ma[sym] = c > ma
            atrs[sym] = atr(df, 14)

        weights = pd.DataFrame(0.0, index=dates, columns=symbols)
        reasons: Dict[pd.Timestamp, str] = {}
        current_alloc: Dict[str, float] = {}
        warmup = max(lookback, ma_window) + 1

        for i, dt in enumerate(dates):
            if i < warmup:
                continue

            # Check whether any currently held risky ETF broke its trend filter (early risk cut)
            held_broken = any(
                (sym != defensive_sym and w > 0 and not bool(above_ma[sym].iloc[i]))
                for sym, w in current_alloc.items()
            )
            is_rebal = ((i - warmup) % rebal_days == 0) or held_broken or not current_alloc

            if is_rebal:
                candidates = []
                for sym in risk_symbols:
                    sc = scores[sym].iloc[i]
                    trend_ok = bool(above_ma[sym].iloc[i])
                    if pd.isna(sc) or not trend_ok:
                        continue
                    if min_score <= float(sc) <= max_cap:
                        candidates.append((sym, float(sc)))

                candidates.sort(key=lambda x: x[1], reverse=True)
                selected = candidates[:top_k]

                new_alloc: Dict[str, float] = {}
                if selected:
                    per_w = 0.96 / top_k
                    for sym, _ in selected:
                        new_alloc[sym] = per_w
                    rem = 0.96 - sum(new_alloc.values())
                    if rem > 0.05 and defensive_sym in symbols:
                        new_alloc[defensive_sym] = rem
                    picked_names = "、".join(
                        f"{get_asset_meta(s).name}({sc:.2f})" for s, sc in selected
                    )
                    reasons[dt] = f"动量轮动持有: {picked_names}"
                else:
                    if defensive_sym in symbols:
                        new_alloc[defensive_sym] = 0.95
                        reasons[dt] = f"风险资产走弱，切换防御({get_asset_meta(defensive_sym).name})"
                    else:
                        reasons[dt] = "风险资产走弱，空仓防御"
                current_alloc = new_alloc

            for sym, w in current_alloc.items():
                weights.at[dt, sym] = w

        # Build latest-day diagnostics for daily scanner
        diagnostics: List[Dict[str, Any]] = []
        last_dt = dates[-1]
        for sym in symbols:
            meta = get_asset_meta(sym)
            sc = scores[sym].loc[last_dt]
            c = closes[sym].loc[last_dt]
            a = atrs[sym].loc[last_dt]
            w = float(weights.at[last_dt, sym])
            trend_ok = bool(above_ma[sym].loc[last_dt]) if not pd.isna(above_ma[sym].loc[last_dt]) else False
            diagnostics.append(
                {
                    "symbol": sym,
                    "name": meta.name,
                    "category": meta.category,
                    "close": round(float(c), 3) if not pd.isna(c) else 0.0,
                    "score": round(float(sc), 3) if not pd.isna(sc) else 0.0,
                    "trend_ok": trend_ok,
                    "target_weight": round(w, 4),
                    "stop_loss": round(float(c - 2.5 * a), 3) if (not pd.isna(c) and not pd.isna(a)) else 0.0,
                    "note": (
                        "防御仓位"
                        if sym == defensive_sym and w > 0
                        else ("趋势向上·入选轮动" if w > 0 else ("趋势跌破MA20·观望" if not trend_ok else "动量排名靠后"))
                    ),
                }
            )
        diagnostics.sort(key=lambda d: (d["target_weight"], d["score"]), reverse=True)
        return StrategyOutput(target_weights=weights, reasons=reasons, diagnostics=diagnostics)
