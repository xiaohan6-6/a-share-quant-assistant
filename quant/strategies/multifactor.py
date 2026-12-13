"""Strategy 4: Cross-Sectional Multi-Factor Ranking with Market Regime Control."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from quant.data.universe import get_asset_meta
from quant.indicators import atr, momentum_score_r2, realized_volatility, sma

from .base import BaseStrategy, StrategyOutput


class MultiFactorStrategy(BaseStrategy):
    name = "multifactor"
    label = "量价多因子综合选股"
    description = (
        "定期对股票/ETF池进行横截面打分：趋势质量动量(35%) + 中期动量(25%) + 低波动因子(25%) "
        "+ 量价配合因子(15%)，结合市场整体趋势水位动态调节总仓位。"
    )
    recommended_pool = "stock"

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {
            "top_k": 3,
            "rebalance_days": 10,
            "regime_ma": 60,
            "bear_cap_exposure": 0.45,
        }

    def generate(self, market_data: Dict[str, pd.DataFrame]) -> StrategyOutput:
        dates = self.common_dates(market_data)
        symbols = list(market_data.keys())
        top_k = max(1, min(int(self.params["top_k"]), len(symbols)))
        rebal_days = max(1, int(self.params["rebalance_days"]))
        regime_ma = int(self.params["regime_ma"])
        bear_cap = float(self.params["bear_cap_exposure"])

        # Build factor matrices (dates x symbols)
        f_mom_r2 = pd.DataFrame(index=dates, columns=symbols, dtype=float)
        f_mom_60 = pd.DataFrame(index=dates, columns=symbols, dtype=float)
        f_low_vol = pd.DataFrame(index=dates, columns=symbols, dtype=float)
        f_vp = pd.DataFrame(index=dates, columns=symbols, dtype=float)
        above_ma60 = pd.DataFrame(False, index=dates, columns=symbols)
        closes = pd.DataFrame(index=dates, columns=symbols, dtype=float)
        atrs = pd.DataFrame(index=dates, columns=symbols, dtype=float)

        for sym in symbols:
            df = market_data[sym].reindex(dates).ffill()
            c = df["close"]
            v = df["volume"]
            ret = c.pct_change()
            closes[sym] = c
            atrs[sym] = atr(df, 14)
            f_mom_r2[sym] = momentum_score_r2(c, 25)
            f_mom_60[sym] = c.pct_change(60)
            f_low_vol[sym] = -realized_volatility(c, 20)
            # Volume-price synergy: 20-day rolling signed volume-weighted return
            vp_raw = (ret * (v / v.rolling(20, min_periods=10).mean())).rolling(20, min_periods=10).mean()
            f_vp[sym] = vp_raw
            above_ma60[sym] = c > sma(c, regime_ma)

        def zscore_row(frame: pd.DataFrame) -> pd.DataFrame:
            mean = frame.mean(axis=1)
            std = frame.std(axis=1).replace(0.0, np.nan)
            return frame.sub(mean, axis=0).div(std, axis=0).clip(-3.0, 3.0).fillna(0.0)

        composite = (
            0.35 * zscore_row(f_mom_r2)
            + 0.25 * zscore_row(f_mom_60)
            + 0.25 * zscore_row(f_low_vol)
            + 0.15 * zscore_row(f_vp)
        )

        weights = pd.DataFrame(0.0, index=dates, columns=symbols)
        reasons: Dict[pd.Timestamp, str] = {}
        current_alloc: Dict[str, float] = {}
        warmup = max(regime_ma, 60) + 2

        for i, dt in enumerate(dates):
            if i < warmup:
                continue

            if (i - warmup) % rebal_days == 0 or not current_alloc:
                breadth = float(above_ma60.iloc[i].mean())
                target_exposure = 0.95 if breadth >= 0.45 else bear_cap

                row_scores = composite.iloc[i].dropna().sort_values(ascending=False)
                # Prefer assets with positive composite score and above MA60 if possible
                picked_syms = [s for s in row_scores.index if row_scores[s] > -0.2][:top_k]

                new_alloc: Dict[str, float] = {}
                if picked_syms and target_exposure > 0.05:
                    per_w = target_exposure / len(picked_syms)
                    for sym in picked_syms:
                        new_alloc[sym] = per_w
                    regime_note = "强势满仓" if breadth >= 0.45 else f"弱势控仓({int(bear_cap*100)}%)"
                    names = "、".join(get_asset_meta(s).name for s in picked_syms)
                    reasons[dt] = f"多因子调仓[{regime_note}]: {names}"
                else:
                    reasons[dt] = "多因子无达标标的，空仓等待"
                current_alloc = new_alloc

            for sym, w in current_alloc.items():
                weights.at[dt, sym] = w

        diagnostics: List[Dict[str, Any]] = []
        last_dt = dates[-1]
        for sym in symbols:
            meta = get_asset_meta(sym)
            c = float(closes.at[last_dt, sym]) if not pd.isna(closes.at[last_dt, sym]) else 0.0
            a = float(atrs.at[last_dt, sym]) if not pd.isna(atrs.at[last_dt, sym]) else 0.0
            sc = float(composite.at[last_dt, sym]) if not pd.isna(composite.at[last_dt, sym]) else 0.0
            w = float(weights.at[last_dt, sym])
            t_ok = bool(above_ma60.at[last_dt, sym])
            diagnostics.append(
                {
                    "symbol": sym,
                    "name": meta.name,
                    "category": meta.category,
                    "close": round(c, 3),
                    "score": round(sc, 3),
                    "trend_ok": t_ok,
                    "target_weight": round(w, 4),
                    "stop_loss": round(c - 2.5 * a, 3) if c > 0 and a > 0 else 0.0,
                    "note": f"综合因子分 {sc:+.2f} · {'入选组合' if w > 0 else '备选观察'}",
                }
            )
        diagnostics.sort(key=lambda d: (d["target_weight"], d["score"]), reverse=True)
        return StrategyOutput(target_weights=weights, reasons=reasons, diagnostics=diagnostics)
