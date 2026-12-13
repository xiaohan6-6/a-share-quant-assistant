"""Strategy 3: RSI + Bollinger Mean Reversion with Crash-Protection Filter."""

from typing import Any, Dict, List

import pandas as pd

from quant.data.universe import get_asset_meta
from quant.indicators import atr, bollinger_bands, rsi, sma

from .base import BaseStrategy, StrategyOutput


class MeanReversionStrategy(BaseStrategy):
    name = "mean_reversion"
    label = "RSI+布林带震荡均值回归"
    description = (
        "针对 A 股高频震荡特性，在超卖回踩布林下轨且 RSI 企稳拐头时分批低吸，"
        "反弹至布林中轨或 RSI 偏热时止盈；内置长均线防暴跌保护，避免抄底单边崩盘。"
    )
    recommended_pool = "stock"

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {
            "rsi_window": 14,
            "rsi_buy": 36.0,
            "rsi_sell": 64.0,
            "boll_window": 20,
            "boll_std": 2.0,
            "guard_ma": 60,
            "max_positions": 4,
        }

    def generate(self, market_data: Dict[str, pd.DataFrame]) -> StrategyOutput:
        dates = self.common_dates(market_data)
        symbols = list(market_data.keys())
        rsi_w = int(self.params["rsi_window"])
        rsi_buy = float(self.params["rsi_buy"])
        rsi_sell = float(self.params["rsi_sell"])
        boll_w = int(self.params["boll_window"])
        boll_std = float(self.params["boll_std"])
        guard_ma = int(self.params["guard_ma"])
        max_pos = max(1, int(self.params["max_positions"]))

        feats: Dict[str, pd.DataFrame] = {}
        for sym in symbols:
            df = market_data[sym].reindex(dates).ffill()
            c = df["close"]
            bb = bollinger_bands(c, boll_w, boll_std)
            f = pd.DataFrame(index=dates)
            f["close"] = c
            f["rsi"] = rsi(c, rsi_w)
            f["rsi_prev"] = f["rsi"].shift(1)
            f["boll_mid"] = bb["boll_mid"]
            f["boll_lower"] = bb["boll_lower"]
            f["boll_pct_b"] = bb["boll_pct_b"]
            f["ma_guard"] = sma(c, guard_ma)
            f["atr14"] = atr(df, 14)
            feats[sym] = f

        weights = pd.DataFrame(0.0, index=dates, columns=symbols)
        reasons: Dict[pd.Timestamp, str] = {}
        holding: Dict[str, bool] = {s: False for s in symbols}
        warmup = max(guard_ma, boll_w, rsi_w) + 2

        for i, dt in enumerate(dates):
            if i < warmup:
                continue

            for sym in symbols:
                row = feats[sym].iloc[i]
                if row[["rsi", "rsi_prev", "boll_lower", "boll_mid", "ma_guard"]].isna().any():
                    holding[sym] = False
                    continue

                not_crashing = row["close"] >= row["ma_guard"] * 0.88
                oversold_entry = (
                    not_crashing
                    and ((row["rsi"] <= rsi_buy) or (row["close"] <= row["boll_lower"] * 1.01))
                    and (row["rsi"] >= row["rsi_prev"] - 1.5)
                )
                rebound_exit = (
                    (row["close"] >= row["boll_mid"] * 1.01)
                    or (row["rsi"] >= rsi_sell)
                    or (row["close"] < row["ma_guard"] * 0.85)
                )

                if not holding[sym] and oversold_entry:
                    holding[sym] = True
                elif holding[sym] and rebound_exit:
                    holding[sym] = False

            active = [
                (sym, float(100.0 - feats[sym].at[dt, "rsi"]))
                for sym in symbols
                if holding[sym]
            ]
            active.sort(key=lambda x: x[1], reverse=True)
            picked = active[:max_pos]

            if picked:
                per_w = min(0.95 / max(1, len(picked)), 0.35 if len(symbols) > 1 else 0.95)
                for sym, _ in picked:
                    weights.at[dt, sym] = per_w
                reasons[dt] = "超卖反弹低吸: " + "、".join(get_asset_meta(s).name for s, _ in picked)
            else:
                reasons[dt] = "暂无超卖低吸机会，保持现金"

        diagnostics: List[Dict[str, Any]] = []
        last_dt = dates[-1]
        for sym in symbols:
            meta = get_asset_meta(sym)
            row = feats[sym].loc[last_dt]
            w = float(weights.at[last_dt, sym])
            c = float(row["close"]) if not pd.isna(row["close"]) else 0.0
            a = float(row["atr14"]) if not pd.isna(row["atr14"]) else 0.0
            r_val = float(row["rsi"]) if not pd.isna(row["rsi"]) else 50.0
            diagnostics.append(
                {
                    "symbol": sym,
                    "name": meta.name,
                    "category": meta.category,
                    "close": round(c, 3),
                    "score": round(50.0 - r_val, 2),
                    "trend_ok": bool(c >= float(row["ma_guard"]) * 0.88) if not pd.isna(row["ma_guard"]) else False,
                    "target_weight": round(w, 4),
                    "stop_loss": round(c - 2.2 * a, 3) if c > 0 and a > 0 else 0.0,
                    "note": f"RSI={r_val:.1f} · {'低吸持仓' if w > 0 else '等待超卖区'}",
                }
            )
        diagnostics.sort(key=lambda d: (d["target_weight"], d["score"]), reverse=True)
        return StrategyOutput(target_weights=weights, reasons=reasons, diagnostics=diagnostics)
