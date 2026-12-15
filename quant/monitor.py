"""Real-time intraday market + stock monitor, pre-market playbook, and noise-filtered alerts.

Design principles:
1. Daily Pre-Market Playbook (09:05-09:24 Mon-Fri): auto-sends once per morning with exact
   price levels ("涨到哪卖、跌到哪止损、什么情况买、什么情况绝不买").
2. Actionable-Only Noise Filter (enabled by default): silences non-actionable chatter and
   only notifies when concrete action or urgent preparation is genuinely required.
3. Combines real-time A-share indices (SSE / SZSE / ChiNext / CSI300) with live stock quotes
   and daily technical anchors (MA5/MA20/MA60, Bollinger upper, ATR14, user's cost).
"""

from datetime import datetime, time as dtime, timedelta
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from quant.catalysts import analyze_stock_catalysts, compute_catalyst_strategy_adjustment
from quant.data.providers import MarketDataService
from quant.data.universe import DEFAULT_STOCK_POOL, get_asset_meta
from quant.decision import RISK_PROFILES
from quant.indicators import enrich_indicators
from quant.notifier import MonitorStore, dispatch_notification
from quant.paper_trade import PaperTradingAccount
from quant.realtime import (
    INDEX_SPECS,
    fetch_realtime_quotes,
    is_a_share_trading_time,
    is_tail_confirm_window,
)

# High-value actionable alert prefixes allowed when actionable_only=True
ACTIONABLE_KEY_PREFIXES = (
    "stop_hit:",
    "stop_pre:",
    "tp_hit:",
    "tail_sell:",
    "tail_buy:",
    "catalyst_veto:",
    "trend_forecast:",
    "market_drop",
    "premarket:",
    "postmarket:",
)


def is_premarket_window(now: Optional[datetime] = None) -> bool:
    """Return True during Mon-Fri 09:05 - 09:24 pre-market briefing window."""
    dt = now or datetime.now()
    if dt.weekday() >= 5:
        return False
    return dtime(9, 5) <= dt.time() <= dtime(9, 24)


def is_postmarket_window(now: Optional[datetime] = None) -> bool:
    """Return True during Mon-Fri 15:10 - 15:35 post-market review & next-day outlook window."""
    dt = now or datetime.now()
    if dt.weekday() >= 5:
        return False
    return dtime(15, 10) <= dt.time() <= dtime(15, 35)


class IntradayMonitorService:
    """Thread-safe intraday monitor + daily pre-market playbook dispatcher."""

    def __init__(
        self,
        store: Optional[MonitorStore] = None,
        account: Optional[PaperTradingAccount] = None,
    ) -> None:
        self.store = store or MonitorStore()
        self.account = account or PaperTradingAccount()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_sent: Dict[str, datetime] = {}
        self._last_heartbeat_ts: float = 0.0
        self._anchors_cache: Dict[str, Tuple[str, Dict[str, float]]] = {}
        self._catalyst_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._latest_snapshot: Optional[Dict[str, Any]] = None

    def _ping_pc_heartbeat_async(self) -> None:
        """Silently update GitHub PC_HEARTBEAT variable every 3 minutes so cloud yields to local PC."""
        now_ts = time.time()
        if now_ts - self._last_heartbeat_ts < 180.0:
            return
        if not shutil.which("gh"):
            return
        self._last_heartbeat_ts = now_ts

        def _worker(ts_str: str) -> None:
            try:
                subprocess.run(
                    [
                        "gh",
                        "variable",
                        "set",
                        "PC_HEARTBEAT",
                        "--body",
                        ts_str,
                        "-R",
                        "xiaohan6-6/a-share-quant-assistant",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=8,
                )
            except Exception:
                pass

        threading.Thread(target=_worker, args=(str(int(now_ts)),), daemon=True).start()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> Dict[str, Any]:
        with self._lock:
            if self.is_running:
                return self.get_status()
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, name="intraday-monitor", daemon=True)
            self._thread.start()
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        return self.get_status()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_once(force_push=False)
            except Exception:
                pass
            settings = self.store.get_settings()
            wait_sec = max(10, int(settings.get("poll_seconds", 15)))
            self._stop_event.wait(wait_sec)

    def _get_daily_anchors(self, symbol: str, force_refresh: bool = False) -> Dict[str, float]:
        today_str = datetime.now().strftime("%Y-%m-%d")
        cached = self._anchors_cache.get(symbol)
        if cached and cached[0] == today_str and not force_refresh:
            return cached[1]

        start_str = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
        svc = MarketDataService()
        df, _ = svc.get_history(symbol, start_date=start_str, source="auto", refresh=force_refresh)
        if df.empty or len(df) < 20:
            anchors = {
                "ma5": 0.0,
                "ma20": 0.0,
                "ma60": 0.0,
                "boll_upper": 0.0,
                "boll_lower": 0.0,
                "atr14": 0.0,
                "rsi14": 50.0,
                "high20": 0.0,
                "low20": 0.0,
                "ema_bull": 0.0,
                "prev_close": 0.0,
            }
        else:
            ind = enrich_indicators(df)
            last = ind.iloc[-1]
            c = float(last["close"])
            high20 = float(df["high"].tail(20).max())
            low20 = float(df["low"].tail(20).min())
            anchors = {
                "ma5": round(float(last["ma5"]) if not pd.isna(last["ma5"]) else c, 3),
                "ma20": round(float(last["ma20"]) if not pd.isna(last["ma20"]) else c, 3),
                "ma60": round(float(last["ma60"]) if not pd.isna(last["ma60"]) else c, 3),
                "boll_upper": round(float(last["boll_upper"]) if not pd.isna(last["boll_upper"]) else c * 1.08, 3),
                "boll_lower": round(float(last["boll_lower"]) if not pd.isna(last["boll_lower"]) else c * 0.92, 3),
                "atr14": round(float(last["atr14"]) if not pd.isna(last["atr14"]) else c * 0.025, 3),
                "rsi14": round(float(last["rsi14"]) if not pd.isna(last["rsi14"]) else 50.0, 1),
                "high20": round(high20, 3),
                "low20": round(low20, 3),
                "ema_bull": 1.0 if float(last["ema12"]) > float(last["ema26"]) else 0.0,
                "prev_close": round(c, 3),
            }
        self._anchors_cache[symbol] = (today_str, anchors)
        return anchors

    def _get_daily_catalyst(self, symbol: str, stock_name: str = "", force_refresh: bool = False) -> Dict[str, Any]:
        """Cache live announcements & news with a 10-minute TTL so midday breaking news is caught."""
        now_ts = time.time()
        cached = self._catalyst_cache.get(symbol)
        if cached and (now_ts - cached[0]) < 600.0 and not force_refresh:
            return cached[1]
        cat = analyze_stock_catalysts(symbol, stock_name=stock_name, include_news=True)
        self._catalyst_cache[symbol] = (now_ts, cat)
        return cat

    def _can_send(self, alert_key: str, cooldown_min: int, now: datetime) -> bool:
        prev = self._last_sent.get(alert_key)
        if prev is None:
            return True
        return (now - prev) >= timedelta(minutes=cooldown_min)

    @staticmethod
    def _is_actionable(alert_key: str) -> bool:
        return any(alert_key.startswith(p) for p in ACTIONABLE_KEY_PREFIXES)

    def generate_premarket_plan(
        self,
        push: bool = False,
        custom_anchors: Optional[Dict[str, Dict[str, float]]] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Generate today's concrete pre-market trading playbook (buy/sell/stop price map)."""
        cur_dt = now or datetime.now()
        today_str = cur_dt.strftime("%Y-%m-%d")
        settings = self.store.get_settings()
        profile = RISK_PROFILES.get(settings.get("risk_style", "balanced"), RISK_PROFILES["balanced"])

        acct = self.account.get_summary()
        held_map = {p["symbol"]: p for p in acct["positions"]}
        watchlist = self.account.get_watchlist()
        watch_syms = list(dict.fromkeys(list(held_map.keys()) + (watchlist or [x.symbol for x in DEFAULT_STOCK_POOL[:3]])))

        items: List[Dict[str, Any]] = []
        lines: List[str] = []

        for sym in watch_syms:
            meta = get_asset_meta(sym)
            anc = (
                custom_anchors[sym]
                if (custom_anchors and sym in custom_anchors)
                else self._get_daily_anchors(sym, force_refresh=False)
            )
            c = float(anc.get("prev_close") or 0.0)
            if c <= 0:
                continue
            ma5 = float(anc.get("ma5") or c)
            ma20 = float(anc.get("ma20") or c)
            ma60 = float(anc.get("ma60") or c)
            atr14 = float(anc.get("atr14") or c * 0.025)
            boll_u = float(anc.get("boll_upper") or c * 1.08)
            high20 = float(anc.get("high20") or c * 1.08)
            rsi14 = float(anc.get("rsi14") or 50.0)
            ema_bull = bool(anc.get("ema_bull", 0.0) > 0.5)

            pos = held_map.get(sym)
            is_held = pos is not None
            avg_cost = float(pos["avg_cost"]) if is_held else 0.0
            shares = int(pos["shares"]) if is_held else 0

            # Fetch catalyst info first so pre-market prices auto-adapt to bullish/bearish news
            cat_info = (
                {
                    "sentiment_label": "消息面中性",
                    "highlights": ["模拟模式未拉取新闻"],
                    "items": [],
                    "veto_buy": False,
                    "strategy_adjustment": compute_catalyst_strategy_adjustment(0.0, False),
                }
                if custom_anchors is not None
                else self._get_daily_catalyst(sym, stock_name=meta.name)
            )
            adj = cat_info.get("strategy_adjustment") or compute_catalyst_strategy_adjustment(0.0, False)
            eff_hard_stop = profile["hard_stop"] * float(adj["hard_stop_mult"])
            eff_atr_mult = profile["atr_mult"] * float(adj["atr_stop_mult_scale"])
            tp_scale = float(adj["take_profit_scale"])

            # Concrete price levels for today's playbook (dynamically adapted by catalyst!)
            if is_held:
                hard_stop = avg_cost * (1.0 - eff_hard_stop)
                atr_stop = max(0.01, c - eff_atr_mult * atr14)
                stop_sell = round(max(hard_stop, atr_stop), 2)
                tp1 = round(max(avg_cost * (1.0 + 0.08 * tp_scale), c + 1.8 * tp_scale * atr14), 2)
                tp2 = round(max(avg_cost * (1.0 + 0.15 * tp_scale), c + 3.0 * tp_scale * atr14), 2)
                breakeven_trigger = round(avg_cost * 1.05, 2)
            else:
                stop_sell = round(max(c * (1.0 - eff_hard_stop), c - eff_atr_mult * atr14), 2)
                tp1 = round(max(c * (1.0 + 0.08 * tp_scale), c + 2.0 * tp_scale * atr14), 2)
                tp2 = round(max(c * (1.0 + 0.14 * tp_scale), c + 3.2 * tp_scale * atr14), 2)
                breakeven_trigger = round(c * 1.05, 2)

            # Support pullback buy zone (only valid when trend is intact)
            support_low = round(min(ma20, ma60) if ma20 > 0 else c * 0.96, 2)
            support_high = round(max(ma20, min(ma5, c * 0.99)), 2)
            breakout_buy = round(max(c * 1.01, ma5 * 1.01), 2)

            trend_state = "多头趋势（站稳20日线）" if (c > ma20 and ema_bull) else ("震荡偏弱（注意防守）" if c > ma20 else "空头弱势（20日线下方）")

            sell_up_plan = (
                f"涨至 {tp1:.2f} 元（第一目标）分批减仓落袋；"
                f"冲高至 {tp2:.2f} 元以上分批止盈；"
                f"若盈利超 +5%（涨破 {breakeven_trigger:.2f}），将止损上移至保本位上方锁利。"
            )
            if adj.get("force_exit_if_held"):
                sell_down_plan = (
                    f"⚠️ 触发重大利空排雷：开盘即建议逢高卖出避险，严禁恋战！极限止损底线 {stop_sell:.2f} 元。"
                )
            else:
                sell_down_plan = (
                    f"跌破 {stop_sell:.2f} 元（{adj['mode']}动态止损线）果断卖出；"
                    f"若跌破 20 日生命线 {ma20:.2f} 元且 14:45 尾盘收不回，尾盘离场避险。"
                )

            if adj.get("force_exit_if_held") or float(adj["position_scale"]) <= 0.0:
                buy_plan = "🚫 受重大利空公告影响，系统已自动一票否决买入，今日严禁买进或补仓！"
            elif c > ma20 and ema_bull:
                if is_held:
                    buy_plan = (
                        f"已持仓 {shares} 股（成本 {avg_cost:.2f}）：严禁下跌补仓；"
                        + ("当前处于防御收紧模式，不建议加仓，逢反弹优先降仓。" if float(adj["position_scale"]) < 0.8 else f"仅当回踩 {support_low:.2f}~{support_high:.2f} 缩量企稳且大盘稳定时考虑轻仓做 T。")
                    )
                else:
                    cap_hint = f"（当前{adj['mode']}，建议单股仓位系数 {int(float(adj['position_scale'])*100)}%）"
                    buy_plan = (
                        f"低吸参考：回踩 {support_low:.2f}~{support_high:.2f} 企稳不破 20 日线时分批低吸；"
                        f"右侧确认：14:40 尾盘稳站 {breakout_buy:.2f} 上方且大盘未大跌时介入{cap_hint}。"
                    )
            else:
                buy_plan = (
                    f"当前走势偏弱（位于20日线 {ma20:.2f} 附近或下方），今日不建议抄底买进；"
                    f"耐心等重新放量站稳 {ma20:.2f} 元上方再考虑。"
                )

            do_not_buy = (
                f"① 大盘盘中跌超 -1.5% 不抄底；② 盘中急拉超 +6% 远离 5 日线({ma5:.2f}) 不追高；"
                f"③ 单笔金额低于 3000 元时切忌频繁买卖（最低 5 元佣金会吃掉约 1.5%~2% 利润）。"
            )

            cat_summary = f"{cat_info['sentiment_label']}｜" + "；".join(cat_info["highlights"][:2])
            latest_titles = [
                f"[{x.get('date', '')} {x.get('sentiment', '')}] {x.get('title', '')[:36]}"
                for x in (cat_info.get("items") or [])[:2]
            ]

            item = {
                "symbol": sym,
                "name": meta.name,
                "is_held": is_held,
                "shares": shares,
                "avg_cost": round(avg_cost, 3),
                "prev_close": round(c, 3),
                "trend_state": trend_state,
                "strategy_mode": adj["mode"],
                "adaptation_note": adj["action_note"],
                "ma5": round(ma5, 2),
                "ma20": round(ma20, 2),
                "ma60": round(ma60, 2),
                "rsi14": rsi14,
                "stop_sell": stop_sell,
                "tp1": tp1,
                "tp2": tp2,
                "support_zone": f"{support_low:.2f} ~ {support_high:.2f}",
                "sell_up_plan": sell_up_plan,
                "sell_down_plan": sell_down_plan,
                "buy_plan": buy_plan,
                "do_not_buy": do_not_buy,
                "catalyst_summary": cat_summary,
                "catalyst_veto": bool(cat_info.get("veto_buy", False)),
                "latest_news": latest_titles,
            }
            items.append(item)

            # Concise intraday directional outlook
            if adj.get("force_exit_if_held"):
                outlook = "偏空承压"
            elif c > ma20 and ema_bull and float(cat_info.get("catalyst_score", 0.0)) >= 2.0:
                outlook = "偏多走强"
            elif c > ma20 and ema_bull and float(cat_info.get("catalyst_score", 0.0)) <= -3.0:
                outlook = "震荡分化"
            elif c > ma20:
                outlook = "多空震荡"
            else:
                outlook = "偏弱整理"

            # Ultra-concise 4-line summary with explicit buy-below / sell-above / stop prices
            buy_below_px = round(max(ma20 * 1.005, min(c * 0.985, ma5)), 2)
            if adj.get("force_exit_if_held") or float(adj["position_scale"]) <= 0.0:
                buy_line = "重大利空，今日禁买/禁补仓"
            elif is_held and float(adj["position_scale"]) < 0.8:
                buy_line = "偏空防御期不加仓，逢反弹先减仓"
            elif c > ma20 and ema_bull:
                buy_line = f"回踩跌到 {buy_below_px:.2f} 以下企稳可低吸（勿追高）"
            else:
                buy_line = f"偏弱不抄底，等重新站稳 {ma20:.2f} 上方再看"

            lines.extend(
                [
                    f"{meta.name}({sym}) 昨收{c:.2f}｜{outlook}｜{cat_info['sentiment_label']}",
                    f"• 买点：{buy_line}",
                    f"• 卖点：涨到 {tp1:.2f} 以上减仓，{tp2:.2f} 止盈",
                    f"• 止损：跌破 {stop_sell:.2f} 果断卖（尾盘破{ma20:.2f}离场）",
                    "",
                ]
            )

        if items:
            first = items[0]
            title = (
                f"盘前策略｜{first['name']}({first['symbol']}) {first['strategy_mode']}"
                if len(items) == 1
                else f"盘前策略｜" + "、".join(x["name"] for x in items[:3])
            )
        else:
            title = f"盘前策略｜{today_str}"
        content = "\n".join(lines).strip()

        push_result = None
        if push and items:
            push_result = dispatch_notification(title, content, settings)
            self.store.save_settings({"last_premarket_date": today_str})
            self.store.add_alert_log(
                alert_key=f"premarket:{today_str}",
                level="info",
                symbol=items[0]["symbol"],
                name="盘前策略",
                title=title,
                message=content,
                channels=push_result["summary"],
            )

        return {
            "date": today_str,
            "title": title,
            "content": content,
            "items": items,
            "pushed": push_result,
        }

    def generate_postmarket_review(
        self,
        push: bool = False,
        mock_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
        custom_anchors: Optional[Dict[str, Dict[str, float]]] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Generate concise post-market recap + catalyst summary + tomorrow scenario outlook."""
        cur_dt = now or datetime.now()
        today_str = cur_dt.strftime("%Y-%m-%d")
        settings = self.store.get_settings()
        profile = RISK_PROFILES.get(settings.get("risk_style", "balanced"), RISK_PROFILES["balanced"])

        acct = self.account.get_summary()
        held_map = {p["symbol"]: p for p in acct["positions"]}
        watchlist = self.account.get_watchlist()
        watch_syms = list(
            dict.fromkeys(list(held_map.keys()) + (watchlist or [x.symbol for x in DEFAULT_STOCK_POOL[:3]]))
        )
        quotes = mock_quotes if mock_quotes is not None else fetch_realtime_quotes(watch_syms, include_indices=True)
        sh_pct = float((quotes.get("sh000001") or {}).get("pct_chg", 0.0))

        lines: List[str] = [f"今日大盘：上证 {sh_pct:+.2f}%"]
        items: List[Dict[str, Any]] = []

        for sym in watch_syms:
            meta = get_asset_meta(sym)
            q = quotes.get(sym)
            anc = (
                custom_anchors[sym]
                if (custom_anchors and sym in custom_anchors)
                else self._get_daily_anchors(sym, force_refresh=True)
            )
            c = float((q or {}).get("price") or anc.get("prev_close") or 0.0)
            if c <= 0:
                continue
            pct = float((q or {}).get("pct_chg", 0.0))
            ma20 = float(anc.get("ma20") or c)
            atr14 = float(anc.get("atr14") or c * 0.025)
            ema_bull = bool(anc.get("ema_bull", 0.0) > 0.5)

            cat_info = (
                {
                    "sentiment_label": "消息面中性",
                    "catalyst_score": 0.0,
                    "highlights": ["模拟模式"],
                    "strategy_adjustment": compute_catalyst_strategy_adjustment(0.0, False),
                }
                if custom_anchors is not None
                else self._get_daily_catalyst(sym, stock_name=meta.name, force_refresh=True)
            )
            adj = cat_info.get("strategy_adjustment") or compute_catalyst_strategy_adjustment(0.0, False)
            pos = held_map.get(sym)
            is_held = pos is not None
            avg_cost = float(pos["avg_cost"]) if is_held else c

            stop_px = round(
                max(avg_cost * (1.0 - profile["hard_stop"] * float(adj["hard_stop_mult"])), c - profile["atr_mult"] * float(adj["atr_stop_mult_scale"]) * atr14),
                2,
            )
            tp_px = round(max(c * (1.0 + 0.08 * float(adj["take_profit_scale"])), c + 2.0 * float(adj["take_profit_scale"]) * atr14), 2)

            # Tomorrow scenario outlook (concise & non-overpromising)
            if adj.get("force_exit_if_held"):
                tmr_view = "偏空承压，明日逢高优先离场"
            elif c > ma20 and ema_bull and pct >= -2.0 and sh_pct >= -1.2:
                if float(cat_info.get("catalyst_score", 0.0)) <= -3.0:
                    tmr_view = f"偏震荡，关注 {tp_px:.2f} 减仓 / {stop_px:.2f} 防守"
                else:
                    tmr_view = f"偏多延续，看 {tp_px:.2f} 压力，守 {stop_px:.2f}"
            elif c > ma20:
                tmr_view = f"震荡消化，明日看能否守住 {ma20:.2f} 生命线"
            else:
                tmr_view = f"偏弱整理，明日不抄底，等重回 {ma20:.2f} 上方"

            items.append(
                {
                    "symbol": sym,
                    "name": meta.name,
                    "close": round(c, 2),
                    "pct_chg": round(pct, 2),
                    "sentiment_label": cat_info["sentiment_label"],
                    "strategy_mode": adj["mode"],
                    "tomorrow_outlook": tmr_view,
                    "stop_loss": stop_px,
                    "take_profit": tp_px,
                }
            )
            lines.extend(
                [
                    f"{meta.name}({sym}) 今收{c:.2f}({pct:+.2f}%)｜{cat_info['sentiment_label']}",
                    f"• 明日研判：{tmr_view}",
                ]
            )

        title = (
            f"盘后复盘｜{items[0]['name']}({items[0]['symbol']}) 明日研判"
            if len(items) == 1
            else f"盘后复盘｜" + "、".join(x["name"] for x in items[:3])
        ) if items else f"盘后复盘｜{today_str}"
        content = "\n".join(lines).strip()

        push_result = None
        if push and items:
            push_result = dispatch_notification(title, content, settings)
            self.store.save_settings({"last_postmarket_date": today_str})
            self.store.add_alert_log(
                alert_key=f"postmarket:{today_str}",
                level="info",
                symbol=items[0]["symbol"],
                name="盘后复盘",
                title=title,
                message=content,
                channels=push_result["summary"],
            )

        return {
            "date": today_str,
            "title": title,
            "content": content,
            "items": items,
            "pushed": push_result,
        }

    def run_once(
        self,
        force_push: bool = False,
        mock_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
        now: Optional[datetime] = None,
        custom_anchors: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        """Run one real-time evaluation cycle over indices + held/watched stocks."""
        cur_dt = now or datetime.now()
        today_str = cur_dt.strftime("%Y-%m-%d")
        in_session, session_label = is_a_share_trading_time(cur_dt)
        in_tail = is_tail_confirm_window(cur_dt)
        settings = self.store.get_settings()
        profile = RISK_PROFILES.get(settings.get("risk_style", "balanced"), RISK_PROFILES["balanced"])

        # Auto-send daily pre-market playbook once per trading morning (09:05-09:24)
        premarket_pushed = None
        if (
            settings.get("enable_premarket_push", True)
            and is_premarket_window(cur_dt)
            and settings.get("last_premarket_date") != today_str
        ):
            premarket_pushed = self.generate_premarket_plan(
                push=True, custom_anchors=custom_anchors, now=cur_dt
            )

        # Auto-send daily post-market review + tomorrow outlook once after close (15:10-15:35)
        postmarket_pushed = None
        if (
            settings.get("enable_postmarket_push", True)
            and is_postmarket_window(cur_dt)
            and settings.get("last_postmarket_date") != today_str
        ):
            postmarket_pushed = self.generate_postmarket_review(
                push=True, mock_quotes=mock_quotes, custom_anchors=custom_anchors, now=cur_dt
            )

        acct_summary = self.account.get_summary()
        held_map = {p["symbol"]: p for p in acct_summary["positions"]}
        watchlist = self.account.get_watchlist()
        watch_syms = list(
            dict.fromkeys(list(held_map.keys()) + (watchlist or [x.symbol for x in DEFAULT_STOCK_POOL[:5]]))
        )

        quotes = mock_quotes if mock_quotes is not None else fetch_realtime_quotes(watch_syms, include_indices=True)

        # Keep persisted holding last_price synced with live intraday quotes
        live_price_updates = {
            sym: float(quotes[sym]["price"])
            for sym in held_map
            if sym in quotes and float(quotes[sym].get("price", 0)) > 0
        }
        if live_price_updates and mock_quotes is None:
            self.account.mark_to_market(live_price_updates)

        # Signal to GitHub Actions that local 15s PC monitor is actively running
        if mock_quotes is None and in_session:
            self._ping_pc_heartbeat_async()

        # Build index panel
        indices_view: List[Dict[str, Any]] = []
        for qcode, display_code, label in INDEX_SPECS:
            key = qcode if qcode in ("sh000001", "sz399001", "sz399006") else qcode[2:]
            q = quotes.get(key)
            if q:
                indices_view.append(
                    {
                        "code": display_code,
                        "name": label,
                        "price": q["price"],
                        "pct_chg": q["pct_chg"],
                        "quote_time": q["quote_time"],
                    }
                )

        sh_q = quotes.get("sh000001") or {}
        sh_pct = float(sh_q.get("pct_chg", 0.0))
        hs300_q = quotes.get("510300") or {}
        hs300_pct = float(hs300_q.get("pct_chg", 0.0))

        # Market sentiment + index-level alerts
        is_etf_rotation_mode = str(settings.get("monitor_mode") or "stock") in (
            "etf_rotation",
            "sector_fund_rotation",
        )
        triggered_alerts: List[Dict[str, Any]] = []
        if sh_pct <= float(settings["index_drop_alert_pct"]) or hs300_pct <= float(settings["index_drop_alert_pct"]):
            market_mood = "大盘急跌 · 高度防守"
            if (not is_etf_rotation_mode) or bool(held_map):
                triggered_alerts.append(
                    {
                        "key": "market_drop",
                        "level": "danger",
                        "symbol": "000001.SH",
                        "name": "A股大盘",
                        "title": f"【风险】大盘急跌 上证 {sh_pct:+.2f}%",
                        "message": (
                            f"情况：上证 {sh_pct:+.2f}% / 沪深300 {hs300_pct:+.2f}%，大盘明显跳水。\n"
                            f"建议：暂不新买或抄底，盯紧持仓止损线。"
                        ),
                    }
                )
        elif sh_pct >= float(settings["index_surge_alert_pct"]):
            market_mood = "大盘强势 · 情绪回暖"
            triggered_alerts.append(
                {
                    "key": "market_surge",
                    "level": "info",
                    "symbol": "000001.SH",
                    "name": "A股大盘",
                    "title": f"【大盘强势】上证 {sh_pct:+.2f}% / 沪深300 {hs300_pct:+.2f}%",
                    "message": f"大盘拉升（上证 {sh_pct:+.2f}%），持仓顺势拿住即可。",
                }
            )
        elif sh_pct >= 0.4:
            market_mood = "大盘偏强 · 顺势持有"
        elif sh_pct <= -0.6:
            market_mood = "大盘偏弱 · 谨慎控仓"
        else:
            market_mood = "大盘震荡 · 盯紧个股"

        # Evaluate every watched/held stock
        stocks_view: List[Dict[str, Any]] = []
        pre_buf = float(settings["pre_warn_buffer_pct"])
        surge_th = float(settings["stock_surge_alert_pct"])
        drop_th = float(settings["stock_drop_alert_pct"])

        for sym in watch_syms:
            q = quotes.get(sym)
            if not q:
                continue
            live_px = float(q["price"])
            pct_chg = float(q["pct_chg"])
            name = str(q.get("name") or get_asset_meta(sym).name)
            anchors = (
                custom_anchors[sym]
                if (custom_anchors and sym in custom_anchors)
                else self._get_daily_anchors(sym)
            )
            ma20 = float(anchors.get("ma20") or live_px)
            ma5 = float(anchors.get("ma5") or live_px)
            atr14 = float(anchors.get("atr14") or live_px * 0.025)
            ema_bull = bool(anchors.get("ema_bull", 0.0) > 0.5)

            pos = held_map.get(sym)
            is_held = pos is not None
            avg_cost = float(pos["avg_cost"]) if is_held else 0.0
            shares = int(pos["shares"]) if is_held else 0
            pnl_pct = round(((live_px / avg_cost) - 1.0) * 100.0, 2) if is_held and avg_cost > 0 else 0.0

            cat_live = (
                {
                    "strategy_adjustment": compute_catalyst_strategy_adjustment(0.0, False),
                    "sentiment_label": "消息面中性",
                    "veto_buy": False,
                    "veto_reason": "",
                }
                if mock_quotes is not None
                else self._get_daily_catalyst(sym, stock_name=name)
            )
            adj = cat_live.get("strategy_adjustment") or compute_catalyst_strategy_adjustment(0.0, False)
            cat_label = str(cat_live.get("sentiment_label") or "消息面中性")
            cat_veto = bool(cat_live.get("veto_buy", False))
            eff_hard_stop = profile["hard_stop"] * float(adj["hard_stop_mult"])
            eff_atr_mult = profile["atr_mult"] * float(adj["atr_stop_mult_scale"])
            tp_scale = float(adj["take_profit_scale"])

            if is_held:
                hard_stop = avg_cost * (1.0 - eff_hard_stop)
                atr_stop = max(0.01, float(q["prev_close"]) - eff_atr_mult * atr14)
                stop_loss = round(max(hard_stop, atr_stop), 3)
                take_profit = round(max(avg_cost * (1.0 + 0.12 * tp_scale), float(q["prev_close"]) + 2.8 * tp_scale * atr14), 3)
            else:
                stop_loss = round(max(live_px * (1.0 - eff_hard_stop), live_px - eff_atr_mult * atr14), 3)
                take_profit = round(max(live_px * (1.0 + 0.10 * tp_scale), live_px + 3.0 * tp_scale * atr14), 3)

            dist_stop_pct = round(((live_px / stop_loss) - 1.0) * 100.0, 2) if stop_loss > 0 else 99.0
            dist_tp_pct = round(((take_profit / live_px) - 1.0) * 100.0, 2) if live_px > 0 else 99.0

            status_badge = "安全持有" if is_held else ("多头观察" if live_px > ma20 else "弱势观望")
            status_level = "ok"
            live_advice = "当前走势在安全区间，无需操作" if is_held else "未到确认买点，耐心等待"

            if is_held:
                if adj.get("force_exit_if_held") or cat_veto:
                    status_badge = "突发重大利空 · 建议卖出"
                    status_level = "danger"
                    live_advice = f"实时抓到重大利空（{cat_live.get('veto_reason') or cat_label}），建议优先卖出避险！"
                    triggered_alerts.append(
                        {
                            "key": f"catalyst_veto:{sym}",
                            "level": "danger",
                            "symbol": sym,
                            "name": name,
                            "title": f"【利空排雷】{name}({sym}) 突发重大利空",
                            "message": (
                                f"情况：实时抓到重大利空（{cat_live.get('veto_reason') or cat_label}），现价 {live_px:.2f}。\n"
                                f"建议：优先卖出避险，严禁补仓。"
                            ),
                        }
                    )
                if live_px <= stop_loss:
                    status_badge = "触发止损 · 建议卖出"
                    status_level = "danger"
                    live_advice = f"现价 {live_px:.2f} 已跌破止损位 {stop_loss:.2f}（盈亏 {pnl_pct:+.1f}%，{cat_label}），建议果断卖出止损！"
                    triggered_alerts.append(
                        {
                            "key": f"stop_hit:{sym}",
                            "level": "danger",
                            "symbol": sym,
                            "name": name,
                            "title": f"【卖出】{name}({sym}) 跌破止损 {stop_loss:.2f}",
                            "message": (
                                f"情况：现价 {live_px:.2f}（{pct_chg:+.2f}%，盈亏 {pnl_pct:+.1f}%）破止损 {stop_loss:.2f}｜{cat_label}｜大盘 {sh_pct:+.2f}%。\n"
                                f"建议：立即卖出止损，控制亏损。"
                            ),
                        }
                    )
                elif 0 < dist_stop_pct <= pre_buf:
                    status_badge = "逼近止损 · 提前预备"
                    status_level = "warn"
                    live_advice = f"距离止损位 {stop_loss:.2f} 仅差 {dist_stop_pct:.2f}%，请提前打开券商 App 做好卖出准备！"
                    triggered_alerts.append(
                        {
                            "key": f"stop_pre:{sym}",
                            "level": "warn",
                            "symbol": sym,
                            "name": name,
                            "title": f"【预备】{name}({sym}) 逼近止损 {stop_loss:.2f}",
                            "message": (
                                f"情况：现价 {live_px:.2f}（{pct_chg:+.2f}%），距止损 {stop_loss:.2f} 仅差 {dist_stop_pct:.1f}%，大盘 {sh_pct:+.2f}%。\n"
                                f"建议：打开交易软件盯盘，跌破 {stop_loss:.2f} 即卖。"
                            ),
                        }
                    )
                elif live_px >= take_profit:
                    status_badge = "到达止盈 · 建议卖出"
                    status_level = "buy"
                    live_advice = f"现价 {live_px:.2f} 已达止盈位 {take_profit:.2f}（浮盈 {pnl_pct:+.1f}%），建议分批卖出落袋！"
                    triggered_alerts.append(
                        {
                            "key": f"tp_hit:{sym}",
                            "level": "buy",
                            "symbol": sym,
                            "name": name,
                            "title": f"【止盈】{name}({sym}) 到达目标 {take_profit:.2f}",
                            "message": (
                                f"情况：现价 {live_px:.2f}（浮盈 {pnl_pct:+.1f}%），已达目标位 {take_profit:.2f}。\n"
                                f"建议：分批卖出落袋，剩余仓位上移止损保本。"
                            ),
                        }
                    )
                elif 0 < dist_tp_pct <= pre_buf:
                    status_badge = "接近止盈 · 观察"
                    status_level = "info"
                    live_advice = f"距离目标止盈位 {take_profit:.2f} 仅差 {dist_tp_pct:.2f}%，可准备分批兑现。"
                    triggered_alerts.append(
                        {
                            "key": f"tp_pre:{sym}",
                            "level": "info",
                            "symbol": sym,
                            "name": name,
                            "title": f"【接近止盈】{name}({sym}) 现价 {live_px:.2f}",
                            "message": f"{name}({sym}) 距离目标价 {take_profit:.2f} 仅差 {dist_tp_pct:.2f}%。",
                        }
                    )

                if in_tail and live_px < ma20 * 0.99:
                    status_badge = "尾盘破20日线 · 建议卖出"
                    status_level = "danger"
                    live_advice = f"尾盘确认跌破 20 日生命线({ma20:.2f})，右侧趋势破坏，建议尾盘卖出避险。"
                    triggered_alerts.append(
                        {
                            "key": f"tail_sell:{sym}",
                            "level": "danger",
                            "symbol": sym,
                            "name": name,
                            "title": f"【尾盘卖】{name}({sym}) 跌破20日线",
                            "message": (
                                f"情况：尾盘现价 {live_px:.2f} 跌破20日线({ma20:.2f})，大盘 {sh_pct:+.2f}%。\n"
                                f"建议：尾盘卖出或减仓避险。"
                            ),
                        }
                    )
            else:
                if is_etf_rotation_mode:
                    status_badge = "ETF多头观察" if live_px > ma20 else "ETF破20日线·观望"
                    status_level = "ok" if live_px > ma20 else "info"
                    live_advice = "两周ETF轮动模式：平时安静守候，仅在每10个交易日调仓日或持仓破位时提醒。"
                elif in_tail and (not cat_veto) and float(adj["position_scale"]) > 0.0 and live_px > ma20 and ema_bull and sh_pct > -1.0:
                    status_badge = "尾盘确认 · 建议关注买点"
                    status_level = "buy"
                    live_advice = f"尾盘站稳 20 日线({ma20:.2f})且{cat_label}、大盘稳定({sh_pct:+.2f}%)，符合开仓条件，止损参考 {stop_loss:.2f}。"
                    triggered_alerts.append(
                        {
                            "key": f"tail_buy:{sym}",
                            "level": "buy",
                            "symbol": sym,
                            "name": name,
                            "title": f"【尾盘买】{name}({sym}) 站稳多头({cat_label})",
                            "message": (
                                f"情况：尾盘现价 {live_px:.2f}（{pct_chg:+.2f}%）站稳20日线｜{cat_label}｜大盘 {sh_pct:+.2f}%。\n"
                                f"建议：可分批买入，止损 {stop_loss:.2f}，目标 {take_profit:.2f}。"
                            ),
                        }
                    )
                elif pct_chg >= 3.0 and live_px > ma20 and sh_pct > -0.5:
                    status_badge = "盘中走强 · 等尾盘确认"
                    status_level = "info"
                    live_advice = f"盘中走强({pct_chg:+.2f}%)并站稳 20 日线，暂不追高，等 14:40 尾盘确认。"
                    triggered_alerts.append(
                        {
                            "key": f"pre_buy:{sym}",
                            "level": "info",
                            "symbol": sym,
                            "name": name,
                            "title": f"【强势观察】{name}({sym}) 盘中 {pct_chg:+.2f}%",
                            "message": f"{name}({sym}) 盘中走强，建议等 14:40 后确认是否买进。",
                        }
                    )

            # Proactive trend-start advance forecast (stock mode only; silenced in biweekly ETF rotation mode)
            tf_key = f"trend_forecast:{sym}"
            is_rising_trend = pct_chg >= 1.5 and live_px > ma20 and ema_bull and sh_pct > -1.0
            is_falling_trend = pct_chg <= -1.8
            if (not is_etf_rotation_mode) and (is_rising_trend or is_falling_trend) and self._can_send(tf_key, 180, cur_dt):
                if mock_quotes is None:
                    cat_live = self._get_daily_catalyst(sym, stock_name=name, force_refresh=True)
                    adj = cat_live.get("strategy_adjustment") or adj
                    cat_label = str(cat_live.get("sentiment_label") or cat_label)
                    cat_veto = bool(cat_live.get("veto_buy", False))
                    eff_hard_stop = profile["hard_stop"] * float(adj["hard_stop_mult"])
                    eff_atr_mult = profile["atr_mult"] * float(adj["atr_stop_mult_scale"])
                    tp_scale = float(adj["take_profit_scale"])
                    if is_held:
                        stop_loss = round(max(avg_cost * (1.0 - eff_hard_stop), float(q["prev_close"]) - eff_atr_mult * atr14), 2)
                        take_profit = round(max(avg_cost * (1.0 + 0.12 * tp_scale), float(q["prev_close"]) + 2.8 * tp_scale * atr14), 2)
                    else:
                        stop_loss = round(max(live_px * (1.0 - eff_hard_stop), live_px - eff_atr_mult * atr14), 2)
                        take_profit = round(max(live_px * (1.0 + 0.10 * tp_scale), live_px + 3.0 * tp_scale * atr14), 2)

                buy_below = round(max(ma20 * 1.005, min(live_px * 0.985, ma5)), 2)
                if cat_veto or float(adj["position_scale"]) <= 0.0:
                    tf_buy = "检测到重大利空，严禁买进或补仓"
                elif is_falling_trend and (live_px < ma20 or float(adj["position_scale"]) < 0.8):
                    tf_buy = f"走弱且消息面{cat_label}，暂不抄底，等站稳 {max(ma20, ma5):.2f} 再看"
                elif is_falling_trend:
                    tf_buy = f"无利空健康回踩，跌到 {buy_below:.2f} 附近企稳可低吸（破 {ma20:.2f} 放弃）"
                else:
                    tf_buy = f"回踩跌到 {buy_below:.2f} 以下可分批买进（勿追高）"

                dir_tag = "走强" if is_rising_trend else "走弱"
                triggered_alerts.append(
                    {
                        "key": tf_key,
                        "level": "buy" if is_rising_trend else "warn",
                        "symbol": sym,
                        "name": name,
                        "title": f"【趋势预判】{name}({sym}) {dir_tag}({pct_chg:+.1f}%)｜{cat_label}",
                        "message": (
                            f"情况：现价 {live_px:.2f}（{pct_chg:+.2f}%），实时核查消息面为「{cat_label}」，大盘 {sh_pct:+.2f}%。\n"
                            f"• 买点：{tf_buy}\n"
                            f"• 卖点：涨到 {take_profit:.2f} 以上分批卖｜跌破 {stop_loss:.2f} 止损"
                        ),
                    }
                )

            # Secondary sharp-move alerts (filtered out when actionable_only=True)
            if pct_chg <= drop_th:
                triggered_alerts.append(
                    {
                        "key": f"drop_move:{sym}",
                        "level": "danger",
                        "symbol": sym,
                        "name": name,
                        "title": f"【盘中急跌】{name}({sym}) {pct_chg:+.2f}%",
                        "message": f"{name}({sym}) 现价 {live_px:.2f}（{pct_chg:+.2f}%），止损参考 {stop_loss:.2f}。",
                    }
                )
            elif pct_chg >= surge_th:
                triggered_alerts.append(
                    {
                        "key": f"surge_move:{sym}",
                        "level": "buy",
                        "symbol": sym,
                        "name": name,
                        "title": f"【盘中急拉】{name}({sym}) {pct_chg:+.2f}%",
                        "message": f"{name}({sym}) 现价 {live_px:.2f}（{pct_chg:+.2f}%），止盈参考 {take_profit:.2f}。",
                    }
                )

            stocks_view.append(
                {
                    "symbol": sym,
                    "name": name,
                    "is_held": is_held,
                    "shares": shares,
                    "avg_cost": round(avg_cost, 3),
                    "price": live_px,
                    "open": q["open"],
                    "high": q["high"],
                    "low": q["low"],
                    "prev_close": q["prev_close"],
                    "pct_chg": pct_chg,
                    "pnl_pct": pnl_pct,
                    "ma5": ma5,
                    "ma20": ma20,
                    "stop_loss": stop_loss,
                    "take_profit": take_profit,
                    "dist_stop_pct": dist_stop_pct,
                    "dist_tp_pct": dist_tp_pct,
                    "status_badge": status_badge,
                    "status_level": status_level,
                    "live_advice": live_advice,
                    "quote_time": q["quote_time"],
                    "source": q["source"],
                }
            )

        # Apply actionable-only noise filter + cooldown deduplication
        actionable_only = bool(settings.get("actionable_only", True))
        can_push_now = force_push or (not settings.get("only_trading_hours", True)) or in_session
        cooldown_min = int(settings.get("cooldown_minutes", 45))
        pushed_this_tick: List[Dict[str, Any]] = []

        if premarket_pushed and premarket_pushed.get("pushed"):
            pushed_this_tick.append(
                {
                    "key": f"premarket:{today_str}",
                    "level": "info",
                    "symbol": "ALL",
                    "name": "盘前策略",
                    "title": premarket_pushed["title"],
                    "channels": premarket_pushed["pushed"]["summary"],
                }
            )
        if postmarket_pushed and postmarket_pushed.get("pushed"):
            pushed_this_tick.append(
                {
                    "key": f"postmarket:{today_str}",
                    "level": "info",
                    "symbol": "ALL",
                    "name": "盘后复盘",
                    "title": postmarket_pushed["title"],
                    "channels": postmarket_pushed["pushed"]["summary"],
                }
            )

        for alert in triggered_alerts:
            if actionable_only and not self._is_actionable(alert["key"]):
                continue
            if not can_push_now:
                continue
            if not force_push and not self._can_send(alert["key"], cooldown_min, cur_dt):
                continue
            dispatch_res = dispatch_notification(alert["title"], alert["message"], settings)
            self._last_sent[alert["key"]] = cur_dt
            self.store.add_alert_log(
                alert_key=alert["key"],
                level=alert["level"],
                symbol=alert["symbol"],
                name=alert["name"],
                title=alert["title"],
                message=alert["message"],
                channels=dispatch_res["summary"],
            )
            pushed_this_tick.append({**alert, "channels": dispatch_res["summary"]})

        snapshot = {
            "checked_at": cur_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "is_running": self.is_running,
            "in_trading_session": in_session,
            "session_label": session_label,
            "in_tail_window": in_tail,
            "actionable_only": actionable_only,
            "market_mood": market_mood,
            "indices": indices_view,
            "stocks": stocks_view,
            "pushed_now": pushed_this_tick,
            "pending_alerts_count": len(triggered_alerts),
            "alert_logs": self.store.get_alert_logs(limit=40),
        }
        self._latest_snapshot = snapshot
        return snapshot

    def get_status(self) -> Dict[str, Any]:
        if self._latest_snapshot is None:
            return self.run_once(force_push=False)
        snap = dict(self._latest_snapshot)
        snap["is_running"] = self.is_running
        snap["alert_logs"] = self.store.get_alert_logs(limit=40)
        return snap


MONITOR_SERVICE = IntradayMonitorService()
