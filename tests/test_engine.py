"""Unit and integration tests for the A-Share Quantitative Trading Assistant."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config import AShareCostConfig
from quant.data.providers import MarketDataService, generate_simulated_a_share
from quant.engine.backtest import BacktestConfig, BacktestEngine
from quant.engine.rules import calc_order_fee, check_price_limit, round_lots
from quant.paper_trade import PaperTradingAccount
from quant.signals import generate_daily_signals
from quant.strategies import create_strategy, list_strategies
from web.app import create_app


class TestAShareRules(unittest.TestCase):
    def test_lot_rounding(self):
        self.assertEqual(round_lots(299, 100), 200)
        self.assertEqual(round_lots(99, 100), 0)
        self.assertEqual(round_lots(-50, 100), 0)

    def test_fees_stock_vs_etf(self):
        cfg = AShareCostConfig()
        # Stock sell has 0.05% stamp duty + commission (min 5) + transfer fee
        stock_sell_fee = calc_order_fee("600519", "SELL", 100_000.0, cfg)
        self.assertAlmostEqual(stock_sell_fee, 25.0 + 1.0 + 50.0, places=2)

        # ETF sell is exempt from stamp duty and transfer fee
        etf_sell_fee = calc_order_fee("510300", "SELL", 100_000.0, cfg)
        self.assertAlmostEqual(etf_sell_fee, 25.0, places=2)

        # Small stock buy enforces minimum 5 RMB commission
        small_buy_fee = calc_order_fee("600519", "BUY", 2_000.0, cfg)
        self.assertGreaterEqual(small_buy_fee, 5.0)

    def test_price_limit_checks(self):
        # Main board ±10%
        ok_buy, _ = check_price_limit("600519", "BUY", 110.0, 100.0, True)
        self.assertFalse(ok_buy)
        ok_sell, _ = check_price_limit("600519", "SELL", 90.0, 100.0, True)
        self.assertFalse(ok_sell)
        # ChiNext ±20%: +11% should still be allowed
        ok_chinext, _ = check_price_limit("300750", "BUY", 111.0, 100.0, True)
        self.assertTrue(ok_chinext)
        blocked_chinext, _ = check_price_limit("300750", "BUY", 120.0, 100.0, True)
        self.assertFalse(blocked_chinext)


class TestBacktestEngineAndStrategies(unittest.TestCase):
    def test_next_open_execution_no_lookahead_and_limit_up_block(self):
        dates = pd.bdate_range("2024-01-02", periods=6)
        df = pd.DataFrame(
            {
                "open": [10.0, 10.0, 11.0, 10.5, 10.6, 10.8],
                "high": [10.2, 10.3, 11.0, 10.8, 10.9, 11.0],
                "low": [9.9, 9.9, 10.8, 10.4, 10.5, 10.6],
                "close": [10.0, 10.0, 11.0, 10.5, 10.7, 10.9],
                "volume": [100000] * 6,
                "amount": [1000000] * 6,
                "pct_chg": [0.0, 0.0, 10.0, -4.5, 1.9, 1.8],
            },
            index=dates,
        )
        # Signal to buy appears on day 1 close -> tries to execute on day 2 open (+10% limit up!)
        weights = pd.DataFrame({"600036": [0.0, 0.9, 0.9, 0.0, 0.0, 0.0]}, index=dates)
        engine = BacktestEngine(BacktestConfig(initial_capital=100_000.0, enable_stop_loss=False))
        res = engine.run({"600036": df}, weights, "test", "测试", benchmark_symbol="600036")
        # Day 2 open is limit up (11.0 vs prev_close 10.0), so buy must be blocked!
        self.assertTrue(any(b["side"] == "BUY" and "涨停" in b["reason"] for b in res.blocked_orders))

    def test_all_four_strategies_run_cleanly(self):
        svc = MarketDataService()
        etfs = ["510300", "510500", "159915", "510880", "518880", "511010"]
        data, sources = svc.get_universe_history(
            etfs, start_date="2023-01-01", end_date="2025-06-01", source="demo"
        )
        engine = BacktestEngine(BacktestConfig(initial_capital=100_000.0))

        for st in list_strategies():
            strat = create_strategy(st["name"])
            out = strat.generate(data)
            res = engine.run(
                data,
                out.target_weights,
                strategy_name=strat.name,
                strategy_label=strat.label,
                benchmark_symbol="510300",
                data_sources=sources,
                signal_reasons=out.reasons,
            )
            self.assertGreater(res.metrics["trading_days"], 400)
            self.assertGreater(res.metrics["final_equity"], 0)
            self.assertLessEqual(res.metrics["max_drawdown"], 0)

    def test_daily_signal_scanner(self):
        report = generate_daily_signals(
            strategy_name="etf_rotation",
            pool="etf",
            capital=100_000.0,
            source="demo",
            end_date="2025-06-01",
        )
        self.assertIn("signals", report)
        self.assertGreater(len(report["signals"]), 0)
        self.assertGreaterEqual(report["target_exposure_pct"], 0.0)
        self.assertLessEqual(report["target_exposure_pct"], 100.0)

    def test_paper_trading_account_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            acct = PaperTradingAccount(db_path=Path(tmpdir) / "paper.db", initial_capital=100_000.0)
            s1 = acct.place_order("510300", "BUY", 5000, 4.00, note="test buy")
            self.assertEqual(len(s1["positions"]), 1)
            self.assertLess(s1["cash"], 80_000.0)
            s2 = acct.place_order("510300", "SELL", 5000, 4.20, note="test sell")
            self.assertEqual(len(s2["positions"]), 0)
            self.assertGreater(s2["total_equity"], 100_900.0)

    def test_flask_web_api(self):
        app = create_app()
        client = app.test_client()

        r_meta = client.get("/api/meta")
        self.assertEqual(r_meta.status_code, 200)
        self.assertEqual(len(r_meta.get_json()["strategies"]), 4)

        r_bt = client.post(
            "/api/backtest",
            json={"strategy": "etf_rotation", "pool": "etf", "source": "demo", "start_date": "2024-01-01"},
        )
        self.assertEqual(r_bt.status_code, 200)
        payload = r_bt.get_json()
        self.assertTrue(payload["ok"])
        self.assertIn("metrics", payload["data"])

        r_sig = client.post(
            "/api/signals",
            json={"strategy": "etf_rotation", "pool": "etf", "source": "demo"},
        )
        self.assertEqual(r_sig.status_code, 200)
        self.assertTrue(r_sig.get_json()["ok"])

        r_dec = client.post(
            "/api/decision",
            json={"pool": "stock", "risk_style": "balanced", "max_holdings": 3, "source": "demo"},
        )
        self.assertEqual(r_dec.status_code, 200)
        dec_payload = r_dec.get_json()
        self.assertTrue(dec_payload["ok"])
        self.assertIn("headline", dec_payload["data"])
        self.assertIn("buy_orders", dec_payload["data"])
        self.assertIn("sell_orders", dec_payload["data"])

    def test_daily_decision_triggers_stop_loss_sell(self):
        from quant.decision import generate_daily_decision

        with tempfile.TemporaryDirectory() as tmpdir:
            acct = PaperTradingAccount(db_path=Path(tmpdir) / "dec.db", initial_capital=100_000.0)
            # Simulate holding a stock bought way above current price -> must trigger hard stop-loss SELL
            acct.upsert_position("600519", shares=100, avg_cost=9999.0, last_price=1500.0)
            report = generate_daily_decision(
                pool="stock",
                risk_style="balanced",
                max_holdings=3,
                source="demo",
                account=acct,
                end_date="2025-06-01",
            )
            sell_syms = [s["symbol"] for s in report["sell_orders"]]
            self.assertIn("600519", sell_syms)
            self.assertIn("止损", report["sell_orders"][0]["reason"])

    def test_realtime_parser_and_intraday_monitor_alerts(self):
        from datetime import datetime
        from quant.monitor import IntradayMonitorService
        from quant.notifier import MonitorStore
        from quant.realtime import parse_tencent_snapshot

        sample = (
            'v_sh000001="1~上证指数~000001~3300.00~3370.00~3365.00~1000~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~20261211144500~-70.00~-2.08~3370.00~3295.00~0~0~500000";\n'
            'v_sh600654="1~中安科~600654~2.55~2.91~2.90~50000~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~20261211144500~-0.36~-12.37~2.90~2.55~0~0~12000";\n'
        )
        parsed = parse_tencent_snapshot(sample)
        self.assertIn("sh000001", parsed)
        self.assertIn("600654", parsed)
        self.assertAlmostEqual(parsed["600654"]["price"], 2.55, places=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "mon.db"
            acct = PaperTradingAccount(db_path=db, initial_capital=100_000.0)
            acct.upsert_position("600654", shares=10000, avg_cost=2.90, last_price=2.90)
            store = MonitorStore(db_path=db)
            store.save_settings({"enable_desktop_sound": False, "only_trading_hours": True, "cooldown_minutes": 30})
            mon = IntradayMonitorService(store=store, account=acct)

            fake_now = datetime(2026, 12, 11, 14, 45, 0)  # Friday tail window
            snap = mon.run_once(
                force_push=False,
                mock_quotes=parsed,
                now=fake_now,
                custom_anchors={"600654": {"ma5": 2.85, "ma20": 2.70, "ma60": 2.80, "atr14": 0.12, "ema_bull": 1.0, "prev_close": 2.91}},
            )
            keys = [p["key"] for p in snap["pushed_now"]]
            self.assertIn("market_drop", keys)
            self.assertIn("stop_hit:600654", keys)
            self.assertIn("tail_sell:600654", keys)

            # Second tick 1 minute later must be deduplicated by cooldown
            snap2 = mon.run_once(
                force_push=False,
                mock_quotes=parsed,
                now=datetime(2026, 12, 11, 14, 46, 0),
                custom_anchors={"600654": {"ma5": 2.85, "ma20": 2.70, "ma60": 2.80, "atr14": 0.12, "ema_bull": 1.0, "prev_close": 2.91}},
            )
            self.assertEqual(len(snap2["pushed_now"]), 0)

    def test_premarket_playbook_and_actionable_noise_filter(self):
        from datetime import datetime
        from quant.monitor import IntradayMonitorService
        from quant.notifier import MonitorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "pm.db"
            acct = PaperTradingAccount(db_path=db, initial_capital=50_000.0)
            acct.set_watchlist(["600654"])
            acct.upsert_position("600654", shares=200, avg_cost=2.90, last_price=2.91)
            store = MonitorStore(db_path=db)
            store.save_settings(
                {"enable_desktop_sound": False, "actionable_only": True, "enable_premarket_push": True}
            )
            mon = IntradayMonitorService(store=store, account=acct)
            anc = {
                "600654": {
                    "ma5": 2.84, "ma20": 2.64, "ma60": 2.81, "boll_upper": 3.15,
                    "boll_lower": 2.45, "atr14": 0.15, "rsi14": 59.6, "high20": 3.12,
                    "low20": 2.50, "ema_bull": 1.0, "prev_close": 2.91,
                }
            }
            # 09:15 pre-market tick should auto-send playbook once, and suppress noisy market_surge
            mock_q = {
                "sh000001": {"symbol": "sh000001", "name": "上证指数", "price": 3700.0, "pct_chg": 2.5, "quote_time": "09:15:00", "open": 3700.0, "high": 3700.0, "low": 3700.0, "prev_close": 3610.0, "source": "mock"},
                "600654": {"symbol": "600654", "name": "中安科", "price": 2.95, "pct_chg": 1.37, "quote_time": "09:15:00", "open": 2.95, "high": 2.95, "low": 2.95, "prev_close": 2.91, "source": "mock"},
            }
            snap1 = mon.run_once(
                force_push=False, mock_quotes=mock_q, now=datetime(2026, 12, 11, 9, 15, 0), custom_anchors=anc
            )
            keys1 = [p["key"] for p in snap1["pushed_now"]]
            self.assertIn("premarket:2026-12-11", keys1)
            self.assertNotIn("market_surge", keys1)  # Filtered out by actionable_only=True

            # Second tick at 09:16 must NOT re-send premarket playbook
            snap2 = mon.run_once(
                force_push=False, mock_quotes=mock_q, now=datetime(2026, 12, 11, 9, 16, 0), custom_anchors=anc
            )
            self.assertEqual(len(snap2["pushed_now"]), 0)

            # 15:15 post-market tick should auto-send review + tomorrow outlook once
            snap3 = mon.run_once(
                force_push=False, mock_quotes=mock_q, now=datetime(2026, 12, 11, 15, 15, 0), custom_anchors=anc
            )
            keys3 = [p["key"] for p in snap3["pushed_now"]]
            self.assertIn("postmarket:2026-12-11", keys3)

            # 15:16 must NOT re-send postmarket review
            snap4 = mon.run_once(
                force_push=False, mock_quotes=mock_q, now=datetime(2026, 12, 11, 15, 16, 0), custom_anchors=anc
            )
            self.assertEqual(len(snap4["pushed_now"]), 0)

    def test_monitor_flask_endpoints(self):
        from unittest.mock import patch

        app = create_app()
        client = app.test_client()
        with patch("quant.monitor.dispatch_notification", return_value={"results": {}, "sent_ok": [], "summary": "mock"}):
            r_set = client.get("/api/monitor/settings")
            self.assertEqual(r_set.status_code, 200)
            self.assertTrue(r_set.get_json()["ok"])
            r_st = client.get("/api/monitor/status")
            self.assertEqual(r_st.status_code, 200)
            self.assertTrue(r_st.get_json()["ok"])

    def test_overfitting_audit_module(self):
        from quant.audit import run_overfitting_audit

        rep = run_overfitting_audit(
            strategy_name="trend_following",
            symbols=["600519", "600036", "600900"],
            start_date="2023-01-01",
            end_date="2025-12-31",
            source="demo",
        )
        self.assertIn("overfit_risk", rep)
        self.assertEqual(len(rep["param_sensitivity"]), 5)
        self.assertGreaterEqual(len(rep["yearly"]), 2)

    def test_catalyst_scoring_and_severe_bearish_veto(self):
        from datetime import datetime
        from quant.catalysts import analyze_stock_catalysts

        now = datetime(2026, 12, 13)
        # Recent official severe filing -> must trigger veto_buy=True
        bad = analyze_stock_catalysts(
            "600654",
            stock_name="中安科",
            announcements_override=[
                {"date": "2026-12-05", "title": "中安科:关于收到中国证监会立案调查通知书的公告", "source": "交易所公告", "url": ""},
            ],
            news_override=[],
            now=now,
        )
        self.assertTrue(bad["veto_buy"])
        self.assertLess(bad["catalyst_score"], -15.0)
        self.assertEqual(bad["sentiment_label"], "重大利空排雷")
        self.assertTrue(bad["strategy_adjustment"]["force_exit_if_held"])
        self.assertEqual(bad["strategy_adjustment"]["position_scale"], 0.0)

        # Moderate bearish warning -> tightens stop-loss and cuts max position
        warn = analyze_stock_catalysts(
            "600654",
            stock_name="中安科",
            announcements_override=[
                {"date": "2026-12-08", "title": "中安科:关于股东拟减持股份的预披露公告", "source": "交易所公告", "url": ""},
            ],
            news_override=[],
            now=now,
        )
        self.assertFalse(warn["veto_buy"])
        self.assertEqual(warn["strategy_adjustment"]["mode"], "防御收紧模式")
        self.assertLess(warn["strategy_adjustment"]["hard_stop_mult"], 1.0)
        self.assertLess(warn["strategy_adjustment"]["position_scale"], 0.8)

        # Substantive bullish filings -> positive score, widens target & boosts sizing
        good = analyze_stock_catalysts(
            "600519",
            stock_name="贵州茅台",
            announcements_override=[
                {"date": "2026-12-08", "title": "贵州茅台:2026年业绩预增公告", "source": "交易所公告", "url": ""},
                {"date": "2026-12-06", "title": "贵州茅台:关于拟回购股份方案的公告", "source": "交易所公告", "url": ""},
            ],
            news_override=[],
            now=now,
        )
        self.assertFalse(good["veto_buy"])
        self.assertGreater(good["catalyst_score"], 8.0)
        self.assertEqual(good["strategy_adjustment"]["mode"], "利好增强模式")
        self.assertGreater(good["strategy_adjustment"]["take_profit_scale"], 1.1)
        self.assertGreater(good["strategy_adjustment"]["position_scale"], 1.0)

    def test_screener_demo_mode(self):
        from quant.screener import scan_market_opportunities

        rep = scan_market_opportunities(top_n=4, source="demo")
        self.assertIn("market_verdict", rep)
        self.assertIn("top_picks", rep)
        self.assertIn("user_holdings_mirror", rep)

    def test_biweekly_etf_rotation_schedule_and_quiet_monitor(self):
        from datetime import datetime
        from quant.etf_rotation_live import count_trading_days_since, evaluate_etf_rotation
        from quant.monitor import IntradayMonitorService
        from quant.notifier import MonitorStore

        dates = pd.bdate_range("2026-12-01", "2027-01-15")
        # Anchor day -> 0 elapsed -> rebalance day
        self.assertEqual(count_trading_days_since(dates, "2026-12-14", datetime(2026, 12, 14, 9, 3)), 0)
        # Next trading day -> 1 elapsed (not rebalance day)
        self.assertEqual(count_trading_days_since(dates, "2026-12-14", datetime(2026, 12, 15, 9, 3)), 1)
        # 10 trading days later (Mon 2026-12-28) -> 10 elapsed -> rebalance day
        self.assertEqual(count_trading_days_since(dates, "2026-12-14", datetime(2026, 12, 28, 9, 3)), 10)

        rep = evaluate_etf_rotation(
            source="demo",
            refresh=False,
            anchor_date="2026-12-14",
            now=datetime(2026, 12, 14, 14, 35),
        )
        self.assertEqual(len(rep["rankings"]), 11)
        self.assertTrue(rep["is_rebalance_day"])
        self.assertIn("基金", rep["title"])
        self.assertIn("操作提醒", rep["content"])
        self.assertIn("满7天", rep["content"])

        # Severe bearish sector headline must trigger early exit warning (even if held < 7 days!)
        rep_bad = evaluate_etf_rotation(
            source="demo",
            refresh=False,
            anchor_date="2026-12-14",
            fund_holdings=[{"fund_code": "007301", "buy_date": "2026-12-13", "amount": 1000.0}],
            headlines_override=[
                {"time": "2026-12-14 14:10", "text": "突发：美国对半导体芯片实施新一轮出口管制与制裁", "source": "测试"},
                {"time": "2026-12-14 14:12", "text": "半导体芯片板块遭遇抛售全线跳水暴跌", "source": "测试"},
            ],
            now=datetime(2026, 12, 14, 14, 35),
        )
        sell_codes = [s["fund_code"] for s in rep_bad["sell_actions"]]
        self.assertIn("007301", sell_codes)
        self.assertIn("利空", rep_bad["sell_actions"][0]["sell_reason"])
        self.assertFalse(rep_bad["sell_actions"][0]["can_sell_free"])

        # In etf_rotation mode with no held positions, intraday monitor must stay silent (no tail_buy/trend_forecast spam)
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "etf_mon.db"
            acct = PaperTradingAccount(db_path=db, initial_capital=5000.0)
            acct.set_watchlist(["510300", "518880"])
            store = MonitorStore(db_path=db)
            store.save_settings(
                {
                    "enable_desktop_sound": False,
                    "monitor_mode": "etf_rotation",
                    "enable_premarket_push": False,
                    "enable_postmarket_push": False,
                }
            )
            mon = IntradayMonitorService(store=store, account=acct)
            mock_q = {
                "sh000001": {"symbol": "sh000001", "name": "上证指数", "price": 3200.0, "pct_chg": -2.5, "quote_time": "14:45:00", "open": 3280.0, "high": 3280.0, "low": 3190.0, "prev_close": 3282.0, "source": "mock"},
                "510300": {"symbol": "510300", "name": "沪深300ETF", "price": 4.20, "pct_chg": 2.4, "quote_time": "14:45:00", "open": 4.10, "high": 4.22, "low": 4.09, "prev_close": 4.10, "source": "mock"},
                "518880": {"symbol": "518880", "name": "黄金ETF", "price": 7.70, "pct_chg": 1.8, "quote_time": "14:45:00", "open": 7.56, "high": 7.72, "low": 7.55, "prev_close": 7.56, "source": "mock"},
            }
            anc = {
                "510300": {"ma5": 4.10, "ma20": 4.00, "ma60": 3.95, "atr14": 0.06, "ema_bull": 1.0, "prev_close": 4.10},
                "518880": {"ma5": 7.55, "ma20": 7.30, "ma60": 7.10, "atr14": 0.10, "ema_bull": 1.0, "prev_close": 7.56},
            }
            snap = mon.run_once(
                force_push=False,
                mock_quotes=mock_q,
                now=datetime(2026, 12, 15, 14, 45, 0),
                custom_anchors=anc,
            )
            self.assertEqual(len(snap["pushed_now"]), 0)

    def test_ai_sim_portfolio_ledger_rules(self):
        from datetime import datetime
        from quant.sim_portfolio import build_initial_sim_ledger, step_ai_sim_portfolio

        ledger = build_initial_sim_ledger()
        fake_report = {
            "date": "2026-12-16",
            "sh_pct": 0.2,
            "is_rebalance_day": False,
            "rankings": [
                {"rank": 1, "symbol": "159928", "fund_code": "012857", "fund_short": "大消费联接C", "live_price": 0.73, "pct_chg": -1.8, "bias20_pct": 1.8, "news_score": 0.0, "news_exit_warn": False, "live_above_ma20": True, "eligible": True},
                {"rank": 2, "symbol": "512400", "fund_code": "004433", "fund_short": "有色金属联接C", "live_price": 1.33, "pct_chg": 0.5, "bias20_pct": 1.9, "news_score": 0.0, "news_exit_warn": False, "live_above_ma20": True, "eligible": True},
                {"rank": 3, "symbol": "515880", "fund_code": "007818", "fund_short": "AI通信联接C", "live_price": 0.421, "pct_chg": 2.9, "bias20_pct": 3.1, "news_score": 0.0, "news_exit_warn": False, "live_above_ma20": True, "eligible": True},
            ],
        }
        res = step_ai_sim_portfolio(ledger, fake_report, commit_trades=True, now=datetime(2026, 12, 16, 14, 30))
        self.assertEqual(len(res["holdings_view"]), 3)
        self.assertAlmostEqual(res["total_injected"], 3000.0, places=2)
        self.assertAlmostEqual(res["cash"], 0.0, places=2)
        self.assertIn("有色金属联接C", res["summary_block"])
        self.assertIn("AI 模拟盘对照", res["summary_block"])


if __name__ == "__main__":
    unittest.main()
