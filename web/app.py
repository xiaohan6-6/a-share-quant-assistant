"""Flask web application exposing backtest, daily signals, comparison, and paper trading APIs."""

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from cli import run_backtest_pipeline
from config import DEFAULT_INITIAL_CAPITAL
from quant.catalysts import analyze_stock_catalysts
from quant.data.universe import DEFAULT_ETF_POOL, DEFAULT_STOCK_POOL
from quant.decision import RISK_PROFILES, generate_daily_decision
from quant.monitor import MONITOR_SERVICE
from quant.notifier import MonitorStore, dispatch_notification
from quant.paper_trade import PaperTradingAccount
from quant.screener import scan_market_opportunities
from quant.signals import generate_daily_signals
from quant.strategies import list_strategies


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates")
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    CORS(app)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/meta", methods=["GET"])
    def api_meta():
        acct = PaperTradingAccount()
        return jsonify(
            {
                "strategies": list_strategies(),
                "etf_pool": [
                    {"symbol": x.symbol, "name": x.name, "category": x.category}
                    for x in DEFAULT_ETF_POOL
                ],
                "stock_pool": [
                    {"symbol": x.symbol, "name": x.name, "category": x.category}
                    for x in DEFAULT_STOCK_POOL
                ],
                "risk_profiles": {k: v["label"] for k, v in RISK_PROFILES.items()},
                "watchlist": acct.get_watchlist(),
                "default_capital": DEFAULT_INITIAL_CAPITAL,
            }
        )

    @app.route("/api/decision", methods=["POST"])
    def api_decision():
        payload = request.get_json(silent=True) or {}
        try:
            custom_raw = payload.get("symbols") or ""
            custom_list = (
                [s.strip() for s in custom_raw.split(",") if s.strip()]
                if isinstance(custom_raw, str)
                else list(custom_raw)
            )
            report = generate_daily_decision(
                pool=payload.get("pool", "stock"),
                custom_symbols=custom_list or None,
                risk_style=payload.get("risk_style", "balanced"),
                max_holdings=int(payload.get("max_holdings", 3)),
                source=payload.get("source", "auto"),
                refresh=bool(payload.get("refresh", False)),
            )
            return jsonify({"ok": True, "data": report})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/decision/execute", methods=["POST"])
    def api_decision_execute():
        payload = request.get_json(silent=True) or {}
        sell_orders = payload.get("sell_orders") or []
        buy_orders = payload.get("buy_orders") or []
        acct = PaperTradingAccount()
        executed = []
        try:
            for s in sell_orders:
                acct.place_order(
                    symbol=str(s["symbol"]),
                    side="SELL",
                    shares=int(s["shares"]),
                    price=float(s["ref_price"]),
                    note=f"决策卖出: {s.get('reason', '')[:40]}",
                )
                executed.append(f"卖出 {s['symbol']} {s['shares']}股")
            for b in buy_orders:
                try:
                    acct.place_order(
                        symbol=str(b["symbol"]),
                        side="BUY",
                        shares=int(b["shares"]),
                        price=float(b["ref_price"]),
                        note="决策买入",
                    )
                    executed.append(f"买入 {b['symbol']} {b['shares']}股")
                except ValueError:
                    continue
            return jsonify({"ok": True, "executed": executed, "account": acct.get_summary()})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/watchlist", methods=["GET", "POST"])
    def api_watchlist():
        acct = PaperTradingAccount()
        if request.method == "GET":
            return jsonify({"ok": True, "watchlist": acct.get_watchlist()})
        payload = request.get_json(silent=True) or {}
        raw = payload.get("symbols") or ""
        syms = [s.strip() for s in raw.replace("，", ",").split(",") if s.strip()] if isinstance(raw, str) else list(raw)
        saved = acct.set_watchlist(syms)
        return jsonify({"ok": True, "watchlist": saved})

    @app.route("/api/portfolio/cash", methods=["POST"])
    def api_portfolio_cash():
        payload = request.get_json(silent=True) or {}
        acct = PaperTradingAccount()
        try:
            summary = acct.set_cash(float(payload.get("cash", 0)))
            return jsonify({"ok": True, "data": summary})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/portfolio/position", methods=["POST"])
    def api_portfolio_position():
        payload = request.get_json(silent=True) or {}
        acct = PaperTradingAccount()
        try:
            summary = acct.upsert_position(
                symbol=str(payload["symbol"]),
                shares=int(payload["shares"]),
                avg_cost=float(payload["avg_cost"]),
                last_price=float(payload.get("last_price") or payload["avg_cost"]),
            )
            return jsonify({"ok": True, "data": summary})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/portfolio/position/delete", methods=["POST"])
    def api_portfolio_position_delete():
        payload = request.get_json(silent=True) or {}
        acct = PaperTradingAccount()
        summary = acct.delete_position(str(payload["symbol"]))
        return jsonify({"ok": True, "data": summary})

    # ================ INTRADAY REAL-TIME MONITOR & NOTIFIER ================
    @app.route("/api/monitor/status", methods=["GET"])
    def api_monitor_status():
        try:
            snap = MONITOR_SERVICE.get_status()
            return jsonify({"ok": True, "data": snap})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/monitor/tick", methods=["POST"])
    def api_monitor_tick():
        payload = request.get_json(silent=True) or {}
        try:
            snap = MONITOR_SERVICE.run_once(force_push=bool(payload.get("force_push", False)))
            return jsonify({"ok": True, "data": snap})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/monitor/start", methods=["POST"])
    def api_monitor_start():
        snap = MONITOR_SERVICE.start()
        return jsonify({"ok": True, "data": snap})

    @app.route("/api/monitor/stop", methods=["POST"])
    def api_monitor_stop():
        snap = MONITOR_SERVICE.stop()
        return jsonify({"ok": True, "data": snap})

    @app.route("/api/monitor/settings", methods=["GET", "POST"])
    def api_monitor_settings():
        store = MonitorStore()
        if request.method == "GET":
            return jsonify({"ok": True, "data": store.get_settings()})
        payload = request.get_json(silent=True) or {}
        try:
            saved = store.save_settings(payload)
            return jsonify({"ok": True, "data": saved})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/monitor/test_push", methods=["POST"])
    def api_monitor_test_push():
        payload = request.get_json(silent=True) or {}
        store = MonitorStore()
        settings = store.save_settings(payload) if payload else store.get_settings()
        title = "【测试通知】A股量化盯盘助手连接成功"
        content = (
            "这是一条来自你本地 A股量化盯盘助手 的测试消息！\n"
            "当你看到这条消息，说明手机推送通道已打通，盘中触发止损/止盈/大盘预警时你会第一时间收到提醒。"
        )
        res = dispatch_notification(title, content, settings)
        store.add_alert_log(
            alert_key="test_push",
            level="info",
            symbol="TEST",
            name="系统测试",
            title=title,
            message=content,
            channels=res["summary"],
        )
        return jsonify({"ok": True, "data": res})

    @app.route("/api/monitor/logs/clear", methods=["POST"])
    def api_monitor_logs_clear():
        MonitorStore().clear_alert_logs()
        return jsonify({"ok": True})

    @app.route("/api/monitor/premarket", methods=["POST"])
    def api_monitor_premarket():
        payload = request.get_json(silent=True) or {}
        try:
            plan = MONITOR_SERVICE.generate_premarket_plan(push=bool(payload.get("push", False)))
            return jsonify({"ok": True, "data": plan})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    # ================ FULL A-SHARE SCREENER & CATALYST INTEL ================
    @app.route("/api/screener", methods=["POST"])
    def api_screener():
        payload = request.get_json(silent=True) or {}
        try:
            report = scan_market_opportunities(
                top_n=int(payload.get("top_n", 6)),
                min_mcap_yi=float(payload.get("min_mcap_yi", 80.0)),
                min_amount_yi=float(payload.get("min_amount_yi", 1.5)),
                max_pe=float(payload.get("max_pe", 90.0)),
                max_price=float(payload.get("max_price", 15.0)),
                main_board_only=bool(payload.get("main_board_only", True)),
                source=str(payload.get("source", "auto")),
            )
            return jsonify({"ok": True, "data": report})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/catalysts/<symbol>", methods=["GET"])
    def api_catalysts(symbol: str):
        try:
            rep = analyze_stock_catalysts(symbol, include_news=True)
            return jsonify({"ok": True, "data": rep})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/backtest", methods=["POST"])
    def api_backtest():
        payload = request.get_json(silent=True) or {}
        try:
            custom_raw = payload.get("symbols") or ""
            custom_list = (
                [s.strip() for s in custom_raw.split(",") if s.strip()]
                if isinstance(custom_raw, str)
                else list(custom_raw)
            )
            result = run_backtest_pipeline(
                strategy_name=payload.get("strategy", "etf_rotation"),
                pool=payload.get("pool", "etf"),
                symbols=custom_list or None,
                start_date=payload.get("start_date") or "2023-01-01",
                end_date=payload.get("end_date") or None,
                capital=float(payload.get("capital", DEFAULT_INITIAL_CAPITAL)),
                source=payload.get("source", "auto"),
                enable_stop_loss=bool(payload.get("enable_stop_loss", True)),
                refresh=bool(payload.get("refresh", False)),
                params=payload.get("params") or None,
            )
            return jsonify({"ok": True, "data": result.to_api_dict()})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/compare", methods=["POST"])
    def api_compare():
        payload = request.get_json(silent=True) or {}
        try:
            pool_mode = payload.get("pool", "auto")
            start_date = payload.get("start_date") or "2023-01-01"
            end_date = payload.get("end_date") or None
            capital = float(payload.get("capital", DEFAULT_INITIAL_CAPITAL))
            source = payload.get("source", "auto")

            rows = []
            for st in list_strategies():
                pool = st["recommended_pool"] if pool_mode == "auto" else pool_mode
                res = run_backtest_pipeline(
                    strategy_name=st["name"],
                    pool=pool,
                    start_date=start_date,
                    end_date=end_date,
                    capital=capital,
                    source=source,
                )
                rows.append(
                    {
                        "strategy_name": st["name"],
                        "strategy_label": st["label"],
                        "pool": pool,
                        "metrics": res.metrics,
                        "dates": [d.strftime("%Y-%m-%d") for d in res.equity_curve.index],
                        "equity": [round(float(v), 2) for v in res.equity_curve.values],
                    }
                )
            rows.sort(key=lambda r: r["metrics"].get("sharpe_ratio", -99), reverse=True)
            return jsonify({"ok": True, "data": rows})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/signals", methods=["POST"])
    def api_signals():
        payload = request.get_json(silent=True) or {}
        try:
            custom_raw = payload.get("symbols") or ""
            custom_list = (
                [s.strip() for s in custom_raw.split(",") if s.strip()]
                if isinstance(custom_raw, str)
                else list(custom_raw)
            )
            report = generate_daily_signals(
                strategy_name=payload.get("strategy", "etf_rotation"),
                pool=payload.get("pool", "etf"),
                custom_symbols=custom_list or None,
                capital=float(payload.get("capital", DEFAULT_INITIAL_CAPITAL)),
                source=payload.get("source", "auto"),
                refresh=bool(payload.get("refresh", False)),
                params=payload.get("params") or None,
            )
            return jsonify({"ok": True, "data": report})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/paper", methods=["GET"])
    def api_paper_get():
        acct = PaperTradingAccount()
        return jsonify({"ok": True, "data": acct.get_summary()})

    @app.route("/api/paper/reset", methods=["POST"])
    def api_paper_reset():
        payload = request.get_json(silent=True) or {}
        acct = PaperTradingAccount()
        summary = acct.reset(float(payload.get("capital", DEFAULT_INITIAL_CAPITAL)))
        return jsonify({"ok": True, "data": summary})

    @app.route("/api/paper/order", methods=["POST"])
    def api_paper_order():
        payload = request.get_json(silent=True) or {}
        acct = PaperTradingAccount()
        try:
            summary = acct.place_order(
                symbol=str(payload["symbol"]),
                side=str(payload["side"]),
                shares=int(payload["shares"]),
                price=float(payload["price"]),
                note=str(payload.get("note", "手动模拟委托")),
            )
            return jsonify({"ok": True, "data": summary})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/paper/sync_signals", methods=["POST"])
    def api_paper_sync():
        payload = request.get_json(silent=True) or {}
        signals = payload.get("signals") or []
        note = str(payload.get("note", "按每日信号一键调仓"))
        acct = PaperTradingAccount()
        try:
            summary = acct.apply_target_signals(signals, note=note)
            return jsonify({"ok": True, "data": summary})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8050, debug=False)
