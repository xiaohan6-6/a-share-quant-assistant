"""Command-line interface for the A-Share Quantitative Trading Assistant."""

import argparse
from datetime import datetime, timedelta
from typing import List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import DEFAULT_BENCHMARK_SYMBOL, DEFAULT_HOST, DEFAULT_INITIAL_CAPITAL, DEFAULT_PORT
from quant.data.providers import MarketDataService
from quant.decision import generate_daily_decision
from quant.engine.backtest import BacktestConfig, BacktestEngine
from quant.paper_trade import PaperTradingAccount
from quant.signals import generate_daily_signals, resolve_pool
from quant.strategies import create_strategy, list_strategies

console = Console()


def run_backtest_pipeline(
    strategy_name: str = "etf_rotation",
    pool: str = "etf",
    symbols: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    capital: float = DEFAULT_INITIAL_CAPITAL,
    source: str = "auto",
    enable_stop_loss: bool = True,
    refresh: bool = False,
    params: Optional[dict] = None,
):
    end_str = end_date or datetime.now().strftime("%Y-%m-%d")
    start_str = start_date or (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
    target_syms = resolve_pool(pool, symbols)

    # Ensure benchmark is fetched for comparison
    fetch_syms = list(dict.fromkeys(target_syms + [DEFAULT_BENCHMARK_SYMBOL]))
    svc = MarketDataService()
    all_data, sources = svc.get_universe_history(
        fetch_syms, start_date=start_str, end_date=end_str, source=source, refresh=refresh
    )
    strat_data = {s: all_data[s] for s in target_syms if s in all_data}
    if not strat_data:
        raise RuntimeError("未能获取到策略标的的历史行情数据")

    strategy = create_strategy(strategy_name, params=params)
    output = strategy.generate(strat_data)

    # Pass benchmark data into engine if present
    engine_data = dict(strat_data)
    if DEFAULT_BENCHMARK_SYMBOL in all_data and DEFAULT_BENCHMARK_SYMBOL not in engine_data:
        engine_data[DEFAULT_BENCHMARK_SYMBOL] = all_data[DEFAULT_BENCHMARK_SYMBOL]

    engine = BacktestEngine(
        BacktestConfig(initial_capital=capital, enable_stop_loss=enable_stop_loss)
    )
    result = engine.run(
        market_data=engine_data,
        target_weights_df=output.target_weights,
        strategy_name=strategy.name,
        strategy_label=strategy.label,
        benchmark_symbol=DEFAULT_BENCHMARK_SYMBOL if DEFAULT_BENCHMARK_SYMBOL in engine_data else target_syms[0],
        data_sources={s: sources.get(s, "unknown") for s in target_syms},
        signal_reasons=output.reasons,
    )
    return result


def cmd_backtest(args: argparse.Namespace) -> None:
    custom = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    result = run_backtest_pipeline(
        strategy_name=args.strategy,
        pool=args.pool,
        symbols=custom,
        start_date=args.start,
        end_date=args.end,
        capital=args.capital,
        source=args.source,
        enable_stop_loss=not args.no_stop_loss,
        refresh=args.refresh,
    )
    m = result.metrics
    src_set = sorted(set(result.data_sources.values()))
    console.print(
        Panel.fit(
            f"[bold cyan]{result.strategy_label}[/bold cyan] ({result.strategy_name})\n"
            f"数据源: {', '.join(src_set)} | 交易日: {m['trading_days']} 天 | 初始资金: ¥{m['initial_capital']:,.0f}",
            title="A股量化回测报告",
        )
    )

    tbl = Table(show_header=True, header_style="bold magenta")
    tbl.add_column("核心指标", style="cyan")
    tbl.add_column("数值", justify="right")
    tbl.add_column("风控/交易指标", style="cyan")
    tbl.add_column("数值", justify="right")

    tbl.add_row("累计收益率", f"{m['total_return']:+.2f}%", "最大回撤", f"{m['max_drawdown']:.2f}%")
    tbl.add_row("年化收益 (CAGR)", f"{m['cagr']:+.2f}%", "最长回撤修复", f"{m['max_dd_days']} 交易日")
    tbl.add_row("基准收益 (沪深300ETF)", f"{m['benchmark_return']:+.2f}%", "胜率 (平仓)", f"{m['win_rate']:.1f}%")
    tbl.add_row("超额收益 (Alpha)", f"{m['excess_return']:+.2f}%", "盈亏比 (PF)", f"{m['profit_factor']:.2f}")
    tbl.add_row("夏普比率 (Sharpe)", f"{m['sharpe_ratio']:.2f}", "总成交笔数", f"{m['trade_count']} 笔")
    tbl.add_row("卡玛比率 (Calmar)", f"{m['calmar_ratio']:.2f}", "累计交易费用", f"¥{m['total_fees']:,.2f}")
    tbl.add_row("期末资产", f"¥{m['final_equity']:,.2f}", "年化波动率", f"{m['annual_volatility']:.2f}%")
    console.print(tbl)

    if result.trades:
        t_tbl = Table(title="最近 10 笔模拟成交记录")
        for col in ("日期", "代码", "名称", "方向", "股数", "成交价", "手续费", "平仓盈亏", "原因"):
            t_tbl.add_column(col)
        for tr in result.trades[-10:]:
            color = "red" if tr.side == "BUY" else "green"
            t_tbl.add_row(
                tr.date,
                tr.symbol,
                tr.name,
                f"[{color}]{tr.side}[/{color}]",
                str(tr.shares),
                f"{tr.price:.3f}",
                f"{tr.fee:.2f}",
                f"{tr.realized_pnl:+.2f}" if tr.side == "SELL" else "-",
                tr.reason,
            )
        console.print(t_tbl)


def cmd_compare(args: argparse.Namespace) -> None:
    tbl = Table(title=f"A股 4 大策略横向回测对比 (标的池: {args.pool} | 数据源: {args.source})")
    for col in ("策略", "累计收益", "年化收益", "基准收益", "夏普比", "最大回撤", "胜率", "交易次数"):
        tbl.add_column(col, justify="right" if col != "策略" else "left")

    for st in list_strategies():
        pool_to_use = args.pool if args.pool != "auto" else st["recommended_pool"]
        res = run_backtest_pipeline(
            strategy_name=st["name"],
            pool=pool_to_use,
            start_date=args.start,
            end_date=args.end,
            capital=args.capital,
            source=args.source,
        )
        m = res.metrics
        tbl.add_row(
            f"{st['label']} ({pool_to_use})",
            f"{m['total_return']:+.2f}%",
            f"{m['cagr']:+.2f}%",
            f"{m['benchmark_return']:+.2f}%",
            f"{m['sharpe_ratio']:.2f}",
            f"{m['max_drawdown']:.2f}%",
            f"{m['win_rate']:.1f}%",
            str(m["trade_count"]),
        )
    console.print(tbl)


def cmd_scan(args: argparse.Namespace) -> None:
    custom = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    report = generate_daily_signals(
        strategy_name=args.strategy,
        pool=args.pool,
        custom_symbols=custom,
        capital=args.capital,
        source=args.source,
        refresh=args.refresh,
    )
    console.print(
        Panel.fit(
            f"策略: [bold cyan]{report['strategy_label']}[/bold cyan] | 数据截止: {report['as_of_date']}\n"
            f"市场温度: [bold yellow]{report['market_regime']}[/bold yellow] (趋势达标率 {report['breadth_pct']}%) | "
            f"建议总仓位: {report['target_exposure_pct']}% | 现金预留: {report['cash_reserve_pct']}%\n"
            f"策略解读: {report['summary_reason']}",
            title="每日盘后交易信号雷达",
        )
    )
    tbl = Table()
    for col in ("代码", "名称", "操作建议", "最新价", "目标仓位", "建议股数", "ATR止损价", "20日涨幅", "说明"):
        tbl.add_column(col)
    for item in report["signals"]:
        tbl.add_row(
            item["symbol"],
            item["name"],
            item["action"],
            f"{item['close']:.3f}",
            f"{item['target_weight_pct']:.1f}%",
            str(item["suggested_shares"]),
            f"{item['stop_loss']:.3f}",
            f"{item['ret_20d']:+.2f}%",
            item["note"],
        )
    console.print(tbl)


def cmd_paper(args: argparse.Namespace) -> None:
    acct = PaperTradingAccount()
    if args.reset:
        summary = acct.reset(args.capital)
        console.print(f"[green]模拟盘已重置，初始资金 ¥{summary['initial_capital']:,.2f}[/green]")
        return
    summary = acct.get_summary()
    console.print(
        Panel.fit(
            f"总资产: [bold cyan]¥{summary['total_equity']:,.2f}[/bold cyan] "
            f"(累计收益 {summary['total_return_pct']:+.2f}%)\n"
            f"可用现金: ¥{summary['cash']:,.2f} | 持仓市值: ¥{summary['market_value']:,.2f} "
            f"| 仓位: {summary['exposure_pct']:.1f}%",
            title="A股模拟盘账本",
        )
    )
    if summary["positions"]:
        tbl = Table(title="当前持仓")
        for col in ("代码", "名称", "持仓股数", "成本价", "最新价", "市值", "浮动盈亏"):
            tbl.add_column(col)
        for p in summary["positions"]:
            tbl.add_row(
                p["symbol"],
                p["name"],
                str(p["shares"]),
                f"{p['avg_cost']:.3f}",
                f"{p['last_price']:.3f}",
                f"¥{p['market_value']:,.2f}",
                f"¥{p['unrealized_pnl']:+,.2f} ({p['unrealized_pnl_pct']:+.2f}%)",
            )
        console.print(tbl)


def cmd_decide(args: argparse.Namespace) -> None:
    custom = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    report = generate_daily_decision(
        pool=args.pool,
        custom_symbols=custom,
        risk_style=args.style,
        max_holdings=args.max_holdings,
        source=args.source,
        refresh=args.refresh,
    )
    srcs = ", ".join(sorted(set(report["data_sources"].values())))
    console.print(
        Panel.fit(
            f"[bold white]{report['headline']}[/bold white]\n"
            f"数据截止: {report['as_of_date']} | 市场温度: [bold yellow]{report['market_regime']}[/bold yellow] "
            f"(多头占比 {report['breadth_pct']}%) | 预计仓位: {report['planned_exposure_pct']}%\n"
            f"账户总资产: ¥{report['account']['total_equity']:,.2f} | 可用现金: ¥{report['account']['cash']:,.2f} | 数据源: {srcs}",
            title="A股每日买卖决策简报",
        )
    )
    if report["sell_orders"]:
        s_tbl = Table(title="[bold green]明日建议卖出[/bold green]")
        for col in ("代码", "名称", "卖出股数", "参考价", "当前盈亏", "卖出原因"):
            s_tbl.add_column(col)
        for s in report["sell_orders"]:
            s_tbl.add_row(
                s["symbol"], s["name"], str(s["shares"]), f"{s['ref_price']:.2f}",
                f"{s['pnl_pct']:+.2f}%", s["reason"],
            )
        console.print(s_tbl)
    if report["buy_orders"]:
        b_tbl = Table(title="[bold red]明日建议买入[/bold red]")
        for col in ("代码", "名称", "评分", "建议股数", "参考买点", "止损价", "止盈参考", "买入理由"):
            b_tbl.add_column(col)
        for b in report["buy_orders"]:
            b_tbl.add_row(
                b["symbol"], b["name"], f"{b['score']:.1f}", str(b["shares"]), b["buy_zone"],
                f"{b['stop_loss']:.2f}", f"{b['take_profit']:.2f}", "；".join(b["reasons"]),
            )
        console.print(b_tbl)
    if report["hold_list"]:
        h_tbl = Table(title="[bold cyan]建议继续持有[/bold cyan]")
        for col in ("代码", "名称", "股数", "现价/成本", "浮盈", "移动止损价"):
            h_tbl.add_column(col)
        for h in report["hold_list"]:
            h_tbl.add_row(
                h["symbol"], h["name"], str(h["shares"]),
                f"{h['ref_price']:.2f}/{h['avg_cost']:.2f}", f"{h['pnl_pct']:+.2f}%", f"{h['stop_loss']:.2f}",
            )
        console.print(h_tbl)


def cmd_watch(args: argparse.Namespace) -> None:
    import time
    from quant.monitor import IntradayMonitorService
    from quant.notifier import MonitorStore

    store = MonitorStore()
    settings = store.get_settings()
    interval = max(10, int(args.interval or settings.get("poll_seconds", 30)))
    svc = IntradayMonitorService(store=store)
    console.print(
        Panel.fit(
            f"[bold green]A股盘中实时盯盘引擎已启动[/bold green]（每 {interval} 秒自动轮询，按 Ctrl+C 停止）\n"
            f"监控范围：大盘三大指数 + 沪深300ETF + 你的当前持仓与自选股\n"
            f"已配置推送通道："
            f"{'微信(PushPlus) ' if settings.get('pushplus_token') else ''}"
            f"{'微信(Server酱) ' if settings.get('serverchan_key') else ''}"
            f"{'QQ邮箱 ' if settings.get('qq_email') else ''}"
            f"{'群机器人 ' if settings.get('webhook_url') else ''}"
            f"{'电脑提示音' if settings.get('enable_desktop_sound') else ''}",
            title="盘中实时盯盘模式",
        )
    )
    try:
        while True:
            snap = svc.run_once(force_push=args.force_push)
            idx_str = " | ".join(
                f"{x['name']} {x['price']:.2f}({x['pct_chg']:+.2f}%)" for x in snap["indices"]
            )
            console.print(f"[cyan][{snap['checked_at']}][/cyan] {snap['session_label']} | {snap['market_mood']}")
            console.print(f"  大盘: {idx_str}")
            for st in snap["stocks"]:
                console.print(
                    f"  {st['name']}({st['symbol']}): 现价 {st['price']:.2f} ({st['pct_chg']:+.2f}%) | "
                    f"止损 {st['stop_loss']:.2f} | 止盈 {st['take_profit']:.2f} | [{st['status_badge']}]"
                )
            for pushed in snap["pushed_now"]:
                console.print(f"  [bold yellow]>>> 已触发推送: {pushed['title']} -> {pushed['channels']}[/bold yellow]")
            if args.once:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        console.print("[yellow]盘中盯盘已手动停止。[/yellow]")


def cmd_screen(args: argparse.Namespace) -> None:
    from quant.screener import scan_market_opportunities

    rep = scan_market_opportunities(
        top_n=args.top_n,
        min_mcap_yi=args.min_mcap,
        min_amount_yi=args.min_amount,
        max_pe=args.max_pe,
        max_price=args.max_price,
        source=args.source,
    )
    console.print(Panel.fit(rep["market_verdict"], title="全A股自动排雷选好股 + 持仓照妖镜"))
    if rep["hot_sectors"]:
        sec_str = " | ".join(
            f"{s['name']}({s['pct_chg']:+.2f}%, 主力{s['main_inflow_yi']:+.1f}亿)" for s in rep["hot_sectors"][:5]
        )
        console.print(f"[bold yellow]当下主线强板块：[/bold yellow]{sec_str}")
    if rep["user_holdings_mirror"]:
        m_tbl = Table(title="持仓照妖镜（你的股票 vs 全市场强股）")
        for col in ("代码", "名称", "综合分", "技术分", "消息面", "照妖镜对比结论"):
            m_tbl.add_column(col)
        for u in rep["user_holdings_mirror"]:
            m_tbl.add_row(
                u["symbol"], u["name"], str(u["final_score"]), str(u["quant_score"]),
                f"{u['sentiment_label']}({u['catalyst_score']:+.1f})", u.get("mirror_verdict", ""),
            )
        console.print(m_tbl)
    if rep["top_picks"]:
        p_tbl = Table(title="全市场精选优质强股 Top Picks")
        for col in ("代码", "名称", "行业", "综合分", "现价", "PE", "市值(亿)", "消息面", "止损/止盈"):
            p_tbl.add_column(col)
        for p in rep["top_picks"]:
            p_tbl.add_row(
                p["symbol"], p["name"], p["sector"], str(p["final_score"]),
                f"{p['price']:.2f}", f"{p['pe']:.1f}", f"{p['mcap_yi']:.0f}",
                f"{p['sentiment_label']}({p['catalyst_score']:+.1f})",
                f"{p['stop_loss']:.2f} / {p['take_profit']:.2f}",
            )
        console.print(p_tbl)


def cmd_audit(args: argparse.Namespace) -> None:
    from quant.audit import run_overfitting_audit

    custom = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    rep = run_overfitting_audit(
        strategy_name=args.strategy,
        pool=args.pool,
        symbols=custom,
        start_date=args.start,
        source=args.source,
    )
    fm = rep["full_metrics"]
    console.print(
        Panel.fit(
            f"[bold cyan]{rep['strategy_label']}[/bold cyan] | 全周期收益: {fm['total_return']:+.2f}% | "
            f"夏普: {fm['sharpe_ratio']:.2f} | 最大回撤: {fm['max_drawdown']:.2f}%\n"
            f"参数稳健盈利占比: {rep['positive_param_ratio']} | 夏普离散度: {rep['sharpe_std']} | "
            f"过拟合风险评级: [bold yellow]{rep['overfit_risk']}[/bold yellow]",
            title="策略样本外与过拟合体检报告",
        )
    )
    y_tbl = Table(title="分年度样本外表现")
    for col in ("年份", "交易日", "策略收益", "基准收益", "最大回撤", "夏普", "交易数"):
        y_tbl.add_column(col)
    for y in rep["yearly"]:
        y_tbl.add_row(
            str(y["year"]), str(y["days"]), f"{y['strategy_return']:+.2f}%",
            f"{y['benchmark_return']:+.2f}%", f"{y['max_drawdown']:.2f}%", f"{y['sharpe']:.2f}", str(y["trades"]),
        )
    console.print(y_tbl)

    p_tbl = Table(title="参数邻域敏感性测试")
    for col in ("参数值", "累计收益", "最大回撤", "夏普", "胜率"):
        p_tbl.add_column(col)
    for p in rep["param_sensitivity"]:
        p_tbl.add_row(
            p["param"], f"{p['total_return']:+.2f}%", f"{p['max_drawdown']:.2f}%",
            f"{p['sharpe']:.2f}", f"{p['win_rate']:.1f}%",
        )
    console.print(p_tbl)


def cmd_premarket(args: argparse.Namespace) -> None:
    from quant.monitor import IntradayMonitorService

    svc = IntradayMonitorService()
    plan = svc.generate_premarket_plan(push=args.push)
    console.print(Panel.fit(plan["content"], title=plan["title"]))
    if plan.get("pushed"):
        console.print(f"[green]已推送至: {plan['pushed']['summary']}[/green]")


def cmd_postmarket(args: argparse.Namespace) -> None:
    from quant.monitor import IntradayMonitorService

    svc = IntradayMonitorService()
    rev = svc.generate_postmarket_review(push=args.push)
    console.print(Panel.fit(rev["content"], title=rev["title"]))
    if rev.get("pushed"):
        console.print(f"[green]已推送至: {rev['pushed']['summary']}[/green]")


def cmd_serve(args: argparse.Namespace) -> None:
    from web.app import create_app

    app = create_app()
    console.print(
        f"[bold green]A股量化交易助手 Web 控制台已启动:[/bold green] http://{args.host}:{args.port}"
    )
    app.run(host=args.host, port=args.port, debug=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A股量化交易助手 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bt = sub.add_parser("backtest", help="运行单个策略历史回测")
    p_bt.add_argument("--strategy", default="etf_rotation", choices=[s["name"] for s in list_strategies()])
    p_bt.add_argument("--pool", default="etf", choices=["etf", "stock"])
    p_bt.add_argument("--symbols", default=None, help="自定义逗号分隔代码，如 510300,510880,518880,511010")
    p_bt.add_argument("--start", default="2023-01-01")
    p_bt.add_argument("--end", default=None)
    p_bt.add_argument("--capital", type=float, default=DEFAULT_INITIAL_CAPITAL)
    p_bt.add_argument("--source", default="auto", choices=["auto", "live", "eastmoney", "tencent", "akshare", "demo"])
    p_bt.add_argument("--no-stop-loss", action="store_true")
    p_bt.add_argument("--refresh", action="store_true")
    p_bt.set_defaults(func=cmd_backtest)

    p_cmp = sub.add_parser("compare", help="横向对比 4 大内置策略")
    p_cmp.add_argument("--pool", default="auto", choices=["auto", "etf", "stock"])
    p_cmp.add_argument("--start", default="2023-01-01")
    p_cmp.add_argument("--end", default=None)
    p_cmp.add_argument("--capital", type=float, default=DEFAULT_INITIAL_CAPITAL)
    p_cmp.add_argument("--source", default="auto", choices=["auto", "live", "demo"])
    p_cmp.set_defaults(func=cmd_compare)

    p_scan = sub.add_parser("scan", help="扫描最新行情并生成次日买卖信号")
    p_scan.add_argument("--strategy", default="etf_rotation", choices=[s["name"] for s in list_strategies()])
    p_scan.add_argument("--pool", default="etf", choices=["etf", "stock"])
    p_scan.add_argument("--symbols", default=None)
    p_scan.add_argument("--capital", type=float, default=DEFAULT_INITIAL_CAPITAL)
    p_scan.add_argument("--source", default="auto", choices=["auto", "live", "demo"])
    p_scan.add_argument("--refresh", action="store_true")
    p_scan.set_defaults(func=cmd_scan)

    p_paper = sub.add_parser("paper", help="查看或重置模拟盘账户")
    p_paper.add_argument("--reset", action="store_true")
    p_paper.add_argument("--capital", type=float, default=DEFAULT_INITIAL_CAPITAL)
    p_paper.set_defaults(func=cmd_paper)

    p_dec = sub.add_parser("decide", help="生成每日明确买卖决策单（卖哪只/买哪只/买多少股/止损价）")
    p_dec.add_argument("--pool", default="stock", choices=["stock", "etf", "watchlist"])
    p_dec.add_argument("--symbols", default=None, help="自定义逗号分隔股票代码")
    p_dec.add_argument("--style", default="balanced", choices=["conservative", "balanced", "aggressive"])
    p_dec.add_argument("--max-holdings", type=int, default=3)
    p_dec.add_argument("--source", default="auto", choices=["auto", "live", "demo"])
    p_dec.add_argument("--refresh", action="store_true")
    p_dec.set_defaults(func=cmd_decide)

    p_watch = sub.add_parser("watch", help="启动盘中实时大盘+个股盯盘与手机推送")
    p_watch.add_argument("--interval", type=int, default=None, help="刷新间隔(秒)")
    p_watch.add_argument("--once", action="store_true", help="仅检测一次后退出")
    p_watch.add_argument("--force-push", action="store_true", help="忽略休市限制强制推送触发项")
    p_watch.set_defaults(func=cmd_watch)

    p_scr = sub.add_parser("screen", help="全A股自动排雷选好股 + 持仓照妖镜 + 公告利好利空复核")
    p_scr.add_argument("--top-n", type=int, default=6)
    p_scr.add_argument("--min-mcap", type=float, default=80.0)
    p_scr.add_argument("--min-amount", type=float, default=1.5)
    p_scr.add_argument("--max-pe", type=float, default=90.0)
    p_scr.add_argument("--max-price", type=float, default=15.0)
    p_scr.add_argument("--source", default="auto", choices=["auto", "live", "demo"])
    p_scr.set_defaults(func=cmd_screen)

    p_aud = sub.add_parser("audit", help="运行分年度样本外检验与过拟合参数敏感性体检")
    p_aud.add_argument("--strategy", default="trend_following", choices=[s["name"] for s in list_strategies()])
    p_aud.add_argument("--pool", default="stock", choices=["stock", "etf"])
    p_aud.add_argument("--symbols", default=None)
    p_aud.add_argument("--start", default="2023-01-01")
    p_aud.add_argument("--source", default="auto", choices=["auto", "live", "demo"])
    p_aud.set_defaults(func=cmd_audit)

    p_pm = sub.add_parser("premarket", help="生成（并可选推送）每日盘前作战计划")
    p_pm.add_argument("--push", action="store_true", help="同时推送到已配置的微信/邮箱")
    p_pm.set_defaults(func=cmd_premarket)

    p_post = sub.add_parser("postmarket", help="生成（并可选推送）每日收盘复盘与明日研判")
    p_post.add_argument("--push", action="store_true", help="同时推送到已配置的微信/邮箱")
    p_post.set_defaults(func=cmd_postmarket)

    p_srv = sub.add_parser("serve", help="启动本地 Web 可视化量化控制台")
    p_srv.add_argument("--host", default=DEFAULT_HOST)
    p_srv.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
