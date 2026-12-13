"""Cloud scheduled job runner for GitHub Actions (09:05 premarket / 14:40 tail / 15:15 postmarket).

Reads holdings/watchlist from cloud_portfolio.json and email credentials strictly from
environment variables (GitHub Secrets) so zero secrets are ever stored in source code.
"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile

from quant.monitor import IntradayMonitorService
from quant.notifier import MonitorStore, dispatch_notification
from quant.paper_trade import PaperTradingAccount
from quant.screener import scan_market_opportunities

BJ_TZ = timezone(timedelta(hours=8))


def load_cloud_config() -> dict:
    cfg_path = Path(__file__).resolve().parent / "cloud_portfolio.json"
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {"watchlist": ["600654"], "cash": 5000.0, "max_price": 15.0, "risk_style": "balanced", "positions": []}


def build_temp_services(cfg: dict, db_path: Path):
    acct = PaperTradingAccount(db_path=db_path, initial_capital=float(cfg.get("cash", 5000.0)))
    acct.set_cash(float(cfg.get("cash", 5000.0)))
    acct.set_watchlist(cfg.get("watchlist") or [])
    for pos in cfg.get("positions") or []:
        if int(pos.get("shares", 0)) > 0 and float(pos.get("avg_cost", 0)) > 0:
            acct.upsert_position(
                symbol=str(pos["symbol"]),
                shares=int(pos["shares"]),
                avg_cost=float(pos["avg_cost"]),
            )

    store = MonitorStore(db_path=db_path)
    store.save_settings(
        {
            "qq_email": os.environ.get("QQ_EMAIL", "").strip(),
            "qq_auth_code": os.environ.get("QQ_AUTH_CODE", "").strip(),
            "receiver_email": os.environ.get("RECEIVER_EMAIL", "").strip(),
            "webhook_url": os.environ.get("WEBHOOK_URL", "").strip(),
            "enable_desktop_sound": False,
            "actionable_only": True,
            "only_trading_hours": False,
            "risk_style": cfg.get("risk_style", "balanced"),
        }
    )
    return acct, store, IntradayMonitorService(store=store, account=acct)


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub Actions 云端定时量化推送任务")
    parser.add_argument("task", choices=["premarket", "tail", "postmarket"])
    parser.add_argument("--dry-run", action="store_true", help="仅打印不发邮件")
    args = parser.parse_args()

    cfg = load_cloud_config()
    now_bj = datetime.now(BJ_TZ).replace(tzinfo=None)
    max_price = float(cfg.get("max_price", 15.0))

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "cloud_quant.db"
        acct, store, mon = build_temp_services(cfg, db_path)
        settings = store.get_settings()

        if args.task == "premarket":
            plan = mon.generate_premarket_plan(push=not args.dry_run, now=now_bj)
            print("=== PREMARKET ===")
            print(plan["title"])
            print(plan["content"])
            print("PUSH:", plan.get("pushed"))

        elif args.task == "tail":
            # Force Beijing 14:45 window context so tail confirmation rules fire accurately
            tail_dt = now_bj.replace(hour=14, minute=45, second=0)
            snap = mon.run_once(force_push=False, now=tail_dt)
            print("=== TAIL CHECK ===")
            print("Market:", snap["market_mood"], "| Pushed:", len(snap["pushed_now"]))
            for p in snap["pushed_now"]:
                print("  PUSHED:", p["title"], "->", p["channels"])

        elif args.task == "postmarket":
            rev = mon.generate_postmarket_review(push=False, now=now_bj)
            # Also attach concise Top 3 <= max_price picks from full A-share screener
            scr = scan_market_opportunities(top_n=3, max_price=max_price, source="live", account=acct)
            extra_lines = []
            if scr["top_picks"]:
                picks_str = "、".join(
                    f"{p['name']}({p['symbol']} {p['price']:.2f}元/{p['final_score']:.0f}分)"
                    for p in scr["top_picks"][:3]
                )
                extra_lines.append(f"• 全市场≤{max_price:.0f}元强股：{picks_str}")
            else:
                extra_lines.append(f"• 全市场≤{max_price:.0f}元今日无达标强股，以防守为主")

            final_content = rev["content"] + "\n" + "\n".join(extra_lines)
            print("=== POSTMARKET ===")
            print(rev["title"])
            print(final_content)
            if not args.dry_run:
                res = dispatch_notification(rev["title"], final_content, settings)
                print("PUSH:", res)


if __name__ == "__main__":
    main()
