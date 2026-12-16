"""Zero-idle-memory Windows Task Scheduler runner for the daily 14:30 fund briefing.

Invoked on weekdays at 14:30 (with 14:35 backup) by Task Scheduler (`AShareDailyFund1430`).
- Runs in ~2-4 seconds (parallel fetch + smart cache) and exits immediately.
- Full try/except error logging + 1 automatic retry on transient network failure.
- Auto-skips weekends and Chinese public holidays (detected via SSE quote date).
- Auto-deduplicates with GitHub Actions via `LAST_FUND_PUSH_DATE` so you ALWAYS get
  exactly ONE crisp report per trading day.
"""

from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from config import DATA_DIR
from quant.etf_rotation_live import evaluate_etf_rotation
from quant.notifier import MonitorStore, dispatch_notification
from quant.sim_portfolio import load_sim_ledger, save_sim_ledger, step_ai_sim_portfolio

LOG_PATH = DATA_DIR / "daily_fund_local.log"
STATE_FILE = DATA_DIR / "last_fund_push.txt"
SIM_LEDGER_PATH = DATA_DIR / "ai_sim_ledger.json"


def log(msg: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")


def _github_already_pushed_today(today_str: str) -> bool:
    if not shutil.which("gh"):
        return False
    try:
        r = subprocess.run(
            [
                "gh",
                "variable",
                "get",
                "LAST_FUND_PUSH_DATE",
                "-R",
                "xiaohan6-6/a-share-quant-assistant",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip() == today_str:
            return True
    except Exception:
        pass
    return False


def _mark_pushed_today(today_str: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(today_str, encoding="utf-8")
    if shutil.which("gh"):
        try:
            subprocess.run(
                [
                    "gh",
                    "variable",
                    "set",
                    "LAST_FUND_PUSH_DATE",
                    "--body",
                    today_str,
                    "-R",
                    "xiaohan6-6/a-share-quant-assistant",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=6,
            )
        except Exception:
            pass


def _run_once() -> None:
    t0 = time.time()
    now = datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    log(f"Triggered daily_fund_local (today={today_str})")

    if now.weekday() >= 5:
        log("Weekend skipped.")
        return

    if STATE_FILE.exists() and STATE_FILE.read_text(encoding="utf-8").strip() == today_str:
        log(f"Already pushed locally on {today_str}; skipping duplicate.")
        return

    if _github_already_pushed_today(today_str):
        log(f"GitHub already pushed on {today_str}; skipping duplicate.")
        STATE_FILE.write_text(today_str, encoding="utf-8")
        return

    local_priv = DATA_DIR / "local_portfolio.json"
    cfg_path = local_priv if local_priv.exists() else (BASE_DIR / "cloud_portfolio.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    rep = evaluate_etf_rotation(
        symbols=cfg.get("watchlist") or None,
        lookback=int(cfg.get("lookback", 20)),
        rebalance_days=int(cfg.get("rebalance_days", 7)),
        top_k=int(cfg.get("top_k", 2)),
        budget=float(cfg.get("budget", 2000.0)),
        anti_trap=bool(cfg.get("anti_trap", True)),
        anchor_date=str(cfg.get("rebalance_anchor") or "2026-12-14"),
        fund_holdings=cfg.get("fund_holdings") or [],
        source="live",
        refresh=True,
        now=now,
    )

    sh_qdate = rep.get("sh_quote_date", "")
    if sh_qdate and sh_qdate != today_str and now.hour >= 10:
        log(f"Market holiday detected (today={today_str}, SSE={sh_qdate}); skipped.")
        return

    store = MonitorStore()
    settings = store.get_settings()

    # Track 2: Independent AI simulated fund portfolio (sync local file + GitHub repo variable)
    gh_sim_raw = ""
    if shutil.which("gh"):
        try:
            r_sim = subprocess.run(
                ["gh", "variable", "get", "AI_SIM_LEDGER", "-R", "xiaohan6-6/a-share-quant-assistant"],
                capture_output=True, text=True, timeout=5,
            )
            if r_sim.returncode == 0:
                gh_sim_raw = r_sim.stdout.strip()
        except Exception:
            pass
    sim_ledger = load_sim_ledger(path=SIM_LEDGER_PATH, raw_json=gh_sim_raw)
    sim_res = step_ai_sim_portfolio(sim_ledger, rep, commit_trades=True, now=now)
    final_content = rep["content"] + "\n" + sim_res["summary_block"]

    res = dispatch_notification(rep["title"], final_content, settings)
    if res.get("sent_ok"):
        _mark_pushed_today(today_str)
        save_sim_ledger(sim_res["ledger"], SIM_LEDGER_PATH)
        if shutil.which("gh"):
            try:
                subprocess.run(
                    [
                        "gh", "variable", "set", "AI_SIM_LEDGER",
                        "--body", json.dumps(sim_res["ledger"], ensure_ascii=False),
                        "-R", "xiaohan6-6/a-share-quant-assistant",
                    ],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8,
                )
            except Exception:
                pass
    log(f"Pushed in {time.time() - t0:.1f}s: {rep['title']} (AI_Sim={sim_res['total_pnl_pct']:+.2f}%) -> {res['summary']}")


def main() -> None:
    for attempt in (1, 2):
        try:
            _run_once()
            return
        except Exception as exc:
            log(f"Attempt {attempt} failed: {exc}\n{traceback.format_exc()}")
            if attempt == 1:
                time.sleep(3)


if __name__ == "__main__":
    main()
