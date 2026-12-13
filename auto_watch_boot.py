"""Silent Windows logon auto-watcher for China A-share trading days.

Behavior on Windows startup (launched via pythonw.exe with zero console window):
- Weekend (Sat/Sun): exits immediately.
- Weekday 00:00 - 07:30 or after 15:08: exits immediately (zero idle memory outside trading day).
- Weekday 07:30 - 09:20: sleeps quietly until 09:20, then begins 15-second live intraday monitoring.
- Weekday 09:20 - 15:06: runs live 15-second intraday monitor (sending PC_HEARTBEAT to GitHub so
  cloud yields cleanly) and exits automatically at 15:06 after market close.
"""

import argparse
from datetime import datetime, time as dtime
import os
from pathlib import Path
import sys
import time

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from config import DATA_DIR
from quant.monitor import IntradayMonitorService
from quant.notifier import MonitorStore

LOG_PATH = DATA_DIR / "auto_watch.log"
LOCK_PATH = DATA_DIR / "auto_watch.pid"


def log(msg: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")


def already_running() -> bool:
    if not LOCK_PATH.exists():
        return False
    try:
        pid = int(LOCK_PATH.read_text(encoding="utf-8").strip())
        if pid == os.getpid():
            return False
        import psutil

        if psutil.pid_exists(pid):
            proc = psutil.Process(pid)
            cmd = " ".join(proc.cmdline()).lower()
            if "auto_watch_boot.py" in cmd:
                return True
    except Exception:
        pass
    return False


def should_run_now(now: datetime) -> tuple[str, str]:
    """Return (mode, reason): 'exit' | 'wait' | 'monitor'."""
    if now.weekday() >= 5:
        return "exit", "周末休市，自动退出"
    t = now.time()
    if t < dtime(7, 30):
        return "exit", "凌晨非盘前时段，自动退出"
    if t >= dtime(15, 6):
        return "exit", "今日已收盘，自动退出"
    if t < dtime(9, 20):
        return "wait", "等待 09:20 集合竞价前启动盯盘"
    return "monitor", "交易日盘中时段，启动15秒实时盯盘"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="仅检测当前时段状态并打印后退出")
    args = parser.parse_args()

    now = datetime.now()
    mode, reason = should_run_now(now)
    if args.check_only:
        print(f"MODE={mode} | REASON={reason} | TIME={now.strftime('%Y-%m-%d %H:%M:%S')}")
        return

    if mode == "exit":
        log(f"Startup skipped: {reason}")
        return

    if already_running():
        log("Another auto_watch_boot instance is already running; exiting duplicate.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")
    log(f"Boot auto-watcher started (PID={os.getpid()}): {reason}")

    try:
        # Wait quietly if booted between 07:30 and 09:20
        while datetime.now().time() < dtime(9, 20):
            if datetime.now().weekday() >= 5:
                return
            time.sleep(30)

        store = MonitorStore()
        svc = IntradayMonitorService(store=store)
        log("Entering 15-second live A-share intraday monitoring loop.")

        while True:
            cur = datetime.now()
            if cur.weekday() >= 5 or cur.time() >= dtime(15, 6):
                log("Market closed (>=15:06). Auto-watcher exiting cleanly.")
                break
            try:
                snap = svc.run_once(force_push=False)
                if snap.get("pushed_now"):
                    titles = ", ".join(p["title"] for p in snap["pushed_now"])
                    log(f"Alert pushed: {titles}")
            except Exception as exc:
                log(f"Tick error (will retry): {exc}")

            wait_sec = max(10, int(store.get_settings().get("poll_seconds", 15)))
            time.sleep(wait_sec)
    finally:
        try:
            if LOCK_PATH.exists() and LOCK_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
                LOCK_PATH.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()
