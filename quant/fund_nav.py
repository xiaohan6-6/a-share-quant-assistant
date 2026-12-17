"""Official 4-decimal off-exchange mutual fund NAV fetcher (Tencent + Sina dual-source).

Solves the tracking discrepancy between secondary-market 3-decimal ETF prices (which suffer
from intraday discount/premium and rounding noise) and official mutual fund company NAVs
displayed in Tonghuashun / Alipay / TiantianFund:
- Historical & yesterday's P&L is locked 100% to official 4-decimal unit NAV (`DWJZ`),
  which already deducts management, custodian, and C-class daily service fees!
- Only TODAY's unclosed intraday change (at 14:30 before night NAV publication) uses
  `yesterday_official_nav * (1 + today_etf_pct * 0.95)`, and automatically snaps to
  official 4-decimal NAV the next day -> ZERO cumulative drift!
"""

from concurrent.futures import ThreadPoolExecutor
import re
from typing import Any, Dict, Iterable, List

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://finance.sina.com.cn/",
}


def fetch_latest_official_navs(fund_codes: Iterable[str], timeout: float = 6.0) -> Dict[str, Dict[str, Any]]:
    """Batch-fetch latest published official 4-decimal unit NAV for multiple 6-digit fund codes.

    Returns `{fund_code: {'nav': float, 'prev_nav': float, 'pct_chg': float, 'nav_date': 'YYYY-MM-DD', 'name': str}}`.
    Works reliably through both domestic networks, TUN VPNs, and GitHub US cloud runners.
    """
    codes = [str(c).strip() for c in fund_codes if str(c).strip().isdigit()]
    if not codes:
        return {}

    out: Dict[str, Dict[str, Any]] = {}

    # Primary: Sina f_ batch endpoint (provides exact nav, prev_nav, and nav_date in 1 request!)
    try:
        q_str = ",".join(f"f_{c}" for c in codes)
        resp = requests.get(f"https://hq.sinajs.cn/list={q_str}", headers=HEADERS, timeout=timeout)
        resp.encoding = "gbk"
        for line in resp.text.splitlines():
            m = re.search(r'hq_str_f_(\d{6})="([^"]+)"', line)
            if not m:
                continue
            code = m.group(1)
            parts = m.group(2).split(",")
            if len(parts) >= 5:
                nav = float(parts[1] or 0.0)
                prev_nav = float(parts[3] or 0.0)
                nav_date = parts[4].strip()[:10]
                if nav > 0:
                    pct = ((nav / prev_nav) - 1.0) * 100.0 if prev_nav > 0 else 0.0
                    out[code] = {
                        "fund_code": code,
                        "name": parts[0].strip(),
                        "nav": round(nav, 4),
                        "prev_nav": round(prev_nav, 4),
                        "pct_chg": round(pct, 4),
                        "nav_date": nav_date,
                    }
    except Exception:
        pass

    # Fallback for any missing code: Tencent jj batch endpoint
    missing = [c for c in codes if c not in out]
    if missing:
        try:
            q_jj = ",".join(f"jj{c}" for c in missing)
            resp2 = requests.get(f"https://qt.gtimg.cn/q={q_jj}", headers=HEADERS, timeout=timeout)
            resp2.encoding = "gbk"
            for line in resp2.text.splitlines():
                m = re.search(r'v_jj(\d{6})="([^"]+)"', line)
                if not m:
                    continue
                code = m.group(1)
                parts = m.group(2).split("~")
                if len(parts) >= 9:
                    nav = float(parts[5] or 0.0)
                    pct = float(parts[7] or 0.0)
                    nav_date = parts[8].strip()[:10]
                    if nav > 0:
                        prev_nav = nav / (1.0 + pct / 100.0) if (1.0 + pct / 100.0) > 0 else nav
                        out[code] = {
                            "fund_code": code,
                            "name": parts[1].strip(),
                            "nav": round(nav, 4),
                            "prev_nav": round(prev_nav, 4),
                            "pct_chg": round(pct, 4),
                            "nav_date": nav_date,
                        }
        except Exception:
            pass

    return out


def fetch_fund_nav_history(fund_code: str, limit: int = 15, timeout: float = 6.0) -> Dict[str, float]:
    """Fetch recent `{YYYY-MM-DD: official_4dec_nav}` map for exact entry-date calibration."""
    code = str(fund_code).strip()
    if not code.isdigit():
        return {}
    try:
        resp = requests.get(
            "https://stock.finance.sina.com.cn/fundInfo/api/openapi.php/CaihuiFundInfoService.getNav",
            params={"symbol": code, "page": 1, "num": limit},
            headers=HEADERS,
            timeout=timeout,
        )
        rows = (((resp.json() or {}).get("result") or {}).get("data") or {}).get("data") or []
        out: Dict[str, float] = {}
        for row in rows:
            dt_str = str(row.get("fbrq") or "")[:10]
            val = float(row.get("jjjz") or 0.0)
            if dt_str and val > 0:
                out[dt_str] = round(val, 4)
        return out
    except Exception:
        return {}


def fetch_nav_histories_parallel(fund_codes: Iterable[str], limit: int = 15) -> Dict[str, Dict[str, float]]:
    """Fetch official NAV histories in parallel for held/simulated funds."""
    unique_codes = sorted({str(c).strip() for c in fund_codes if str(c).strip().isdigit()})
    if not unique_codes:
        return {}
    out: Dict[str, Dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(unique_codes))) as pool:
        futs = {c: pool.submit(fetch_fund_nav_history, c, limit) for c in unique_codes}
        for c, fut in futs.items():
            out[c] = fut.result()
    return out
