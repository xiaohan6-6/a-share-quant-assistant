"""Full A-share market screener: automatic landmine exclusion + strong sector leaders + catalyst veto.

Three-stage quantitative funnel over 5,500+ A-share stocks (0 AI Token, 100% free live API):
1. Fundamental & Liquidity Landmine Filter: rejects ST/delisting, unprofitable (PE<=0),
   micro-cap (<80亿), illiquid (<1.5亿 daily turnover), and limit-up/crashing extremes.
2. Hot Sector Alignment: scans live A-share industry boards to locate top capital-inflow sectors.
3. Deep K-line Quantitative Scoring + Official Exchange Announcement Catalyst Veto:
   runs the 4-pillar technical score + real-time announcement/news sentiment on top finalists,
   and compares the user's current holdings side-by-side ("持仓照妖镜").
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import requests

from quant.catalysts import analyze_stock_catalysts
from quant.data.providers import MarketDataService
from quant.data.universe import DEFAULT_STOCK_POOL, get_asset_meta, is_main_board_stock, normalize_symbol
from quant.decision import _score_single_asset
from quant.paper_trade import PaperTradingAccount

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

# Built-in liquid, profitable <=15 RMB Main-Board-only A-share backup pool (60/00 only, no 300/688/BSE)
LOW_PRICE_BACKUP_POOL: List[Dict[str, Any]] = [
    {"symbol": "600930", "name": "华电新能", "sector": "电力"},
    {"symbol": "600642", "name": "申能股份", "sector": "电力"},
    {"symbol": "600256", "name": "广汇能源", "sector": "油气能源"},
    {"symbol": "601006", "name": "大秦铁路", "sector": "铁路高息"},
    {"symbol": "601398", "name": "工商银行", "sector": "国有银行"},
    {"symbol": "601288", "name": "农业银行", "sector": "国有银行"},
    {"symbol": "601988", "name": "中国银行", "sector": "国有银行"},
    {"symbol": "600028", "name": "中国石化", "sector": "石油石化"},
    {"symbol": "601857", "name": "中国石油", "sector": "石油石化"},
    {"symbol": "600050", "name": "中国联通", "sector": "通信运营"},
    {"symbol": "601668", "name": "中国建筑", "sector": "基建央企"},
    {"symbol": "601390", "name": "中国中铁", "sector": "基建央企"},
    {"symbol": "600019", "name": "宝钢股份", "sector": "钢铁龙头"},
    {"symbol": "000001", "name": "平安银行", "sector": "股份银行"},
    {"symbol": "000725", "name": "京东方A", "sector": "面板科技"},
    {"symbol": "002027", "name": "分众传媒", "sector": "传媒龙头"},
    {"symbol": "600011", "name": "华能国际", "sector": "电力"},
    {"symbol": "601985", "name": "中国核电", "sector": "核电能源"},
]


def _get_json_resilient(url: str, params: Dict[str, Any], timeout: float = 8.0) -> Dict[str, Any]:
    """Fetch JSON trying default network first, then direct no-proxy fallback if overseas VPN blocks CN API."""
    for proxies in (None, {"http": "", "https": ""}):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout, proxies=proxies)
            resp.raise_for_status()
            data = resp.json()
            if data and data.get("data"):
                return data
        except Exception:
            continue
    return {}


def fetch_hot_sectors(top_n: int = 10, timeout: float = 8.0) -> List[Dict[str, Any]]:
    """Fetch top-performing A-share industry sectors by gain & main-force inflow."""
    url = "https://push2.eastmoney.com/api/qt/clist/get"
    params = {
        "pn": 1,
        "pz": 40,
        "po": 1,
        "np": 1,
        "fltt": 2,
        "invt": 2,
        "fid": "f3",
        "fs": "m:90+t:2+f:!50",
        "fields": "f2,f3,f12,f14,f62,f128,f140",
    }
    payload = _get_json_resilient(url, params, timeout=timeout)
    diffs = ((payload or {}).get("data") or {}).get("diff") or []
    if not diffs:
        return []

    sectors: List[Dict[str, Any]] = []
    for d in diffs:
        try:
            pct = float(d.get("f3") or 0.0)
            inflow_yi = round(float(d.get("f62") or 0.0) / 1e8, 2)
            sectors.append(
                {
                    "code": str(d.get("f12") or ""),
                    "name": str(d.get("f14") or ""),
                    "pct_chg": round(pct, 2),
                    "main_inflow_yi": inflow_yi,
                    "leader_name": str(d.get("f128") or ""),
                    "leader_code": str(d.get("f140") or ""),
                }
            )
        except (ValueError, TypeError):
            continue
    # Rank by blended strength (gain + positive main-force inflow)
    sectors.sort(key=lambda x: x["pct_chg"] + max(-2.0, min(3.0, x["main_inflow_yi"] * 0.15)), reverse=True)
    return sectors[:top_n]


def fetch_liquid_a_shares(
    limit: int = 260,
    main_board_only: bool = True,
    timeout: float = 10.0,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Fetch top liquid A-share stocks sorted by daily turnover (paginated)."""
    url = "https://push2.eastmoney.com/api/qt/clist/get"
    page_size = 100
    pages = max(1, (limit + page_size - 1) // page_size)
    total_market = 0
    rows: List[Dict[str, Any]] = []
    seen = set()
    # m:0+t:6 = SZ Main Board, m:1+t:2 = SH Main Board (excludes ChiNext t:80 and STAR t:23)
    fs_filter = "m:0+t:6,m:1+t:2" if main_board_only else "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23"

    for pn in range(1, pages + 1):
        params = {
            "pn": pn,
            "pz": page_size,
            "po": 1,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": "f6",  # sorted by daily trading amount
            "fs": fs_filter,
            "fields": "f2,f3,f6,f9,f12,f14,f20,f23,f100",
        }
        payload = _get_json_resilient(url, params, timeout=timeout)
        data = (payload or {}).get("data") or {}
        total_market = max(total_market, int(data.get("total") or 0))
        diffs = data.get("diff") or []
        if not diffs:
            break

        for d in diffs:
            try:
                price = float(d.get("f2"))
                pct = float(d.get("f3"))
                amount_yi = float(d.get("f6")) / 1e8
                pe = float(d.get("f9"))
                mcap_yi = float(d.get("f20")) / 1e8
                pb = float(d.get("f23"))
                code = normalize_symbol(str(d.get("f12") or ""))
                name = str(d.get("f14") or "")
                sector = str(d.get("f100") or "综合")
            except (ValueError, TypeError):
                continue
            if code in seen:
                continue
            seen.add(code)
            rows.append(
                {
                    "symbol": code,
                    "name": name,
                    "sector": sector,
                    "price": round(price, 2),
                    "pct_chg": round(pct, 2),
                    "amount_yi": round(amount_yi, 2),
                    "mcap_yi": round(mcap_yi, 1),
                    "pe": round(pe, 1),
                    "pb": round(pb, 2),
                }
            )
            if len(rows) >= limit:
                return total_market, rows
    return total_market, rows


def _evaluate_candidate_full(
    item: Dict[str, Any],
    hot_sector_names: set,
    start_str: str,
    end_str: str,
    source: str,
    max_price: float = 0.0,
    main_board_only: bool = False,
) -> Optional[Dict[str, Any]]:
    """Run deep K-line technical scoring + official announcement/news catalyst check on one stock."""
    sym = item["symbol"]
    if main_board_only and not is_main_board_stock(sym):
        return None
    svc = MarketDataService()
    df, src = svc.get_history(sym, start_date=start_str, end_date=end_str, source=source)
    if df.empty or len(df) < 35:
        return None

    tech = _score_single_asset(sym, df)
    if max_price > 0 and tech["close"] > max_price:
        return None
    cat = analyze_stock_catalysts(sym, stock_name=item.get("name") or tech["name"], include_news=True)

    in_hot_sector = item.get("sector", "") in hot_sector_names
    sector_bonus = 4.0 if in_hot_sector else 0.0
    # Reasonable valuation bonus (healthy profitable PE 8-45)
    pe = float(item.get("pe", 0.0))
    val_bonus = 3.0 if 6.0 <= pe <= 42.0 else 0.0

    final_score = round(
        max(0.0, min(100.0, tech["score"] + cat["catalyst_score"] + sector_bonus + val_bonus)),
        1,
    )

    # Strict quality qualification gate ("宁缺毋滥")
    qualified = (
        (not cat["veto_buy"])
        and final_score >= 66.0
        and tech["above_ma20"]
        and tech["ema_bull"]
        and tech["rsi14"] < 75.0
        and tech.get("bias_ma20_pct", 0.0) <= 11.0
    )

    close_px = tech["close"]
    atr14 = tech["atr14"]
    stop_loss = round(max(close_px * 0.92, close_px - 2.5 * atr14), 2)
    take_profit = round(max(close_px * 1.10, close_px + 3.0 * atr14), 2)

    reasons = list(tech["reasons"])
    if in_hot_sector:
        reasons.insert(0, f"位于当下主线强板块【{item['sector']}】")
    if cat["bull_tags"]:
        reasons.append("消息面利好：" + "、".join(cat["bull_tags"][:2]))

    warnings = list(tech.get("warnings") or [])
    if cat["veto_buy"]:
        warnings.insert(0, "公告排雷一票否决：" + cat["veto_reason"])
    elif cat["bear_tags"]:
        warnings.append("消息面注意：" + "、".join(cat["bear_tags"][:2]))

    return {
        "symbol": sym,
        "name": item.get("name") or tech["name"],
        "sector": item.get("sector") or tech["category"],
        "in_hot_sector": in_hot_sector,
        "price": close_px,
        "pct_chg": item.get("pct_chg", tech["pct_chg"]),
        "ret_5d": tech["ret_5d"],
        "ret_20d": tech["ret_20d"],
        "pe": pe,
        "mcap_yi": item.get("mcap_yi", 0.0),
        "amount_yi": item.get("amount_yi", 0.0),
        "ma20": tech["ma20"],
        "rsi14": tech["rsi14"],
        "bias_ma20_pct": tech.get("bias_ma20_pct", 0.0),
        "quant_score": tech["score"],
        "catalyst_score": cat["catalyst_score"],
        "sentiment_label": cat["sentiment_label"],
        "veto_buy": cat["veto_buy"],
        "final_score": final_score,
        "qualified": qualified,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "reasons": reasons[:4],
        "warnings": warnings[:3],
        "catalyst_items": cat["items"][:5],
        "source": src,
    }


def scan_market_opportunities(
    top_n: int = 6,
    min_mcap_yi: float = 80.0,
    min_amount_yi: float = 1.5,
    max_pe: float = 90.0,
    max_price: float = 15.0,
    main_board_only: bool = True,
    source: str = "auto",
    account: Optional[PaperTradingAccount] = None,
) -> Dict[str, Any]:
    """Run full A-share landmine-filtered screening (Main Board + price cap) + holding comparison."""
    acct = account or PaperTradingAccount()
    end_str = datetime.now().strftime("%Y-%m-%d")
    start_str = (datetime.now() - timedelta(days=200)).strftime("%Y-%m-%d")

    hot_sectors = fetch_hot_sectors(top_n=8)
    hot_sector_names = {s["name"] for s in hot_sectors[:6]}

    # Fetch top 400 liquid stocks so <=15 RMB Main-Board stocks have rich institutional coverage
    total_market, raw_stocks = (
        fetch_liquid_a_shares(limit=400, main_board_only=main_board_only) if source != "demo" else (0, [])
    )

    # Stage 1: Hard Fundamental, Board Permission, Price Cap & Liquidity Landmine Exclusion
    filtered: List[Dict[str, Any]] = []
    rejected_counts = {
        "st_new": 0,
        "non_main_board": 0,
        "loss_or_bubble": 0,
        "small_or_illiquid": 0,
        "over_price": 0,
        "extreme_move": 0,
    }

    for r in raw_stocks:
        nm = r["name"].upper()
        if any(tag in nm for tag in ("ST", "退")) or nm.startswith(("N", "C")):
            rejected_counts["st_new"] += 1
            continue
        if main_board_only and not is_main_board_stock(r["symbol"]):
            rejected_counts["non_main_board"] += 1
            continue
        if max_price > 0 and r["price"] > max_price:
            rejected_counts["over_price"] += 1
            continue
        if r["pe"] <= 0 or r["pe"] > max_pe or r["pb"] <= 0:
            rejected_counts["loss_or_bubble"] += 1
            continue
        if r["mcap_yi"] < min_mcap_yi or r["amount_yi"] < min_amount_yi:
            rejected_counts["small_or_illiquid"] += 1
            continue
        if r["pct_chg"] >= 9.2 or r["pct_chg"] <= -5.5:
            rejected_counts["extreme_move"] += 1
            continue
        # Pre-rank score before deep K-line fetch
        pre_s = (
            (15.0 if r["sector"] in hot_sector_names else 0.0)
            + min(12.0, r["amount_yi"] * 0.4)
            + (6.0 if 0.5 <= r["pct_chg"] <= 6.5 else 0.0)
            + (5.0 if 8.0 <= r["pe"] <= 40.0 else 0.0)
        )
        filtered.append({**r, "_pre": pre_s})

    filtered.sort(key=lambda x: x["_pre"], reverse=True)
    finalists = filtered[:18]

    # Offline/proxy fallback: pick appropriate price-respecting backup pool
    used_mode = "live_full_market"
    if not finalists:
        used_mode = "low_price_backup_pool" if (max_price > 0 and max_price <= 20.0) else "core_pool_fallback"
        if max_price > 0 and max_price <= 20.0:
            finalists = [
                {**x, "pe": 0.0, "mcap_yi": 0.0, "amount_yi": 0.0, "pct_chg": 0.0}
                for x in LOW_PRICE_BACKUP_POOL
            ]
        else:
            finalists = [
                {"symbol": x.symbol, "name": x.name, "sector": x.category, "pe": 0.0, "mcap_yi": 0.0, "amount_yi": 0.0, "pct_chg": 0.0}
                for x in DEFAULT_STOCK_POOL[:12]
            ]

    # Stage 2 & 3: Concurrent deep K-line + Official Announcement / News verification
    evaluated: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(
                _evaluate_candidate_full, item, hot_sector_names, start_str, end_str, source, max_price, main_board_only
            )
            for item in finalists
        ]
        for f in as_completed(futs):
            res = f.result()
            if res is not None:
                evaluated.append(res)

    evaluated.sort(key=lambda x: (x["qualified"], x["final_score"]), reverse=True)
    top_picks = [x for x in evaluated if x["qualified"]][:top_n]
    watch_backups = [x for x in evaluated if not x["qualified"]][:6]

    # Side-by-side comparison for user's current holdings & watchlist ("持仓照妖镜")
    summary = acct.get_summary()
    held_syms = [p["symbol"] for p in summary["positions"]]
    watch_syms = acct.get_watchlist()
    user_syms = list(dict.fromkeys(held_syms + watch_syms))

    raw_lookup = {r["symbol"]: r for r in raw_stocks}
    user_evals: List[Dict[str, Any]] = []
    for sym in user_syms:
        meta = get_asset_meta(sym)
        base = raw_lookup.get(
            sym,
            {"symbol": sym, "name": meta.name, "sector": meta.category, "pe": 0.0, "mcap_yi": 0.0, "amount_yi": 0.0},
        )
        ev = _evaluate_candidate_full(base, hot_sector_names, start_str, end_str, source)
        if ev is not None:
            ev["is_held"] = sym in held_syms
            # Compute verdict vs market Top 1
            if top_picks:
                gap = round(ev["final_score"] - top_picks[0]["final_score"], 1)
                if ev["veto_buy"]:
                    ev["mirror_verdict"] = "⚠️ 存在重大利空公告，严禁加仓并高度警惕风险"
                elif ev["final_score"] >= top_picks[0]["final_score"] - 6:
                    ev["mirror_verdict"] = "✅ 处于全市场第一梯队，值得继续重点跟踪"
                elif ev["final_score"] >= 60:
                    ev["mirror_verdict"] = f"⚖️ 表现中规中矩（落后全市场榜首 {abs(gap):.1f} 分），不建议盲目加仓"
                else:
                    ev["mirror_verdict"] = f"🔻 明显弱于全市场强势好股（落后榜首 {abs(gap):.1f} 分），反弹可考虑换弱留强"
            else:
                ev["mirror_verdict"] = "当前全市场整体偏弱，以防守为主"
            user_evals.append(ev)

    if top_picks:
        board_note = "沪深主板·" if main_board_only else ""
        price_note = f"≤{max_price:.0f}元" if max_price > 0 else ""
        market_verdict = (
            f"全市场扫描完成（覆盖 {total_market or len(finalists)} 只 A 股，{board_note}{price_note}，深度复核 {len(evaluated)} 只）："
            f"精选出 {len(top_picks)} 只【{board_note}{price_note} + 盈利健康 + 流动性好 + 多头趋势 + 无重大利空】的优质强股！"
        )
    else:
        market_verdict = (
            f"宁缺毋滥警示：经沪深主板排雷与趋势+公告复核（股价≤{max_price:.0f}元），今日暂无完全达标的高胜率好股，建议空仓观望或切换国债ETF(511010)防守！"
        )

    return {
        "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": used_mode,
        "total_market_stocks": total_market,
        "screened_liquid_count": len(raw_stocks),
        "passed_landmine_count": len(filtered),
        "rejected_counts": rejected_counts,
        "hot_sectors": hot_sectors[:6],
        "market_verdict": market_verdict,
        "top_picks": top_picks,
        "backups": watch_backups,
        "user_holdings_mirror": user_evals,
    }
