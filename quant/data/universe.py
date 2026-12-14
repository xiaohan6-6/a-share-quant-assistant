"""Curated A-share ETF & stock pools and exchange/price-limit helpers."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class AssetMeta:
    symbol: str
    name: str
    asset_type: str  # "etf" or "stock"
    category: str
    exchange: str    # "SH" or "SZ"


# 精选高流动性宽基 / 红利 / 风格 / 商品 / 债券 ETF（覆盖 A 股全周期轮动）
DEFAULT_ETF_POOL: List[AssetMeta] = [
    AssetMeta("510300", "沪深300ETF", "etf", "大盘蓝筹", "SH"),
    AssetMeta("510500", "中证500ETF", "etf", "中盘成长", "SH"),
    AssetMeta("159915", "创业板ETF", "etf", "成长弹性", "SZ"),
    AssetMeta("588000", "科创50ETF", "etf", "硬科技", "SH"),
    AssetMeta("510880", "红利ETF", "etf", "红利防御", "SH"),
    AssetMeta("518880", "黄金ETF", "etf", "商品避险", "SH"),
    AssetMeta("513100", "纳指ETF", "etf", "跨境分散", "SH"),
    AssetMeta("511010", "国债ETF", "etf", "固收防御", "SH"),
]

# 零权限门槛 + 低单价（200~760元一手）高夏普 5-ETF 核心轮动池（最适合小资金新手）
ZERO_THRESHOLD_ETF_POOL: List[AssetMeta] = [
    AssetMeta("510300", "沪深300ETF", "etf", "大盘蓝筹", "SH"),
    AssetMeta("510500", "中证500ETF", "etf", "中盘成长", "SH"),
    AssetMeta("510880", "红利ETF", "etf", "高股息红利", "SH"),
    AssetMeta("518880", "黄金ETF", "etf", "黄金避险", "SH"),
    AssetMeta("513100", "纳指ETF", "etf", "海外科技", "SH"),
]

# 11 大核心行业+防御全赛道池（对应 0申购、满7天0赎回的场外 C 类 ETF 联接基金，专治小资金短波段）
SECTOR_FUND_POOL: List[AssetMeta] = [
    AssetMeta("512480", "半导体ETF", "etf", "科技芯片", "SH"),
    AssetMeta("515880", "通信ETF", "etf", "AI算力通信", "SH"),
    AssetMeta("159928", "消费ETF", "etf", "大消费", "SZ"),
    AssetMeta("512010", "医药ETF", "etf", "医药医疗", "SH"),
    AssetMeta("512660", "军工ETF", "etf", "国防军工", "SH"),
    AssetMeta("512400", "有色金属ETF", "etf", "有色金属", "SH"),
    AssetMeta("516160", "新能源ETF", "etf", "新能源", "SH"),
    AssetMeta("512880", "证券ETF", "etf", "券商金融", "SH"),
    AssetMeta("510880", "红利ETF", "etf", "红利防御", "SH"),
    AssetMeta("518880", "黄金ETF", "etf", "黄金避险", "SH"),
    AssetMeta("513100", "纳指ETF", "etf", "海外科技", "SH"),
]

# 精选高流动性代表性 A 股核心行业龙头池（覆盖消费/金融/科技/新能源/医药/高股息/资源/制造）
DEFAULT_STOCK_POOL: List[AssetMeta] = [
    AssetMeta("600519", "贵州茅台", "stock", "白酒消费", "SH"),
    AssetMeta("000858", "五粮液", "stock", "白酒消费", "SZ"),
    AssetMeta("300750", "宁德时代", "stock", "新能源电池", "SZ"),
    AssetMeta("002594", "比亚迪", "stock", "新能源汽车", "SZ"),
    AssetMeta("601318", "中国平安", "stock", "大金融保险", "SH"),
    AssetMeta("600036", "招商银行", "stock", "银行蓝筹", "SH"),
    AssetMeta("300059", "东方财富", "stock", "券商弹性", "SZ"),
    AssetMeta("600900", "长江电力", "stock", "高股息公用", "SH"),
    AssetMeta("601088", "中国神华", "stock", "高股息煤炭", "SH"),
    AssetMeta("601899", "紫金矿业", "stock", "有色黄金", "SH"),
    AssetMeta("000333", "美的集团", "stock", "家电龙头", "SZ"),
    AssetMeta("000651", "格力电器", "stock", "家电红利", "SZ"),
    AssetMeta("600276", "恒瑞医药", "stock", "创新医药", "SH"),
    AssetMeta("300760", "迈瑞医疗", "stock", "医疗器械", "SZ"),
    AssetMeta("002475", "立讯精密", "stock", "消费电子", "SZ"),
    AssetMeta("688981", "中芯国际", "stock", "半导体芯片", "SH"),
    AssetMeta("002371", "北方华创", "stock", "半导体设备", "SZ"),
    AssetMeta("600030", "中信证券", "stock", "龙头券商", "SH"),
    AssetMeta("601857", "中国石油", "stock", "能源红利", "SH"),
    AssetMeta("600887", "伊利股份", "stock", "必选消费", "SH"),
]

EXTRA_KNOWN_ASSETS: List[AssetMeta] = [
    AssetMeta("600654", "中安科", "stock", "安保智造", "SH"),
    AssetMeta("600930", "华电新能", "stock", "电力", "SH"),
    AssetMeta("600642", "申能股份", "stock", "电力", "SH"),
    AssetMeta("600256", "广汇能源", "stock", "油气能源", "SH"),
    AssetMeta("601006", "大秦铁路", "stock", "铁路高息", "SH"),
    AssetMeta("601398", "工商银行", "stock", "国有银行", "SH"),
    AssetMeta("601288", "农业银行", "stock", "国有银行", "SH"),
    AssetMeta("601988", "中国银行", "stock", "国有银行", "SH"),
    AssetMeta("600028", "中国石化", "stock", "石油石化", "SH"),
    AssetMeta("600050", "中国联通", "stock", "通信运营", "SH"),
    AssetMeta("601668", "中国建筑", "stock", "基建央企", "SH"),
    AssetMeta("601390", "中国中铁", "stock", "基建央企", "SH"),
    AssetMeta("600019", "宝钢股份", "stock", "钢铁龙头", "SH"),
    AssetMeta("000001", "平安银行", "stock", "股份银行", "SZ"),
    AssetMeta("000725", "京东方A", "stock", "面板科技", "SZ"),
    AssetMeta("002027", "分众传媒", "stock", "传媒龙头", "SZ"),
    AssetMeta("600011", "华能国际", "stock", "电力", "SH"),
    AssetMeta("601985", "中国核电", "stock", "核电能源", "SH"),
]

ASSET_REGISTRY: Dict[str, AssetMeta] = {
    item.symbol: item
    for item in (DEFAULT_ETF_POOL + SECTOR_FUND_POOL + DEFAULT_STOCK_POOL + EXTRA_KNOWN_ASSETS)
}


def normalize_symbol(symbol: str) -> str:
    """Normalize symbol like 'sh600519', '600519.SH' -> '600519'."""
    s = symbol.strip().upper()
    for prefix in ("SH", "SZ", "BJ"):
        if s.startswith(prefix) and len(s) == 8 and s[2:].isdigit():
            return s[2:]
    if "." in s:
        s = s.split(".")[0]
    return s.zfill(6) if s.isdigit() else s


def infer_exchange(symbol: str) -> str:
    """Infer SH / SZ / BJ exchange from 6-digit A-share code."""
    code = normalize_symbol(symbol)
    if code.startswith(("5", "6", "9")):
        return "SH"
    if code.startswith(("4", "8")):
        return "BJ"
    return "SZ"


def is_etf_symbol(symbol: str) -> bool:
    """Detect whether a 6-digit code is an exchange-traded fund."""
    code = normalize_symbol(symbol)
    if code in ASSET_REGISTRY:
        return ASSET_REGISTRY[code].asset_type == "etf"
    return code.startswith(("51", "56", "58", "15", "16"))


def is_main_board_stock(symbol: str) -> bool:
    """Return True ONLY for regular SSE/SZSE Main Board stocks (no ChiNext/STAR/BSE permission needed)."""
    code = normalize_symbol(symbol)
    return code.startswith(("600", "601", "603", "605", "000", "001", "002", "003"))


def get_price_limit_pct(symbol: str, name: str = "") -> float:
    """Return daily A-share price limit ratio (0.10, 0.20, 0.30, or 0.05 for ST)."""
    code = normalize_symbol(symbol)
    upper_name = (name or "").upper()
    if "ST" in upper_name:
        return 0.05
    if code.startswith(("300", "301", "688", "689", "588")):
        return 0.20
    if code.startswith(("4", "8")):
        return 0.30
    return 0.10


def get_asset_meta(symbol: str) -> AssetMeta:
    """Look up known metadata or infer sensible defaults for arbitrary A-share codes."""
    code = normalize_symbol(symbol)
    if code in ASSET_REGISTRY:
        return ASSET_REGISTRY[code]
    asset_type = "etf" if is_etf_symbol(code) else "stock"
    return AssetMeta(
        symbol=code,
        name=f"标的{code}",
        asset_type=asset_type,
        category="自定义ETF" if asset_type == "etf" else "自定义个股",
        exchange=infer_exchange(code),
    )
