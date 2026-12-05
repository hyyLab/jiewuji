"""v1.2.1 全局常量、SCHEMA、公共契约工具与时间工具（唯一来源，冻结）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


# D-7：异常类对象唯一定义于 config.py；views.py / audit.py re-export 同名符号。
class LeakageError(RuntimeError):
    """信息越界。"""


class DataContractError(RuntimeError):
    """数据契约违规。"""


TZ = "Asia/Shanghai"
FREQ = "15min"
FREQ_DELTA = pd.Timedelta(minutes=15)
_NS_PER_STEP = 15 * 60 * 1_000_000_000
STEPS_PER_DAY = 96
DEFAULT_HORIZON_DAYS = 30
DEFAULT_HORIZON_STEPS = 2880
REAL_FCST_STEPS = 192
FCST_AGE_SENTINEL = -1

# F-09：vintage 可用性唯一判定入口（views / audit / fixtures 共用）。
FORECAST_VINTAGE_POLICY = "auto"  # "require" | "auto" | "disable"
# F-01：CSV 中 naive 时间戳的业务口径（国内现货 CSV 普遍为本地墙上时间）。
NAIVE_TIMESTAMP_POLICY = "localize"  # "localize" | "reject"
# F-04：precompute() 必须覆盖的窗口集合。
PRECOMPUTE_WINDOWS = (96, 672, 2688)

DATA_DIR = Path("data")
MODEL_DIR = Path("artifacts/models")
OUTPUT_DIR = Path("artifacts/outputs")

# H-2：取消输出硬裁剪。CLIP_MIN / CLIP_MAX 恒为 None，CLIP_MIN_CONFIRMED 恒为 False
# （后者仅为兼容 M5 现有读取而保留，不生效；v1.2.4 计划删除）。
# 本模拟环境考核要求捕获极值、曲线形态不严重失真：真实 RT 最低 -100、低于 -50 的
# 点占非空值 19%，硬裁剪会把这 19% 全部截成 -50。极值交给模型与分位数区间自行学习。
CLIP_MIN = None
CLIP_MIN_CONFIRMED = False
CLIP_MAX: Optional[float] = None

SEASON_MAP = {
    1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 2, 7: 2, 8: 2,
    9: 2, 10: 2, 11: 1, 12: 0,
}  # 0=dry 1=normal 2=wet
assert set(SEASON_MAP) == set(range(1, 13))

HORIZON_BUCKETS = ((1, 96, 1), (97, 672, 2), (673, 1440, 3), (1441, 2880, 4))

LAMBDA_H_PRIOR = 0.0
DA_DRIFT_CLIP_MODE = "asof_rolling_residual"
PROXY_MIN_SAMPLES = 8

TRAIN_ANCHOR_STEP_DAYS = 7
EVAL_ANCHOR_STEP_DAYS = 31
PURGE_LABEL_END_STEPS = 2880   # H-1：t(2880)=asof+2880*FREQ，末点即 label_end
SPLIT_RATIOS = (0.70, 0.15, 0.15)
RANDOM_STATE = 42
LGB_PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
    "seed": RANDOM_STATE,
    "num_threads": 1,
}

BATTERY_POWER_MW = 1.0
BATTERY_CAPACITY_MWH = 2.0
ETA_C = 0.95
ETA_D = 0.95
CHARGE_WINDOW_STEPS = 8
DISCHARGE_WINDOW_STEPS = 8
C_DEG_PER_CHG_MWH = 0.0
ORACLE_PROFIT_ELIGIBLE_YUAN = 10.0
DAILY_MIN_OBSERVED_RATIO = 0.80

# ---------------------------------------------------------------------------
# M7 后处理层（v1.2.3 增量，不改动任何冻结签名）：
# forecast() 之后、evaluate() 之前，由 main 编排调用 src/postprocess.py。
# 设计与全部实验证据见 docs/mae-surgery-report.md；选点协议（R1-R3，仅
# Eval，Test 仅终验）与生产常量的一致性由 scripts/mae_surgery_lab.py
# stage_final 断言：选定 (width, w) 必须等于下方两个常量。
# 1) 季节条件中位数嫁接层：训练标签中坍塌(RT<0)占比 >= 阈值的 (month, slot)
#    格点，把 P50 拉向该格点训练标签中位数。参数由训练期 purged walk-forward
#    选定（含 h>=97 限制，val MAE 106.95 -> 106.87，无害性检验），eval 月份
#    无训练格点时自动不生效；test 期整体 MAE 150.38 -> 140.31（单独层）。
# 2) 分时段分位混合层：当日 P50 滑动均值 argmax/argmin 选峰/谷窗，峰掺 P90、
#    谷掺 P10；(width, w) 由 R1-R3 规则在 Eval 中性区内取 eval_mae 最小者
#    （width=16、w=0.15，见 docs/surgery-data/final_combo.csv selected 行）。
# ---------------------------------------------------------------------------
POSTPROCESS_DIR_SUFFIX = "_post"   # 气候态表存放于 <model_dir><SUFFIX>/ 兄弟目录
CLIMATOLOGY_COLUMNS = ("month", "slot", "median", "collapse_rate", "n")
SEASONAL_LAYER_ENABLED = True
SEASONAL_MIN_CELL_SAMPLES = 20
SEASONAL_COLLAPSE_RATE_THRESHOLD = 0.5
SEASONAL_BLEND_S = 1.0
# 嫁接仅作用于 h >= 97（T+1 起）：T+0 段模型拥有昨日同刻的量新鲜信息，
# 自身条件估计更可信；实验证实全 horizon 嫁接会使 test B1 从 87.47 恶化到
# 100.53，限制后季节层自身不再触碰 T+0；B1 的残余变化（90.55 vs 87.47）
# 全部来自协议选定的分位混合（width=16）。
SEASONAL_MIN_HORIZON_STEPS = 97
PEAK_VALLEY_BLEND_W = 0.15
PEAK_VALLEY_BLEND_WIDTH_STEPS = 16

# F-13：节假日固定日历（B 的 features.py 按 {-1,0,1} 值域消费）。
HOLIDAY_UNKNOWN = -1
HOLIDAY_FALLBACK_CALENDAR: dict[str, tuple[str, ...]] = {
    "holidays": (),           # "YYYY-MM-DD"；权威数据由 data/ 提供，不内置、不编造
    "makeup_workdays": (),
}
HOLIDAY_FALLBACK_CALENDAR_PATH: Optional[Path] = DATA_DIR / "holiday_calendar.csv"

SCHEMA_VERSION = "1.2.3"            # H-1/H-2：统一升版，旧模型/旧特征一律失效
FEATURE_SCHEMA_VERSION = "1.2.3"
CONFIG_VERSION = "1.2.3"
MODEL_VERSION = "1.2.3"

DATETIME_COL = "datetime"
FCST_VALID_TIME_COL = "datetime"
FCST_PUBLISHED_COL = "published_at"
RT_FILE = "target_rt_price.csv"
DA_FILE = "feature_da_price.csv"
ACTUALS_FILE = "feature_actuals.csv"
FORECASTS_FILE = "feature_forecasts.csv"
RT_RAW_COL = "rt_node_price_2B"
DA_RAW_COL = "da_price"
RT_INTERNAL_COL = "rt"
DA_INTERNAL_COL = "da"
RT_RAW_TO_INTERNAL = {RT_RAW_COL: RT_INTERNAL_COL}
DA_RAW_TO_INTERNAL = {DA_RAW_COL: DA_INTERNAL_COL}

ACTUALS_COLS = (
    "actual_load",
    "act_new_energy_type_0",
    "act_new_energy_type_2",
    "act_new_energy_type_4",
    "act_new_energy_type_12",
    "act_gen_type_1",
    "sys_reserve_type_2",
    "sys_reserve_type_3",
)

FCST_COLS = (
    "fcst_total_gen",
    "fcst_non_market",
    "fcst_new_energy_type_4",
    "fcst_new_energy_type_13",
    "fcst_new_energy_type_14",
    "fcst_water",
)

TABLE_VALUE_COLS: dict[str, tuple[str, ...]] = {
    RT_FILE: (RT_RAW_COL,),
    DA_FILE: (DA_RAW_COL,),
    ACTUALS_FILE: ACTUALS_COLS,
    FORECASTS_FILE: FCST_COLS,
}

CATEGORICAL_FEATURES = (
    "dow",
    "is_weekend",
    "is_holiday",
    "is_makeup_workday",
    "month",
    "season",
    "h_bucket",
    "is_fcst_real",
)

FEATURE_COLUMNS: tuple[str, ...] = (
    # 日历与目标 horizon（7）
    "dow", "is_weekend", "is_holiday", "is_makeup_workday",
    "month", "season", "h",
    # RT 历史（9）
    "rt_lag_96", "rt_lag_192", "rt_lag_672",
    "rt_roll_mean_7d_asof",
    "rt_q10_same_dow_asof", "rt_q50_same_dow_asof", "rt_q90_same_dow_asof",
    "rt_missing_mask_lag", "rt_missing_run_length_asof",
    # DA 历史与代理（2）
    "da_lag_96", "da_proxy",
    # actuals 的 asof 侧特征（8）
    "actual_load_asof",
    "act_new_energy_type_0_asof", "act_new_energy_type_2_asof",
    "act_new_energy_type_4_asof", "act_new_energy_type_12_asof",
    "act_gen_type_1_asof",
    "sys_reserve_type_2_asof", "sys_reserve_type_3_asof",
    # forecast 融合（6）
    "fcst_total_gen", "fcst_non_market",
    "fcst_new_energy_type_4", "fcst_new_energy_type_13",
    "fcst_new_energy_type_14", "fcst_water",
    # forecast 元信息（3）
    "is_fcst_real", "fcst_age", "fcst_missing_mask",
    # horizon（2）
    "h_days", "h_bucket",
)  # 共 37 列，顺序冻结

assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 37
assert set(CATEGORICAL_FEATURES) <= set(FEATURE_COLUMNS)
# H-2 硬钉：任何把输出裁剪改回来的手滑都会在 import 期失败。
assert CLIP_MIN is None and CLIP_MAX is None and not CLIP_MIN_CONFIRMED


# ---------------------------------------------------------------------------
# F-01 / F-02：时间戳公共校验（views / audit / fixtures 同源）
# ---------------------------------------------------------------------------

def _resolve(data_dir: str | Path) -> Path:
    p = Path(data_dir)
    return p if p.is_absolute() else ROOT / p


def validate_grid(t: pd.Timestamp, label: str) -> pd.Timestamp:
    """F-02：所有接口时间戳入参必须带 TZ 且落在 15 分钟网格。"""
    if not isinstance(t, pd.Timestamp) or t.tz is None or str(t.tz) != TZ:
        raise DataContractError(f"{label} 必须是带 {TZ} 时区的 pd.Timestamp")
    if t.minute % 15 or t.second or t.microsecond or t.nanosecond:
        raise DataContractError(f"{label} 必须对齐 15 分钟网格: {t}")
    return t


def validate_asof(asof: pd.Timestamp) -> pd.Timestamp:
    validate_grid(asof, "asof")
    if asof.hour != 23 or asof.minute != 45:
        raise DataContractError("asof 必须为自然日 23:45")
    return asof


def validate_timestamp_series(s: pd.Series, label: str) -> pd.Series:
    """F-01：CSV 时间戳解析唯一入口。

    - 带 offset 的字符串 -> tz_convert(TZ)
    - naive 字符串      -> NAIVE_TIMESTAMP_POLICY="localize" 时 tz_localize(TZ)
                           "reject" 时直接抛 DataContractError
    禁止 utc=True 把 naive 解释为 UTC（会造成 8 小时整体错移，且 15min 网格检查抓不到）。
    """
    try:
        raw = pd.to_datetime(s, errors="raise")
    except (ValueError, TypeError) as exc:
        raise DataContractError(f"{label} 时间戳无法解析: {exc}") from exc
    if isinstance(raw.dtype, pd.DatetimeTZDtype):
        out = raw.dt.tz_convert(TZ)
    elif str(raw.dtype).startswith("datetime64"):
        if NAIVE_TIMESTAMP_POLICY == "reject":
            raise DataContractError(f"{label} 含 naive 时间戳，policy=reject 拒绝加载")
        out = raw.dt.tz_localize(TZ)
    else:
        raise DataContractError(f"{label} 含混合时区/无法归一化的时间戳")
    ns = out.astype("int64").to_numpy()
    if (ns % _NS_PER_STEP != 0).any():
        raise DataContractError(f"{label} 存在非 15 分钟对齐时间戳")
    return out


# ---------------------------------------------------------------------------
# F-03 / F-10：表级契约同源校验
# ---------------------------------------------------------------------------

def parse_table(
    df: pd.DataFrame,
    filename: str,
    value_cols: tuple[str, ...],
) -> pd.DataFrame:
    """规范化：时间戳 -> tz-aware Asia/Shanghai；数值列 -> float64。失败即抛。"""
    out = df.copy()
    if DATETIME_COL not in out.columns:
        raise DataContractError(f"{filename} 缺少 {DATETIME_COL}")
    out[DATETIME_COL] = validate_timestamp_series(out[DATETIME_COL], f"{filename}.{DATETIME_COL}")
    if FCST_PUBLISHED_COL in out.columns:
        out[FCST_PUBLISHED_COL] = validate_timestamp_series(
            out[FCST_PUBLISHED_COL], f"{filename}.{FCST_PUBLISHED_COL}"
        )
    for c in value_cols:
        if c not in out.columns:
            raise DataContractError(f"{filename} 缺少 {c}")
        s = out[c]
        if s.dtype == object:
            s = s.replace(r"^\s*$", np.nan, regex=True)
        try:
            out[c] = pd.to_numeric(s, errors="raise").astype("float64")
        except (ValueError, TypeError) as exc:
            raise DataContractError(f"{filename}.{c} 存在无法转换的非空字符串: {exc}") from exc
    return out


def validate_table(
    df: pd.DataFrame,
    filename: str,
    value_cols: tuple[str, ...],
) -> list[str]:
    """F-03/F-10：对已由 parse_table 规范化的表执行全部冻结契约检查，返回错误列表。

    检查项：列齐备与列数、唯一性键、datetime 非降序 + 复合键非降序、
    网格连续性、D-4 全表断言（published_at <= valid_time）、数值 dtype。
    调用方策略：FeatureView 非空即抛；audit_asof 记入 schema_errors；
    fixtures.validate_schema 直接返回错误列表。
    """
    errors: list[str] = []
    is_fcst = filename == FORECASTS_FILE
    has_col = FCST_PUBLISHED_COL in df.columns

    expected_cols = 1 + len(value_cols) + (1 if is_fcst and has_col else 0)
    if len(df.columns) != expected_cols:
        errors.append(f"{filename} 列数不符: 期望 {expected_cols}，实际 {len(df.columns)}")
    for c in (DATETIME_COL,) + tuple(value_cols):
        if c not in df.columns:
            errors.append(f"{filename} 缺少 {c}")
    if not is_fcst and has_col:
        errors.append(f"{filename} 不应包含 {FCST_PUBLISHED_COL}")
    if errors:
        return errors

    ts = df[DATETIME_COL]
    if not isinstance(ts.dtype, pd.DatetimeTZDtype) or str(ts.dtype.tz) != TZ:
        errors.append(f"{filename}.{DATETIME_COL} 必须为 datetime64[ns, {TZ}]")
    if (ts.diff().dropna() < pd.Timedelta(0)).any():
        errors.append(f"{filename} datetime 非升序（禁止静默排序）")

    uniq_ts = ts.drop_duplicates()
    if len(uniq_ts) > 1 and (uniq_ts.diff().dropna() != FREQ_DELTA).any():
        errors.append(f"{filename} 唯一 datetime 序列存在非 {FREQ} 间隔")

    if is_fcst and has_col:
        pub = df[FCST_PUBLISHED_COL]
        pub_ok = isinstance(ts.dtype, pd.DatetimeTZDtype) and isinstance(pub.dtype, pd.DatetimeTZDtype)
        if not pub_ok:
            errors.append(f"{filename}.{FCST_PUBLISHED_COL} 必须为 datetime64[ns, {TZ}]")
        else:
            bad = int((pub.astype("int64").to_numpy()
                       > ts.astype("int64").to_numpy()).sum())
            if bad:
                errors.append(f"D-4 published_at > valid_time: {bad} 条")
            # 同一 valid_time 内 published_at 必须非降序（复合键排序契约）
            order = np.lexsort((pub.astype("int64").to_numpy(), ts.astype("int64").to_numpy()))
            if not np.array_equal(order, np.arange(len(df))):
                errors.append(f"{filename} 复合键 (datetime, published_at) 未按非降序排列")
        key = [DATETIME_COL, FCST_PUBLISHED_COL]
    else:
        key = [DATETIME_COL]
    if df.duplicated(subset=key).any():
        errors.append(f"{filename} 唯一性键 {tuple(key)} 存在重复")

    for c in value_cols:
        if str(df[c].dtype) != "float64":
            errors.append(f"{filename}.{c} 必须为 float64")
    return errors


def detect_forecast_vintage(data_dir: str | Path) -> bool:
    """F-09：vintage 可用性的唯一判定入口（运行时探测，禁止硬编码）。

    True  = 物理含 published_at 且 policy != "disable"
    policy="require" 且缺列 -> 抛 DataContractError
    """
    p = _resolve(data_dir) / FORECASTS_FILE
    if not p.exists():
        raise DataContractError(f"缺失文件: {p}")
    head = pd.read_csv(p, nrows=0)
    physical = FCST_PUBLISHED_COL in head.columns
    if FORECAST_VINTAGE_POLICY == "require" and not physical:
        raise DataContractError("policy=require 但 forecasts 缺少 published_at")
    return physical and FORECAST_VINTAGE_POLICY != "disable"


def forecast_index(
    asof: pd.Timestamp,
    horizon_steps: int = DEFAULT_HORIZON_STEPS,
) -> pd.DatetimeIndex:
    """独家实现：其他模块一律 from src.config import forecast_index。"""
    validate_asof(asof)
    if not isinstance(horizon_steps, int) or isinstance(horizon_steps, bool):
        raise DataContractError("horizon_steps 必须为 int")
    if horizon_steps <= 0 or horizon_steps > DEFAULT_HORIZON_STEPS:
        raise DataContractError("horizon_steps 必须落在 1..2880")
    idx = pd.date_range(
        # H-1：窗口自 T 当日 00:00 起算（asof = T-1 23:45），
        # t(h) = asof + h * FREQ，h=1..2880；末点 = T+29 23:45。
        start=asof + FREQ_DELTA, periods=horizon_steps, freq=FREQ, tz=TZ
    )
    idx.name = "valid_time"
    return idx
