"""v1.2 全局常量、SCHEMA、特征列与时间工具（唯一来源，冻结）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


# D-7：异常类对象唯一定义于 config.py；views.py re-export 同名符号。
class LeakageError(RuntimeError):
    """信息越界。"""


class DataContractError(RuntimeError):
    """数据契约违规。"""


TZ = "Asia/Shanghai"
FREQ = "15min"
FREQ_DELTA = pd.Timedelta("15min")
STEPS_PER_DAY = 96
DEFAULT_HORIZON_DAYS = 30
DEFAULT_HORIZON_STEPS = 2880
REAL_FCST_STEPS = 192
FCST_AGE_SENTINEL = -1
FORECAST_VINTAGE_POLICY = "auto"  # "require" | "auto" | "disable"

DATA_DIR = Path("data")
MODEL_DIR = Path("artifacts/models")
OUTPUT_DIR = Path("artifacts/outputs")

CLIP_MIN = -50.0
CLIP_MIN_CONFIRMED = True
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
PURGE_LABEL_END_STEPS = 2976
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

SCHEMA_VERSION = "1.2.0"
FEATURE_SCHEMA_VERSION = "1.2.0"
CONFIG_VERSION = "1.2.0"
MODEL_VERSION = "1.2.0"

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
assert CLIP_MIN_CONFIRMED or CLIP_MIN is None


def validate_asof(asof: pd.Timestamp) -> pd.Timestamp:
    """公开校验工具；所有模块统一调用，避免各写一份时间断言。"""
    if not isinstance(asof, pd.Timestamp):
        raise DataContractError("asof 必须是 pd.Timestamp")
    if asof.tz is None or str(asof.tz) != TZ:
        raise DataContractError("asof 必须带 Asia/Shanghai 时区")
    if asof.second or asof.microsecond or asof.nanosecond or asof.minute % 15:
        raise DataContractError("asof 必须对齐 15 分钟网格")
    if asof.hour != 23 or asof.minute != 45:
        raise DataContractError("asof 必须为自然日 23:45")
    return asof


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
    start = asof + 97 * FREQ_DELTA
    idx = pd.date_range(start=start, periods=horizon_steps, freq=FREQ, tz=TZ)
    idx.name = "valid_time"
    return idx
