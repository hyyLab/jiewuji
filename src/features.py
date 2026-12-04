"""M3 特征工程：特征信息集固定于 asof（v1.2.3）。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src import config as C
from src.proxies import ProxyBundle
from src.views import FeatureView

# §0.7：FEATURE_COLUMNS 唯一定义于 config.py；此处仅 re-export。
FEATURE_COLUMNS = C.FEATURE_COLUMNS


@dataclass
class FeatureMeta:
    asof: pd.Timestamp
    feature_schema_version: str
    horizon_steps: int
    source_max_time: dict[str, pd.Timestamp | None]
    historical_source_max_time: pd.Timestamp
    slot_indexed_columns: tuple[str, ...]
    holiday_calendar_coverage: tuple[pd.Timestamp, pd.Timestamp] | None
    holiday_fallback_dates: tuple[pd.Timestamp, ...]
    categorical_features: tuple[str, ...]


@dataclass
class FeatureResult:
    X: pd.DataFrame
    meta: FeatureMeta


def _slot_history(series: pd.Series, target: pd.DatetimeIndex,
                  asof: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    """按目标 slot 回看完整自然日，禁止映射到 asof 之后。"""
    if series.empty:
        return (pd.Series(np.nan, index=target, dtype="float64"),
                pd.Series(1, index=target, dtype="int8"))
    ahead = ((target.asi8 - asof.value) // C.FREQ_DELTA.value).astype("int64")
    days_back = np.maximum(1, (ahead + C.STEPS_PER_DAY - 1) // C.STEPS_PER_DAY)
    src_ns = target.asi8 - days_back * C.STEPS_PER_DAY * C.FREQ_DELTA.value
    src_idx = pd.DatetimeIndex(src_ns, tz=C.TZ, name="valid_time")
    values = series.reindex(src_idx).to_numpy(dtype="float64")
    return (pd.Series(values, index=target, dtype="float64"),
            pd.Series(np.isnan(values).astype("int8"), index=target, dtype="int8"))


def _holiday_calendar(target: pd.DatetimeIndex):
    dates = pd.Index(target.normalize().unique()).sort_values()
    mapping: dict[date, tuple[int, int]] = {}
    covered: set[date] = set()
    fb_holidays = {str(x) for x in C.HOLIDAY_FALLBACK_CALENDAR.get("holidays", ())}
    fb_workdays = {str(x) for x in C.HOLIDAY_FALLBACK_CALENDAR.get("makeup_workdays", ())}
    path = C._resolve(C.HOLIDAY_FALLBACK_CALENDAR_PATH) if C.HOLIDAY_FALLBACK_CALENDAR_PATH is not None else None
    if path is not None and path.exists():
        cal = pd.read_csv(path)
        # 文档未冻结 CSV schema；采用 date,is_holiday,is_makeup_workday 三列。
        required = {"date", "is_holiday", "is_makeup_workday"}
        if not required.issubset(cal.columns):
            raise C.DataContractError("holiday_calendar.csv 必须包含 date,is_holiday,is_makeup_workday")
        parsed = pd.to_datetime(cal["date"], errors="raise").dt.date
        for d, hol, makeup in zip(parsed, cal["is_holiday"], cal["is_makeup_workday"]):
            if pd.isna(hol) or pd.isna(makeup) or int(hol) not in (0, 1) or int(makeup) not in (0, 1):
                raise C.DataContractError("holiday_calendar.csv 标记必须为 0/1")
            mapping[d] = (int(hol), int(makeup))
            covered.add(d)
    try:
        from chinese_calendar import is_holiday, is_workday
    except ImportError:
        is_holiday = is_workday = None

    fallback: set[date] = set()
    for ts in dates:
        d = ts.date()
        if d in mapping:
            continue
        if d.isoformat() in fb_holidays:
            mapping[d] = (1, 0)
            covered.add(d)
            fallback.add(d)
        elif d.isoformat() in fb_workdays:
            mapping[d] = (0, 1)
            covered.add(d)
            fallback.add(d)
        elif is_holiday is not None:
            try:
                hol, work = bool(is_holiday(d)), bool(is_workday(d))
                makeup = d.weekday() >= 5 and work
                mapping[d] = (int(hol and not makeup), int(makeup))
                covered.add(d)
            except (ValueError, NotImplementedError):
                fallback.add(d)
        else:
            fallback.add(d)

    hvals, mvals = [], []
    for ts in target:
        pair = mapping.get(ts.date())
        hvals.append(C.HOLIDAY_UNKNOWN if pair is None else pair[0])
        mvals.append(C.HOLIDAY_UNKNOWN if pair is None else pair[1])
    coverage = ((pd.Timestamp(min(covered), tz=C.TZ), pd.Timestamp(max(covered), tz=C.TZ))
                if covered else None)
    fallback_dates = tuple(pd.Timestamp(d, tz=C.TZ) for d in sorted(fallback))
    return (pd.Series(hvals, index=target, dtype="int8"),
            pd.Series(mvals, index=target, dtype="int8"), coverage, fallback_dates)


def _same_dow_quantiles(hist: pd.Series, target: pd.DatetimeIndex):
    if hist.empty:
        nan = np.full(len(target), np.nan)
        return nan.copy(), nan.copy(), nan.copy()
    frame = pd.DataFrame({
        "value": hist.to_numpy(dtype="float64"),
        "dow": hist.index.dayofweek,
        "slot": hist.index.hour * 4 + hist.index.minute // 15,
    })
    quantiles = frame.groupby(["dow", "slot"])["value"].quantile([.1, .5, .9]).unstack()
    keys = pd.MultiIndex.from_arrays(
        [target.dayofweek, target.hour * 4 + target.minute // 15],
        names=["dow", "slot"],
    )
    aligned = quantiles.reindex(keys)
    return tuple(aligned[q].to_numpy(dtype="float64") for q in (.1, .5, .9))


def build_features(view: FeatureView, asof: pd.Timestamp, proxies: ProxyBundle,
                   horizon_steps: int = 2880) -> FeatureResult:
    asof = C.validate_asof(asof)
    if view.asof != asof:
        raise C.DataContractError("view.asof 必须等于 asof")
    if proxies.asof != asof or proxies.horizon_steps != horizon_steps:
        raise C.DataContractError("ProxyBundle.asof/horizon_steps 与请求不一致")
    idx = C.forecast_index(asof, horizon_steps)
    h = np.arange(1, horizon_steps + 1, dtype="int64")
    dow = idx.dayofweek.to_numpy(dtype="int64")
    holiday, makeup, calendar_coverage, fallback_dates = _holiday_calendar(idx)
    season = np.array([C.SEASON_MAP[int(m)] for m in idx.month], dtype="int64")
    buckets = np.empty(horizon_steps, dtype="int64")
    for lo, hi, value in C.HORIZON_BUCKETS:
        buckets[(h >= lo) & (h <= hi)] = value

    # FeatureView 在构造时已物理切片 <=asof；以下所有读取仍显式以 asof 结束。
    start = asof - pd.Timedelta(days=70)
    rt = view.rt(start, asof)
    da = view.da(start, asof)
    actuals = view.actuals(start, asof)
    rt96, rt_mask = _slot_history(rt, idx, asof)
    rt192, _ = _slot_history(rt, idx - 96 * C.FREQ_DELTA, asof)
    rt672, _ = _slot_history(rt, idx - 576 * C.FREQ_DELTA, asof)
    da96, _ = _slot_history(da, idx, asof)

    rt7 = rt.loc[rt.index >= asof - pd.Timedelta(days=7)]
    roll_mean = float(rt7.mean()) if len(rt7) else np.nan
    q10, q50, q90 = _same_dow_quantiles(rt, idx)
    missing_run = 0
    for is_missing in rt.isna().to_numpy(dtype=bool)[::-1]:
        if not is_missing:
            break
        missing_run += 1
    run_values = np.full(horizon_steps, missing_run, dtype="int64")

    actual_values = {}
    for col in C.ACTUALS_COLS:
        observed = actuals[col].dropna()
        actual_values[col] = float(observed.iloc[-1]) if len(observed) else np.nan

    fcst = proxies.fcst
    if not fcst.index.equals(idx) or tuple(fcst.columns) != tuple(C.FCST_COLS):
        raise C.DataContractError("ProxyBundle.fcst index/列序不匹配")
    X = pd.DataFrame(index=idx)
    X["dow"] = dow
    X["is_weekend"] = (dow >= 5).astype("int64")
    X["is_holiday"] = holiday.to_numpy()
    X["is_makeup_workday"] = makeup.to_numpy()
    X["month"] = idx.month.astype("int64")
    X["season"] = season
    X["h"] = h
    X["rt_lag_96"] = rt96.to_numpy()
    X["rt_lag_192"] = rt192.to_numpy()
    X["rt_lag_672"] = rt672.to_numpy()
    X["rt_roll_mean_7d_asof"] = roll_mean
    X["rt_q10_same_dow_asof"] = q10
    X["rt_q50_same_dow_asof"] = q50
    X["rt_q90_same_dow_asof"] = q90
    X["rt_missing_mask_lag"] = rt_mask.to_numpy()
    X["rt_missing_run_length_asof"] = run_values
    X["da_lag_96"] = da96.to_numpy()
    X["da_proxy"] = proxies.da.reindex(idx).to_numpy(dtype="float64")
    X["actual_load_asof"] = actual_values[C.ACTUALS_COLS[0]]
    for col in C.ACTUALS_COLS[1:]:
        X[f"{col}_asof"] = actual_values[col]
    for col in C.FCST_COLS:
        X[col] = fcst[col].to_numpy(dtype="float64")
    X["is_fcst_real"] = proxies.is_fcst_real.reindex(idx).to_numpy(dtype="int8")
    X["fcst_age"] = proxies.fcst_age.reindex(idx).to_numpy(dtype="int32")
    X["fcst_missing_mask"] = proxies.fcst_missing_mask_compressed.reindex(idx).to_numpy(dtype="int8")
    X["h_days"] = ((h - 1) // C.STEPS_PER_DAY + 1).astype("int64")
    X["h_bucket"] = buckets
    X = X.loc[:, list(FEATURE_COLUMNS)]
    for col in ("dow", "is_weekend", "is_holiday", "is_makeup_workday", "month", "season",
                "h", "rt_missing_mask_lag", "rt_missing_run_length_asof", "is_fcst_real",
                "fcst_age", "fcst_missing_mask", "h_days", "h_bucket"):
        X[col] = X[col].astype("int64")
    if not X.index.equals(idx) or tuple(X.columns) != tuple(FEATURE_COLUMNS):
        raise C.DataContractError("特征索引或 37 列顺序不符合 v1.2.3")

    source_max = {
        "rt": rt.index.max() if len(rt) else None,
        "da": da.index.max() if len(da) else None,
        "actuals": actuals.index.max() if len(actuals) else None,
        "fcst_history": asof,
        "forecast_proxy": asof,
    }
    for name, value in source_max.items():
        if value is not None and value > asof:
            raise C.LeakageError(f"{name} 特征来源越过 asof: {value}")
    historical_max = max(v for v in source_max.values() if v is not None)
    meta = FeatureMeta(
        asof=asof, feature_schema_version=C.FEATURE_SCHEMA_VERSION,
        horizon_steps=horizon_steps, source_max_time=source_max,
        historical_source_max_time=historical_max,
        slot_indexed_columns=("rt_lag_96", "rt_lag_192", "rt_lag_672", "da_lag_96"),
        holiday_calendar_coverage=calendar_coverage,
        holiday_fallback_dates=fallback_dates,
        categorical_features=tuple(C.CATEGORICAL_FEATURES),
    )
    return FeatureResult(X=X, meta=meta)
