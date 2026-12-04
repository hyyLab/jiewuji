"""M1 数据审计（v1.2.1 冻结接口）。audit_asof 只进训练/预测前质检链。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

DataContractError = C.DataContractError


@dataclass
class AuditResult:
    fit_end: pd.Timestamp
    row_count: dict[str, int]
    time_range: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    duplicate_datetime_count: dict[str, int]
    duplicate_version_count: dict[str, int]
    ordering_violation_count: dict[str, int]
    multi_version_time_count: int
    invalid_interval_count: dict[str, int]
    missing_rate_per_column: dict[str, float]
    valid_count_per_column: dict[str, int]
    rt_missing_rate_by_observed_price_quantile: dict[str, float]
    rt_observed_price_range: tuple[float, float] | None
    missing_by_calendar: pd.DataFrame
    missing_by_slot: pd.DataFrame
    missing_adjacent_price: pd.DataFrame
    forecast_vintage_available: bool
    vintage_backfill_violation_count: int
    schema_errors: list[str]
    warnings: list[str]


@dataclass
class FullAuditResult:
    generated_at: pd.Timestamp
    full_time_range: tuple[pd.Timestamp, pd.Timestamp]
    rt_full_price_range: tuple[float, float] | None
    missing_rate_full: dict[str, float]
    rt_missing_by_full_price_quantile: dict[str, float]
    seasonal_missing: pd.DataFrame
    diagnostics: dict[str, object]


def _resolve(data_dir: str) -> Path:
    return C._resolve(data_dir)


def _load(path: Path, filename: str, cols: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    """F-01/F-10：与 FeatureView 同源解析；诊断工具收集错误而不抛。"""
    if not path.exists():
        return pd.DataFrame(), [f"缺失文件: {path}"]
    raw = pd.read_csv(path)
    try:
        df = C.parse_table(raw, filename, cols)
    except (DataContractError, ValueError, TypeError) as exc:
        return pd.DataFrame(), [f"{filename}: {exc}"]
    return df, []


def _cut_asof(df: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    if df.empty:
        return df
    m = df[C.DATETIME_COL] <= asof
    if C.FCST_PUBLISHED_COL in df.columns:
        m &= df[C.FCST_PUBLISHED_COL] <= asof
    return df.loc[m].copy()


def _quantile_missing(rt: pd.Series) -> dict[str, float]:
    """按可观测 RT 价格分位分组，观察各组对应时段的缺失情况。"""
    obs = rt.dropna()
    if obs.empty:
        return {}
    edges = np.quantile(obs.to_numpy(), [0.2, 0.4, 0.6, 0.8])
    prev = rt.ffill()
    grp = np.digitize(prev.to_numpy(dtype="float64"), edges)
    valid = np.isfinite(prev.to_numpy(dtype="float64"))
    grp = np.where(valid, grp, -1)
    miss = rt.isna().to_numpy()
    labels = ["q0_20", "q20_40", "q40_60", "q60_80", "q80_100", "no_prior_price"]
    out = {}
    for g, label in enumerate(labels):
        sel = grp == (g if g < 5 else -1)
        out[label] = float(miss[sel].mean()) if sel.any() else float("nan")
    return out


def _adjacent_price(rt: pd.Series) -> pd.DataFrame:
    before = rt.ffill().where(rt.isna())
    after = rt.bfill().where(rt.isna())
    rows = []
    for side, s in (("before", before), ("after", after)):
        v = s.dropna()
        rows.append(
            {
                "side": side,
                "q10": float(v.quantile(0.10)) if len(v) else float("nan"),
                "q50": float(v.quantile(0.50)) if len(v) else float("nan"),
                "q90": float(v.quantile(0.90)) if len(v) else float("nan"),
                "count": int(len(v)),
            }
        )
    return pd.DataFrame(rows, columns=["side", "q10", "q50", "q90", "count"])


def audit_asof(data_dir: str, asof: pd.Timestamp) -> AuditResult:
    asof = C.validate_asof(asof)
    d = _resolve(data_dir)
    schema_errors: list[str] = []
    warnings: list[str] = []

    specs = [
        (C.RT_FILE, (C.RT_RAW_COL,)),
        (C.DA_FILE, (C.DA_RAW_COL,)),
        (C.ACTUALS_FILE, tuple(C.ACTUALS_COLS)),
        (C.FORECASTS_FILE, tuple(C.FCST_COLS)),
    ]
    full: dict[str, pd.DataFrame] = {}
    raw: dict[str, pd.DataFrame] = {}
    for filename, cols in specs:
        df, errs = _load(d / filename, filename, cols)
        schema_errors.extend(errs)
        if df.empty:
            full[filename] = pd.DataFrame()
            raw[filename] = pd.DataFrame()
            continue
        # F-03/F-08：全表（asof 截断前）执行与 FeatureView 相同的契约校验。
        # D-4 违例升级进 schema_errors，由 main.py 第 2 步统一硬失败。
        schema_errors.extend(f"{filename}: {e}" for e in C.validate_table(df, filename, cols))
        full[filename] = df
        raw[filename] = _cut_asof(df, asof)

    row_count = {k: int(len(v)) for k, v in raw.items()}
    time_range: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    duplicate_datetime_count: dict[str, int] = {}
    duplicate_version_count: dict[str, int] = {}
    ordering_violation_count: dict[str, int] = {}
    invalid_interval_count: dict[str, int] = {}
    missing_rate_per_column: dict[str, float] = {}
    valid_count_per_column: dict[str, int] = {}
    multi_version_time_count = 0

    for filename, cols in specs:
        src = full[filename]
        df = raw[filename]
        if src.empty:
            time_range[filename] = (pd.NaT, pd.NaT)
            duplicate_datetime_count[filename] = 0
            duplicate_version_count[filename] = 0
            ordering_violation_count[filename] = 0
            invalid_interval_count[filename] = 0
            for c in cols:
                missing_rate_per_column[f"{filename}:{c}"] = float("nan")
                valid_count_per_column[f"{filename}:{c}"] = 0
            warnings.append(f"{filename} 无 <=asof 数据")
            continue
        ts = src[C.DATETIME_COL]
        dts = raw[filename][C.DATETIME_COL] if not df.empty else ts.iloc[:0]
        time_range[filename] = (dts.min() if len(dts) else pd.NaT,
                                dts.max() if len(dts) else pd.NaT)
        has_col = C.FCST_PUBLISHED_COL in src.columns
        if has_col:
            # F-07：forecast 的合法多版本不计入 duplicate_datetime_count。
            duplicate_datetime_count[filename] = 0
            duplicate_version_count[filename] = int(
                src.duplicated(subset=[C.DATETIME_COL, C.FCST_PUBLISHED_COL]).sum()
            )
            vc = ts.value_counts()
            multi_version_time_count = int((vc > 1).sum())
        else:
            duplicate_datetime_count[filename] = int(ts.duplicated().sum())
            duplicate_version_count[filename] = 0
        # F-07：不排序，独立报告顺序违例与间隔违例。
        ordering_violation_count[filename] = int((ts.diff().dropna() < pd.Timedelta(0)).sum())
        uniq = ts.drop_duplicates()
        invalid_interval_count[filename] = int(
            (uniq.diff().dropna() != C.FREQ_DELTA).sum()
        ) if len(uniq) > 1 else 0
        for c in cols:
            key = f"{filename}:{c}"
            missing_rate_per_column[key] = float(df[c].isna().mean()) if not df.empty else float("nan")
            valid_count_per_column[key] = int(df[c].notna().sum()) if not df.empty else 0

    rt_df = raw[C.RT_FILE]
    rt = (
        rt_df.set_index(C.DATETIME_COL)[C.RT_RAW_COL].astype("float64")
        if not rt_df.empty
        else pd.Series(dtype="float64")
    )
    if not rt.empty:
        idx = pd.date_range(rt.index.min(), asof, freq=C.FREQ, tz=C.TZ)
        rt = rt.reindex(idx)
    obs = rt.dropna()
    rt_range = (float(obs.min()), float(obs.max())) if len(obs) else None

    if len(rt):
        slot = rt.index.hour * 4 + rt.index.minute // 15
        month = rt.index.month
        season = month.map(C.SEASON_MAP)
        miss = rt.isna()
        cal = pd.DataFrame({"month": month, "season": season, "miss": miss.to_numpy()})
        missing_by_calendar = (
            cal.groupby(["month", "season"], as_index=False)
            .agg(missing_rate=("miss", "mean"), observed_count=("miss", "count"))
        )
        by_slot = pd.DataFrame({"slot": slot, "miss": miss.to_numpy()})
        missing_by_slot = (
            by_slot.groupby("slot", as_index=False)
            .agg(missing_rate=("miss", "mean"), observed_count=("miss", "count"))
        )
    else:
        missing_by_calendar = pd.DataFrame(
            columns=["month", "season", "missing_rate", "observed_count"]
        )
        missing_by_slot = pd.DataFrame(
            columns=["slot", "missing_rate", "observed_count"]
        )

    # F-08：D-4 在 asof 截断前的全表统计，且违例进入 schema_errors（不再只是 warning）。
    fc_full = full[C.FORECASTS_FILE]
    backfill = 0
    if not fc_full.empty and C.FCST_PUBLISHED_COL in fc_full.columns:
        backfill = int((fc_full[C.FCST_PUBLISHED_COL] > fc_full[C.DATETIME_COL]).sum())
        if backfill:
            schema_errors.append(f"{C.FORECASTS_FILE}: D-4 published_at > valid_time: {backfill} 条")
            warnings.append(f"D-4 全表违例 {backfill} 条（截断前统计）")

    # F-09：与 FeatureView 共用唯一 vintage 判定入口。
    forecast_vintage_available = C.detect_forecast_vintage(str(d))

    return AuditResult(
        fit_end=asof,
        row_count=row_count,
        time_range=time_range,
        duplicate_datetime_count=duplicate_datetime_count,
        duplicate_version_count=duplicate_version_count,
        ordering_violation_count=ordering_violation_count,
        multi_version_time_count=multi_version_time_count,
        invalid_interval_count=invalid_interval_count,
        missing_rate_per_column=missing_rate_per_column,
        valid_count_per_column=valid_count_per_column,
        rt_missing_rate_by_observed_price_quantile=_quantile_missing(rt),
        rt_observed_price_range=rt_range,
        missing_by_calendar=missing_by_calendar,
        missing_by_slot=missing_by_slot,
        missing_adjacent_price=_adjacent_price(rt),
        forecast_vintage_available=forecast_vintage_available,
        vintage_backfill_violation_count=backfill,
        schema_errors=schema_errors,
        warnings=warnings,
    )
