"""M1 数据审计（v1.2 冻结接口）。audit_asof 只进训练/预测前质检链。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C


def _resolve(data_dir: str) -> Path:
    p = Path(data_dir)
    return p if p.is_absolute() else C.ROOT / p


@dataclass
class AuditResult:
    fit_end: pd.Timestamp
    row_count: dict[str, int]
    time_range: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    duplicate_datetime_count: dict[str, int]
    duplicate_version_count: dict[str, int]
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


def _load(data_dir: Path, filename: str) -> tuple[pd.DataFrame, list[str]]:
    path = data_dir / filename
    if not path.exists():
        return pd.DataFrame(), [f"缺失文件: {path}"]
    df = pd.read_csv(path)
    if C.DATETIME_COL not in df.columns:
        return df, [f"{filename} 缺少 {C.DATETIME_COL}"]
    df[C.DATETIME_COL] = pd.to_datetime(df[C.DATETIME_COL], utc=True).dt.tz_convert(C.TZ)
    if C.FCST_PUBLISHED_COL in df.columns:
        df[C.FCST_PUBLISHED_COL] = pd.to_datetime(
            df[C.FCST_PUBLISHED_COL], utc=True
        ).dt.tz_convert(C.TZ)
    return df, []


def _numeric(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        s = out[c]
        if s.dtype == object:
            s = s.replace(r"^\s*$", np.nan, regex=True)
        try:
            out[c] = pd.to_numeric(s, errors="raise").astype("float64")
        except (ValueError, TypeError) as exc:
            raise C.DataContractError(f"{c} 存在无法转换的非空字符串: {exc}") from exc
    return out


def _cut_asof(df: pd.DataFrame, asof: pd.Timestamp, is_forecast: bool) -> pd.DataFrame:
    if df.empty:
        return df
    m = df[C.DATETIME_COL] <= asof
    if is_forecast and C.FCST_PUBLISHED_COL in df.columns:
        m &= df[C.FCST_PUBLISHED_COL] <= asof
    return df.loc[m].copy()


def _quantile_missing(rt: pd.Series) -> dict[str, float]:
    """按可观测 RT 价格分位分组，观察各组对应时段的缺失率。"""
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
        (C.RT_FILE, (C.RT_RAW_COL,), False),
        (C.DA_FILE, (C.DA_RAW_COL,), False),
        (C.ACTUALS_FILE, tuple(C.ACTUALS_COLS), False),
        (C.FORECASTS_FILE, tuple(C.FCST_COLS), True),
    ]
    raw: dict[str, pd.DataFrame] = {}
    for filename, cols, is_fcst in specs:
        df, errs = _load(d, filename)
        schema_errors.extend(errs)
        if df.empty:
            raw[filename] = df
            continue
        for c in cols:
            if c not in df.columns:
                schema_errors.append(f"{filename} 缺少 {c}")
        df = _numeric(df, cols)
        raw[filename] = _cut_asof(df, asof, is_fcst)

    row_count = {k: int(len(v)) for k, v in raw.items()}
    time_range: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    duplicate_datetime_count: dict[str, int] = {}
    duplicate_version_count: dict[str, int] = {}
    invalid_interval_count: dict[str, int] = {}
    missing_rate_per_column: dict[str, float] = {}
    valid_count_per_column: dict[str, int] = {}

    for filename, cols, is_fcst in specs:
        df = raw[filename]
        if df.empty:
            time_range[filename] = (pd.NaT, pd.NaT)
            duplicate_datetime_count[filename] = 0
            duplicate_version_count[filename] = 0
            invalid_interval_count[filename] = 0
            for c in cols:
                missing_rate_per_column[f"{filename}:{c}"] = float("nan")
                valid_count_per_column[f"{filename}:{c}"] = 0
            warnings.append(f"{filename} 无 <=asof 数据")
            continue
        ts = df[C.DATETIME_COL]
        time_range[filename] = (ts.min(), ts.max())
        duplicate_datetime_count[filename] = int(ts.duplicated().sum())
        if is_fcst and C.FCST_PUBLISHED_COL in df.columns:
            duplicate_version_count[filename] = int(
                df.duplicated(subset=[C.DATETIME_COL, C.FCST_PUBLISHED_COL]).sum()
            )
        else:
            duplicate_version_count[filename] = 0
        uniq = ts.drop_duplicates().sort_values()
        invalid_interval_count[filename] = int(
            (uniq.diff().dropna() != C.FREQ_DELTA).sum()
        )
        for c in cols:
            if c not in df.columns:
                continue
            key = f"{filename}:{c}"
            missing_rate_per_column[key] = float(df[c].isna().mean())
            valid_count_per_column[key] = int(df[c].notna().sum())

    rt_df = raw[C.RT_FILE]
    rt = (
        rt_df.set_index(C.DATETIME_COL)[C.RT_RAW_COL].astype("float64")
        if not rt_df.empty and C.RT_RAW_COL in rt_df.columns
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

    fc_df = raw[C.FORECASTS_FILE]
    has_vintage = (
        not fc_df.empty and C.FCST_PUBLISHED_COL in fc_df.columns
    ) or (
        C.FCST_PUBLISHED_COL in pd.read_csv(d / C.FORECASTS_FILE, nrows=0).columns
        if (d / C.FORECASTS_FILE).exists()
        else False
    )
    backfill = 0
    if has_vintage and not fc_df.empty:
        backfill = int((fc_df[C.FCST_PUBLISHED_COL] > fc_df[C.DATETIME_COL]).sum())
        if backfill:
            warnings.append(f"published_at > valid_time 违例 {backfill} 条（D-4）")

    return AuditResult(
        fit_end=asof,
        row_count=row_count,
        time_range=time_range,
        duplicate_datetime_count=duplicate_datetime_count,
        duplicate_version_count=duplicate_version_count,
        invalid_interval_count=invalid_interval_count,
        missing_rate_per_column=missing_rate_per_column,
        valid_count_per_column=valid_count_per_column,
        rt_missing_rate_by_observed_price_quantile=_quantile_missing(rt),
        rt_observed_price_range=rt_range,
        missing_by_calendar=missing_by_calendar,
        missing_by_slot=missing_by_slot,
        missing_adjacent_price=_adjacent_price(rt),
        forecast_vintage_available=bool(has_vintage),
        vintage_backfill_violation_count=backfill,
        schema_errors=schema_errors,
        warnings=warnings,
    )
