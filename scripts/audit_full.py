"""离线全量诊断。物理位于 scripts/，不进入 src/ 预测依赖图。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.audit import FullAuditResult


def _resolve(data_dir: str) -> Path:
    return C._resolve(data_dir)


def audit_full(data_dir: str) -> FullAuditResult:
    d = _resolve(data_dir)
    frames: dict[str, pd.DataFrame] = {}
    coerce_count = 0
    parse_notes: list[str] = []
    for filename in (C.RT_FILE, C.DA_FILE, C.ACTUALS_FILE, C.FORECASTS_FILE):
        path = d / filename
        if not path.exists():
            frames[filename] = pd.DataFrame()
            parse_notes.append(f"缺失文件: {path}")
            continue
        df = pd.read_csv(path)
        # F-01：时间戳解析与生产加载器同源（禁止 utc=True 误解释 naive）。
        for col in (C.DATETIME_COL, C.FCST_PUBLISHED_COL):
            if col in df.columns:
                try:
                    df[col] = C.validate_timestamp_series(df[col], f"{filename}.{col}")
                except C.DataContractError as exc:
                    parse_notes.append(str(exc))
        # 离线诊断允许 coerce，但必须显式报强制转换数（禁止静默）。
        for col in C.TABLE_VALUE_COLS[filename]:
            if col not in df.columns:
                continue
            s = df[col]
            numeric = pd.to_numeric(s, errors="coerce")
            coerce_count += int((s.notna() & numeric.isna()).sum())
            df[col] = numeric.astype("float64")
        frames[filename] = df

    rt_df = frames[C.RT_FILE]
    if not rt_df.empty and C.RT_RAW_COL in rt_df.columns and C.DATETIME_COL in rt_df.columns:
        rt = rt_df[C.RT_RAW_COL].astype("float64")
        t0, t1 = rt_df[C.DATETIME_COL].min(), rt_df[C.DATETIME_COL].max()
    else:
        rt = pd.Series(dtype="float64")
        t0 = t1 = pd.NaT

    obs = rt.dropna()
    price_range = (float(obs.min()), float(obs.max())) if len(obs) else None
    if len(obs):
        edges = np.quantile(obs.to_numpy(), [0.2, 0.4, 0.6, 0.8])
        grp = np.digitize(rt.ffill().to_numpy(dtype="float64"), edges)
        miss = rt.isna().to_numpy()
        qmiss = {
            f"q{i}": float(miss[grp == i].mean()) if (grp == i).any() else float("nan")
            for i in range(5)
        }
    else:
        qmiss = {}

    missing_full: dict[str, float] = {}
    for filename, df in frames.items():
        for col in df.columns:
            if col in (C.DATETIME_COL, C.FCST_PUBLISHED_COL):
                continue
            missing_full[f"{filename}:{col}"] = float(df[col].isna().mean())

    seasonal = (
        pd.DataFrame(
            {
                "month": rt_df[C.DATETIME_COL].dt.month,
                "season": rt_df[C.DATETIME_COL].dt.month.map(C.SEASON_MAP),
                "miss": rt.isna().to_numpy(),
            }
        )
        .groupby(["month", "season"], as_index=False)["miss"]
        .mean()
        if not rt_df.empty
        else pd.DataFrame(columns=["month", "season", "miss"])
    )

    return FullAuditResult(
        generated_at=pd.Timestamp.now(tz=C.TZ),
        full_time_range=(t0, t1),
        rt_full_price_range=price_range,
        missing_rate_full=missing_full,
        rt_missing_by_full_price_quantile=qmiss,
        seasonal_missing=seasonal,
        diagnostics={
            "row_counts": {k: int(len(v)) for k, v in frames.items()},
            "coerced_value_count": coerce_count,
            "parse_notes": parse_notes,
        },
    )
