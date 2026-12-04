"""离线全量诊断。物理位于 scripts/，不进入 src/ 预测依赖图。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.audit import FullAuditResult


def _resolve(data_dir: str) -> Path:
    p = Path(data_dir)
    return p if p.is_absolute() else C.ROOT / p


def audit_full(data_dir: str) -> FullAuditResult:
    d = _resolve(data_dir)
    frames: dict[str, pd.DataFrame] = {}
    for filename in (C.RT_FILE, C.DA_FILE, C.ACTUALS_FILE, C.FORECASTS_FILE):
        path = d / filename
        df = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if not df.empty and C.DATETIME_COL in df.columns:
            df[C.DATETIME_COL] = pd.to_datetime(
                df[C.DATETIME_COL], utc=True
            ).dt.tz_convert(C.TZ)
        frames[filename] = df

    rt_df = frames[C.RT_FILE]
    if not rt_df.empty and C.RT_RAW_COL in rt_df.columns:
        rt = pd.to_numeric(rt_df[C.RT_RAW_COL], errors="coerce").astype("float64")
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
        for c in df.columns:
            if c in (C.DATETIME_COL, C.FCST_PUBLISHED_COL):
                continue
            v = pd.to_numeric(df[c], errors="coerce")
            missing_full[f"{filename}:{c}"] = float(v.isna().mean())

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
        diagnostics={"row_counts": {k: int(len(v)) for k, v in frames.items()}},
    )
