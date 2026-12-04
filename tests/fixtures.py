"""共享合成数据 fixture（实现者 A 负责，v1.2 契约）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C


def synthetic_data_dir(
    tmp_path,
    days: int = 463,
    start: str = "2025-01-01 00:00:00+08:00",
    with_forecast_vintage: bool = True,
    revision_versions: bool = True,
    backfill_violation: bool = False,
) -> str:
    d = Path(tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range(start=pd.Timestamp(start), periods=days * C.STEPS_PER_DAY, freq=C.FREQ)
    idx = idx.tz_convert(C.TZ)
    n = len(idx)
    slot = (idx.hour * 4 + idx.minute // 15).to_numpy()
    rng = np.random.default_rng(7)

    rt = 130.0 + 120.0 * np.sin(2 * np.pi * slot / 96.0) + rng.normal(0, 15, n)
    rt[slot < 20] -= 160.0  # 负价
    rt[rng.random(n) < 0.03] = np.nan
    pd.DataFrame({C.DATETIME_COL: idx, C.RT_RAW_COL: rt}).to_csv(d / C.RT_FILE, index=False)

    da = 120.0 + 60.0 * np.sin(2 * np.pi * slot / 96.0) + rng.normal(0, 3, n)
    pd.DataFrame({C.DATETIME_COL: idx, C.DA_RAW_COL: da}).to_csv(d / C.DA_FILE, index=False)

    act = pd.DataFrame({C.DATETIME_COL: idx})
    for j, col in enumerate(C.ACTUALS_COLS):
        act[col] = 1000.0 + j * 10 + 100.0 * np.sin(2 * np.pi * slot / 96.0) + rng.normal(0, 5, n)
    act.to_csv(d / C.ACTUALS_FILE, index=False)

    fcst = pd.DataFrame({C.DATETIME_COL: idx})
    for j, col in enumerate(C.FCST_COLS):
        fcst[col] = 500.0 + j * 10 + 50.0 * np.sin(2 * np.pi * slot / 96.0) + rng.normal(0, 2, n)
    if with_forecast_vintage:
        # 主版提前 4 天发布，保证未来 192 点在测试 asof 下全部可见
        fcst[C.FCST_PUBLISHED_COL] = idx - pd.Timedelta("4D")
        if revision_versions:
            # 晚期修订版：published_at == valid_time（满足 D-4 的 <=），
            # 对 asof 之后的有效时刻必然 published_at > asof，应被剔除。
            late = fcst.copy()
            late[C.FCST_PUBLISHED_COL] = idx
            for col in C.FCST_COLS:
                late[col] = late[col] + 1000.0
            fcst = pd.concat([fcst, late], ignore_index=True)
        if backfill_violation:
            bad = fcst.iloc[[0]].copy()
            bad[C.DATETIME_COL] = idx[0]
            bad[C.FCST_PUBLISHED_COL] = idx[0] + C.FREQ_DELTA
            fcst = pd.concat([fcst, bad], ignore_index=True)
        # 同一 valid_time 的多版本相邻，且整体 datetime 严格升序
        fcst = fcst.sort_values(
            [C.DATETIME_COL, C.FCST_PUBLISHED_COL]
        ).reset_index(drop=True)
    fcst.to_csv(d / C.FORECASTS_FILE, index=False)
    return str(d)


def validate_schema(data_dir: str) -> list[str]:
    """按 0.3 校验，返回错误列表；空列表表示通过。"""
    d = Path(data_dir)
    errors: list[str] = []
    specs = [
        (C.RT_FILE, (C.RT_RAW_COL,)),
        (C.DA_FILE, (C.DA_RAW_COL,)),
        (C.ACTUALS_FILE, tuple(C.ACTUALS_COLS)),
        (C.FORECASTS_FILE, tuple(C.FCST_COLS)),
    ]
    for filename, cols in specs:
        path = d / filename
        if not path.exists():
            errors.append(f"缺失文件: {path}")
            continue
        head = pd.read_csv(path, nrows=0)
        for c in (C.DATETIME_COL,) + cols:
            if c not in head.columns:
                errors.append(f"{filename} 缺少 {c}")
        df = pd.read_csv(path)
        if C.DATETIME_COL in df.columns:
            ts = pd.to_datetime(df[C.DATETIME_COL], utc=True).dt.tz_convert(C.TZ)
            if filename == C.FORECASTS_FILE and C.FCST_PUBLISHED_COL in df.columns:
                pub = pd.to_datetime(
                    df[C.FCST_PUBLISHED_COL], utc=True
                ).dt.tz_convert(C.TZ)
                dup = pd.DataFrame(
                    {C.DATETIME_COL: ts, C.FCST_PUBLISHED_COL: pub}
                ).duplicated().any()
            else:
                dup = ts.duplicated().any()
            if dup:
                errors.append(f"{filename} 唯一性键重复")
            if (ts.astype("int64") % (15 * 60 * 1_000_000_000) != 0).any():
                errors.append(f"{filename} 存在非 15 分钟对齐时间戳")
        for c in cols:
            if c in df.columns:
                try:
                    pd.to_numeric(df[c].replace(r"^\s*$", np.nan, regex=True), errors="raise")
                except (ValueError, TypeError):
                    errors.append(f"{filename}.{c} 存在无法转换的非空字符串")
    return errors
