"""共享合成数据 fixture（实现者 A 负责，v1.2.1 契约）。"""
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
    naive_timestamps: bool = False,
) -> str:
    d = Path(tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range(
        start=pd.Timestamp(start), periods=days * C.STEPS_PER_DAY, freq=C.FREQ
    )
    idx = idx.tz_convert(C.TZ)
    n = len(idx)
    slot = (idx.hour * 4 + idx.minute // 15).to_numpy()
    rng = np.random.default_rng(7)

    def write_ts(df: pd.DataFrame, path: Path) -> None:
        out = df.copy()
        if naive_timestamps:
            out[C.DATETIME_COL] = pd.to_datetime(out[C.DATETIME_COL]).dt.tz_localize(None)
            if C.FCST_PUBLISHED_COL in out.columns:
                out[C.FCST_PUBLISHED_COL] = pd.to_datetime(
                    out[C.FCST_PUBLISHED_COL]
                ).dt.tz_localize(None)
        out.to_csv(path, index=False)

    rt = 130.0 + 120.0 * np.sin(2 * np.pi * slot / 96.0) + rng.normal(0, 15, n)
    rt[slot < 20] -= 160.0  # 负价
    rt[rng.random(n) < 0.03] = np.nan
    write_ts(pd.DataFrame({C.DATETIME_COL: idx, C.RT_RAW_COL: rt}), d / C.RT_FILE)

    da = 120.0 + 60.0 * np.sin(2 * np.pi * slot / 96.0) + rng.normal(0, 3, n)
    write_ts(pd.DataFrame({C.DATETIME_COL: idx, C.DA_RAW_COL: da}), d / C.DA_FILE)

    act = pd.DataFrame({C.DATETIME_COL: idx})
    for j, col in enumerate(C.ACTUALS_COLS):
        act[col] = 1000.0 + j * 10 + 100.0 * np.sin(2 * np.pi * slot / 96.0) + rng.normal(0, 5, n)
    write_ts(act, d / C.ACTUALS_FILE)

    fcst = pd.DataFrame({C.DATETIME_COL: idx})
    for j, col in enumerate(C.FCST_COLS):
        fcst[col] = 500.0 + j * 10 + 50.0 * np.sin(2 * np.pi * slot / 96.0) + rng.normal(0, 2, n)
    if with_forecast_vintage:
        # 主版提前 4 天发布，保证未来 192 点在测试 asof 下全部可见
        fcst[C.FCST_PUBLISHED_COL] = idx - pd.Timedelta(days=4)
        if revision_versions:
            # 事后修订版：published_at == valid_time（满足 D-4 的 <=）。
            # 对未来 valid_time 必然 published_at > asof，应被剔除。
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
        # 同一 valid_time 的多版本相邻，且整体按复合键非降序
        fcst = fcst.sort_values(
            [C.DATETIME_COL, C.FCST_PUBLISHED_COL]
        ).reset_index(drop=True)
    write_ts(fcst, d / C.FORECASTS_FILE)
    return str(d)


def validate_schema(data_dir: str) -> list[str]:
    """F-10：与 FeatureView / audit_asof 完全同源（config.parse_table + validate_table）。

    覆盖：必需列与文件列数、datetime/published_at 解析与 15min 网格、
    published_at <= valid_time（D-4）、forecast 复合键排序与唯一性、
    网格连续性、数值 dtype。返回错误列表；空列表表示通过。
    仅作 fixture 自检，运行时合格性仍以 FeatureView 构造为唯一依据。
    """
    d = Path(data_dir)
    errors: list[str] = []
    for filename, cols in C.TABLE_VALUE_COLS.items():
        path = d / filename
        if not path.exists():
            errors.append(f"缺失文件: {path}")
            continue
        raw = pd.read_csv(path)
        try:
            df = C.parse_table(raw, filename, cols)
        except (C.DataContractError, ValueError, TypeError) as exc:
            errors.append(f"{filename}: {exc}")
            continue
        errors.extend(f"{filename}: {e}" for e in C.validate_table(df, filename, cols))
    return errors
