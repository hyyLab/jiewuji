"""离线清洗模块契约测试（A 侧，不依赖 M3–M6）。"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.clean import (
    DA_LONG_GAP_POLICY,
    DEFAULT_POLICY,
    CleanPolicy,
    clean_all_tables,
    clean_table,
)

START = "2025-01-01 00:00:00+08:00"


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range(start=pd.Timestamp(START), periods=n, freq=C.FREQ)


def _table(filename: str, values: dict[str, np.ndarray], n: int, with_pub: bool = False) -> pd.DataFrame:
    idx = _idx(n)
    df = pd.DataFrame({C.DATETIME_COL: idx})
    for col, arr in values.items():
        df[col] = np.asarray(arr, dtype="float64")
    if with_pub:
        df[C.FCST_PUBLISHED_COL] = idx - pd.Timedelta(days=4)
    return df


def _rt(a: np.ndarray) -> tuple[pd.DataFrame, str, tuple[str, ...]]:
    return _table(C.RT_FILE, {C.RT_RAW_COL: a}, len(a)), C.RT_FILE, (C.RT_RAW_COL,)


# ---------------------------------------------------------------------------
# 缺失分级
# ---------------------------------------------------------------------------

def test_short_gap_ffill_and_segment_head_bfill():
    a = np.full(200, 100.0)
    a[10:12] = np.nan          # 中间 2 点，左侧有效 -> ffill
    a[0:2] = np.nan            # 段首 2 点，只能右侧 -> bfill
    raw, fn, cols = _rt(a)
    out, reps = clean_table(raw, fn, cols)
    assert out[C.RT_RAW_COL].iloc[10:12].tolist() == [100.0, 100.0]
    assert out[C.RT_RAW_COL].iloc[0:2].tolist() == [100.0, 100.0]
    assert reps[0].short_filled == 4
    assert reps[0].future_sourced_fill == 2
    assert reps[0].missing_after == 0

    out2, reps2 = clean_table(raw, fn, cols, replace(DEFAULT_POLICY, allow_future_sourced_fill=False))
    assert np.isnan(out2[C.RT_RAW_COL].iloc[0]) and np.isnan(out2[C.RT_RAW_COL].iloc[1])
    assert out2[C.RT_RAW_COL].iloc[10:12].tolist() == [100.0, 100.0]
    assert reps2[0].future_sourced_fill == 0


def test_mid_gap_linear_interpolation():
    a = np.full(200, 100.0)
    a[20:28] = np.nan          # 8 点（2h），两侧有效 -> 线性插值
    out, reps = clean_table(*_rt(a))
    got = out[C.RT_RAW_COL].iloc[20:28].to_numpy()
    assert np.allclose(got, 100.0)
    assert reps[0].interp_filled == 8
    assert reps[0].missing_after == 0


def test_long_gap_kept_as_nan_and_marked():
    a = np.full(300, 100.0)
    a[50:200] = np.nan         # 150 点（>24h）-> 保留 NaN + 段级标记
    raw, fn, cols = _rt(a)
    out, reps = clean_table(raw, fn, cols)
    assert int(out[C.RT_RAW_COL].isna().sum()) == 150
    assert reps[0].long_gap_segments
    assert reps[0].long_gap_segments[0]["length"] == 150
    assert "2025-01-01" in reps[0].long_gap_segments[0]["start"]


def test_da_long_gap_mask_proxy_decision():
    a = np.full(400, 200.0)
    a[:150] = np.nan
    a[200:] = np.nan           # 两段长缺口，只有中间 50 点有值
    raw = _table(C.DA_FILE, {C.DA_RAW_COL: a}, len(a))
    out, reps = clean_table(raw, C.DA_FILE, (C.DA_RAW_COL,))
    assert reps[0].decision.startswith("mask_proxy")
    assert len(reps[0].long_gap_segments) == 2
    assert int(out[C.DA_RAW_COL].isna().sum()) == 350   # 一个点都没伪造
    assert DA_LONG_GAP_POLICY == "mask_proxy"


# ---------------------------------------------------------------------------
# 异常值
# ---------------------------------------------------------------------------

def test_isolated_spike_repaired_by_short_fill():
    a = np.full(240, 100.0) + 5.0 * np.sin(np.arange(240) / 8.0)
    a[100] = 5000.0           # 孤立单点尖峰
    out, reps = clean_table(*_rt(a))
    assert reps[0].outlier_points >= 1
    assert abs(float(out[C.RT_RAW_COL].iloc[100]) - 100.0) < 30.0
    assert reps[0].short_filled >= 1 or reps[0].interp_filled >= 1
    assert reps[0].missing_after == 0


def test_zscore_only_is_more_aggressive_than_intersection():
    a = np.full(240, 100.0) + 20.0 * np.sin(np.arange(240) / 6.0)
    a[100] = 5000.0
    raw, fn, cols = _rt(a)
    _, r_default = clean_table(raw, fn, cols)
    _, r_zonly = clean_table(raw, fn, cols, replace(DEFAULT_POLICY, zscore_only=True))
    assert r_zonly[0].outlier_points >= r_default[0].outlier_points
    assert r_zonly[0].z_candidates >= r_default[0].z_candidates


def test_negative_price_not_clipped_to_prediction_bound():
    a = np.full(200, 100.0)
    a[30:60] = -100.0         # 真实负电价连续段，不是孤立尖峰
    a[100] = -100.0           # 单点负价（相对邻域是尖峰，但不应被抬到 CLIP_MIN）
    out, _ = clean_table(*_rt(a))
    assert (out[C.RT_RAW_COL].iloc[30:60] == -100.0).all()
    assert out[C.RT_RAW_COL].min() <= -100.0    # 清洗层不做 -50 硬裁剪


# ---------------------------------------------------------------------------
# forecasts 与契约保持
# ---------------------------------------------------------------------------

def test_forecast_gaps_untouched_for_m2_row_fallback():
    n = 200
    vals = {c: np.full(n, 500.0) for c in C.FCST_COLS}
    vals[C.FCST_COLS[0]][20:40] = np.nan
    raw = _table(C.FORECASTS_FILE, vals, n)
    out, reps = clean_table(raw, C.FORECASTS_FILE, C.FCST_COLS)
    assert int(out[C.FCST_COLS[0]].isna().sum()) == 20
    assert reps[0].untouched_gaps
    assert "M2" in reps[0].decision


def test_cleaned_table_still_passes_contract_and_shape():
    n = 200
    vals = {c: np.full(n, 500.0) for c in C.FCST_COLS}
    vals[C.FCST_COLS[1]][10:12] = np.nan
    raw = _table(C.FORECASTS_FILE, vals, n, with_pub=True)
    expected_cols = list(raw.columns)
    expected_pub = raw[C.FCST_PUBLISHED_COL].copy()
    out, _ = clean_table(raw, C.FORECASTS_FILE, C.FCST_COLS)
    assert list(out.columns) == expected_cols
    assert len(out) == n
    pd.testing.assert_series_equal(
        out[C.FCST_PUBLISHED_COL].astype("int64"), expected_pub.astype("int64")
    )
    pd.testing.assert_series_equal(
        out[C.DATETIME_COL].astype("int64"), raw[C.DATETIME_COL].astype("int64")
    )
    assert C.validate_table(out, C.FORECASTS_FILE, C.FCST_COLS) == []


def test_forecast_without_published_at_supported():
    """真实数据的 feature_forecasts.csv 是 7 列无 vintage，必须能清洗。"""
    n = 200
    vals = {c: np.full(n, 500.0) for c in C.FCST_COLS}
    raw = _table(C.FORECASTS_FILE, vals, n, with_pub=False)
    out, reps = clean_table(raw, C.FORECASTS_FILE, C.FCST_COLS)
    assert len(out.columns) == 7
    assert reps[0].missing_before == 0


# ---------------------------------------------------------------------------
# 全表汇总与报告
# ---------------------------------------------------------------------------

def _all_frames(n: int = 300) -> dict[str, pd.DataFrame]:
    idx = _idx(n)
    rt = np.full(n, 100.0)
    rt[50:100] = np.nan
    da = np.full(n, 200.0)
    da[:120] = np.nan
    da[200:] = np.nan
    act = {c: np.full(n, 1000.0 + j) for j, c in enumerate(C.ACTUALS_COLS)}
    fct = {c: np.full(n, 500.0 + j) for j, c in enumerate(C.FCST_COLS)}
    fct[C.FCST_COLS[0]][10:30] = np.nan
    return {
        C.RT_FILE: _table(C.RT_FILE, {C.RT_RAW_COL: rt}, n),
        C.DA_FILE: _table(C.DA_FILE, {C.DA_RAW_COL: da}, n),
        C.ACTUALS_FILE: _table(C.ACTUALS_FILE, act, n),
        C.FORECASTS_FILE: _table(C.FORECASTS_FILE, fct, n),
    }


def test_clean_all_tables_report_and_da_baseline():
    frames = _all_frames()
    cleaned, report = clean_all_tables(frames, data_dir="data", out_dir="data_cleaned")
    assert set(cleaned) == set(C.TABLE_VALUE_COLS)
    assert len(report.tables) == 4
    assert report.da_long_gap_policy == "mask_proxy"
    assert report.da_decision["long_gap_points_kept_as_nan"] > 0
    assert report.da_decision["observed_baseline"]["observed_rows"] == 80
    assert report.totals["missing_after"] > 0       # 长段确实保留 NaN
    assert report.totals["cells"] == 300 * (1 + 1 + 8 + 6)
    assert any("CLIP_MIN" in note for note in report.notes)
    import json
    parsed = json.loads(report.to_json())
    assert parsed["schema_version"] == C.SCHEMA_VERSION


def test_all_cleaned_frames_roundtrip_contract():
    cleaned, _ = clean_all_tables(_all_frames())
    for fn, cols in C.TABLE_VALUE_COLS.items():
        raw_csv = cleaned[fn]
        df = C.parse_table(raw_csv, fn, cols)
        assert C.validate_table(df, fn, cols) == []
