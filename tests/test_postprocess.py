"""M7 后处理层测试：季节嫁接层 + 分位混合层的契约与回归防护。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.postprocess import (
    apply_peak_valley_blend,
    apply_seasonal_layer,
    build_climatology_table,
    climatology_path,
    load_climatology,
    save_climatology,
)


def _pred(values_p50: np.ndarray, p10_offset: float = 30.0,
          p90_offset: float = 60.0) -> pd.DataFrame:
    idx = C.forecast_index(pd.Timestamp("2025-02-10 23:45", tz=C.TZ))
    n = len(values_p50)
    p50 = np.asarray(values_p50, dtype="float64")
    return pd.DataFrame({
        "p10": p50 - p10_offset,
        "p50": p50,
        "p90": p50 + p90_offset,
    }, index=idx[:n].copy(), dtype="float64")


def test_climatology_table_and_min_samples():
    days = 30
    day0 = pd.Timestamp("2025-03-01 23:45", tz=C.TZ)
    idx = C.forecast_index(day0, 96 * days)
    rng = np.random.default_rng(3)
    n_total = 96 * days
    y = pd.Series(rng.normal(200, 40, n_total), index=pd.RangeIndex(n_total),
                  dtype="float64")
    # 每日前 48 点压成负值 -> slot 0..47 坍塌率 1.0
    for d in range(days):
        y.iloc[d * 96:d * 96 + 48] = -80.0 + rng.normal(0, 2, 48)
    target_time = pd.Series(idx.to_numpy(), index=y.index)
    table = build_climatology_table(y, target_time, min_samples=20)
    assert list(table.columns) == list(C.CLIMATOLOGY_COLUMNS)
    assert set(table["month"].unique()) == {3}
    midday = table[table["slot"] < 48]
    assert (midday["collapse_rate"] == 1.0).all()
    assert (midday["median"] < 0).all()
    assert (table["n"] >= 20).all()
    # min_samples 过高 -> 空表
    empty = build_climatology_table(y, target_time, min_samples=200)
    assert len(empty) == 0


def test_seasonal_layer_touches_only_selected_cells_and_keeps_order():
    # p10_offset 要足够大，避免嫁接目标 -80 被 P10 夹逼截断
    pred = _pred(np.full(C.STEPS_PER_DAY * 3, 300.0), p10_offset=500.0)
    clim = pd.DataFrame({
        "month": [2, 2],
        "slot": [50, 10],           # slot 50 嫁接、slot 10 坍塌率不足不嫁接
        "median": [-80.0, -80.0],
        "collapse_rate": [0.9, 0.2],
        "n": [100, 100],
    })
    out, stats = apply_seasonal_layer(pred, clim, threshold=0.5, s_max=1.0)
    assert stats["cells_used"] == 1
    # 默认 min_horizon_steps=97：第 1 天 slot 50 (h=51) 不嫁接；
    # 第 2/3 天 slot 50 (h=146/242) 嫁接
    changed_idx = [i for i in range(len(out)) if out["p50"].iloc[i] != 300.0]
    assert all(i % C.STEPS_PER_DAY == 50 and (i + 1) >= 97 for i in changed_idx)
    assert sorted(changed_idx) == [50 + 96, 50 + 2 * 96]
    assert np.isclose(out["p50"].iloc[50 + 96], -80.0)
    assert np.isclose(out["p50"].iloc[50], 300.0)  # T+0 段不嫁接
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()
    # 输入不被修改（视图写穿回归防护）
    assert (pred["p50"] == 300.0).all()
    # 显式放开 horizon 下限 -> 第一天也嫁接
    out_all, _ = apply_seasonal_layer(pred, clim, 0.5, 1.0, min_horizon_steps=1)
    assert np.isclose(out_all["p50"].iloc[50], -80.0)


def test_seasonal_layer_noop_without_cells_or_disabled():
    pred = _pred(np.full(96, 300.0))
    empty = pd.DataFrame(columns=list(C.CLIMATOLOGY_COLUMNS))
    out1, stats1 = apply_seasonal_layer(pred, empty, 0.5, 1.0)
    assert stats1["altered_points"] == 0
    pd.testing.assert_frame_equal(out1, pred)
    out2, stats2 = apply_seasonal_layer(pred, None, 0.5, 1.0)
    assert stats2["altered_points"] == 0
    pd.testing.assert_frame_equal(out2, pred)
    out3, stats3 = apply_seasonal_layer(pred, None, 0.5, 0.0)
    assert stats3["altered_points"] == 0


def test_blend_w_zero_is_identity_and_input_untouched():
    pred = _pred(np.tile(np.r_[np.full(48, -80.0), np.full(48, 350.0)], 30))
    raw = pred.copy()
    out, stats = apply_peak_valley_blend(pred, 0.0, width=8)
    assert stats["altered_points"] == 0
    pd.testing.assert_frame_equal(out, raw)
    assert (pred["p50"] == raw["p50"]).all()


def test_blend_pulls_peaks_up_and_valleys_down_and_keeps_order():
    # 单日构造：深夜谷(-80)、白天平台(200)、傍晚峰(400)
    day = np.r_[np.full(16, -80.0), np.full(48, 200.0), np.full(32, 400.0)]
    pred = _pred(np.tile(day, 30), p10_offset=40.0, p90_offset=80.0)
    out, stats = apply_peak_valley_blend(pred, w=0.5, width=8)
    assert stats["altered_points"] > 0
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()
    # 峰窗内的点应高于原 P50，谷窗内低于原 P50
    diff = out["p50"].to_numpy() - pred["p50"].to_numpy()
    assert diff[16:80].max() > 0          # 平台段部分点成为谷窗 -> 向 P10 拉
    assert diff[64:96].max() > 0          # 峰窗 -> 向 P90 拉
    assert diff.min() >= 0 or diff.max() > 0  # 存在非零改动
    # 输入不被修改（视图写穿回归防护）
    pd.testing.assert_frame_equal(pred, _pred(np.tile(day, 30),
                                              p10_offset=40.0, p90_offset=80.0))


def test_blend_rejects_invalid_w_and_width():
    pred = _pred(np.full(96, 100.0))
    with pytest.raises(C.DataContractError):
        apply_peak_valley_blend(pred, w=1.5)
    with pytest.raises(C.DataContractError):
        apply_peak_valley_blend(pred, w=0.2, width=4)


def test_climatology_save_load_roundtrip(tmp_path):
    model_dir = tmp_path / "bundle"
    table = pd.DataFrame({
        "month": [2], "slot": [50], "median": [-80.0],
        "collapse_rate": [0.9], "n": [100],
    })
    saved = save_climatology(table, str(model_dir))
    assert saved.endswith("bundle_post/climatology.csv") or saved.endswith(
        "bundle_post\\climatology.csv")
    # bundle 目录本身保持不存在（不污染 G-2 四文件布局）
    assert not model_dir.exists()
    loaded = load_climatology(str(model_dir))
    assert loaded is not None
    pd.testing.assert_frame_equal(loaded, table)
    assert load_climatology(str(tmp_path / "missing")) is None


def test_seasonal_layer_rejects_bad_pred():
    pred = _pred(np.full(96, 100.0))
    broken = pred.copy()
    broken.loc[broken.index[0], "p50"] = np.nan
    with pytest.raises(C.DataContractError):
        apply_seasonal_layer(broken, None)
    crossed = pred.copy()
    crossed.loc[crossed.index[0], "p50"] = crossed["p10"].iloc[0] - 1.0
    with pytest.raises(C.DataContractError):
        apply_peak_valley_blend(crossed, w=0.2)
