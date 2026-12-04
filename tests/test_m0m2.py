"""实现者 A 自测：M0 视图 / M1 审计 / M2 代理（v1.2.1 契约）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.audit_full import audit_full
from src import config as C
from src.audit import AuditResult, FullAuditResult, audit_asof
from src.proxies import (
    BlendResult,
    ProxyBundle,
    _template,
    blend_forecasts,
    build_proxy_bundle,
    da_proxy,
    fcst_proxy,
)
from src.views import DataContractError, FeatureView, LeakageError
from tests.fixtures import synthetic_data_dir, validate_schema

ASOF = pd.Timestamp("2025-03-01 23:45", tz=C.TZ)
DAYS = 90
IDX = C.forecast_index(ASOF)


def _data(tmp_path, **kw) -> str:
    return synthetic_data_dir(tmp_path, days=DAYS, **kw)


# ---------------------------------------------------------------------------
# 基础路径（v1.2 原有）
# ---------------------------------------------------------------------------

def test_forecast_index_contract():
    assert isinstance(IDX, pd.DatetimeIndex)
    assert len(IDX) == 2880
    assert IDX.name == "valid_time"
    assert str(IDX.tz) == C.TZ
    # H-1：t(h) = asof + h*FREQ；h=1 -> T 00:00，h=96 -> T 23:45，
    # h=97 -> T+1 00:00，h=2880 -> T+29 23:45（30 个完整自然日）。
    assert IDX[0] == ASOF + C.FREQ_DELTA
    assert IDX[95] == ASOF + 96 * C.FREQ_DELTA
    assert IDX[96] == ASOF + 97 * C.FREQ_DELTA
    assert IDX[2879] == ASOF + C.PURGE_LABEL_END_STEPS * C.FREQ_DELTA
    assert IDX[2879] == ASOF + 2880 * C.FREQ_DELTA
    assert IDX.is_unique and IDX.is_monotonic_increasing
    with pytest.raises(DataContractError):
        C.forecast_index(ASOF, 0)
    with pytest.raises(DataContractError):
        C.forecast_index(ASOF, 2881)
    with pytest.raises(DataContractError):
        C.validate_asof(pd.Timestamp("2025-03-01 23:30", tz=C.TZ))
    with pytest.raises(DataContractError):
        C.validate_asof(pd.Timestamp("2025-03-01 23:45"))


def test_history_read_and_leakage(tmp_path):
    d = _data(tmp_path)
    assert validate_schema(d) == []
    v = FeatureView(d, ASOF)
    s = v.rt(ASOF - 10 * C.FREQ_DELTA, ASOF)
    assert len(s) == 11
    assert s.name == C.RT_INTERNAL_COL
    assert s.dtype == "float64"
    assert s.index.max() <= ASOF
    assert v.da(ASOF - 10 * C.FREQ_DELTA, ASOF).name == C.DA_INTERNAL_COL
    assert list(v.actuals(ASOF - 2 * C.FREQ_DELTA, ASOF).columns) == list(C.ACTUALS_COLS)

    with pytest.raises(LeakageError):
        v.rt(ASOF, ASOF + C.FREQ_DELTA)
    with pytest.raises(LeakageError):
        v.da(ASOF, ASOF + C.FREQ_DELTA)
    with pytest.raises(LeakageError):
        v.actuals(ASOF, ASOF + C.FREQ_DELTA)

    # 防泄漏 6：修改 asof 之后的 RT/DA/actuals，视图输出完全不变
    for filename, raw in ((C.RT_FILE, C.RT_RAW_COL), (C.DA_FILE, C.DA_RAW_COL)):
        p = Path(d) / filename
        df = pd.read_csv(p)
        df[C.DATETIME_COL] = pd.to_datetime(df[C.DATETIME_COL], utc=True).dt.tz_convert(C.TZ)
        df.loc[df[C.DATETIME_COL] > ASOF, raw] = 99999.0
        df.to_csv(p, index=False)
    p = Path(d) / C.ACTUALS_FILE
    df = pd.read_csv(p)
    df[C.DATETIME_COL] = pd.to_datetime(df[C.DATETIME_COL], utc=True).dt.tz_convert(C.TZ)
    for col in C.ACTUALS_COLS:
        df.loc[df[C.DATETIME_COL] > ASOF, col] = 99999.0
    df.to_csv(p, index=False)

    v2 = FeatureView(d, ASOF)
    pd.testing.assert_series_equal(s, v2.rt(ASOF - 10 * C.FREQ_DELTA, ASOF))


def test_fcst_history_contract(tmp_path):
    v = FeatureView(_data(tmp_path), ASOF)
    hist = v.fcst_history(ASOF - 100 * C.FREQ_DELTA, ASOF)
    assert list(hist.columns) == list(C.FCST_COLS)
    assert hist.index.name == "valid_time"
    assert hist.index.max() <= ASOF
    assert all(str(t) == "float64" for t in hist.dtypes)
    with pytest.raises(LeakageError):
        v.fcst_history(ASOF - 10 * C.FREQ_DELTA, ASOF + C.FREQ_DELTA)


def test_forecasts_vintage_filter(tmp_path):
    v = FeatureView(_data(tmp_path), ASOF)
    assert v.forecast_vintage_available
    real = v.forecasts(IDX[0], IDX[191])
    assert len(real) == 192
    assert real.index.name == "valid_time"
    assert list(real.columns) == list(C.FCST_COLS) + [C.FCST_PUBLISHED_COL]
    assert (real[C.FCST_PUBLISHED_COL] <= ASOF).all()
    assert (real[C.FCST_PUBLISHED_COL].astype("int64").to_numpy()
            <= real.index.astype("int64").to_numpy()).all()
    assert (real[C.FCST_COLS[0]] < 1000).all()
    with pytest.raises(LeakageError):
        v.forecasts(IDX[0], IDX[192])
    with pytest.raises(LeakageError):
        v.forecasts(IDX[0] - C.FREQ_DELTA, IDX[191])


def test_no_vintage_downgrade(tmp_path):
    d = _data(tmp_path, with_forecast_vintage=False)
    v = FeatureView(d, ASOF)
    assert not v.forecast_vintage_available
    with pytest.raises(DataContractError):
        v.forecasts(IDX[0], IDX[191])
    b = build_proxy_bundle(v)  # 必须跳过 view.forecasts()，不抛错
    assert not b.forecast_vintage_available
    assert b.forecast_switch_time is None
    assert (b.is_fcst_real == 0).all()
    assert (b.fcst_age == C.FCST_AGE_SENTINEL).all()
    assert (b.fcst_missing_mask == 1).all().all()
    assert (b.fcst_missing_mask_compressed == 1).all()


def test_vintage_bundle_switch_and_masks(tmp_path):
    v = FeatureView(_data(tmp_path), ASOF)
    b = build_proxy_bundle(v)
    assert isinstance(b, ProxyBundle)
    assert b.asof == ASOF and b.horizon_steps == 2880
    assert b.forecast_vintage_available
    assert b.forecast_switch_time == IDX[192]
    assert b.da.name == "da_proxy" and b.da.dtype == "float64"
    assert b.da.index.equals(IDX)
    assert list(b.fcst.columns) == list(C.FCST_COLS)
    assert b.fcst.index.equals(IDX)
    assert (b.is_fcst_real.iloc[:192] == 1).all()
    assert (b.is_fcst_real.iloc[192:] == 0).all()
    assert (b.fcst_age.iloc[192:] == C.FCST_AGE_SENTINEL).all()
    assert (b.fcst_age.iloc[:192] >= 0).all()
    assert b.fcst_missing_mask.shape == (2880, 6)
    assert (b.fcst_missing_mask.iloc[192:] == 1).all().all()
    assert (b.fcst.iloc[:192] < 1000).all().all()
    assert set(b.meta) == {"da", "blend"} | set(C.FCST_COLS)
    assert all(m.fit_end <= ASOF for m in b.meta.values())


def test_future_revision_does_not_change_features(tmp_path):
    d1 = _data(tmp_path / "with_rev", revision_versions=True)
    d2 = _data(tmp_path / "no_rev", revision_versions=False)
    b1 = build_proxy_bundle(FeatureView(d1, ASOF))
    b2 = build_proxy_bundle(FeatureView(d2, ASOF))
    pd.testing.assert_frame_equal(b1.fcst.iloc[:192], b2.fcst.iloc[:192])
    pd.testing.assert_series_equal(b1.is_fcst_real, b2.is_fcst_real)


def test_proxy_signatures_and_meta(tmp_path):
    v = FeatureView(_data(tmp_path, with_forecast_vintage=False), ASOF)
    da, m = da_proxy(v)
    assert da.index.equals(IDX)
    assert m.fit_end <= ASOF and isinstance(m.valid_count, int)
    fp, fm = fcst_proxy(v)
    assert list(fp.columns) == list(C.FCST_COLS)
    assert fp.index.equals(IDX)
    assert set(fm) == set(C.FCST_COLS)
    assert all(x.fit_end <= ASOF for x in fm.values())


def test_asof_rolling_contract(tmp_path):
    v = FeatureView(_data(tmp_path, with_forecast_vintage=False), ASOF)
    r = v.asof_rolling("rt", 672)
    assert list(r.columns) == ["value", "valid_count", "fit_end"]
    assert len(r) == 672
    assert r.index.max() == ASOF
    assert r.index.name == "valid_time"
    assert r["value"].dtype == "float64"
    assert r["valid_count"].dtype == "int64"
    assert (r["fit_end"] <= ASOF).all()
    with pytest.raises(DataContractError):
        v.asof_rolling("bogus", 96)
    with pytest.raises(DataContractError):
        v.asof_rolling("rt", 0)


def test_precompute(tmp_path):
    v = FeatureView(_data(tmp_path, with_forecast_vintage=False), ASOF)
    earlier = ASOF - pd.Timedelta(days=7)
    v.precompute([earlier, ASOF])
    assert v._cache[(earlier, "rt", 672)]["fit_end"].max() == earlier
    with pytest.raises(LeakageError):
        v.precompute([ASOF + pd.Timedelta(days=7)])


def test_audit_asof_contract(tmp_path):
    d = _data(tmp_path)
    a = audit_asof(d, ASOF)
    assert isinstance(a, AuditResult)
    assert a.fit_end <= ASOF
    assert a.forecast_vintage_available is True
    assert isinstance(a.missing_by_calendar, pd.DataFrame)
    assert list(a.missing_by_calendar.columns) == [
        "month", "season", "missing_rate", "observed_count"
    ]
    assert list(a.missing_by_slot.columns) == ["slot", "missing_rate", "observed_count"]
    assert list(a.missing_adjacent_price.columns) == ["side", "q10", "q50", "q90", "count"]
    assert a.rt_observed_price_range is not None
    assert a.rt_missing_rate_by_observed_price_quantile
    assert a.schema_errors == []
    assert isinstance(a.ordering_violation_count, dict)
    assert isinstance(a.multi_version_time_count, int)


def test_audit_full_isolated(tmp_path):
    d = _data(tmp_path)
    f = audit_full(d)
    assert isinstance(f, FullAuditResult)
    assert not isinstance(f, AuditResult)
    assert f.rt_full_price_range is not None
    assert "coerced_value_count" in f.diagnostics


# ---------------------------------------------------------------------------
# F-01 / F-02 / F-03：时间戳解析、网格、排序与连续性
# ---------------------------------------------------------------------------

def test_naive_timestamp_localize_and_reject(tmp_path, monkeypatch):
    d = _data(tmp_path, naive_timestamps=True)
    v = FeatureView(d, ASOF)
    assert validate_schema(d) == []
    assert v.rt(ASOF, ASOF).index[0] == ASOF
    monkeypatch.setattr(C, "NAIVE_TIMESTAMP_POLICY", "reject")
    with pytest.raises(DataContractError):
        FeatureView(d, ASOF)


def test_non_grid_request_rejected(tmp_path):
    v = FeatureView(_data(tmp_path), ASOF)
    bad = ASOF - pd.Timedelta(minutes=7)
    with pytest.raises(DataContractError):
        v.rt(bad, ASOF)
    with pytest.raises(DataContractError):
        v.da(ASOF, ASOF + pd.Timedelta(minutes=7))
    with pytest.raises(DataContractError):
        v.forecasts(IDX[0] - pd.Timedelta(minutes=1), IDX[191])


def test_non_grid_csv_rejected_and_audit_consistent(tmp_path):
    d = _data(tmp_path)
    p = Path(d) / C.RT_FILE
    df = pd.read_csv(p)
    df.loc[10, C.DATETIME_COL] = "2025-01-01 00:07:00+08:00"
    df.to_csv(p, index=False)
    assert any("15 分钟" in e or "间隔" in e for e in validate_schema(d))
    with pytest.raises(DataContractError):
        FeatureView(d, ASOF)
    a = audit_asof(d, ASOF)
    assert a.schema_errors


def test_unordered_csv_rejected_and_audit_consistent(tmp_path):
    d = _data(tmp_path)
    p = Path(d) / C.DA_FILE
    df = pd.read_csv(p)
    df.iloc[5], df.iloc[6] = df.iloc[6].copy(), df.iloc[5].copy()
    df.to_csv(p, index=False)
    assert validate_schema(d)
    with pytest.raises(DataContractError):
        FeatureView(d, ASOF)
    a = audit_asof(d, ASOF)
    assert any("非升序" in e or "间隔" in e for e in a.schema_errors)
    assert a.ordering_violation_count[C.DA_FILE] > 0 or a.invalid_interval_count[C.DA_FILE] > 0


def test_duplicate_datetime_rejected(tmp_path):
    d = _data(tmp_path, with_forecast_vintage=False)
    p = Path(d) / C.RT_FILE
    df = pd.read_csv(p)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df.to_csv(p, index=False)
    assert validate_schema(d)
    with pytest.raises(DataContractError):
        FeatureView(d, ASOF)


# ---------------------------------------------------------------------------
# F-04：precompute 缓存必须被 asof_rolling 实际读取
# ---------------------------------------------------------------------------

def test_precompute_cache_hit_all_columns(tmp_path):
    d = _data(tmp_path, with_forecast_vintage=False)
    v = FeatureView(d, ASOF)
    v.precompute([ASOF])
    assert (ASOF, "actual_load", 2688) in v._cache
    assert (ASOF, C.DA_INTERNAL_COL, 96) in v._cache
    v2 = FeatureView(d, ASOF)
    for col, win in (("rt", 672), ("actual_load", 2688)):
        pd.testing.assert_frame_equal(
            v.asof_rolling(col, win), v2.asof_rolling(col, win)
        )


# ---------------------------------------------------------------------------
# F-05 / F-06：real 入口断言与切换点语义
# ---------------------------------------------------------------------------

def _empty_real_with_schema() -> pd.DataFrame:
    return pd.DataFrame(columns=list(C.FCST_COLS) + [C.FCST_PUBLISHED_COL])


def _one_row_real(value_nan_col: str | None = None) -> pd.DataFrame:
    real = pd.DataFrame(
        [[500.0] * len(C.FCST_COLS)],
        index=IDX[:1],
        columns=list(C.FCST_COLS),
    )
    real[C.FCST_PUBLISHED_COL] = IDX[0] - 96 * 4 * C.FREQ_DELTA
    if value_nan_col:
        real.loc[IDX[0], value_nan_col] = np.nan
    return real


def test_blend_real_entry_validation(tmp_path):
    v = FeatureView(_data(tmp_path, with_forecast_vintage=False), ASOF)
    proxy = fcst_proxy(v)[0]

    with pytest.raises(DataContractError):
        blend_forecasts(None, proxy, ASOF)  # type: ignore[arg-type]

    bad_cols = pd.DataFrame(columns=list(reversed(C.FCST_COLS)) + [C.FCST_PUBLISHED_COL])
    with pytest.raises(DataContractError):
        blend_forecasts(bad_cols, proxy, ASOF)

    bad_tz = _one_row_real()
    bad_tz.index = bad_tz.index.tz_localize(None)
    with pytest.raises(DataContractError):
        blend_forecasts(bad_tz, proxy, ASOF)

    dup = pd.concat([_one_row_real(), _one_row_real()], axis=0)
    with pytest.raises(DataContractError):
        blend_forecasts(dup, proxy, ASOF)

    bad_d4 = _one_row_real()
    bad_d4.loc[IDX[0], C.FCST_PUBLISHED_COL] = IDX[0] + C.FREQ_DELTA
    with pytest.raises(DataContractError):
        blend_forecasts(bad_d4, proxy, ASOF)

    bad_future = _one_row_real()
    bad_future.loc[IDX[0], C.FCST_PUBLISHED_COL] = ASOF + C.FREQ_DELTA
    with pytest.raises(LeakageError):
        blend_forecasts(bad_future, proxy, ASOF)


def test_switch_time_with_zero_real_rows(tmp_path):
    """F-06：有 vintage 结构但 0 行真实值时，切换点仍为 idx[192]。"""
    v = FeatureView(_data(tmp_path, with_forecast_vintage=False), ASOF)
    proxy = fcst_proxy(v)[0]
    br = blend_forecasts(_empty_real_with_schema(), proxy, ASOF)
    assert isinstance(br, BlendResult)
    assert br.switch_time == IDX[192]
    assert br.real_steps == 0 and br.proxy_steps == 2880
    assert (br.is_fcst_real == 0).all()
    assert (br.fcst_age == C.FCST_AGE_SENTINEL).all()
    assert (br.fcst_missing_mask == 1).all().all()
    # 无 vintage 的降级哨兵必须仍返回 None
    br2 = blend_forecasts(pd.DataFrame(), proxy, ASOF)
    assert br2.switch_time is None


def test_single_missing_column_row_fallback(tmp_path):
    """F-12(3)：任一预测列缺失 -> 整行六列全部回退代理。"""
    v = FeatureView(_data(tmp_path, with_forecast_vintage=False), ASOF)
    proxy = fcst_proxy(v)[0]
    br = blend_forecasts(_one_row_real(C.FCST_COLS[2]), proxy, ASOF)
    assert br.is_fcst_real.iloc[0] == 0
    assert br.fcst_age.iloc[0] == C.FCST_AGE_SENTINEL
    assert (br.fcst_missing_mask.iloc[0] == 1).all()
    pd.testing.assert_series_equal(
        br.fcst.iloc[0].astype("float64"), proxy.iloc[0].astype("float64"),
        check_names=False,
    )


def test_template_empty_history_propagates_nan():
    empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz=C.TZ))
    s, n, fb = _template(empty, IDX[:96], 4, ASOF, C.PROXY_MIN_SAMPLES)
    assert s.isna().all() and n == 0 and fb is True
    assert s.index.equals(IDX[:96])


# ---------------------------------------------------------------------------
# F-07 / F-08 / F-09 / F-11：审计口径、D-4、vintage 三态
# ---------------------------------------------------------------------------

def test_duplicate_datetime_count_multiversion(tmp_path):
    a = audit_asof(_data(tmp_path), ASOF)
    assert a.duplicate_datetime_count[C.FORECASTS_FILE] == 0
    assert a.duplicate_version_count[C.FORECASTS_FILE] == 0
    assert a.multi_version_time_count > 0
    assert a.ordering_violation_count[C.FORECASTS_FILE] == 0


def test_backfill_hard_fail_and_audit_consistency(tmp_path):
    d = _data(tmp_path, backfill_violation=True)
    assert any("D-4" in e for e in validate_schema(d))
    with pytest.raises(DataContractError):
        FeatureView(d, ASOF)
    a = audit_asof(d, ASOF)
    assert a.vintage_backfill_violation_count > 0
    # F-08：D-4 违例升级进 schema_errors，供 main.py 第 2 步统一硬失败
    assert any("D-4" in e for e in a.schema_errors)


def test_vintage_policy_consistency(tmp_path, monkeypatch):
    d = _data(tmp_path)
    assert audit_asof(d, ASOF).forecast_vintage_available == FeatureView(d, ASOF).forecast_vintage_available

    monkeypatch.setattr(C, "FORECAST_VINTAGE_POLICY", "disable")
    assert audit_asof(d, ASOF).forecast_vintage_available is False
    assert FeatureView(d, ASOF).forecast_vintage_available is False

    monkeypatch.setattr(C, "FORECAST_VINTAGE_POLICY", "require")
    d2 = _data(tmp_path / "no_vintage", with_forecast_vintage=False)
    with pytest.raises(DataContractError):
        FeatureView(d2, ASOF)
    with pytest.raises(DataContractError):
        audit_asof(d2, ASOF)


def test_disable_policy_no_vintage_effect(tmp_path, monkeypatch):
    """F-11：disable 只关闭未来真实段；校验、历史模板逐位不变。"""
    d = _data(tmp_path)
    v_on = FeatureView(d, ASOF)
    hist_on = v_on._fcst_history.copy()
    monkeypatch.setattr(C, "FORECAST_VINTAGE_POLICY", "disable")
    v_off = FeatureView(d, ASOF)
    assert not v_off.forecast_vintage_available
    pd.testing.assert_frame_equal(hist_on, v_off._fcst_history)
    b = build_proxy_bundle(v_off)
    assert not b.forecast_vintage_available
    assert b.forecast_switch_time is None
    assert (b.is_fcst_real == 0).all()
    with pytest.raises(DataContractError):
        v_off.forecasts(IDX[0], IDX[191])
    # D-4 防线在 disable 下同样生效
    d_bad = _data(tmp_path / "bad", backfill_violation=True)
    with pytest.raises(DataContractError):
        FeatureView(d_bad, ASOF)


# ---------------------------------------------------------------------------
# F-10 / F-13：schema 自检覆盖与节假日常量
# ---------------------------------------------------------------------------

def test_validate_schema_covers_all_contract_items(tmp_path):
    d = _data(tmp_path)
    assert validate_schema(d) == []
    # 列数一致
    p = Path(d) / C.ACTUALS_FILE
    df = pd.read_csv(p).drop(columns=[C.ACTUALS_COLS[0]])
    df.to_csv(p, index=False)
    assert validate_schema(d)
    assert any("缺少" in e or "列数" in e for e in validate_schema(d))


def test_holiday_constants_and_versions():
    assert C.HOLIDAY_UNKNOWN == -1
    assert isinstance(C.HOLIDAY_FALLBACK_CALENDAR, dict)
    assert set(C.HOLIDAY_FALLBACK_CALENDAR) == {"holidays", "makeup_workdays"}
    assert C.HOLIDAY_FALLBACK_CALENDAR_PATH is not None
    # H-1/H-2：四个版本号统一升 1.2.3
    assert C.SCHEMA_VERSION == "1.2.3"
    assert C.FEATURE_SCHEMA_VERSION == "1.2.3"
    assert C.CONFIG_VERSION == "1.2.3"
    assert C.MODEL_VERSION == "1.2.3"
    assert len(C.FEATURE_COLUMNS) == 37
    assert set(C.CATEGORICAL_FEATURES) <= set(C.FEATURE_COLUMNS)
