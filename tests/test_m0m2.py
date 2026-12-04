"""实现者 A 自测：M0 视图 / M1 审计 / M2 代理（v1.2 契约）。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.audit_full import audit_full
from src import config as C
from src.audit import AuditResult, FullAuditResult, audit_asof
from src.proxies import (
    build_proxy_bundle,
    da_proxy,
    fcst_proxy,
)
from src.views import DataContractError, FeatureView, LeakageError
from tests.fixtures import synthetic_data_dir, validate_schema

ASOF = pd.Timestamp("2025-03-01 23:45", tz=C.TZ)
DAYS = 90


def _data(tmp_path, **kw) -> str:
    return synthetic_data_dir(tmp_path, days=DAYS, **kw)


def test_forecast_index_contract():
    idx = C.forecast_index(ASOF)
    assert isinstance(idx, pd.DatetimeIndex)
    assert len(idx) == 2880
    assert idx.name == "valid_time"
    assert str(idx.tz) == C.TZ
    assert idx[0] == ASOF + 97 * C.FREQ_DELTA
    assert idx[95] == ASOF + 192 * C.FREQ_DELTA
    assert idx[2879] == ASOF + 2976 * C.FREQ_DELTA
    assert idx.is_unique and idx.is_monotonic_increasing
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
    idx = C.forecast_index(ASOF)
    real = v.forecasts(idx[0], idx[191])
    assert len(real) == 192
    assert real.index.name == "valid_time"
    assert list(real.columns) == list(C.FCST_COLS) + [C.FCST_PUBLISHED_COL]
    assert (real[C.FCST_PUBLISHED_COL] <= ASOF).all()
    assert (real[C.FCST_PUBLISHED_COL].astype("int64").to_numpy()
            <= real.index.astype("int64").to_numpy()).all()
    # 主版保留，+1000 的晚期修订版（published_at > asof）被剔除
    assert (real[C.FCST_COLS[0]] < 1000).all()
    with pytest.raises(LeakageError):
        v.forecasts(idx[0], idx[192])
    with pytest.raises(LeakageError):
        v.forecasts(idx[0] - C.FREQ_DELTA, idx[191])


def test_backfill_violation_hard_fail(tmp_path):
    d = _data(tmp_path, backfill_violation=True)
    with pytest.raises(DataContractError):
        FeatureView(d, ASOF)


def test_duplicate_datetime_rejected(tmp_path):
    d = _data(tmp_path, with_forecast_vintage=False)
    p = Path(d) / C.RT_FILE
    df = pd.read_csv(p)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df.to_csv(p, index=False)
    with pytest.raises(DataContractError):
        FeatureView(d, ASOF)


def test_no_vintage_downgrade(tmp_path):
    d = _data(tmp_path, with_forecast_vintage=False)
    v = FeatureView(d, ASOF)
    assert not v.forecast_vintage_available
    idx = C.forecast_index(ASOF)
    with pytest.raises(DataContractError):
        v.forecasts(idx[0], idx[191])
    b = build_proxy_bundle(v)  # 必须跳过 view.forecasts()，不抛错
    assert not b.forecast_vintage_available
    assert b.forecast_switch_time is None
    assert (b.is_fcst_real == 0).all()
    assert (b.fcst_age == C.FCST_AGE_SENTINEL).all()
    assert (b.fcst_missing_mask == 1).all().all()


def test_vintage_bundle_switch_and_masks(tmp_path):
    v = FeatureView(_data(tmp_path), ASOF)
    idx = C.forecast_index(ASOF)
    b = build_proxy_bundle(v)
    assert b.asof == ASOF and b.horizon_steps == 2880
    assert b.forecast_vintage_available
    assert b.forecast_switch_time == idx[192]
    assert b.da.name == "da_proxy" and b.da.dtype == "float64"
    assert b.da.index.equals(idx)
    assert list(b.fcst.columns) == list(C.FCST_COLS)
    assert b.fcst.index.equals(idx)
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
    assert da.index.equals(C.forecast_index(ASOF))
    assert m.fit_end <= ASOF and isinstance(m.valid_count, int)
    fp, fm = fcst_proxy(v)
    assert list(fp.columns) == list(C.FCST_COLS)
    assert fp.index.equals(C.forecast_index(ASOF))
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
    earlier = ASOF - pd.Timedelta("7D")
    v.precompute([earlier, ASOF])
    assert v._cache[(earlier, "rt", 672)]["fit_end"].max() == earlier
    with pytest.raises(LeakageError):
        v.precompute([ASOF + pd.Timedelta("7D")])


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


def test_audit_full_isolated(tmp_path):
    d = _data(tmp_path)
    f = audit_full(d)
    assert isinstance(f, FullAuditResult)
    assert not isinstance(f, AuditResult)
    assert f.rt_full_price_range is not None
