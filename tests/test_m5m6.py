"""C 的 M5/M6 契约自测；使用 A 提供的共享 synthetic_data_dir。"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.eval_truth import EvalTruthView
from src.evaluate import (
    AnchorCurves,
    CaptureResult,
    EvaluateResult,
    SplitMetrics,
    evaluate,
    settle_daily_trade,
)
from src.forecast import ForecastMeta, forecast, predict_quantiles
from src.model import ModelContractError
from tests.fixtures import synthetic_data_dir


ASOF = pd.Timestamp("2025-05-01 23:45", tz=C.TZ)


def _fake_bundle(trained_label_end_max=ASOF - pd.Timedelta("2D"), p10=30.0, p50=20.0, p90=10.0):
    class FakeModel:
        def __init__(self, value):
            self.value = value

        def predict(self, X):
            return pd.Series(self.value, index=X.index, dtype="float64")

    return SimpleNamespace(
        p10=FakeModel(p10),
        p50=FakeModel(p50),
        p90=FakeModel(p90),
        feature_columns=C.FEATURE_COLUMNS,
        trained_label_end_max=trained_label_end_max,
        model_version=C.MODEL_VERSION,
        config_version=C.CONFIG_VERSION,
        feature_schema_version=C.FEATURE_SCHEMA_VERSION,
    )


def test_eval_truth_isolated_and_preserves_missing(tmp_path):
    data_dir = synthetic_data_dir(tmp_path, days=463)
    view = EvalTruthView(data_dir)
    truth = view.truth(ASOF, 2880)
    expected = C.forecast_index(ASOF)
    assert truth.index.equals(expected)
    assert truth.name == "rt"
    assert truth.dtype == "float64"
    assert truth.isna().any()
    assert not hasattr(view, "rt")
    assert not hasattr(view, "forecasts")


def test_settlement_soc_closure_and_negative_prices():
    day = pd.Timestamp("2025-05-02 00:00", tz=C.TZ)
    idx = pd.date_range(day, periods=96, freq=C.FREQ, tz=C.TZ)
    idx.name = "valid_time"
    values = np.full(96, 50.0)
    values[:8] = -20.0
    values[88:] = 100.0
    prices = pd.Series(values, index=idx, name="rt", dtype="float64")
    result = settle_daily_trade(
        prices,
        list(idx[:8]),
        list(idx[88:]),
    )
    assert result.traded
    assert result.soc_start_mwh == 0.0
    assert abs(result.soc_end_mwh) < 1e-10
    assert result.charge_energy_grid_mwh == pytest.approx(2.0)
    assert result.discharge_energy_grid_mwh == pytest.approx(2.0 * C.ETA_C * C.ETA_D)
    assert result.charge_cost_yuan < 0
    assert result.profit_yuan > result.gross_revenue_yuan


def test_predict_quantiles_keeps_index_and_column_order():
    bundle = _fake_bundle()
    idx = C.forecast_index(ASOF, 4)
    X = pd.DataFrame(0.0, index=idx, columns=C.FEATURE_COLUMNS)
    result = predict_quantiles(X, bundle)
    assert list(result.columns) == ["p10", "p50", "p90"]
    assert result.index.equals(idx)
    assert result.dtypes.eq("float64").all()
    with pytest.raises(ModelContractError):
        predict_quantiles(X[list(reversed(C.FEATURE_COLUMNS))], bundle)


def test_forecast_repairs_quantile_crossing_and_preserves_p50(tmp_path, monkeypatch):
    data_dir = synthetic_data_dir(tmp_path, days=463)
    fake_features = types.ModuleType("src.features")

    def build_features(view, asof, proxies, horizon_steps):
        idx = C.forecast_index(asof, horizon_steps)
        X = pd.DataFrame(0.0, index=idx, columns=C.FEATURE_COLUMNS)
        meta = SimpleNamespace(
            source_max_time={"rt": asof, "da": asof, "actuals": asof}
        )
        return SimpleNamespace(X=X, meta=meta)

    fake_features.build_features = build_features
    monkeypatch.setitem(sys.modules, "src.features", fake_features)

    pred, meta = forecast(ASOF, _fake_bundle(), data_dir)
    assert list(pred.columns) == ["p10", "p50", "p90"]
    assert pred.index.equals(C.forecast_index(ASOF))
    assert (pred["p10"] == 20.0).all()
    assert (pred["p50"] == 20.0).all()
    assert (pred["p90"] == 20.0).all()
    assert meta.p50_altered_count == 0
    assert meta.p50_altered_max_abs == 0.0
    assert meta.clip_min is None
    assert meta.clip_max is None
    assert meta.clip_changed_count == 0
    assert meta.quantile_crossing_count_before_fix == 2 * C.DEFAULT_HORIZON_STEPS
    assert meta.source_max_time["rt"] == ASOF


def test_forecast_rejects_training_label_overlap():
    with pytest.raises(C.LeakageError):
        forecast(ASOF, _fake_bundle(trained_label_end_max=ASOF))


def _empty_capture() -> CaptureResult:
    daily = pd.DataFrame(columns=[
        "anchor_id", "trade_date", "observed_ratio", "valid_day",
        "negative_price_day", "traded", "oracle_profit_yuan", "pred_profit_yuan",
    ])
    return CaptureResult(
        capture_total=None, capture_daily_mean=None, eligible_days=0,
        total_days=0, missing_days=0, negative_price_days=0,
        oracle_profit_total_yuan=0.0, pred_profit_total_yuan=0.0,
        eligible_oracle_profit_yuan=0.0, eligible_pred_profit_yuan=0.0,
        trade_rate=0.0, trade_days=0, no_trade_days=0, neg_profit_days=0,
        opportunity_loss_yuan=0.0, daily_results=daily,
    )


def test_evaluate_keeps_eval_and_test_separate(tmp_path, monkeypatch):
    data_dir = synthetic_data_dir(tmp_path, days=463)
    eval_asof = pd.Timestamp("2025-05-01 23:45", tz=C.TZ)
    test_asof = pd.Timestamp("2025-06-01 23:45", tz=C.TZ)

    def fast_capture(pred, truth, decision="p50"):
        return _empty_capture()

    monkeypatch.setattr("src.evaluate.capture_ratio", fast_capture)
    predictions = {}
    metas = {}
    for anchor in (eval_asof, test_asof):
        idx = C.forecast_index(anchor)
        pred = pd.DataFrame(
            {"p10": 10.0, "p50": 20.0, "p90": 30.0},
            index=idx,
            dtype="float64",
        )
        meta = ForecastMeta(
            asof=anchor, forecast_start=idx[0], horizon_steps=2880,
            model_version=C.MODEL_VERSION, config_version=C.CONFIG_VERSION,
            feature_schema_version=C.FEATURE_SCHEMA_VERSION,
            forecast_vintage_available=False, real_forecast_steps=0,
            proxy_forecast_steps=2880, forecast_switch_time=None,
            clip_min=C.CLIP_MIN, clip_max=C.CLIP_MAX,
            quantile_crossing_count_before_fix=0, p50_altered_count=0,
            p50_altered_max_abs=0.0, clip_changed_count=0,
            source_max_time={"rt": anchor},
        )
        predictions[anchor] = pred
        metas[anchor] = meta

    split = SimpleNamespace(eval_anchors=[eval_asof], test_anchors=[test_asof])
    result = evaluate(predictions, split, data_dir, forecast_meta=metas)
    assert set(result.by_split) == {"eval", "test"}
    assert result.by_split["eval"].anchor_count == 1
    assert result.by_split["test"].anchor_count == 1
    assert set(result.forecast_meta) == {eval_asof, test_asof}
    assert result.forecast_meta is metas
    assert result.by_split["eval"].curves[eval_asof].meta is metas[eval_asof]
    assert result.by_split["test"].curves[test_asof].meta is metas[test_asof]
    assert isinstance(result.by_split["eval"].curves[eval_asof], AnchorCurves)


def test_evaluate_requires_explicit_forecast_meta(tmp_path):
    data_dir = synthetic_data_dir(tmp_path, days=463)
    split = SimpleNamespace(eval_anchors=[ASOF], test_anchors=[])
    with pytest.raises(TypeError):
        evaluate({}, split, data_dir)


def test_evaluate_rejects_forecast_meta_key_mismatch(tmp_path):
    data_dir = synthetic_data_dir(tmp_path, days=463)
    split = SimpleNamespace(eval_anchors=[ASOF], test_anchors=[])
    with pytest.raises(C.DataContractError):
        evaluate({}, split, data_dir, forecast_meta={ASOF: object()})


def test_evaluate_rejects_meta_asof_mismatch(tmp_path):
    data_dir = synthetic_data_dir(tmp_path, days=463)
    split = SimpleNamespace(eval_anchors=[ASOF], test_anchors=[])
    idx = C.forecast_index(ASOF)
    pred = pd.DataFrame({"p10": 1.0, "p50": 2.0, "p90": 3.0}, index=idx)
    other = ASOF - pd.Timedelta(days=1)
    meta = ForecastMeta(
        asof=other, forecast_start=idx[0], horizon_steps=len(idx),
        model_version=C.MODEL_VERSION, config_version=C.CONFIG_VERSION,
        feature_schema_version=C.FEATURE_SCHEMA_VERSION,
        forecast_vintage_available=False, real_forecast_steps=0,
        proxy_forecast_steps=len(idx), forecast_switch_time=None,
        clip_min=C.CLIP_MIN, clip_max=C.CLIP_MAX,
        quantile_crossing_count_before_fix=0, p50_altered_count=0,
        p50_altered_max_abs=0.0, clip_changed_count=0,
        source_max_time={"rt": ASOF},
    )
    with pytest.raises(C.DataContractError):
        evaluate({ASOF: pred}, split, data_dir, forecast_meta={ASOF: meta})


@pytest.mark.parametrize("violation", ["horizon", "index", "columns"])
def test_evaluate_rejects_prediction_contract_mismatch(tmp_path, violation):
    data_dir = synthetic_data_dir(tmp_path, days=463)
    split = SimpleNamespace(eval_anchors=[ASOF], test_anchors=[])
    idx = C.forecast_index(ASOF)
    pred = pd.DataFrame(
        {"p10": 1.0, "p50": 2.0, "p90": 3.0}, index=idx, dtype="float64"
    )
    horizon = len(idx)
    if violation == "index":
        pred.index = pred.index + C.FREQ_DELTA
        pred.index.name = "valid_time"
    elif violation == "columns":
        pred = pred.rename(columns={"p90": "p95"})
    elif violation == "horizon":
        horizon -= 1
    meta = ForecastMeta(
        asof=ASOF, forecast_start=idx[0], horizon_steps=horizon,
        model_version=C.MODEL_VERSION, config_version=C.CONFIG_VERSION,
        feature_schema_version=C.FEATURE_SCHEMA_VERSION,
        forecast_vintage_available=False, real_forecast_steps=0,
        proxy_forecast_steps=horizon, forecast_switch_time=None,
        clip_min=C.CLIP_MIN, clip_max=C.CLIP_MAX,
        quantile_crossing_count_before_fix=0, p50_altered_count=0,
        p50_altered_max_abs=0.0, clip_changed_count=0,
        source_max_time={"rt": ASOF},
    )
    with pytest.raises(C.DataContractError):
        evaluate({ASOF: pred}, split, data_dir, forecast_meta={ASOF: meta})


def test_forecast_does_not_clip_extreme_output(tmp_path, monkeypatch):
    data_dir = synthetic_data_dir(tmp_path, days=463)
    fake_features = types.ModuleType("src.features")

    def build_features(view, asof, proxies, horizon_steps):
        idx = C.forecast_index(asof, horizon_steps)
        X = pd.DataFrame(0.0, index=idx, columns=C.FEATURE_COLUMNS)
        meta = SimpleNamespace(
            source_max_time={"rt": asof, "da": asof, "actuals": asof}
        )
        return SimpleNamespace(X=X, meta=meta)

    fake_features.build_features = build_features
    monkeypatch.setitem(sys.modules, "src.features", fake_features)

    bundle = _fake_bundle(p10=-100.0, p50=-80.0, p90=-60.0)
    pred, meta = forecast(ASOF, bundle, data_dir)
    assert (pred["p10"] == -100.0).all()
    assert (pred["p50"] == -80.0).all()
    assert (pred["p90"] == -60.0).all()
    assert meta.clip_min is None
    assert meta.clip_max is None
    assert meta.clip_changed_count == 0


def test_capture_ratio_covers_t0_through_t29_and_uses_asof_anchor_id(monkeypatch):
    idx = C.forecast_index(ASOF)
    truth = pd.Series(1.0, index=idx, name="rt", dtype="float64")
    pred = pd.DataFrame(
        {"p10": 0.0, "p50": 1.0, "p90": 2.0}, index=idx, dtype="float64"
    )
    monkeypatch.setattr(
        "src.evaluate.select_oracle_windows", lambda prices, day: ([], [], False)
    )
    monkeypatch.setattr(
        "src.evaluate.select_p50_windows", lambda prices, day: ([], [], False)
    )
    monkeypatch.setattr(
        "src.evaluate.select_quantile_windows", lambda prices, day: ([], [], False)
    )
    from src.evaluate import capture_ratio

    result = capture_ratio(pred, truth, "p50")
    daily = result.daily_results
    assert len(daily) == 30
    assert daily["trade_date"].iloc[0] == ASOF + C.FREQ_DELTA
    assert daily["trade_date"].iloc[-1] == ASOF.normalize() + pd.Timedelta(days=30)
    assert set(daily["anchor_id"]) == {ASOF}
