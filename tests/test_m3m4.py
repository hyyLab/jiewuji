"""M3/M4 契约测试：特征防泄漏、标签隔离、purge、训练集与模型 bundle。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.dataset import build_training_set
from src.features import FeatureMeta, build_features
from src.labels import LabelAccessError, LabelView
from src.model import ModelBundle, ModelContractError, QuantileLGB
from src.proxies import build_proxy_bundle
from src.split import make_split
from src.views import FeatureView
from tests.fixtures import synthetic_data_dir

ASOF = pd.Timestamp("2025-03-01 23:45", tz=C.TZ)


def _data(tmp_path, days=90, **kwargs):
    return synthetic_data_dir(tmp_path, days=days, **kwargs)


def test_features_contract_and_h1_index(tmp_path):
    view = FeatureView(_data(tmp_path), ASOF)
    result = build_features(view, ASOF, build_proxy_bundle(view))
    assert isinstance(result.meta, FeatureMeta)
    assert result.X.index.equals(C.forecast_index(ASOF))
    assert result.X.index[0] == ASOF + C.FREQ_DELTA
    assert result.X.index[-1] == ASOF + 2880 * C.FREQ_DELTA
    assert tuple(result.X.columns) == C.FEATURE_COLUMNS
    assert result.X.shape == (2880, 37)
    assert result.meta.feature_schema_version == "1.2.3"
    assert all(t is None or t <= ASOF for t in result.meta.source_max_time.values())
    assert result.meta.historical_source_max_time <= ASOF
    assert result.X["h_days"].iloc[0] == 1
    assert result.X["h_days"].iloc[95] == 1
    assert result.X["h_days"].iloc[96] == 2


def test_features_reject_mismatched_asof_and_proxy(tmp_path):
    view = FeatureView(_data(tmp_path), ASOF)
    proxy = build_proxy_bundle(view)
    with pytest.raises(C.DataContractError):
        build_features(view, ASOF + pd.Timedelta(days=1), proxy)
    with pytest.raises(C.DataContractError):
        build_features(view, ASOF, build_proxy_bundle(view, 192))


def test_features_do_not_read_t_day_actuals(tmp_path):
    d1 = _data(tmp_path / "one", days=90)
    d2 = _data(tmp_path / "two", days=90)
    for filename in (C.RT_FILE, C.DA_FILE, C.ACTUALS_FILE):
        path = Path(d2) / filename
        frame = pd.read_csv(path)
        ts = pd.to_datetime(frame[C.DATETIME_COL], utc=True).dt.tz_convert(C.TZ)
        frame.loc[ts > ASOF, frame.columns.difference([C.DATETIME_COL])] = 987654.0
        frame.to_csv(path, index=False)
    v1, v2 = FeatureView(d1, ASOF), FeatureView(d2, ASOF)
    a = build_features(v1, ASOF, build_proxy_bundle(v1))
    b = build_features(v2, ASOF, build_proxy_bundle(v2))
    pd.testing.assert_frame_equal(a.X, b.X)


def test_label_index_coverage_and_nan_rows(tmp_path):
    labels = LabelView(_data(tmp_path))
    first, last = labels.label_coverage()
    assert str(first.tz) == C.TZ and str(last.tz) == C.TZ
    idx = labels.label_index(ASOF, 2880)
    assert idx.equals(C.forecast_index(ASOF))
    values = labels.labels(ASOF)
    assert values.index.equals(idx)
    assert values.isna().any()


def test_label_view_rejects_empty_or_invalid_file(tmp_path):
    data = _data(tmp_path)
    (Path(data) / C.RT_FILE).write_text("datetime,rt_node_price_2B\n", encoding="utf-8")
    with pytest.raises(LabelAccessError):
        LabelView(data)


def test_split_purge_invariants(tmp_path):
    split = make_split(_data(tmp_path, days=463))
    assert split.train_anchors and split.eval_anchors and split.test_anchors
    assert split.config_version == "1.2.3"
    assert split.train_label_end_max < min(split.eval_anchors)
    eval_end = max(a + 2880 * C.FREQ_DELTA for a in split.eval_anchors)
    assert eval_end < min(split.test_anchors)
    assert split.eval_forecast_start_min == C.forecast_index(min(split.eval_anchors))[0]
    assert split.test_forecast_start_min == C.forecast_index(min(split.test_anchors))[0]


def test_training_set_range_index_and_position_concat(tmp_path):
    data = _data(tmp_path, days=463)
    split = make_split(data)
    training = build_training_set(data, split)
    assert isinstance(training.X.index, pd.RangeIndex)
    assert isinstance(training.y.index, pd.RangeIndex)
    assert training.X.index.equals(training.y.index)
    assert training.sample_mask.index.equals(training.X.index)
    assert training.anchor_id.index.equals(training.X.index)
    assert training.target_time.index.equals(training.X.index)
    assert tuple(training.X.columns) == C.FEATURE_COLUMNS
    assert training.effective_sample_count == int(training.sample_mask.sum())
    assert set(training.feature_meta) == set(split.train_anchors)
    assert set(training.missing_rate_per_anchor) == set(split.train_anchors)


def _small_fitted_bundle():
    rng = np.random.default_rng(11)
    n = 400
    X = pd.DataFrame(index=pd.RangeIndex(n))
    for col in C.FEATURE_COLUMNS:
        X[col] = (rng.integers(0, 4, n, dtype=np.int32)
                  if col in C.CATEGORICAL_FEATURES else rng.normal(size=n))
    y = pd.Series(10 + X["h"].to_numpy() * .01 + rng.normal(size=n), index=X.index)
    models = {name: QuantileLGB(q).fit(X, y)
              for name, q in (("p10", .1), ("p50", .5), ("p90", .9))}
    anchor = pd.Timestamp("2025-01-01 23:45", tz=C.TZ)
    return ModelBundle(
        p10=models["p10"], p50=models["p50"], p90=models["p90"],
        feature_columns=C.FEATURE_COLUMNS,
        trained_asof_max=anchor,
        trained_label_end_max=anchor + 2880 * C.FREQ_DELTA,
        data_schema_version=C.SCHEMA_VERSION,
        feature_schema_version=C.FEATURE_SCHEMA_VERSION,
        config_version=C.CONFIG_VERSION, model_version=C.MODEL_VERSION,
    )


def test_quantile_model_fit_mask_and_predict():
    rng = np.random.default_rng(2)
    n = 300
    X = pd.DataFrame({c: rng.normal(size=n) for c in C.FEATURE_COLUMNS})
    for col in C.CATEGORICAL_FEATURES:
        X[col] = rng.integers(0, 3, n)
    y = pd.Series(rng.normal(size=n), index=X.index)
    mask = pd.Series(True, index=X.index)
    mask.iloc[:10] = False
    y.iloc[10] = np.nan
    pred = QuantileLGB(.5).fit(X, y, mask).predict(X)
    assert pred.index.equals(X.index)
    assert np.isfinite(pred).all()


def test_model_bundle_four_file_roundtrip_and_version_guard(tmp_path):
    bundle = _small_fitted_bundle()
    path = tmp_path / "bundle"
    assert bundle.save(str(path)) == str(path)
    assert {p.name for p in path.iterdir()} == {"p10.txt", "p50.txt", "p90.txt", "metadata.json"}
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["model_version"] == "1.2.3"
    assert metadata["trained_label_end_max"].endswith("+08:00")
    loaded = ModelBundle.load(str(path))
    assert loaded.model_version == "1.2.3"
    assert loaded.trained_label_end_max == bundle.trained_label_end_max
    metadata["model_version"] = "1.2.2"
    (path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ModelContractError):
        ModelBundle.load(str(path))


def test_model_bundle_rejects_missing_or_extra_file(tmp_path):
    bundle = _small_fitted_bundle()
    path = tmp_path / "bundle"
    bundle.save(str(path))
    (path / "p90.txt").unlink()
    with pytest.raises(ModelContractError):
        ModelBundle.load(str(path))
    bundle.save(str(path))
    (path / "unexpected.bin").write_text("x", encoding="utf-8")
    with pytest.raises(ModelContractError):
        ModelBundle.load(str(path))
