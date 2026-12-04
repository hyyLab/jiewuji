"""M5: 按冻结的 v1.2 契约生成 30 天三分位预测。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src import config as C
from src.proxies import build_proxy_bundle
from src.views import FeatureView

if TYPE_CHECKING:
    from src.model import ModelBundle


@dataclass
class ForecastMeta:
    asof: pd.Timestamp
    forecast_start: pd.Timestamp
    horizon_steps: int
    model_version: str
    config_version: str
    feature_schema_version: str
    forecast_vintage_available: bool
    real_forecast_steps: int
    proxy_forecast_steps: int
    forecast_switch_time: pd.Timestamp | None
    clip_min: float | None
    clip_max: float | None
    quantile_crossing_count_before_fix: int
    p50_altered_count: int
    p50_altered_max_abs: float
    clip_changed_count: int
    source_max_time: dict[str, pd.Timestamp | None]


def _model_error(message: str) -> Exception:
    try:
        from src.model import ModelContractError
    except ImportError:
        return C.DataContractError(message)
    return ModelContractError(message)


def _validate_prediction_series(
    value: object, name: str, index: pd.Index
) -> pd.Series:
    if not isinstance(value, pd.Series):
        raise _model_error(f"{name}.predict() 必须返回 pd.Series")
    if not value.index.equals(index):
        raise _model_error(f"{name}.predict() 返回 index 与 X.index 不一致")
    try:
        out = value.astype("float64", copy=True)
    except (TypeError, ValueError) as exc:
        raise _model_error(f"{name}.predict() 结果不能转换为 float64") from exc
    if not np.isfinite(out.to_numpy()).all():
        raise _model_error(f"{name}.predict() 结果含 NaN 或 ±inf")
    return out


def predict_quantiles(X: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    """预测三分位；保留 X.index，绝不在此处重排特征列。"""
    if not isinstance(X, pd.DataFrame):
        raise _model_error("X 必须为 pd.DataFrame")
    expected = tuple(bundle.feature_columns)
    if tuple(X.columns) != expected:
        raise _model_error(
            f"X.columns 顺序不符：expected={expected!r}, got={tuple(X.columns)!r}"
        )
    if X.columns.has_duplicates:
        raise _model_error("X.columns 不得重复")
    if not X.index.is_unique or not X.index.is_monotonic_increasing:
        raise _model_error("X.index 必须唯一且严格递增")

    p10 = _validate_prediction_series(bundle.p10.predict(X), "p10", X.index)
    p50 = _validate_prediction_series(bundle.p50.predict(X), "p50", X.index)
    p90 = _validate_prediction_series(bundle.p90.predict(X), "p90", X.index)
    return pd.DataFrame(
        {"p10": p10, "p50": p50, "p90": p90},
        index=X.index.copy(),
        dtype="float64",
    )


def forecast(
    asof: pd.Timestamp,
    bundle: ModelBundle,
    data_dir: str = str(C.DATA_DIR),
    horizon_steps: int = C.DEFAULT_HORIZON_STEPS,
) -> tuple[pd.DataFrame, ForecastMeta]:
    """使用已训练模型预测；不训练、不读取标签或评估真值。"""
    asof = C.validate_asof(asof)
    if asof <= bundle.trained_label_end_max:
        raise C.LeakageError(
            "预测锚点必须严格晚于模型训练标签截止："
            f"asof={asof}, trained_label_end_max={bundle.trained_label_end_max}"
        )
    expected_index = C.forecast_index(asof, horizon_steps)

    view = FeatureView(data_dir, asof)
    proxies = build_proxy_bundle(view, horizon_steps)
    # 延迟导入 B 的 M3，避免本模块在 B 文件尚未交付时引入额外副作用。
    from src.features import build_features

    feature_result = build_features(view, asof, proxies, horizon_steps)
    X = feature_result.X
    if not X.index.equals(expected_index):
        raise _model_error("FeatureResult.X.index 与 forecast_index 不一致")
    if tuple(X.columns) != tuple(bundle.feature_columns):
        raise _model_error("FeatureResult.X.columns 与 ModelBundle.feature_columns 不一致")

    raw = predict_quantiles(X, bundle)
    raw_values = raw[["p10", "p50", "p90"]].to_numpy(dtype="float64", copy=True)
    if not np.isfinite(raw_values).all():
        raise _model_error("原始预测含 NaN 或 ±inf")

    p10_raw = raw["p10"].to_numpy(copy=True)
    p50_raw = raw["p50"].to_numpy(copy=True)
    p90_raw = raw["p90"].to_numpy(copy=True)
    crossing_before = int(
        np.count_nonzero(p10_raw > p50_raw)
        + np.count_nonzero(p90_raw < p50_raw)
    )

    # v1.2 P0-6：固定 P50，只向内夹逼 P10/P90。
    p10 = np.minimum(p10_raw, p50_raw)
    p50 = p50_raw.copy()
    p90 = np.maximum(p90_raw, p50_raw)

    clip_min = C.CLIP_MIN if C.CLIP_MIN_CONFIRMED else None
    clip_max = C.CLIP_MAX
    if not C.CLIP_MIN_CONFIRMED and C.CLIP_MIN is not None:
        raise C.DataContractError(
            "CLIP_MIN_CONFIRMED=False 时 CLIP_MIN 必须为 None"
        )
    before_clip = np.column_stack([p10, p50, p90])
    clipped = before_clip.copy()
    if clip_min is not None:
        clipped = np.maximum(clipped, float(clip_min))
    if clip_max is not None:
        clipped = np.minimum(clipped, float(clip_max))
    clip_changed_count = int(
        np.any(clipped != before_clip, axis=1).sum()
    )

    # clip 对三列使用相同单调函数，理论上保持次序；仍按契约复核并修复。
    p10_c, p50_c, p90_c = clipped.T
    p10_c = np.minimum(p10_c, p50_c)
    p90_c = np.maximum(p90_c, p50_c)
    pred = pd.DataFrame(
        {"p10": p10_c, "p50": p50_c, "p90": p90_c},
        index=expected_index.copy(),
        dtype="float64",
    )
    values = pred.to_numpy()
    if (
        not np.isfinite(values).all()
        or pred.isna().any().any()
        or not (pred["p10"] <= pred["p50"]).all()
        or not (pred["p50"] <= pred["p90"]).all()
    ):
        raise _model_error("最终预测必须有限、无缺失且满足 p10 <= p50 <= p90")

    meta = ForecastMeta(
        asof=asof,
        forecast_start=expected_index[0],
        horizon_steps=horizon_steps,
        model_version=str(bundle.model_version),
        config_version=str(bundle.config_version),
        feature_schema_version=str(bundle.feature_schema_version),
        forecast_vintage_available=bool(proxies.forecast_vintage_available),
        real_forecast_steps=int(proxies.is_fcst_real.sum()),
        proxy_forecast_steps=int(horizon_steps - proxies.is_fcst_real.sum()),
        forecast_switch_time=proxies.forecast_switch_time,
        clip_min=clip_min,
        clip_max=clip_max,
        quantile_crossing_count_before_fix=crossing_before,
        p50_altered_count=0,
        p50_altered_max_abs=0.0,
        clip_changed_count=clip_changed_count,
        source_max_time=dict(feature_result.meta.source_max_time),
    )
    return pred, meta
