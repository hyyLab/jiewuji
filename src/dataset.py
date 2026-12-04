"""M4 训练样本构造：位置拼接、RangeIndex、标签与特征严格隔离。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config as C
from src.features import FeatureMeta, build_features
from src.labels import LabelView
from src.proxies import build_proxy_bundle
from src.split import SplitResult
from src.views import FeatureView


@dataclass
class TrainingSet:
    X: pd.DataFrame
    y: pd.Series
    sample_mask: pd.Series
    anchor_id: pd.Series
    target_time: pd.Series
    feature_meta: dict[pd.Timestamp, FeatureMeta]
    missing_rate_per_anchor: dict[pd.Timestamp, float]
    total_missing_rate: float
    effective_sample_count: int


def build_training_set(data_dir: str, split: SplitResult,
                       feature_columns: tuple[str, ...] = C.FEATURE_COLUMNS,
                       horizon_steps: int = 2880) -> TrainingSet:
    columns = tuple(feature_columns)
    if not columns or len(columns) != len(set(columns)):
        raise C.DataContractError("feature_columns 必须为非空且无重复的列序")
    unknown = set(columns) - set(C.FEATURE_COLUMNS)
    if unknown:
        raise C.DataContractError(f"feature_columns 含未知列: {sorted(unknown)}")
    anchors = list(split.train_anchors)
    if not anchors:
        raise C.DataContractError("split.train_anchors 不能为空")

    label_view = LabelView(data_dir)
    x_parts, y_parts, anchor_parts, target_parts = [], [], [], []
    feature_meta: dict[pd.Timestamp, FeatureMeta] = {}
    missing_rates: dict[pd.Timestamp, float] = {}
    for anchor in anchors:
        anchor = C.validate_asof(anchor)
        view = FeatureView(data_dir, anchor)
        proxy = build_proxy_bundle(view, horizon_steps)
        result = build_features(view, anchor, proxy, horizon_steps)
        X_anchor = result.X.loc[:, list(columns)].copy()
        y_anchor = label_view.labels(anchor, horizon_steps)
        idx = C.forecast_index(anchor, horizon_steps)
        if not X_anchor.index.equals(idx) or not y_anchor.index.equals(idx):
            raise C.DataContractError(f"锚点 {anchor} 的 X/y 索引不一致")
        if len(X_anchor) != len(y_anchor):
            raise C.DataContractError("X/y 长度不一致")
        x_parts.append(X_anchor.to_numpy(dtype="float64", copy=True))
        y_parts.append(y_anchor.to_numpy(dtype="float64", copy=True))
        # 转为本地墙上时间后再位置拼接，避免把 UTC epoch 误当本地 naive 时间。
        anchor_parts.append(np.full(horizon_steps, anchor.tz_localize(None).to_datetime64(),
                                    dtype="datetime64[ns]"))
        target_parts.append(idx.tz_localize(None).to_numpy(dtype="datetime64[ns]"))
        feature_meta[anchor] = result.meta
        missing_rates[anchor] = float(X_anchor.isna().to_numpy().mean())

    X_values = np.concatenate(x_parts, axis=0)
    y_values = np.concatenate(y_parts, axis=0)
    anchor_values = np.concatenate(anchor_parts)
    target_values = np.concatenate(target_parts)
    ri = pd.RangeIndex(len(y_values))
    X = pd.DataFrame(X_values, columns=list(columns), index=ri)
    y = pd.Series(y_values, index=ri, name="rt", dtype="float64")
    sample_mask = pd.Series(np.isfinite(y_values), index=ri, name="sample_mask", dtype=bool)
    anchor_id = pd.Series(pd.to_datetime(anchor_values).tz_localize(C.TZ),
                          index=ri, name="anchor_id")
    target_time = pd.Series(pd.to_datetime(target_values).tz_localize(C.TZ),
                            index=ri, name="target_time")
    total_missing = float(X.isna().to_numpy().mean()) if X.size else 0.0
    return TrainingSet(
        X=X, y=y, sample_mask=sample_mask, anchor_id=anchor_id, target_time=target_time,
        feature_meta=feature_meta, missing_rate_per_anchor=missing_rates,
        total_missing_rate=total_missing, effective_sample_count=int(sample_mask.sum()),
    )
