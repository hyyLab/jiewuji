"""M4 LightGBM 分位数模型与原子化 ModelBundle 持久化（v1.2.3）。"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.dataset import TrainingSet, build_training_set
from src.split import SplitResult


class ModelContractError(RuntimeError):
    """模型输入、训练或持久化契约违规。"""


_QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
_MODEL_FILES = {"p10": "p10.txt", "p50": "p50.txt", "p90": "p90.txt"}
_METADATA_FIELDS = {
    "model_version", "data_schema_version", "feature_schema_version", "config_version",
    "feature_columns", "categorical_features", "quantiles", "lgb_params", "model_files",
    "trained_asof_max", "trained_label_end_max", "random_state", "saved_at",
}


def _aware_timestamp(value: Any, field: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise ModelContractError(f"metadata.{field} 不是有效时间戳") from exc
    if ts.tz is None:
        raise ModelContractError(f"metadata.{field} 必须包含时区偏移")
    return ts.tz_convert(C.TZ)


def _validate_X(X: pd.DataFrame, feature_columns: tuple[str, ...]) -> None:
    if not isinstance(X, pd.DataFrame):
        raise ModelContractError("X 必须为 pandas.DataFrame")
    if tuple(X.columns) != tuple(feature_columns) or X.columns.has_duplicates:
        raise ModelContractError("X.columns 必须与模型 feature_columns 同序且无重复")
    if not X.index.is_unique:
        raise ModelContractError("X.index 必须唯一")


# D-13：固定的未知类别编码。所有分类列的合法类别均远小于该值；
# 不得按当前批次的最大类别动态计算，否则 train/predict 会发生类别漂移。
HOLIDAY_UNKNOWN_CODE = 127


def _model_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """将契约中的 -1 未知类别映射为全局固定的非负独立编码。"""
    frame = X.copy()
    for col in C.CATEGORICAL_FEATURES:
        if col not in frame.columns:
            continue
        values = pd.to_numeric(frame[col], errors="raise")
        invalid_negative = values.lt(C.HOLIDAY_UNKNOWN) & values.notna()
        if invalid_negative.any():
            raise ModelContractError(
                f"{col} 含有契约外负类别: {sorted(values[invalid_negative].unique().tolist())}"
            )
        frame[col] = values.mask(values.eq(C.HOLIDAY_UNKNOWN), HOLIDAY_UNKNOWN_CODE)
    return frame


class QuantileLGB:
    def __init__(self, quantile: float, feature_columns: tuple[str, ...] = C.FEATURE_COLUMNS,
                 random_state: int = 42) -> None:
        if quantile not in (0.1, 0.5, 0.9):
            raise ModelContractError("quantile 仅允许 0.1/0.5/0.9")
        if tuple(feature_columns) != tuple(C.FEATURE_COLUMNS):
            raise ModelContractError("v1.2.3 模型必须使用冻结的 37 列 FEATURE_COLUMNS")
        self.quantile = float(quantile)
        self.feature_columns = tuple(feature_columns)
        self.random_state = int(random_state)
        self.booster: lgb.Booster | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series,
            sample_mask: pd.Series | None = None) -> "QuantileLGB":
        _validate_X(X, self.feature_columns)
        if not isinstance(y, pd.Series) or not y.index.equals(X.index):
            raise ModelContractError("y 必须为与 X 同索引的 Series")
        if sample_mask is None:
            mask = np.ones(len(X), dtype=bool)
        else:
            if not isinstance(sample_mask, pd.Series) or not sample_mask.index.equals(X.index):
                raise ModelContractError("sample_mask 必须为与 X 同索引的 Series")
            mask = sample_mask.to_numpy(dtype=bool, copy=True)
        values = y.to_numpy(dtype="float64")
        mask &= np.isfinite(values)
        if not mask.any():
            raise ModelContractError("没有可用于训练的有限标签样本")
        train_X = _model_matrix(X.iloc[np.flatnonzero(mask)])
        train_y = values[mask]
        params = dict(C.LGB_PARAMS)
        params.update({"objective": "quantile", "alpha": self.quantile, "seed": self.random_state})
        dataset = lgb.Dataset(
            train_X, label=train_y,
            categorical_feature=list(C.CATEGORICAL_FEATURES),
            free_raw_data=False,
        )
        try:
            # 不传 num_boost_round，使用 LightGBM 默认训练轮数。
            self.booster = lgb.train(params, dataset)
        except Exception as exc:
            raise ModelContractError(f"LightGBM 训练失败: {exc}") from exc
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        _validate_X(X, self.feature_columns)
        if self.booster is None:
            raise ModelContractError("模型尚未 fit/load")
        try:
            values = self.booster.predict(_model_matrix(X), num_threads=1)
        except Exception as exc:
            raise ModelContractError(f"LightGBM 预测失败: {exc}") from exc
        return pd.Series(np.asarray(values, dtype="float64"), index=X.index.copy(),
                         name=f"p{int(self.quantile * 100)}")

    def save(self, path: str) -> str:
        if self.booster is None:
            raise ModelContractError("不能保存未训练模型")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(target))
        with target.open("r+b") as f:
            os.fsync(f.fileno())
        return str(target)

    @classmethod
    def load(cls, path: str) -> "QuantileLGB":
        target = Path(path)
        if not target.is_file():
            raise ModelContractError(f"模型文件不存在: {target}")
        try:
            booster = lgb.Booster(model_file=str(target))
            if booster.num_feature() != len(C.FEATURE_COLUMNS):
                raise ModelContractError("Booster 特征数量与 v1.2.3 不一致")
            if tuple(booster.feature_name()) != tuple(C.FEATURE_COLUMNS):
                raise ModelContractError("Booster 特征列顺序与 v1.2.3 不一致")
            obj = cls(0.5, C.FEATURE_COLUMNS, C.RANDOM_STATE)
            obj.booster = booster
            return obj
        except ModelContractError:
            raise
        except Exception as exc:
            raise ModelContractError(f"LightGBM Booster 加载失败: {exc}") from exc


@dataclass
class ModelBundle:
    p10: QuantileLGB
    p50: QuantileLGB
    p90: QuantileLGB
    feature_columns: tuple[str, ...]
    trained_asof_max: pd.Timestamp
    trained_label_end_max: pd.Timestamp
    data_schema_version: str
    feature_schema_version: str
    config_version: str
    model_version: str

    def save(self, model_dir: str = str(C.MODEL_DIR)) -> str:
        if self.model_version != C.MODEL_VERSION or self.model_version != "1.2.3":
            raise ModelContractError('model_version 必须为 "1.2.3"')
        if tuple(self.feature_columns) != tuple(C.FEATURE_COLUMNS):
            raise ModelContractError("ModelBundle.feature_columns 不符合冻结列序")
        if any(ts.tz is None for ts in (self.trained_asof_max, self.trained_label_end_max)):
            raise ModelContractError("训练边界时间戳必须为 tz-aware")
        target = Path(model_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.tmp-{uuid.uuid4().hex}"
        backup = target.parent / f"{target.name}.bak"
        moved_old = False
        installed_new = False
        try:
            tmp.mkdir(parents=False, exist_ok=False)
            for key, model in (("p10", self.p10), ("p50", self.p50), ("p90", self.p90)):
                if model.booster is None or tuple(model.feature_columns) != tuple(self.feature_columns):
                    raise ModelContractError(f"{key} 模型未训练或特征列不一致")
                model.save(str(tmp / _MODEL_FILES[key]))
            metadata = {
                "model_version": self.model_version,
                "data_schema_version": self.data_schema_version,
                "feature_schema_version": self.feature_schema_version,
                "config_version": self.config_version,
                "feature_columns": list(self.feature_columns),
                "categorical_features": list(C.CATEGORICAL_FEATURES),
                "quantiles": dict(_QUANTILES),
                "lgb_params": dict(C.LGB_PARAMS),
                "model_files": dict(_MODEL_FILES),
                "trained_asof_max": self.trained_asof_max.isoformat(),
                "trained_label_end_max": self.trained_label_end_max.isoformat(),
                "random_state": C.RANDOM_STATE,
                "saved_at": pd.Timestamp.now(tz=C.TZ).isoformat(),
            }
            metadata_path = tmp / "metadata.json"
            with metadata_path.open("w", encoding="utf-8", newline="\n") as f:
                json.dump(metadata, f, ensure_ascii=False, sort_keys=True, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            if {p.name for p in tmp.iterdir()} != {"p10.txt", "p50.txt", "p90.txt", "metadata.json"}:
                raise ModelContractError("临时 bundle 文件布局不符合 G-2")
            if backup.exists():
                shutil.rmtree(backup) if backup.is_dir() else backup.unlink()
            if target.exists():
                os.replace(target, backup)
                moved_old = True
            os.replace(tmp, target)
            installed_new = True
            if backup.exists():
                shutil.rmtree(backup)
            return str(target)
        except Exception:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            if moved_old and backup.exists():
                if installed_new and target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                if not target.exists():
                    os.replace(backup, target)
            raise

    @classmethod
    def load(cls, model_dir: str = str(C.MODEL_DIR)) -> "ModelBundle":
        root = Path(model_dir)
        expected_files = {"p10.txt", "p50.txt", "p90.txt", "metadata.json"}
        if not root.is_dir() or {p.name for p in root.iterdir()} != expected_files:
            raise ModelContractError("ModelBundle 目录必须恰好包含四个 G-2 文件")
        try:
            metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelContractError(f"metadata.json 无法解析: {exc}") from exc
        missing = _METADATA_FIELDS - set(metadata)
        if missing:
            raise ModelContractError(f"metadata.json 缺少字段: {sorted(missing)}")
        trained_asof = _aware_timestamp(metadata["trained_asof_max"], "trained_asof_max")
        trained_label_end = _aware_timestamp(metadata["trained_label_end_max"], "trained_label_end_max")
        _aware_timestamp(metadata["saved_at"], "saved_at")
        versions = {
            "model_version": C.MODEL_VERSION,
            "data_schema_version": C.SCHEMA_VERSION,
            "feature_schema_version": C.FEATURE_SCHEMA_VERSION,
            "config_version": C.CONFIG_VERSION,
        }
        for key, expected in versions.items():
            if metadata[key] != expected:
                raise ModelContractError(f"{key}={metadata[key]!r} 与当前版本 {expected!r} 不匹配")
        if metadata["model_version"] != "1.2.3":
            raise ModelContractError('model_version 必须为 "1.2.3"')
        if metadata["feature_columns"] != list(C.FEATURE_COLUMNS):
            raise ModelContractError("metadata.feature_columns 顺序或内容不匹配")
        if metadata["categorical_features"] != list(C.CATEGORICAL_FEATURES):
            raise ModelContractError("metadata.categorical_features 不匹配")
        if metadata["quantiles"] != _QUANTILES:
            raise ModelContractError("metadata.quantiles 不匹配")
        if metadata["model_files"] != _MODEL_FILES:
            raise ModelContractError("metadata.model_files 必须使用三个固定文件名")
        if not isinstance(metadata["lgb_params"], dict) or not isinstance(metadata["random_state"], int):
            raise ModelContractError("metadata.lgb_params/random_state 类型错误")
        models: dict[str, QuantileLGB] = {}
        for key, quantile in _QUANTILES.items():
            model = QuantileLGB.load(str(root / _MODEL_FILES[key]))
            model.quantile = quantile
            model.random_state = int(metadata["random_state"])
            models[key] = model
        return cls(
            p10=models["p10"], p50=models["p50"], p90=models["p90"],
            feature_columns=tuple(metadata["feature_columns"]),
            trained_asof_max=trained_asof, trained_label_end_max=trained_label_end,
            data_schema_version=metadata["data_schema_version"],
            feature_schema_version=metadata["feature_schema_version"],
            config_version=metadata["config_version"], model_version=metadata["model_version"],
        )


def _save_seasonal_climatology(training: TrainingSet, model_dir: str) -> str:
    """M7 后处理层资产：从训练标签统计 (month, slot) 气候态表并写兄弟目录。

    只依赖训练标签（LabelView 信息集），不读任何评估真值；写入
    <model_dir>_post/climatology.csv，不影响 G-2 四文件 bundle 布局。
    消费方为 src/postprocess.apply_seasonal_layer（main 编排时加载）。
    """
    if not C.SEASONAL_LAYER_ENABLED:
        return ""
    yv = training.y.to_numpy(dtype="float64")
    months = pd.DatetimeIndex(training.target_time.to_numpy()).month
    slot = np.arange(len(yv)) % C.STEPS_PER_DAY
    rows = []
    for m in range(1, 13):
        for s in range(C.STEPS_PER_DAY):
            sel = (months == m) & (slot == s) & np.isfinite(yv)
            n = int(sel.sum())
            if n < C.SEASONAL_MIN_CELL_SAMPLES:
                continue
            rows.append({
                "month": m, "slot": s,
                "median": float(np.median(yv[sel])),
                "collapse_rate": float((yv[sel] < 0).mean()),
                "n": n,
            })
    table = pd.DataFrame(rows, columns=list(C.CLIMATOLOGY_COLUMNS))
    from pathlib import Path as _Path
    root = _Path(model_dir)
    target = root.parent / f"{root.name}{C.POSTPROCESS_DIR_SUFFIX}" / "climatology.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    return str(target)


def train(data_dir: str, split: SplitResult,
          model_dir: str = str(C.MODEL_DIR)) -> ModelBundle:
    training: TrainingSet = build_training_set(data_dir, split)
    models = {
        key: QuantileLGB(quantile, C.FEATURE_COLUMNS, C.RANDOM_STATE).fit(
            training.X, training.y, training.sample_mask
        )
        for key, quantile in _QUANTILES.items()
    }
    bundle = ModelBundle(
        p10=models["p10"], p50=models["p50"], p90=models["p90"],
        feature_columns=tuple(C.FEATURE_COLUMNS),
        trained_asof_max=max(split.train_anchors),
        trained_label_end_max=max(a + C.PURGE_LABEL_END_STEPS * C.FREQ_DELTA
                                  for a in split.train_anchors),
        data_schema_version=C.SCHEMA_VERSION,
        feature_schema_version=C.FEATURE_SCHEMA_VERSION,
        config_version=C.CONFIG_VERSION, model_version=C.MODEL_VERSION,
    )
    bundle.save(model_dir)
    _save_seasonal_climatology(training, model_dir)
    return bundle
