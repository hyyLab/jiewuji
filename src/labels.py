"""M4 标签读取视图；与特征视图隔离（v1.2.3）。"""
from __future__ import annotations

import pandas as pd

from src import config as C


class LabelAccessError(RuntimeError):
    """标签文件缺失、为空或违反数据契约。"""


class LabelView:
    def __init__(self, data_dir: str) -> None:
        path = C._resolve(data_dir) / C.RT_FILE
        if not path.exists():
            raise LabelAccessError(f"标签文件不存在: {path}")
        try:
            raw = pd.read_csv(path)
            parsed = C.parse_table(raw, C.RT_FILE, C.TABLE_VALUE_COLS[C.RT_FILE])
            errors = C.validate_table(parsed, C.RT_FILE, C.TABLE_VALUE_COLS[C.RT_FILE])
            if errors or parsed.empty:
                raise LabelAccessError(
                    "标签表为空或契约校验失败: " + "; ".join(errors or ["空文件"])
                )
            idx = pd.DatetimeIndex(parsed[C.DATETIME_COL], name="valid_time")
            self._labels = pd.Series(
                parsed[C.RT_RAW_COL].to_numpy(dtype="float64"),
                index=idx, name="rt", dtype="float64",
            )
            self._coverage = (idx[0], idx[-1])
        except LabelAccessError:
            raise
        except Exception as exc:
            raise LabelAccessError(f"无法加载 RT 标签表: {exc}") from exc

    def labels(self, asof: pd.Timestamp, horizon_steps: int = 2880) -> pd.Series:
        asof = C.validate_asof(asof)
        idx = C.forecast_index(asof, horizon_steps)
        if not idx.isin(self._labels.index).all():
            raise LabelAccessError("标签索引未完整覆盖 forecast_index")
        out = self._labels.reindex(idx).astype("float64")
        out.index.name = "valid_time"
        out.name = "rt"
        return out.copy()

    def label_index(self, asof: pd.Timestamp, horizon_steps: int = 2880) -> pd.DatetimeIndex:
        asof = C.validate_asof(asof)
        idx = C.forecast_index(asof, horizon_steps)
        if not idx.isin(self._labels.index).all():
            raise LabelAccessError("标签索引未完整覆盖 forecast_index")
        return idx.copy()

    def label_coverage(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        return self._coverage[0], self._coverage[1]
