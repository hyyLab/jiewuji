"""M6 真值视图：独立读取 RT 原始文件，与特征/代理/预测链物理隔离。"""
from __future__ import annotations

import pandas as pd

from src import config as C


class EvalTruthView:
    """仅供 evaluate.py 使用；不继承 FeatureView，不暴露历史特征接口。"""

    def __init__(self, data_dir: str) -> None:
        path = C._resolve(data_dir) / C.RT_FILE
        if not path.exists():
            raise C.DataContractError(f"评估真值文件不存在: {path}")
        df = pd.read_csv(path)
        parsed = C.parse_table(df, C.RT_FILE, C.TABLE_VALUE_COLS[C.RT_FILE])
        errors = C.validate_table(parsed, C.RT_FILE, C.TABLE_VALUE_COLS[C.RT_FILE])
        if errors:
            raise C.DataContractError("评估真值文件 schema 错误: " + "; ".join(errors))

        idx = pd.DatetimeIndex(parsed[C.DATETIME_COL], name="valid_time")
        values = parsed[C.RT_RAW_COL]
        self._rt = pd.Series(values.to_numpy(), index=idx, name="rt", dtype="float64")

    def truth(
        self,
        asof: pd.Timestamp,
        horizon_steps: int = C.DEFAULT_HORIZON_STEPS,
    ) -> pd.Series:
        asof = C.validate_asof(asof)
        idx = C.forecast_index(asof, horizon_steps)
        # reindex 只用于将缺失真值显式保留为 NaN；不填充、不改变目标索引。
        out = self._rt.reindex(idx).astype("float64")
        out.index.name = "valid_time"
        out.name = "rt"
        return out.copy()
