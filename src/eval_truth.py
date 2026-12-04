"""M6 真值视图：独立读取 RT 原始文件，与特征/代理/预测链物理隔离。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C


class EvalTruthView:
    """仅供 evaluate.py 使用；不继承 FeatureView，不暴露历史特征接口。"""

    def __init__(self, data_dir: str) -> None:
        base = Path(data_dir)
        path = (base if base.is_absolute() else C.ROOT / base) / C.RT_FILE
        if not path.exists():
            raise C.DataContractError(f"评估真值文件不存在: {path}")
        df = pd.read_csv(path)
        required = {C.DATETIME_COL, C.RT_RAW_COL}
        missing = required - set(df.columns)
        if missing:
            raise C.DataContractError(f"评估真值文件缺少字段: {sorted(missing)}")

        raw_time = df[C.DATETIME_COL]
        parsed = []
        for value in raw_time:
            try:
                stamp = pd.Timestamp(value)
            except Exception as exc:
                raise C.DataContractError(f"非法 RT datetime: {value!r}") from exc
            if stamp.tzinfo is None:
                raise C.DataContractError("RT datetime 禁止 naive timestamp")
            parsed.append(stamp.tz_convert(C.TZ))
        idx = pd.DatetimeIndex(parsed, name="valid_time")
        if idx.hasnans:
            raise C.DataContractError("RT datetime 不得为空")
        ns_per_step = int(C.FREQ_DELTA.value)
        if (idx.asi8 % ns_per_step != 0).any():
            raise C.DataContractError("RT datetime 存在非 15 分钟对齐时间戳")
        if not idx.is_unique:
            raise C.DataContractError("RT datetime 存在重复")
        if not idx.is_monotonic_increasing:
            raise C.DataContractError("RT datetime 必须严格递增")

        values = df[C.RT_RAW_COL]
        if values.dtype == object:
            values = values.replace(r"^\s*$", np.nan, regex=True)
        try:
            values = pd.to_numeric(values, errors="raise").astype("float64")
        except (TypeError, ValueError) as exc:
            raise C.DataContractError("RT 价格存在无法转换的非空字符串") from exc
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
