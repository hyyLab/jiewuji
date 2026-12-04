"""M4 时间锚点切分与唯一 purge 执行主体（v1.2.3）。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src import config as C
from src.labels import LabelAccessError, LabelView


@dataclass
class SplitResult:
    train_anchors: list[pd.Timestamp]
    eval_anchors: list[pd.Timestamp]
    test_anchors: list[pd.Timestamp]
    train_label_end_max: pd.Timestamp
    eval_forecast_start_min: pd.Timestamp
    test_forecast_start_min: pd.Timestamp
    asof_range: tuple[pd.Timestamp, pd.Timestamp]
    train_anchor_overlap_ratio: float
    independent_anchor_count: int
    config_version: str


def _label_end(asof: pd.Timestamp) -> pd.Timestamp:
    return asof + C.PURGE_LABEL_END_STEPS * C.FREQ_DELTA


def _partition_sizes(n: int, train_ratio: float, eval_ratio: float) -> tuple[int, int, int]:
    n_train = max(1, int(n * train_ratio))
    n_eval = max(1, int(n * eval_ratio))
    n_test = n - n_train - n_eval
    if n_test < 1:
        n_test = 1
        if n_train > 1:
            n_train -= 1
        else:
            n_eval -= 1
    return n_train, n_eval, n_test


def make_split(data_dir: str, anchor_step_days: int = 7, train_ratio: float = 0.70,
               eval_ratio: float = 0.15, purge_days: int = 30) -> SplitResult:
    if not isinstance(anchor_step_days, int) or isinstance(anchor_step_days, bool) or anchor_step_days <= 0:
        raise ValueError("anchor_step_days 必须为正整数")
    if not (0 < train_ratio < 1 and 0 < eval_ratio < 1 and train_ratio + eval_ratio < 1):
        raise ValueError("train_ratio/eval_ratio 必须为正且总和小于 1")
    if purge_days != 30 or C.PURGE_LABEL_END_STEPS != 2880:
        raise ValueError("v1.2.3 purge_days 固定为 30，PURGE_LABEL_END_STEPS 固定为 2880")

    label_view = LabelView(data_dir)
    first, last = label_view.label_coverage()
    latest_asof = last - C.PURGE_LABEL_END_STEPS * C.FREQ_DELTA
    if latest_asof < first:
        raise LabelAccessError("标签覆盖不足以形成一个完整 2880 步锚点")

    day0, day_end = first.normalize(), latest_asof.normalize()
    days = pd.date_range(day0, day_end, freq=f"{anchor_step_days}D")
    candidates = [
        pd.Timestamp(d.date(), tz=C.TZ) + pd.Timedelta(hours=23, minutes=45)
        for d in days
    ]
    candidates = [a for a in candidates if a >= first and _label_end(a) <= last]
    valid: list[pd.Timestamp] = []
    for anchor in candidates:
        try:
            label_view.label_index(anchor, C.DEFAULT_HORIZON_STEPS)
            valid.append(anchor)
        except LabelAccessError:
            continue
    if len(valid) < 3:
        raise LabelAccessError(f"可用锚点不足以切分 train/eval/test: {len(valid)}")

    n_train, n_eval, n_test = _partition_sizes(len(valid), train_ratio, eval_ratio)
    raw_train = valid[:n_train]
    raw_eval = valid[n_train:n_train + n_eval]
    raw_test = valid[n_train + n_eval:n_train + n_eval + n_test]
    eval_boundary, test_boundary = raw_eval[0], raw_test[0]

    # 标签末点必须严格早于下一分区首锚点；等于边界也 purge。
    train = [a for a in raw_train if _label_end(a) < eval_boundary]
    evaluation = [a for a in raw_eval if _label_end(a) < test_boundary]
    test = raw_test
    if not train or not evaluation or not test:
        raise LabelAccessError("purge 后 train/eval/test 至少一组为空；需更长标签覆盖")
    train_end = max(_label_end(a) for a in train)
    eval_end = max(_label_end(a) for a in evaluation)
    if not train_end < min(evaluation) or not eval_end < min(test):
        raise C.DataContractError("purge 不变量失败：相邻分区标签末点必须严格早于下一分区锚点")

    if len(valid) > 1:
        gaps = [(b - a) / C.FREQ_DELTA for a, b in zip(valid[:-1], valid[1:])]
        overlap = [max(0.0, 1.0 - float(g) / C.PURGE_LABEL_END_STEPS) for g in gaps]
        overlap_ratio = float(sum(overlap) / len(overlap))
    else:
        overlap_ratio = 0.0
    independent = max(1, int(round(len(valid) * (1.0 - overlap_ratio))))
    return SplitResult(
        train_anchors=train,
        eval_anchors=evaluation,
        test_anchors=test,
        train_label_end_max=train_end,
        eval_forecast_start_min=C.forecast_index(min(evaluation))[0],
        test_forecast_start_min=C.forecast_index(min(test))[0],
        asof_range=(valid[0], valid[-1]),
        train_anchor_overlap_ratio=overlap_ratio,
        independent_anchor_count=independent,
        config_version=C.CONFIG_VERSION,
    )
