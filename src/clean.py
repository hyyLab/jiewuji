"""离线数据清洗核心（v1.2.2 配套工具，纯函数、无 I/O）。

定位：数据进入 FeatureView 之前的**一次性训练数据准备**。
- 不被 M0–M6 任何预测模块 import，不加入 §3 依赖图（与 scripts/audit_full.py 同级性质）。
- 不新增/删除/重命名任何列，不改时间戳、不改行数、不改唯一性键、不改 published_at。
- 写回前用 C.parse_table / C.validate_table 自检，保证清洗产物仍满足 §0.3 全部契约。
- 策略参数只在本模块内，不写入 config.py，不构成 §0.6 公共常量。

老板口径（本模块的前提）：清洗是训练集数据处理，允许使用双侧邻点做短段填充；
防泄露只约束外推期特征构造。清洗绝不把 asof 之后的真实值送进外推期特征——
因为 FeatureView 仍按 asof 物理切片，且外推期特征本来就只消费 proxy / 历史模板。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src import config as C


# ---------------------------------------------------------------------------
# DA 80% 缺失的唯一裁决（三选一，见 docs/CLEANING.md）
#   "分段插值"  -> 否决：真实数据两段长缺口 367 天 / 2 天，直线插值会伪造价格斜坡
#   "拆模型"    -> 否决：v1.2.2 冻结 37 列 + 单一 ModelBundle，B/C 正在写 M3–M6
#   "标记+代理" -> 采纳：长段保留 NaN + 段级元数据标记，交由 M2 da_proxy、
#                 M3 NaN 传播、M4 sample_mask 天然消费；不加列、不改签名
# ---------------------------------------------------------------------------
DA_LONG_GAP_POLICY = "mask_proxy"


@dataclass(frozen=True)
class CleanPolicy:
    """清洗策略（只作为 clean_table / CLI 参数，不进 config.py）。"""

    # 缺失分级，单位为 15min 步
    short_gap_max: int = 2             # 1~2 点：前向填充；段首才允许后向
    interp_gap_max: int = 12           # 3~12 点（≤3h）：两侧线性插值
    mid_gap_max: int = 96              # 13~96 点（≤24h）：保留 NaN，标记该日不可用
    # >96 点（>24h）：保留 NaN，标记长段，DA 走 mask_proxy 裁决

    # 异常值：孤立尖峰 ∩ 滚动稳健 z-score（默认取交集，避免大规模误杀）
    jump_quantile: float = 0.995       # 相邻偏离分位数阈值
    near_gap_max: int = 12             # 「前后有效观测」最多相隔 3h，跨长段不算邻居
    zscore_window: int = 96            # 1 天滚动窗
    zscore_min_periods: int = 8
    zscore_k: float = 3.0              # 笔记口径 |z|>3
    mad_floor_ratio: float = 0.02      # MAD 退化为 0 时的量级下限，防 z 爆炸
    zscore_only: bool = False          # True=纯 z-score 模式（仅供实验，默认关闭）

    # 边界
    allow_future_sourced_fill: bool = True   # 老板口径：训练数据准备允许双侧邻点
    fill_forecast_gaps: bool = False         # forecasts 缺失保持 NaN，交 M2 整行回退


DEFAULT_POLICY = CleanPolicy()


@dataclass
class ColumnReport:
    filename: str
    column: str
    rows: int
    missing_before: int
    missing_after: int
    short_filled: int
    interp_filled: int
    future_sourced_fill: int
    outlier_points: int
    spike_candidates: int
    z_candidates: int
    jump_threshold: float | None
    mad_floor: float
    mid_gap_segments: list[dict[str, Any]] = field(default_factory=list)
    long_gap_segments: list[dict[str, Any]] = field(default_factory=list)
    untouched_gaps: list[dict[str, Any]] = field(default_factory=list)
    decision: str = ""


@dataclass
class CleanReport:
    generated_at: str
    data_dir: str
    out_dir: str
    schema_version: str
    policy: dict[str, Any]
    da_long_gap_policy: str
    tables: dict[str, list[dict[str, Any]]]
    da_decision: dict[str, Any]
    totals: dict[str, Any]
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        import json

        return json.dumps(asdict(self), ensure_ascii=False, indent=2, default=str)


def _gap_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """返回连续 True 段的 [start, end) 列表。"""
    out: list[tuple[int, int]] = []
    i, n = 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        out.append((i, j))
        i = j
    return out


def _detect_outliers(s: pd.Series, policy: CleanPolicy) -> tuple[np.ndarray, dict[str, Any]]:
    """孤立单点尖峰 ∩ 滚动稳健 z-score。

    只用「前后 3h 内各有一个有效观测、且该点相对两侧都偏离」来定义尖峰，
    避免把真实电价阶跃（从 A 跳到 B 并保持）或负价连续段误判为异常。
    z-score 用 rolling median + MAD，并对 MAD 加量级下限：真实数据里多列
    MAD≈0，纯 |z|>3 会抹掉 12%~34% 的正常点（见 docs/CLEANING.md 实测）。
    """
    a = s.to_numpy(dtype="float64")
    n = len(a)
    finite = np.isfinite(a)
    idx = np.arange(n, dtype="float64")

    prev_val = pd.Series(np.where(finite, a, np.nan)).ffill().shift(1).to_numpy()
    next_val = pd.Series(np.where(finite, a, np.nan)).bfill().shift(-1).to_numpy()
    prev_pos = pd.Series(np.where(finite, idx, np.nan)).ffill().shift(1).to_numpy()
    next_pos = pd.Series(np.where(finite, idx, np.nan)).bfill().shift(-1).to_numpy()
    prev_gap = idx - prev_pos
    next_gap = next_pos - idx

    near = (
        finite
        & np.isfinite(prev_val) & np.isfinite(next_val)
        & np.isfinite(prev_gap) & np.isfinite(next_gap)
        & (prev_gap <= policy.near_gap_max) & (next_gap <= policy.near_gap_max)
    )
    d_prev = np.abs(a - prev_val)
    d_next = np.abs(a - next_val)
    dep = pd.Series(np.where(near, np.minimum(d_prev, d_next), np.nan)).dropna()
    thr = float(dep.quantile(policy.jump_quantile)) if len(dep) else float("inf")
    spike = near & (np.nan_to_num(d_prev, nan=0.0) > thr) & (np.nan_to_num(d_next, nan=0.0) > thr)

    med = s.rolling(policy.zscore_window, min_periods=policy.zscore_min_periods, center=True).median()
    mad = (s - med).abs().rolling(
        policy.zscore_window, min_periods=policy.zscore_min_periods, center=True
    ).median()
    q01 = float(s.quantile(0.01)) if s.notna().any() else 0.0
    q99 = float(s.quantile(0.99)) if s.notna().any() else 0.0
    floor = max(policy.mad_floor_ratio * (q99 - q01), 1e-6)
    scale = np.maximum(1.4826 * np.nan_to_num(mad.to_numpy(), nan=0.0), floor)
    z = np.abs(a - np.nan_to_num(med.to_numpy(), nan=0.0)) / (scale + 1e-9)
    zflag = np.isfinite(a) & (z > policy.zscore_k)

    outlier = zflag if policy.zscore_only else (spike & zflag)
    info = {
        "spike_candidates": int(spike.sum()),
        "z_candidates": int(zflag.sum()),
        "jump_threshold": None if not np.isfinite(thr) else thr,
        "mad_floor": floor,
    }
    return outlier, info


def _fill_gaps(
    s: pd.Series,
    policy: CleanPolicy,
    *,
    allow_fill: bool,
    filename: str,
    time_index: pd.DatetimeIndex,
) -> tuple[pd.Series, dict[str, Any]]:
    """按连续缺失段长度分级处理；长段一律保留 NaN（不伪造）。"""
    a = s.to_numpy(dtype="float64").copy()
    n = len(a)
    index = s.index
    tindex = time_index
    st: dict[str, Any] = {
        "short_filled": 0,
        "interp_filled": 0,
        "future_sourced_fill": 0,
        "mid_gap_segments": [],
        "long_gap_segments": [],
        "untouched_gaps": [],
        "da_mask_proxy_points": 0,
    }

    def seg_meta(lo: int, hi: int) -> dict[str, Any]:
        return {
            "start": str(tindex[lo]),
            "end": str(tindex[hi - 1]),
            "length": int(hi - lo),
        }

    for lo, hi in _gap_segments(~np.isfinite(a)):
        length = hi - lo
        left_ok = lo > 0 and np.isfinite(a[lo - 1])
        right_ok = hi < n and np.isfinite(a[hi])
        meta = seg_meta(lo, hi)

        if not allow_fill:
            # forecasts：复合版本语义 + M2 已有「任一列缺失 -> 整行六列回退代理」，
            # 清洗层不插值，避免用别的版本/别的时刻的值污染版本纯度。
            st["untouched_gaps"].append(meta)
            continue

        # DA 长段硬保护：mask_proxy 裁决，禁止跨越数周/数月的伪插值。
        if filename == C.DA_FILE and length > policy.interp_gap_max:
            st["long_gap_segments"].append(meta)
            st["da_mask_proxy_points"] += int(length)
            continue

        if length <= policy.short_gap_max and left_ok:
            a[lo:hi] = a[lo - 1]
            st["short_filled"] += int(length)
        elif (
            length <= policy.short_gap_max
            and right_ok
            and policy.allow_future_sourced_fill
        ):
            a[lo:hi] = a[hi]
            st["short_filled"] += int(length)
            st["future_sourced_fill"] += int(length)
        elif (
            length <= policy.interp_gap_max
            and left_ok
            and right_ok
            and policy.allow_future_sourced_fill
        ):
            a[lo:hi] = np.linspace(a[lo - 1], a[hi], length + 2)[1:-1]
            st["interp_filled"] += int(length)
            st["future_sourced_fill"] += int(length)
        elif length <= policy.mid_gap_max:
            st["mid_gap_segments"].append(meta)      # 13~96 点：保留 NaN，标记该日不可用
        else:
            st["long_gap_segments"].append(meta)     # >96 点：保留 NaN，标记长段
    return pd.Series(a, index=index, name=s.name, dtype="float64"), st


def clean_table(
    raw: pd.DataFrame,
    filename: str,
    value_cols: tuple[str, ...],
    policy: CleanPolicy = DEFAULT_POLICY,
) -> tuple[pd.DataFrame, list[ColumnReport]]:
    """清洗单张表。返回 (清洗后的规范化 DataFrame, 逐列报告)。

    不增删行/列、不改时间戳与 published_at、不改列顺序；
    末尾用 C.validate_table 自检，不合格直接抛 DataContractError。
    """
    df = C.parse_table(raw, filename, value_cols)
    out = df.copy()
    time_index = pd.DatetimeIndex(df[C.DATETIME_COL])
    is_forecast = filename == C.FORECASTS_FILE
    reports: list[ColumnReport] = []

    for col in value_cols:
        s = df[col].astype("float64")
        missing_before = int((~np.isfinite(s.to_numpy())).sum())

        outlier, info = _detect_outliers(s, policy)
        s2 = s.copy()
        s2[outlier] = np.nan
        filled, st = _fill_gaps(
            s2, policy,
            allow_fill=not (is_forecast and not policy.fill_forecast_gaps),
            filename=filename,
            time_index=time_index,
        )
        out[col] = filled

        missing_after = int((~np.isfinite(filled.to_numpy())).sum())
        decision = "short/interp fill + long-gap mask"
        if is_forecast and not policy.fill_forecast_gaps:
            decision = "keep NaN -> M2 整行回退代理"
        elif filename == C.DA_FILE:
            decision = "mask_proxy（长段保留 NaN + 段级标记，交 M2 da_proxy）"
        reports.append(
            ColumnReport(
                filename=filename,
                column=col,
                rows=len(df),
                missing_before=missing_before,
                missing_after=missing_after,
                short_filled=st["short_filled"],
                interp_filled=st["interp_filled"],
                future_sourced_fill=st["future_sourced_fill"],
                outlier_points=int(outlier.sum()),
                spike_candidates=info["spike_candidates"],
                z_candidates=info["z_candidates"],
                jump_threshold=info["jump_threshold"],
                mad_floor=info["mad_floor"],
                mid_gap_segments=st["mid_gap_segments"],
                long_gap_segments=st["long_gap_segments"],
                untouched_gaps=st["untouched_gaps"],
                decision=decision,
            )
        )

    # 清洗产物必须仍能通过 v1.2.2 §0.3 全部契约（View / audit 可原样加载）。
    errors = C.validate_table(out, filename, value_cols)
    if errors:
        raise C.DataContractError(f"{filename} 清洗后契约校验失败: " + " | ".join(errors))
    return out, reports


def _da_baseline(df: pd.DataFrame) -> dict[str, Any]:
    """DA 有值段的稳健基线（只写进报告，不落 CSV、不进特征矩阵）。

    用途：让老板看到「若将来要改善 da_proxy 的季节性模板，可用什么数」；
    本版不接入 M2，不改任何签名。
    """
    tindex = pd.DatetimeIndex(df[C.DATETIME_COL])
    s = pd.Series(df[C.DA_RAW_COL].to_numpy(dtype="float64"), index=tindex)
    obs = s.dropna()
    if obs.empty:
        return {"observed_rows": 0, "note": "DA 全列为空，da_proxy 将走全 NaN fallback"}
    key = pd.DataFrame(
        {
            "dow": obs.index.dayofweek,
            "slot": obs.index.hour * 4 + obs.index.minute // 15,
        },
        index=obs.index,
    )
    by_dow = obs.groupby(key["dow"]).median()
    return {
        "observed_rows": int(len(obs)),
        "observed_start": str(obs.index.min()),
        "observed_end": str(obs.index.max()),
        "median": float(obs.median()),
        "q10": float(obs.quantile(0.10)),
        "q90": float(obs.quantile(0.90)),
        "by_dow_median": {int(k): float(v) for k, v in by_dow.items()},
    }


def clean_all_tables(
    frames: dict[str, pd.DataFrame],
    *,
    data_dir: str = "",
    out_dir: str = "",
    policy: CleanPolicy = DEFAULT_POLICY,
) -> tuple[dict[str, pd.DataFrame], CleanReport]:
    """清洗四张表（纯函数，I/O 由 scripts/clean_data.py 负责）。"""
    cleaned: dict[str, pd.DataFrame] = {}
    tables: dict[str, list[dict[str, Any]]] = {}
    for filename, value_cols in C.TABLE_VALUE_COLS.items():
        if filename not in frames:
            raise C.DataContractError(f"缺少输入表: {filename}")
        out, reps = clean_table(frames[filename], filename, value_cols, policy)
        cleaned[filename] = out
        tables[filename] = [asdict(r) for r in reps]

    da_reps = tables[C.DA_FILE]
    da_long_points = sum(
        seg["length"]
        for r in da_reps
        for seg in r["long_gap_segments"]
    )
    da_decision = {
        "policy": DA_LONG_GAP_POLICY,
        "long_gap_points_kept_as_nan": int(da_long_points),
        "observed_baseline": _da_baseline(cleaned[C.DA_FILE]),
        "consumer_chain": (
            "M2 da_proxy（<=asof 历史模板，空历史按 F-12 反例返回全 NaN + "
            "fallback_used=True） -> M3 NaN 传播（禁止插值） -> M4 sample_mask 排除"
        ),
        "not_done": [
            "分段插值：367 天 / 2 天长缺口直线插值会伪造价格斜坡，否决",
            "拆模型：v1.2.3 冻结 37 列 + 单一 ModelBundle，且 B/C 正在写 M3–M6，否决",
        ],
    }

    all_reps = [r for reps in tables.values() for r in reps]
    totals = {
        "cells": int(sum(r["rows"] for r in all_reps)),
        "missing_before": int(sum(r["missing_before"] for r in all_reps)),
        "missing_after": int(sum(r["missing_after"] for r in all_reps)),
        "short_filled": int(sum(r["short_filled"] for r in all_reps)),
        "interp_filled": int(sum(r["interp_filled"] for r in all_reps)),
        "outlier_points": int(sum(r["outlier_points"] for r in all_reps)),
        "future_sourced_fill": int(sum(r["future_sourced_fill"] for r in all_reps)),
        "long_gap_segments": int(sum(len(r["long_gap_segments"]) for r in all_reps)),
        "mid_gap_segments": int(sum(len(r["mid_gap_segments"]) for r in all_reps)),
    }
    notes = [
        "H-2：v1.2.3 起 CLIP_MIN/CLIP_MAX 恒为 None、CLIP_MIN_CONFIRMED=False，"
        "外推期输出不截断；本模拟环境考核要求捕获极值（真实 RT 最低 -100，低于 -50 的"
        "点占非空值 19%），清洗层同样不做任何硬上下界裁剪，负价 DA/RT 原样保留。",
        "本层「异常值裁剪」= 孤立尖峰 ∩ 滚动稳健 z>3 置 NaN 后短段插值，"
        "不是边界 clamp；纯 |z|>3 在本数据上会误杀 12%~34% 正常点，故默认取交集。",
        "缺失分级中的 1~2 点 / ≤3h 插值在真实数据上零触发：四表所有缺口均为 "
        "192~35232 点的整段缺失，主战场是长段标记 + 孤立尖峰修复（见 docs/CLEANING.md 实测）。",
        "清洗是离线训练数据准备，允许双侧邻点短段填充；外推期特征仍由 FeatureView "
        "按 asof 物理切片隔离，>asof 的真实值不会进入模型输入。",
        "四表逐表独立处理，不做跨表 merge：v1.2.3 §0.3 冻结列数（2/2/9/7），"
        "merge 会新增列破坏 SCHEMA；View 已按 datetime 索引对齐。",
        "节假日列不存在，is_holiday / is_makeup_workday 由 M3 从日期推导，清洗层不碰。",
    ]
    return cleaned, CleanReport(
        generated_at=str(pd.Timestamp.now(tz=C.TZ)),
        data_dir=data_dir,
        out_dir=out_dir,
        schema_version=C.SCHEMA_VERSION,
        policy=asdict(policy),
        da_long_gap_policy=DA_LONG_GAP_POLICY,
        tables=tables,
        da_decision=da_decision,
        totals=totals,
        notes=notes,
    )
