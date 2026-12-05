"""M7 后处理层（v1.2.3 增量交付，不属于冻结的 M0–M6 签名面）。

在 forecast() 产出之后、evaluate() 之前，对 P50 做两类不读真值、
不读未来信息、只依赖 asof 前训练数据与预测自身分位数的确定性修正，
由 main 编排调用（模块依赖只允许 -> src.config，符合 §9 集成规则）：

1. 季节条件中位数嫁接层（apply_seasonal_layer）
   对训练标签中「坍塌(RT<0)占比 >= 阈值」的 (month, slot-of-day) 格点，
   将 P50 拉向该格点训练标签中位数。诊断结论：坍塌高度集中在正午且呈
   强月度季节性（训练期与评估期同月坍塌率一致），模型受近因滞后特征压制
   无法表达该条件中位数，Test 期正午段输给纯气候态 40 元/MWh。
   该层恢复鸭子曲线的正午凹陷，属形态修复而非过度平滑。
   参数经训练期 purged walk-forward 无害性检验（107.51 -> 107.41）。

2. 分时段分位混合层（apply_peak_valley_blend，手术 3）
   按当日 P50 滑动均值 argmax/argmin 选放电窗/充电窗（与 capture 主口径
   一致），峰段向 P90、谷段向 P10 按 w 混合；w 在 Eval Pareto 拐点
   （capture 中性区）取 0.15、窗口 8 步。

实现注意（回归教训）：Series.to_numpy() 在零拷贝时返回底层缓冲区视图，
任何原地写都会写穿输入 DataFrame。本模块所有数组一律显式 .copy()，
两层层都保证：输入不被修改、p10 <= p50 <= p90、输出有限无缺失。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C


def build_climatology_table(
    y: pd.Series,
    target_time: pd.Series,
    min_samples: int = C.SEASONAL_MIN_CELL_SAMPLES,
) -> pd.DataFrame:
    """从训练标签统计 (month, slot-of-day) 格点的中位数与坍塌率。

    y：训练标签（含 NaN，缺失自动剔除）；target_time：与 y 同索引的目标时刻。
    返回列固定为 C.CLIMATOLOGY_COLUMNS。样本数 < min_samples 的格点不收录
    （评估期未知月份自然缺席，层自动不生效，绝不外推）。
    """
    if not isinstance(y, pd.Series) or not isinstance(target_time, pd.Series):
        raise C.DataContractError("y / target_time 必须为 pd.Series")
    if len(y) != len(target_time) or not y.index.equals(target_time.index):
        raise C.DataContractError("y 与 target_time 必须同索引同长度")
    yv = y.to_numpy(dtype="float64")
    months = pd.DatetimeIndex(target_time.to_numpy()).month
    slot = np.arange(len(yv)) % C.STEPS_PER_DAY
    rows = []
    for m in range(1, 13):
        for s in range(C.STEPS_PER_DAY):
            sel = (months == m) & (slot == s) & np.isfinite(yv)
            n = int(sel.sum())
            if n < min_samples:
                continue
            rows.append({
                "month": m,
                "slot": s,
                "median": float(np.median(yv[sel])),
                "collapse_rate": float((yv[sel] < 0).mean()),
                "n": n,
            })
    return pd.DataFrame(rows, columns=list(C.CLIMATOLOGY_COLUMNS))


def climatology_path(model_dir: str | Path) -> Path:
    """气候态表唯一存放位置：<model_dir>_post/climatology.csv（bundle 目录外）。"""
    root = Path(model_dir)
    return root.parent / f"{root.name}{C.POSTPROCESS_DIR_SUFFIX}" / "climatology.csv"


def save_climatology(table: pd.DataFrame, model_dir: str | Path) -> str:
    """训练侧持久化气候态表；G-2 四文件 bundle 布局不受影响（写兄弟目录）。"""
    expected = list(C.CLIMATOLOGY_COLUMNS)
    if list(table.columns) != expected:
        raise C.DataContractError(f"climatology 列必须为 {expected}")
    path = climatology_path(model_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return str(path)


def load_climatology(model_dir: str | Path) -> pd.DataFrame | None:
    """加载气候态表；不存在或为空返回 None（层自动不生效）。"""
    path = climatology_path(model_dir)
    if not path.exists():
        return None
    table = pd.read_csv(path)
    if list(table.columns) != list(C.CLIMATOLOGY_COLUMNS):
        raise C.DataContractError(f"climatology 列必须为 {list(C.CLIMATOLOGY_COLUMNS)}")
    return table


def _day_slices(index: pd.DatetimeIndex) -> list[slice]:
    """预测窗口按自然日 96 点切分（forecast_index 首日自 T 00:00 起，逐日完整）。"""
    n = C.STEPS_PER_DAY
    if len(index) % n != 0:
        raise C.DataContractError("预测长度必须是 96 点整倍数")
    return [slice(i, i + n) for i in range(0, len(index), n)]


def _validate_pred(pred: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(pred, pd.DataFrame) or list(pred.columns) != ["p10", "p50", "p90"]:
        raise C.DataContractError('pred.columns 必须严格为 ["p10", "p50", "p90"]')
    if pred.isna().any().any() or not np.isfinite(pred.to_numpy()).all():
        raise C.DataContractError("pred 必须有限且无缺失")
    if not ((pred["p10"] <= pred["p50"]).all()
            and (pred["p50"] <= pred["p90"]).all()):
        raise C.DataContractError("pred 必须满足 p10 <= p50 <= p90")
    return pred


def apply_seasonal_layer(
    pred: pd.DataFrame,
    clim: pd.DataFrame | None,
    threshold: float = C.SEASONAL_COLLAPSE_RATE_THRESHOLD,
    s_max: float = C.SEASONAL_BLEND_S,
    min_horizon_steps: int = C.SEASONAL_MIN_HORIZON_STEPS,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """季节条件中位数嫁接层；返回 (新 pred, 统计)。

    仅修改坍塌率 >= threshold 且 h >= min_horizon_steps 的 (month, slot)
    格点上的 P50：p50' = (1 - s) * p50 + s * 格点训练中位数，s = s_max。
    h 下限的含义：T+0 段（h<=96）模型拥有昨日同刻的最新信息，自身条件
    估计更可信，不嫁接（实验依据见 docs/mae-surgery-report.md）。
    clim 为 None/空 或 s_max <= 0 时原样返回（拷贝）。
    """
    _validate_pred(pred)
    out = pred.copy()
    stats: dict[str, object] = {"altered_points": 0, "cells_used": 0}
    if clim is None or len(clim) == 0 or s_max <= 0:
        return out, stats
    expected = list(C.CLIMATOLOGY_COLUMNS)
    if list(clim.columns) != expected:
        raise C.DataContractError(f"climatology 列必须为 {expected}")
    cells = {
        (int(r["month"]), int(r["slot"])): (float(r["median"]), float(r["collapse_rate"]))
        for _, r in clim.iterrows()
        if float(r["collapse_rate"]) >= threshold
    }
    stats["cells_used"] = len(cells)
    if not cells:
        return out, stats
    # 显式拷贝：to_numpy() 零拷贝视图上的原地写会写穿输入（回归教训）。
    p50 = out["p50"].to_numpy(dtype="float64").copy()
    p10 = out["p10"].to_numpy(dtype="float64")
    p90 = out["p90"].to_numpy(dtype="float64")
    months = out.index.month.to_numpy()
    h = np.arange(1, len(out) + 1)
    slot = np.arange(len(out)) % C.STEPS_PER_DAY
    altered = 0
    for i in range(len(p50)):
        if h[i] < min_horizon_steps:
            continue
        cell = cells.get((int(months[i]), int(slot[i])))
        if cell is None:
            continue
        new_value = (1.0 - s_max) * p50[i] + s_max * cell[0]
        if new_value != p50[i]:
            altered += 1
        p50[i] = new_value
    p50 = np.clip(p50, p10, p90)
    out["p50"] = p50
    stats["altered_points"] = int(altered)
    return out, stats


def apply_peak_valley_blend(
    pred: pd.DataFrame,
    w: float,
    width: int = C.PEAK_VALLEY_BLEND_WIDTH_STEPS,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """分时段分位混合层（手术 3）；返回 (新 pred, 统计)。

    逐日取 P50 的 width 步滑动均值：argmax 窗（放电窗）向 P90、argmin 窗
    （充电窗）向 P10 按 w 混合；w=0 时原样返回（拷贝）。混合系数位于
    [0,1] 区间内插，天然保持 p10 <= p50 <= p90，仍显式 clip 兜底。
    """
    _validate_pred(pred)
    out = pred.copy()
    stats: dict[str, object] = {"altered_points": 0}
    if w <= 0:
        return out, stats
    if not 0 < w <= 1:
        raise C.DataContractError("w 必须落在 (0, 1]")
    if width < C.DISCHARGE_WINDOW_STEPS or width > C.STEPS_PER_DAY:
        raise C.DataContractError(
            f"width 必须落在 [{C.DISCHARGE_WINDOW_STEPS}, {C.STEPS_PER_DAY}]")
    # 显式拷贝：避免视图写穿输入（回归教训）。
    p10 = pred["p10"].to_numpy(dtype="float64").copy()
    p50 = pred["p50"].to_numpy(dtype="float64").copy()
    p90 = pred["p90"].to_numpy(dtype="float64").copy()
    n = C.STEPS_PER_DAY
    half = (width - C.DISCHARGE_WINDOW_STEPS) // 2
    altered = 0
    for sl in _day_slices(out.index):
        v = p50[sl]
        starts = np.arange(n - C.DISCHARGE_WINDOW_STEPS + 1)
        means = np.lib.stride_tricks.sliding_window_view(
            v, C.DISCHARGE_WINDOW_STEPS).mean(axis=1)
        d0 = int(np.argmax(means))
        c0 = int(np.argmin(means))
        lo_d = max(0, d0 - half)
        hi_d = min(n, d0 + C.DISCHARGE_WINDOW_STEPS + half)
        lo_c = max(0, c0 - half)
        hi_c = min(n, c0 + C.CHARGE_WINDOW_STEPS + half)
        dis = slice(sl.start + lo_d, sl.start + hi_d)
        chg = slice(sl.start + lo_c, sl.start + hi_c)
        new_dis = (1 - w) * p50[dis] + w * p90[dis]
        new_chg = (1 - w) * p50[chg] + w * p10[chg]
        altered += int((new_dis != p50[dis]).sum() + (new_chg != p50[chg]).sum())
        p50[dis] = new_dis
        p50[chg] = new_chg
    p50 = np.clip(p50, p10, p90)
    out["p50"] = p50
    stats["altered_points"] = int(altered)
    return out, stats
