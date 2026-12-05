"""M6 绘图：只消费 EvaluateResult 中缓存的 AnchorCurves。"""
from __future__ import annotations

from math import ceil
from pathlib import Path

import matplotlib.font_manager as _fm
import matplotlib.pyplot as plt
import pandas as pd

from src import config as C
from src.evaluate import EvaluateResult

# 中文标签字体注册（缺省 DejaVu Sans 无 CJK 字形，标题会变豆腐块）。
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf",
    "/usr/share/fonts/truetype/chinese/NotoSansSC-Bold.ttf",
)
for _font in _FONT_CANDIDATES:
    try:
        from pathlib import Path as _Path
        if _Path(_font).exists():
            _fm.fontManager.addfont(_font)
    except Exception:  # noqa: BLE001 字体注册失败不阻塞绘图
        pass
plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_anchors(result: EvaluateResult, out_path: str) -> str:
    """输出多锚点 RT / P50 / P10-P90 图，不重新读取数据或生成预测。"""
    if not isinstance(result, EvaluateResult):
        raise C.DataContractError("result 必须为 EvaluateResult")
    curves = []
    for split_name in ("eval", "test"):
        metrics = result.by_split.get(split_name)
        if metrics is None:
            continue
        for asof, curve in metrics.curves.items():
            curves.append((split_name, asof, curve))
    if not curves:
        raise C.DataContractError("EvaluateResult 中没有可绘制的 AnchorCurves")

    cols = 2
    rows = ceil(len(curves) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, max(4.2, 3.8 * rows)), squeeze=False)
    flat = list(axes.ravel())

    for ax, (split_name, asof, curve) in zip(flat, curves):
        pred = curve.pred
        truth = curve.rt_true
        if not pred.index.equals(truth.index):
            raise C.DataContractError(f"{asof} 的曲线预测与真值 index 不一致")
        if list(pred.columns) != ["p10", "p50", "p90"]:
            raise C.DataContractError(f"{asof} 的预测列序不符合 v1.2.3")

        # pandas/matplotlib 保留 NaN 间断，不做任何插值。
        ax.plot(truth.index, truth.to_numpy(), label="RT truth", linewidth=0.8)
        ax.plot(pred.index, pred["p50"].to_numpy(), label="P50", linewidth=0.9)
        ax.fill_between(
            pred.index,
            pred["p10"].to_numpy(),
            pred["p90"].to_numpy(),
            alpha=0.18,
            label="P10-P90",
        )
        forecast_start = curve.meta.forecast_start
        ax.axvline(
            forecast_start,
            linestyle="--",
            linewidth=0.8,
            label=f"forecast_start {forecast_start:%m-%d %H:%M}",
        )
        switch = curve.meta.forecast_switch_time
        if switch is not None:
            ax.axvline(
                switch,
                linestyle=":",
                linewidth=0.9,
                label=f"forecast switch {switch:%m-%d %H:%M}",
            )
        elif not curve.meta.forecast_vintage_available:
            ax.text(
                0.01, 0.98, "全 horizon 使用代理",
                transform=ax.transAxes, va="top", ha="left",
            )
        ax.set_title(f"{split_name} | asof={asof:%Y-%m-%d}")
        ax.set_ylabel("价格（元/MWh）")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc="best")

    for ax in flat[len(curves):]:
        ax.set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()

    path = Path(out_path)
    if not path.is_absolute():
        path = C.ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path.resolve())
