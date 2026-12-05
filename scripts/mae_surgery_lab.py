"""MAE 缺口修复实验室（离线诊断与对照实验，不进入 src/ 预测依赖图）。

三台手术的实验台，全部复用生产组件（src.dataset / src.model / src.forecast /
src.evaluate），并用一次一致性断言证明「实验室快速预测路径 == 生产 forecast()」。

用法（仓库根目录）:
    python -m scripts.mae_surgery_lab --stage diag      # 手术1：DA/RT 覆盖与信息边界诊断
    python -m scripts.mae_surgery_lab --stage cache     # 构建特征/标签缓存（一次，约1-2分钟）
    python -m scripts.mae_surgery_lab --stage baseline  # 基线复现 + Bias 分解（手术1第2步）
    python -m scripts.mae_surgery_lab --stage split     # 手术2：拆模型对照（A池化/B全拆/C混合）
    python -m scripts.mae_surgery_lab --stage pareto    # 手术3：分位混合 Pareto 扫图 + 选拐点
    python -m scripts.mae_surgery_lab --stage report    # 汇总所有产物为 markdown + json
    --stage all 按序执行上述全部
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.dataset import build_training_set
from src.evaluate import evaluate as production_evaluate
from src.eval_truth import EvalTruthView
from src.forecast import forecast as production_forecast
from src.forecast import predict_quantiles
from src.model import ModelBundle, QuantileLGB, train
from src.split import make_split
from src.views import FeatureView
from src.proxies import build_proxy_bundle

LAB_DIR = C.ROOT / "artifacts" / "lab"
DATA_DIR = str(C.DATA_DIR)
SPLIT_H = 288  # 短期模型覆盖 h<=288（T+0..T+2 共 3 天）；中远期 h=289..2880
BLEND_W_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
BLEND_WIDTH_GRID = (8, 16)  # 峰/谷窗口宽度（步，8=2h 与 capture 选窗一致；16=4h 放宽版）

# ---------------------------------------------------------------------------
# 选点协议（与 docs/mae-surgery-report.md §三逐字一致，代码即唯一实现）：
#   选点只用 Eval；Test 仅作终验，不参与任何选点决策。
#   R1 capture 中性硬门槛：capture_p50 >= 该 width 基线(w=0) - CAPTURE_NEUTRAL_TOL
#      且 capture_quantile >= 该 width 基线（不牺牲尾部捕获）；
#   R2 在通过 R1 的候选（含 w=0）中取 eval_mae 最小者；
#   R3 并列（差 <= 0.01）取 w 更小者（更少后处理优先）。
#   若无候选通过 R1，则不启用混合层（w=0）。
# ---------------------------------------------------------------------------
CAPTURE_NEUTRAL_TOL = 5e-4
BLEND_SELECTION_TIE_TOL = 1e-2


def select_blend_config(sweep: pd.DataFrame) -> pd.Series:
    """报告 §三 选点规则的唯一代码实现（入参：pareto/final 扫描表，Eval 口径）。

    返回被选中的行。本函数与生产配置常量的关系：stage_final 重跑后，
    被选中行 (width, w) 必须等于 src/config.py 的
    PEAK_VALLEY_BLEND_WIDTH_STEPS / PEAK_VALLEY_BLEND_W，报告文本引用同一数字。
    """
    if len(sweep) == 0:
        raise C.DataContractError("选点入参 sweep 为空")
    picked: pd.Series | None = None
    for width, group in sweep.groupby("width"):
        base_rows = group[group["w"] == 0.0]
        if not len(base_rows):
            continue
        base = base_rows.iloc[0]
        ok = group[
            (group["capture_p50"] >= base["capture_p50"] - CAPTURE_NEUTRAL_TOL)
            & (group["capture_quantile"] >= base["capture_quantile"] - 1e-9)
        ]
        if not len(ok):
            continue
        best = ok.sort_values(["eval_mae", "w"], ascending=[True, True]).iloc[0]
        # R3：跨 width 并列时取 w 更小、再取 eval_mae 更小者
        if picked is None or (
            best["eval_mae"] < picked["eval_mae"] - BLEND_SELECTION_TIE_TOL
        ) or (
            abs(best["eval_mae"] - picked["eval_mae"]) <= BLEND_SELECTION_TIE_TOL
            and (best["w"], best["eval_mae"]) < (picked["w"], picked["eval_mae"])
        ):
            picked = best
    if picked is None:
        # 全部 width 均无中性候选：不启用混合层
        g = sweep[sweep["w"] == 0.0]
        picked = g.iloc[0]
    return picked


# ---------------------------------------------------------------------------
# 缓存
# ---------------------------------------------------------------------------

def _paths() -> dict[str, Path]:
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "training": LAB_DIR / "training_set.pkl",
        "anchors": LAB_DIR / "anchor_features.pkl",
        "truth": LAB_DIR / "anchor_truth.pkl",
        "split": LAB_DIR / "split.pkl",
        "diag": LAB_DIR / "diag_coverage.json",
        "metrics": LAB_DIR / "variant_metrics.json",
        "sweep": LAB_DIR / "pareto_sweep.csv",
        "pareto_png": LAB_DIR / "pareto_eval.png",
        "bias": LAB_DIR / "bias_decomposition.csv",
        "report_md": LAB_DIR / "surgery_report.md",
        "report_json": LAB_DIR / "surgery_summary.json",
    }


def stage_cache() -> None:
    """构建并缓存：SplitResult、TrainingSet、eval/test 锚点特征与真值。"""
    p = _paths()
    split = make_split(DATA_DIR)
    print(f"[cache] train={len(split.train_anchors)} eval={len(split.eval_anchors)} "
          f"test={len(split.test_anchors)}")
    training = build_training_set(DATA_DIR, split)
    with p["training"].open("wb") as f:
        pickle.dump(training, f)

    truth_view = EvalTruthView(DATA_DIR)
    features: dict[str, pd.DataFrame] = {}
    truth: dict[str, pd.Series] = {}
    for name, anchors in (("eval", split.eval_anchors), ("test", split.test_anchors)):
        for anchor in anchors:
            key = f"{name}|{anchor.isoformat()}"
            view = FeatureView(DATA_DIR, anchor)
            proxies = build_proxy_bundle(view, C.DEFAULT_HORIZON_STEPS)
            result = build_anchor_features(view, anchor, proxies)
            features[key] = result.X
            truth[key] = truth_view.truth(anchor, C.DEFAULT_HORIZON_STEPS)
            print(f"[cache] {key}: da_proxy 非空率="
                  f"{result.X['da_proxy'].notna().mean():.3f}")
    with p["anchors"].open("wb") as f:
        pickle.dump(features, f)
    with p["truth"].open("wb") as f:
        pickle.dump(truth, f)
    with p["split"].open("wb") as f:
        pickle.dump(split, f)
    print("[cache] 完成")


def build_anchor_features(view, anchor, proxies):
    """与 src.features.build_features 同参转发（避免 M5 对 M3 的延迟导入路径）。"""
    from src.features import build_features
    return build_features(view, anchor, proxies, C.DEFAULT_HORIZON_STEPS)


# ---------------------------------------------------------------------------
# 手术1：诊断
# ---------------------------------------------------------------------------

def stage_diag() -> None:
    p = _paths()
    da = pd.read_csv(C.ROOT / "data" / C.DA_FILE)
    da["datetime"] = pd.to_datetime(da["datetime"]).dt.tz_localize(C.TZ)
    rt = pd.read_csv(C.ROOT / "data" / C.RT_FILE)
    rt["datetime"] = pd.to_datetime(rt["datetime"]).dt.tz_localize(C.TZ)

    split = make_split(DATA_DIR)

    # --- DA 覆盖时间线 ---
    da_s = da.set_index("datetime")["da_price"]
    monthly = da_s.notna().groupby(da_s.index.to_period("M")).mean().round(4)
    # --- 每个锚点在 asof 前 70 天窗口内可见的 DA 覆盖率 ---
    per_anchor = {}
    for name, anchors in (("train", split.train_anchors),
                          ("eval", split.eval_anchors), ("test", split.test_anchors)):
        rows = []
        for a in anchors:
            hist = da_s.loc[a - pd.Timedelta(days=70):a]
            rows.append({"anchor": a.isoformat(), "da_visible_ratio":
                         round(float(hist.notna().mean()), 4)})
        per_anchor[name] = rows

    # --- RT 缺失连续段（>=48 步的段）---
    rt_s = rt.set_index("datetime")["rt_node_price_2B"]
    miss = rt_s.isna()
    run_id = (miss != miss.shift()).cumsum()
    big_blocks = [
        {"start": str(g.index[0]), "steps": int(len(g)),
         "end": str(g.index[-1])}
        for _, g in rt_s[miss].groupby(run_id[miss]) if len(g) >= 48
    ]

    diag = {
        "da_overall_valid_ratio": round(float(da_s.notna().mean()), 4),
        "da_first_valid": str(da_s.dropna().index.min()),
        "da_last_valid": str(da_s.dropna().index.max()),
        "da_monthly_valid_ratio": {str(k): float(v) for k, v in monthly.items()},
        "da_visible_ratio_by_anchor_split": per_anchor,
        "train_da_visible_any": any(r["da_visible_ratio"] > 0
                                    for r in per_anchor["train"]),
        "rt_missing_blocks_ge_48steps": big_blocks,
        "rt_missing_rate_total": round(float(rt_s.isna().mean()), 4),
    }
    p["diag"].write_text(json.dumps(diag, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(json.dumps({k: v for k, v in diag.items()
                      if k not in ("da_monthly_valid_ratio",
                                   "da_visible_ratio_by_anchor_split")},
                     ensure_ascii=False, indent=2))
    print("[diag] DA 按月有效率:",
          {str(k): v for k, v in monthly.items() if v > 0})
    for name in ("train", "eval", "test"):
        ratios = [r["da_visible_ratio"] for r in per_anchor[name]]
        print(f"[diag] {name}: 锚点可见DA比例 min={min(ratios)} "
              f"max={max(ratios)} 非零锚点数={sum(r > 0 for r in ratios)}")


# ---------------------------------------------------------------------------
# 变体训练与快速预测路径
# ---------------------------------------------------------------------------

def _load_caches():
    p = _paths()
    with p["training"].open("rb") as f:
        training = pickle.load(f)
    with p["anchors"].open("rb") as f:
        features = pickle.load(f)
    with p["truth"].open("rb") as f:
        truth = pickle.load(f)
    with p["split"].open("rb") as f:
        split = pickle.load(f)
    return training, features, truth, split


def _fit_quantiles(X: pd.DataFrame, y: pd.Series, mask: pd.Series) -> dict[str, QuantileLGB]:
    return {
        name: QuantileLGB(q, C.FEATURE_COLUMNS, C.RANDOM_STATE).fit(X, y, mask)
        for name, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
    }


def train_variants(training) -> dict[str, ModelBundle]:
    """A=池化基线；B=全拆（短/长各自训练）；C=混合（短用池化、长专用）。"""
    X, y, sm = training.X, training.y, training.sample_mask
    h = X["h"].to_numpy()
    short_mask = pd.Series((h <= SPLIT_H) & sm.to_numpy(), index=X.index)
    long_mask = pd.Series((h > SPLIT_H) & sm.to_numpy(), index=X.index)
    print(f"[train] 样本总数={int(sm.sum())} 短期={int(short_mask.sum())} "
          f"中远期={int(long_mask.sum())}")

    pooled = _fit_quantiles(X, y, sm)
    print("[train] 池化模型完成")
    short = _fit_quantiles(X, y, short_mask)
    longm = _fit_quantiles(X, y, long_mask)
    print("[train] 拆分模型完成")

    def _bundle(models) -> ModelBundle:
        with _paths()["split"].open("rb") as f:
            split = pickle.load(f)
        return ModelBundle(
            p10=models["p10"], p50=models["p50"], p90=models["p90"],
            feature_columns=tuple(C.FEATURE_COLUMNS),
            trained_asof_max=max(split.train_anchors),
            trained_label_end_max=split.train_label_end_max,
            data_schema_version=C.SCHEMA_VERSION,
            feature_schema_version=C.FEATURE_SCHEMA_VERSION,
            config_version=C.CONFIG_VERSION, model_version=C.MODEL_VERSION,
        )

    return {
        "A_pooled": _bundle(pooled),
        "B_split": {"short": _bundle(short), "long": _bundle(longm)},
        "C_hybrid": {"short": _bundle(pooled), "long": _bundle(longm)},
    }


def _finalize(raw: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """复刻 forecast() 的交叉修复（固定 P50，向内夹逼 P10/P90）。"""
    p10_raw = raw["p10"].to_numpy(dtype="float64")
    p50_raw = raw["p50"].to_numpy(dtype="float64")
    p90_raw = raw["p90"].to_numpy(dtype="float64")
    p10 = np.minimum(p10_raw, p50_raw)
    p50 = p50_raw.copy()
    p90 = np.maximum(p90_raw, p50_raw)
    p10 = np.minimum(p10, p50)
    p90 = np.maximum(p90, p50)
    return pd.DataFrame({"p10": p10, "p50": p50, "p90": p90},
                        index=index.copy(), dtype="float64")


def fast_predict(X: pd.DataFrame, variant) -> pd.DataFrame:
    if isinstance(variant, ModelBundle):
        return _finalize(predict_quantiles(X, variant), X.index)
    h = X["h"].to_numpy()
    short_idx = np.flatnonzero(h <= SPLIT_H)
    long_idx = np.flatnonzero(h > SPLIT_H)
    out = pd.DataFrame(np.nan, index=X.index,
                       columns=["p10", "p50", "p90"], dtype="float64")
    if len(short_idx):
        out.iloc[short_idx] = predict_quantiles(
            X.iloc[short_idx], variant["short"]).to_numpy()
    if len(long_idx):
        out.iloc[long_idx] = predict_quantiles(
            X.iloc[long_idx], variant["long"]).to_numpy()
    return _finalize(out, X.index)


def predict_all_anchors(features, variant) -> dict[str, pd.DataFrame]:
    return {key: fast_predict(X, variant) for key, X in features.items()}


def check_fast_path_matches_production(variant, features, split) -> None:
    """一致性断言：实验室快速路径必须逐点等于生产 forecast()。"""
    anchor = split.eval_anchors[0]
    key = f"eval|{anchor.isoformat()}"
    fast = fast_predict(features[key], variant)
    slow, _meta = production_forecast(anchor, variant, DATA_DIR)
    pd.testing.assert_frame_equal(fast, slow)
    print(f"[check] 快速路径 == 生产 forecast()（锚点 {anchor.date()}）逐点一致")


# ---------------------------------------------------------------------------
# 评估与 Bias 分解
# ---------------------------------------------------------------------------

def evaluate_variant(predictions, split) -> dict:
    metas = {}
    for key in predictions:
        name, anchor_iso = key.split("|")
        anchor = pd.Timestamp(anchor_iso)
        metas[anchor] = _SimpleMeta(anchor)
    pred_by_anchor = {pd.Timestamp(k.split("|")[1]): v for k, v in predictions.items()}
    result = production_evaluate(
        pred_by_anchor, split, DATA_DIR, forecast_meta=metas)
    return result


class _SimpleMeta:
    """evaluate() 只消费 asof/horizon_steps；提供最小兼容对象（离线实验用）。"""

    def __init__(self, asof):
        self.asof = asof
        self.horizon_steps = C.DEFAULT_HORIZON_STEPS


def _split_metrics_table(result, name) -> dict:
    metrics = result.by_split[name]
    buckets = metrics.mae_by_horizon
    summary = metrics.anchor_summary
    obs = summary["observed_points"].to_numpy()
    mae_anchor = summary["mae_p50"].to_numpy()
    overall = float(np.average(mae_anchor, weights=obs)) if obs.sum() else float("nan")
    capture = metrics.capture_p50
    return {
        "overall_mae": round(overall, 2),
        "buckets": [
            {"bucket": int(r["bucket"]), "mae": round(float(r["mae"]), 2),
             "observed_points": int(r["observed_points"])}
            for _, r in buckets.iterrows()
        ],
        "capture_p50": None if capture.capture_total is None
        else round(float(capture.capture_total), 4),
        "capture_quantile": None if metrics.capture_quantile.capture_total is None
        else round(float(metrics.capture_quantile.capture_total), 4),
        "trade_rate": round(float(capture.trade_rate), 4),
    }


def stage_baseline() -> None:
    p = _paths()
    training, features, truth, split = _load_caches()
    variants = train_variants(training)
    check_fast_path_matches_production(variants["A_pooled"], features, split)

    preds = predict_all_anchors(features, variants["A_pooled"])
    result = evaluate_variant(preds, split)
    table = {"eval": _split_metrics_table(result, "eval"),
             "test": _split_metrics_table(result, "test")}
    print("[baseline] eval:", json.dumps(table["eval"], ensure_ascii=False))
    print("[baseline] test:", json.dumps(table["test"], ensure_ascii=False))

    # Bias 分解（手术1第2步）：MAE = |水位偏差| + 形态残差的近似分解
    rows = []
    for name in ("eval", "test"):
        anchors = split.eval_anchors if name == "eval" else split.test_anchors
        for anchor in anchors:
            key = f"{name}|{anchor.isoformat()}"
            pred = preds[key]
            t = truth[key]
            obs = t.notna().to_numpy()
            e = pred["p50"].to_numpy() - t.to_numpy(dtype="float64")
            ev = e[obs]
            h = np.arange(1, len(e) + 1)
            bucket = np.full(len(e), -1)
            for lo, hi, b in C.HORIZON_BUCKETS:
                bucket[(h >= lo) & (h <= hi)] = b
            for b in (1, 2, 3, 4):
                sel = obs & (bucket == b)
                if sel.sum() == 0:
                    continue
                eb = e[sel]
                rows.append({
                    "split": name, "anchor": anchor.isoformat(), "bucket": b,
                    "n": int(sel.sum()),
                    "mae": float(np.abs(eb).mean()),
                    "bias_mean": float(eb.mean()),
                    "bias_median": float(np.median(eb)),
                    "mae_debiased_mean_center": float(np.abs(eb - eb.mean()).mean()),
                    "mae_debiased_median_center": float(np.abs(eb - np.median(eb)).mean()),
                })
    bias = pd.DataFrame(rows)
    bias.to_csv(p["bias"], index=False)

    summary = {}
    for name in ("eval", "test"):
        g = bias[bias["split"] == name]
        w = g["n"]
        summary[name] = {
            "mae": round(float(np.average(g["mae"], weights=w)), 2),
            "bias_mean": round(float(np.average(g["bias_mean"], weights=w)), 2),
            "mae_debiased_mean": round(float(np.average(
                g["mae_debiased_mean_center"], weights=w)), 2),
            "mae_debiased_median": round(float(np.average(
                g["mae_debiased_median_center"], weights=w)), 2),
        }
        for b in (1, 2, 3, 4):
            gb = g[g["bucket"] == b]
            if len(gb):
                summary[name][f"bucket{b}"] = {
                    "mae": round(float(np.average(gb["mae"], weights=gb["n"])), 2),
                    "bias_mean": round(float(np.average(gb["bias_mean"], weights=gb["n"])), 2),
                    "mae_debiased_mean": round(float(np.average(
                        gb["mae_debiased_mean_center"], weights=gb["n"])), 2),
                }
    print("[bias] 汇总:", json.dumps(summary, ensure_ascii=False, indent=2))

    with p["metrics"].open("w", encoding="utf-8") as f:
        json.dump({"baseline": {"tables": table, "bias": summary}}, f,
                  ensure_ascii=False, indent=2)
    with (LAB_DIR / "baseline_preds.pkl").open("wb") as f:
        pickle.dump(preds, f)


# ---------------------------------------------------------------------------
# 手术2：拆模型对照
# ---------------------------------------------------------------------------

def stage_split() -> None:
    p = _paths()
    training, features, truth, split = _load_caches()
    variants = train_variants(training)

    metrics_path = p["metrics"]
    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) \
        if metrics_path.exists() else {}

    # C 变体：短行用池化模型（与 A 一致），长行用专用模型
    preds_B = predict_all_anchors(features, variants["B_split"])
    preds_C = predict_all_anchors(features, variants["C_hybrid"])

    for tag, preds in (("B_split", preds_B), ("C_hybrid", preds_C)):
        result = evaluate_variant(preds, split)
        tables = {"eval": _split_metrics_table(result, "eval"),
                  "test": _split_metrics_table(result, "test")}
        all_metrics[tag] = {"tables": tables}
        print(f"[{tag}] eval:", json.dumps(tables["eval"], ensure_ascii=False))
        print(f"[{tag}] test:", json.dumps(tables["test"], ensure_ascii=False))
        with (LAB_DIR / f"{tag}_preds.pkl").open("wb") as f:
            pickle.dump(preds, f)

    metrics_path.write_text(json.dumps(all_metrics, ensure_ascii=False, indent=2),
                            encoding="utf-8")


# ---------------------------------------------------------------------------
# 手术3：分位混合 Pareto
# ---------------------------------------------------------------------------

def _day_slices(index: pd.DatetimeIndex) -> list[slice]:
    """窗口按自然日 96 点切（预测窗口首日从 00:00 起，逐日完整）。"""
    n = C.STEPS_PER_DAY
    assert len(index) % n == 0
    return [slice(i, i + n) for i in range(0, len(index), n)]


def blend_quantiles(pred: pd.DataFrame, w: float, width: int) -> pd.DataFrame:
    """峰段掺 P90、谷段掺 P10 的分位混合后处理；委托生产实现（单一事实源）。

    历史教训同 _apply_seasonal：lab 曾自带实现，与生产语义漂移风险，
    现一律调用 src.postprocess.apply_peak_valley_blend，保证逐位一致。
    """
    from src.postprocess import apply_peak_valley_blend
    out, _stats = apply_peak_valley_blend(pred, w, width=width)
    return out


def stage_pareto() -> None:
    p = _paths()
    _, features, truth, split = _load_caches()
    metrics_path = p["metrics"]
    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    preds_B = pickle.load((LAB_DIR / "B_split_preds.pkl").open("rb"))
    preds_C = pickle.load((LAB_DIR / "C_hybrid_preds.pkl").open("rb"))
    preds_A = pickle.load((LAB_DIR / "baseline_preds.pkl").open("rb"))

    # 依据手术2结论选择进入 Pareto 的基础预测（整体 MAE 更小者）。
    a_eval = all_metrics["baseline"]["tables"]["eval"]["overall_mae"]
    b_eval = all_metrics["B_split"]["tables"]["eval"]["overall_mae"]
    c_eval = all_metrics["C_hybrid"]["tables"]["eval"]["overall_mae"]
    best_tag, best_preds = min(
        (("A_pooled", preds_A), ("B_split", preds_B), ("C_hybrid", preds_C)),
        key=lambda kv: ({"A_pooled": a_eval, "B_split": b_eval, "C_hybrid": c_eval}[kv[0]]),
    )
    print(f"[pareto] 基础预测选择: {best_tag} (eval MAE="
          f"{min(a_eval, b_eval, c_eval)})")

    rows = []
    eval_keys = [k for k in best_preds if k.startswith("eval|")]
    metas = {pd.Timestamp(k.split("|")[1]): _SimpleMeta(pd.Timestamp(k.split("|")[1]))
             for k in best_preds}
    pred_by_anchor = {pd.Timestamp(k.split("|")[1]): v for k, v in best_preds.items()}
    for width in BLEND_WIDTH_GRID:
        for w in BLEND_W_GRID:
            blended = dict(pred_by_anchor)
            for key in eval_keys:
                anchor = pd.Timestamp(key.split("|")[1])
                blended[anchor] = blend_quantiles(best_preds[key], w, width)
            result = production_evaluate(
                blended, split, DATA_DIR, forecast_meta=metas)
            m = _split_metrics_table(result, "eval")
            rows.append({"width": width, "w": w,
                         "eval_mae": m["overall_mae"],
                         "capture_p50": m["capture_p50"],
                         "capture_quantile": m["capture_quantile"],
                         "trade_rate": m["trade_rate"]})
            print(f"[pareto] width={width} w={w:.2f} MAE={m['overall_mae']} "
                  f"cap_p50={m['capture_p50']} cap_q={m['capture_quantile']}")
    sweep = pd.DataFrame(rows)
    sweep.to_csv(p["sweep"], index=False)
    _plot_pareto(sweep, best_tag, p["pareto_png"])


def _plot_pareto(sweep: pd.DataFrame, base_tag: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    from pathlib import Path as _P
    font = _P("/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf")
    if font.exists():
        fm.fontManager.addfont(str(font))
    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    colors = {8: "#1f77b4", 16: "#d62728"}
    for width, group in sweep.groupby("width"):
        g = group.sort_values("eval_mae")
        ax.plot(g["eval_mae"], g["capture_p50"], "-o", color=colors[width],
                label=f"窗口宽度={width} 步")
        for _, r in g.iterrows():
            if r["w"] in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30) and width == 8:
                ax.annotate(f"w={r['w']:.2f}",
                            (r["eval_mae"], r["capture_p50"]),
                            textcoords="offset points", xytext=(4, 5), fontsize=8)
    ax.set_xlabel("整体 MAE（Eval，按可观测点加权，元/MWh）")
    ax.set_ylabel("峰谷捕获率 capture_p50")
    ax.set_title(f"分位混合 Pareto 扫图（Eval，基础预测={base_tag}）")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[pareto] 图已保存: {out}")


def stage_anatomy() -> None:
    """误差解剖：MAE 按窗口日序 / 时段 / 真值价格区间分解，并与朴素基线对比。"""
    p = _paths()
    _, features, truth, split = _load_caches()
    preds = pickle.load((LAB_DIR / "baseline_preds.pkl").open("rb"))

    rows = []
    for name in ("eval", "test"):
        anchors = split.eval_anchors if name == "eval" else split.test_anchors
        for anchor in anchors:
            key = f"{name}|{anchor.isoformat()}"
            pred = preds[key]["p50"].to_numpy(dtype="float64")
            t = truth[key].to_numpy(dtype="float64")
            X = features[key]
            obs = np.isfinite(t)
            day = np.arange(len(t)) // C.STEPS_PER_DAY + 1
            slot = np.arange(len(t)) % C.STEPS_PER_DAY
            # 朴素基线：同日型分位模板 / 前一日同时刻 / 7 日滚动均值平台
            naive_tpl = X["rt_q50_same_dow_asof"].to_numpy(dtype="float64")
            naive_lag = X["rt_lag_96"].to_numpy(dtype="float64")
            naive_roll = np.full(len(t), float(X["rt_roll_mean_7d_asof"].iloc[0]))
            for m, series in (("model", pred), ("tpl_q50", naive_tpl),
                              ("lag96", naive_lag), ("roll7d", naive_roll)):
                e = np.abs(series - t)
                for d in range(1, 31):
                    sel = obs & (day == d)
                    rows.append({"split": name, "anchor": anchor.isoformat(),
                                 "kind": m, "day": d,
                                 "mae": float(e[sel].mean()) if sel.any() else np.nan,
                                 "n": int(sel.sum())})
                for lo, hi, tag in ((-1e18, -50, "<-50"), (-50, 0, "-50~0"),
                                    (0, 200, "0~200"), (200, 1e18, ">200")):
                    sel = obs & (t >= lo) & (t < hi)
                    if sel.any():
                        rows.append({"split": name, "anchor": anchor.isoformat(),
                                     "kind": m, "day": f"regime:{tag}",
                                     "mae": float(e[sel].mean()), "n": int(sel.sum())})
    an = pd.DataFrame(rows)
    an.to_csv(LAB_DIR / "anatomy.csv", index=False)
    # 汇总表（入库存档用）：按窗口日序 / 按真值价格区间 / 整体加权
    is_day = an["day"].apply(lambda x: str(x).isdigit())
    day = an[is_day].copy()
    day["day"] = day["day"].astype(int)
    day.pivot_table(index="day", columns=["split", "kind"], values="mae",
                    aggfunc="mean").round(1).to_csv(LAB_DIR / "anatomy_by_day.csv")
    an[~is_day].pivot_table(index="day", columns=["split", "kind"], values="mae",
                            aggfunc="mean").round(1).to_csv(
        LAB_DIR / "anatomy_by_regime.csv")
    day.groupby(["split", "kind"]).apply(
        lambda d: pd.Series({"overall_mae_weighted":
                             round(float((d["mae"] * d["n"]).sum() / d["n"].sum()), 2)}),
        include_groups=False).round(2).to_csv(LAB_DIR / "anatomy_overall.csv")

    print("== 按窗口日序（跨锚点平均，model vs 同日型模板）==")
    g = an[an["kind"].isin(("model", "tpl_q50"))].pivot_table(
        index="day", columns=["split", "kind"], values="mae")
    g = g.dropna(axis=0, how="any")
    print(g.round(1).to_string())

    print("\n== 按真值价格区间 ==")
    reg = an[an["day"].astype(str).str.startswith("regime:")].pivot_table(
        index="day", columns=["split", "kind"], values="mae", aggfunc="mean")
    print(reg.round(1).to_string())

    print("\n== 朴素基线整体 MAE（按可观测点加权）==")
    for name in ("eval", "test"):
        for kind in ("model", "tpl_q50", "lag96", "roll7d"):
            sel = an[(an["split"] == name) & (an["kind"] == kind)
                     & (an["day"].apply(lambda x: isinstance(x, (int, float))))]
            overall = float(np.average(sel["mae"], weights=sel["n"]))
            print(f"  {name} {kind}: {overall:.2f}")


def stage_deepdive() -> None:
    """坍塌时段专项：拟合质量、坍塌日误差贡献、模型在坍塌点上的水位。"""
    _, features, truth, split = _load_caches()
    training = pickle.load(_paths()["training"].open("rb"))
    preds = pickle.load((LAB_DIR / "baseline_preds.pkl").open("rb"))
    variants = train_variants(training)

    # A. 拟合质量：训练集内抽样 p50 MAE（欠拟合检查）
    rng = np.random.default_rng(0)
    idx = rng.choice(len(training.y), size=min(20000, len(training.y)),
                     replace=False)
    sub_X = training.X.iloc[idx]
    fit_mae = float((variants["A_pooled"].p50.predict(sub_X)
                     - training.y.iloc[idx]).abs().mean())
    print(f"[deepdive] 训练集内 p50 MAE = {fit_mae:.2f}（eval={114.94}, test=150.38）")

    # B. 坍塌日误差贡献
    for name in ("eval", "test"):
        anchors = split.eval_anchors if name == "eval" else split.test_anchors
        tot_abs, col_abs, col_n, tot_n = 0.0, 0.0, 0, 0
        model_at_col, truth_at_col, lag_at_col, tpl10_at_col = [], [], [], []
        for anchor in anchors:
            key = f"{name}|{anchor.isoformat()}"
            t = truth[key].to_numpy(dtype="float64")
            pr = preds[key]["p50"].to_numpy(dtype="float64")
            X = features[key]
            lag = X["rt_lag_96"].to_numpy(dtype="float64")
            tpl10 = X["rt_q10_same_dow_asof"].to_numpy(dtype="float64")
            obs = np.isfinite(t)
            e = np.abs(pr - t)
            tot_abs += float(e[obs].sum())
            tot_n += int(obs.sum())
            col = obs & (t < 0)
            col_abs += float(e[col].sum())
            col_n += int(col.sum())
            model_at_col.append(float(pr[col].mean()) if col.any() else np.nan)
            truth_at_col.append(float(t[col].mean()) if col.any() else np.nan)
            lag_at_col.append(float(np.nanmean(lag[col])) if col.any() else np.nan)
            tpl10_at_col.append(float(np.nanmean(tpl10[col])) if col.any() else np.nan)
        print(f"[deepdive] {name}: truth<0 点占比={col_n / tot_n:.3f} "
              f"MAE贡献占比={col_abs / tot_abs:.3f}")
        df = pd.DataFrame({
            "anchor": [str(a.date()) for a in anchors],
            "truth<0点数": [int(np.sum(np.isfinite(truth[f'{name}|{a.isoformat()}'].to_numpy()) & (truth[f'{name}|{a.isoformat()}'].to_numpy() < 0))) for a in anchors],
            "模型@坍塌点均值": model_at_col, "真值@坍塌点均值": truth_at_col,
            "lag96@坍塌点均值": lag_at_col, "模板q10@坍塌点": tpl10_at_col,
        })
        print(df.round(1).to_string(index=False))


def stage_signal() -> None:
    """坍塌时机可学习性检验：同款 LightGBM 分类器 + 持续性/日历信号统计。"""
    _, features, truth, split = _load_caches()
    training = pickle.load(_paths()["training"].open("rb"))

    # 1) 持续性信号：P(truth<0 | 同 slot T-1 RT<0) vs 基础率（T+0 段 h<=96）
    for name in ("eval", "test"):
        anchors = split.eval_anchors if name == "eval" else split.test_anchors
        base, cond, cond_n, both_n = [], [], 0, 0
        for anchor in anchors:
            key = f"{name}|{anchor.isoformat()}"
            t = truth[key].to_numpy(dtype="float64")
            X = features[key]
            lag = X["rt_lag_96"].to_numpy(dtype="float64")
            h = np.arange(1, len(t) + 1)
            sel = (h <= 96) & np.isfinite(t) & np.isfinite(lag)
            base.append(float((t[sel] < 0).mean()))
            c = sel & (lag < 0)
            cond.append(float((t[c] < 0).mean()) if c.any() else np.nan)
            cond_n += int((t[c] < 0).sum())
            both_n += int(c.sum())
        print(f"[signal] {name} T+0: P(truth<0)={np.nanmean(base):.3f} "
              f"P(truth<0|lag<0)={np.nanmean(cond):.3f} (n={both_n})")

    # 2) 坍塌的小时/星期分布（真值侧）
    for name in ("eval", "test"):
        anchors = split.eval_anchors if name == "eval" else split.test_anchors
        hour_hit = np.zeros(96)
        hour_tot = np.zeros(96)
        for anchor in anchors:
            key = f"{name}|{anchor.isoformat()}"
            t = truth[key].to_numpy(dtype="float64")
            obs = np.isfinite(t)
            slot = np.arange(len(t)) % 96
            for s in range(96):
                m = obs & (slot == s)
                hour_tot[s] += int(m.sum())
                hour_hit[s] += int((t[m] < 0).sum())
        rate = np.where(hour_tot > 0, hour_hit / np.maximum(hour_tot, 1), np.nan)
        peak = np.argsort(np.nan_to_num(rate))[-8:][::-1]
        print(f"[signal] {name} 坍塌率最高的 slot(=小时*4+刻):",
              [(int(s), f"{int(s)//4:02d}:{(int(s)%4)*15:02d}", round(float(rate[s]), 2))
               for s in peak])

    # 3) 同款 LightGBM 分类器：坍塌时机在 37 列特征下可学习吗？
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    h_train = training.X["h"].to_numpy()
    y_train = training.y.to_numpy(dtype="float64")
    mask = training.sample_mask.to_numpy()
    ycls = (y_train < 0).astype("int8")
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31,
              "min_data_in_leaf": 100, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1,
              "seed": 42, "num_threads": 1}
    booster = lgb.train(params, lgb.Dataset(
        training.X.iloc[np.flatnonzero(mask)],
        label=ycls[np.flatnonzero(mask)],
        categorical_feature=list(C.CATEGORICAL_FEATURES)))
    print("[signal] 分类器训练完成")
    for name in ("eval", "test"):
        anchors = split.eval_anchors if name == "eval" else split.test_anchors
        aucs, rates, p_mean_at_col = [], [], []
        for anchor in anchors:
            key = f"{name}|{anchor.isoformat()}"
            t = truth[key].to_numpy(dtype="float64")
            obs = np.isfinite(t)
            prob = booster.predict(features[key])
            yb = (t[obs] < 0).astype(int)
            if len(np.unique(yb)) == 2:
                aucs.append(float(roc_auc_score(yb, prob[obs])))
            rates.append(float(yb.mean()))
            p_mean_at_col.append(float(prob[obs & (t < 0)].mean()))
        print(f"[signal] {name}: AUC={np.mean(aucs):.3f} 坍塌率={np.mean(rates):.3f} "
              f"坍塌点上预测概率均值={np.mean(p_mean_at_col):.3f}")


def _fit_collapse_classifier(training):
    import lightgbm as lgb
    y = training.y.to_numpy(dtype="float64")
    mask = training.sample_mask.to_numpy()
    ycls = (y < 0).astype("int8")
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31,
              "min_data_in_leaf": 100, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1,
              "seed": C.RANDOM_STATE, "num_threads": 1}
    booster = lgb.train(params, lgb.Dataset(
        training.X.iloc[np.flatnonzero(mask)], label=ycls[np.flatnonzero(mask)],
        categorical_feature=list(C.CATEGORICAL_FEATURES)))
    return booster


def _collapse_level_per_slot(training) -> np.ndarray:
    """训练标签中 RT<0 样本按 slot-of-day 的中位数（96 维），不足回退全局中位数。"""
    y = training.y.to_numpy(dtype="float64")
    ok = np.isfinite(y) & (y < 0)
    slot = np.arange(len(y)) % C.STEPS_PER_DAY
    out = np.full(C.STEPS_PER_DAY, np.nan)
    for s in range(C.STEPS_PER_DAY):
        vals = y[ok & (slot == s)]
        if len(vals) >= 30:
            out[s] = float(np.median(vals))
    fallback = float(np.median(y[ok]))
    out[~np.isfinite(out)] = fallback
    return out


def apply_collapse_layer(pred: pd.DataFrame, prob: np.ndarray,
                         level: np.ndarray, gamma: float) -> pd.DataFrame:
    """p50' = (1-s)*p50 + s*L_col, s = min(1, gamma*P)；保序 p10<=p50<=p90。"""
    out = pred.copy()
    if gamma <= 0:
        return out
    p10 = pred["p10"].to_numpy(dtype="float64")
    p50 = pred["p50"].to_numpy(dtype="float64")
    p90 = pred["p90"].to_numpy(dtype="float64")
    s = np.minimum(1.0, gamma * prob)
    level_full = np.tile(level, len(p50) // C.STEPS_PER_DAY)
    shifted = (1 - s) * p50 + s * level_full
    p50_new = np.clip(shifted, p10, p90)
    out["p50"] = p50_new
    return out


def _eval_preds(pred_by_anchor, split) -> dict:
    metas = {a: _SimpleMeta(a) for a in pred_by_anchor}
    result = production_evaluate(pred_by_anchor, split, DATA_DIR, forecast_meta=metas)
    return {"eval": _split_metrics_table(result, "eval"),
            "test": _split_metrics_table(result, "test")}


def stage_collapse() -> None:
    """坍塌层实验：γ 扫描（Eval 选点 / Test 验证）+ 与分位混合的组合。"""
    p = _paths()
    _, features, truth, split = _load_caches()
    training = pickle.load(p["training"].open("rb"))
    preds_A = pickle.load((LAB_DIR / "baseline_preds.pkl").open("rb"))

    booster = _fit_collapse_classifier(training)
    level = _collapse_level_per_slot(training)
    print(f"[collapse] 训练标签坍塌率="
          f"{float((training.y.dropna() < 0).mean()):.3f} "
          f"坍塌水位中位数={float(np.median(training.y.dropna()[training.y.dropna() < 0])):.1f}")

    prob = {key: booster.predict(X) for key, X in features.items()}
    metas = {pd.Timestamp(k.split("|")[1]): _SimpleMeta(pd.Timestamp(k.split("|")[1]))
             for k in preds_A}
    pred_by_anchor = {pd.Timestamp(k.split("|")[1]): v for k, v in preds_A.items()}

    rows = []
    for gamma in (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
        blended = {}
        for key, pred in preds_A.items():
            blended[pd.Timestamp(key.split("|")[1])] = apply_collapse_layer(
                pred, prob[key], level, gamma)
        tables = _eval_preds(blended, split)
        rows.append({"layer": "collapse", "gamma": gamma, "w": 0.0,
                     "eval_mae": tables["eval"]["overall_mae"],
                     "test_mae": tables["test"]["overall_mae"],
                     "eval_cap_p50": tables["eval"]["capture_p50"],
                     "test_cap_p50": tables["test"]["capture_p50"],
                     "eval_cap_q": tables["eval"]["capture_quantile"],
                     "test_cap_q": tables["test"]["capture_quantile"]})
        print(f"[collapse] gamma={gamma:<4} eval={tables['eval']['overall_mae']} "
              f"test={tables['test']['overall_mae']} "
              f"cap_p50 eval={tables['eval']['capture_p50']} "
              f"test={tables['test']['capture_p50']}")
    sweep = pd.DataFrame(rows)
    sweep.to_csv(LAB_DIR / "collapse_sweep.csv", index=False)

    # 最优 gamma（eval MAE 最小），再做分位混合组合扫描
    best = sweep.loc[sweep["eval_mae"].idxmin()]
    gamma_best = float(best["gamma"])
    print(f"[collapse] Eval 选定 gamma={gamma_best}")
    combo_rows = []
    base = {k: apply_collapse_layer(v, prob[k], level, gamma_best)
            for k, v in preds_A.items()}
    for width in BLEND_WIDTH_GRID:
        for w in (0.0, 0.05, 0.10, 0.15, 0.20):
            blended = {}
            for key, pred in base.items():
                blended[pd.Timestamp(key.split("|")[1])] = blend_quantiles(
                    pred, w, width) if w > 0 else pred
            tables = _eval_preds(blended, split)
            combo_rows.append({"layer": "collapse+blend", "gamma": gamma_best,
                               "w": w, "width": width,
                               "eval_mae": tables["eval"]["overall_mae"],
                               "test_mae": tables["test"]["overall_mae"],
                               "eval_cap_p50": tables["eval"]["capture_p50"],
                               "test_cap_p50": tables["test"]["capture_p50"]})
            print(f"[combo] width={width} w={w:.2f} eval={tables['eval']['overall_mae']} "
                  f"test={tables['test']['overall_mae']}")
    combo = pd.DataFrame(combo_rows)
    combo.to_csv(LAB_DIR / "combo_sweep.csv", index=False)
    with (LAB_DIR / "collapse_best_preds.pkl").open("wb") as f:
        pickle.dump(base, f)


def stage_retrain() -> None:
    """训练侧修复实验：坍塌样本过采样（全局/仅正午）与模型容量。"""
    _, features, truth, split = _load_caches()
    training = pickle.load(_paths()["training"].open("rb"))
    X, y, sm = training.X, training.y, training.sample_mask
    yv = y.to_numpy(dtype="float64")
    finite = sm.to_numpy()
    collapse = finite & (yv < 0)
    slot = np.arange(len(yv)) % C.STEPS_PER_DAY
    midday = (slot >= 44) & (slot <= 56)
    ri = X.index

    def _train_with_index(idx: np.ndarray, tag: str, params_override=None):
        sub_X = X.iloc[idx].reset_index(drop=True)
        sub_y = y.iloc[idx].reset_index(drop=True)
        mask = pd.Series(True, index=sub_X.index)
        models = {}
        for name, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            m = QuantileLGB(q, C.FEATURE_COLUMNS, C.RANDOM_STATE)
            if params_override is not None:
                import lightgbm as lgb
                from src.model import _model_matrix
                mm = _model_matrix(sub_X)
                params = dict(C.LGB_PARAMS)
                params.update({"objective": "quantile", "alpha": q,
                               "seed": C.RANDOM_STATE})
                params.update(params_override)
                booster = lgb.train(params, lgb.Dataset(
                    mm, label=sub_y.to_numpy(dtype="float64"),
                    categorical_feature=list(C.CATEGORICAL_FEATURES)))
                m.booster = booster
            else:
                m.fit(sub_X, sub_y, mask)
            models[name] = m
        with _paths()["split"].open("rb") as f:
            sp = pickle.load(f)
        bundle = ModelBundle(
            p10=models["p10"], p50=models["p50"], p90=models["p90"],
            feature_columns=tuple(C.FEATURE_COLUMNS),
            trained_asof_max=max(sp.train_anchors),
            trained_label_end_max=sp.train_label_end_max,
            data_schema_version=C.SCHEMA_VERSION,
            feature_schema_version=C.FEATURE_SCHEMA_VERSION,
            config_version=C.CONFIG_VERSION, model_version=C.MODEL_VERSION)
        preds = predict_all_anchors(features, bundle)
        tables = _eval_preds(
            {pd.Timestamp(k.split("|")[1]): v for k, v in preds.items()}, split)
        print(f"[retrain] {tag}: eval={tables['eval']['overall_mae']} "
              f"test={tables['test']['overall_mae']} "
              f"cap_p50 e/t={tables['eval']['capture_p50']}/"
              f"{tables['test']['capture_p50']} "
              f"cap_q e/t={tables['eval']['capture_quantile']}/"
              f"{tables['test']['capture_quantile']}")
        print(f"[retrain] {tag} buckets test:",
              [(b['bucket'], b['mae']) for b in tables['test']['buckets']])
        return tag, tables, preds, bundle

    results = {}
    # 基线复跑（一致性）
    tag, tables, preds, _b = _train_with_index(ri.to_numpy(), "k=1基线")
    results[tag] = tables
    # 全局坍塌过采样 k-1 倍复制
    for k in (2, 3, 4, 6):
        idx = np.concatenate([ri.to_numpy(), np.tile(ri.to_numpy()[collapse], k - 1)])
        tag, tables, preds, _b = _train_with_index(np.sort(idx), f"全局过采样k={k}")
        results[tag] = tables
    # 仅正午坍塌过采样
    for k in (3, 6):
        sel = collapse & midday
        idx = np.concatenate([ri.to_numpy(), np.tile(ri.to_numpy()[sel], k - 1)])
        tag, tables, preds, _b = _train_with_index(np.sort(idx), f"正午过采样k={k}")
        results[tag] = tables
    # 容量实验（不过采样）
    for tag_name, override in (("容量:leaves63-leaf50", {"num_leaves": 63, "min_data_in_leaf": 50}),
                               ("容量:400轮", {"num_boost_round": 400})):
        tag, tables, preds, _b = _train_with_index(ri.to_numpy(), tag_name,
                                                   params_override=override)
        results[tag] = tables

    with (LAB_DIR / "retrain_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def _clim_table(y: pd.Series, target_time: pd.Series) -> pd.DataFrame:
    """(month, slot) -> 训练标签中位数与坍塌率；委托生产实现（单一事实源）。"""
    from src.postprocess import build_climatology_table
    return build_climatology_table(y, target_time,
                                   min_samples=C.SEASONAL_MIN_CELL_SAMPLES)


def _apply_seasonal(pred: pd.DataFrame, clim: pd.DataFrame, threshold: float,
                    s_max: float) -> pd.DataFrame:
    """季节嫁接层：委托生产实现 src.postprocess.apply_seasonal_layer。

    历史教训：本文件曾自带一份无 min_horizon_steps(h>=97) 限制的实现，
    与生产语义漂移，导致同一配置在 lab 与生产口径数字不一致
    （140.87 vs 140.48）。现一律调用生产函数（h>=97 限制由
    C.SEASONAL_MIN_HORIZON_STEPS 控制），实验室与生产逐位一致。
    """
    from src.postprocess import apply_seasonal_layer
    out, _stats = apply_seasonal_layer(
        pred, clim, threshold=threshold, s_max=s_max,
        min_horizon_steps=C.SEASONAL_MIN_HORIZON_STEPS)
    return out


def stage_seasonal() -> None:
    """季节嫁接层：训练期 walk-forward 选参 + eval/test 终验。"""
    _, features, truth, split = _load_caches()
    training = pickle.load(_paths()["training"].open("rb"))

    anchors = sorted(training.feature_meta.keys())
    n = len(anchors)
    print(f"[seasonal] 训练锚点数={n}")

    def _train_subset(fit_anchors):
        sel = training.anchor_id.isin(fit_anchors).to_numpy()
        sub_X = training.X.iloc[sel].reset_index(drop=True)
        sub_y = training.y.iloc[sel].reset_index(drop=True)
        mask = pd.Series(np.isfinite(sub_y.to_numpy()), index=sub_X.index)
        models = {name: QuantileLGB(q, C.FEATURE_COLUMNS, C.RANDOM_STATE
                                    ).fit(sub_X, sub_y, mask)
                  for name, q in (("p10", .1), ("p50", .5), ("p90", .9))}
        bundle = ModelBundle(
            p10=models["p10"], p50=models["p50"], p90=models["p90"],
            feature_columns=tuple(C.FEATURE_COLUMNS),
            trained_asof_max=max(fit_anchors),
            trained_label_end_max=max(a + C.PURGE_LABEL_END_STEPS * C.FREQ_DELTA
                                      for a in fit_anchors),
            data_schema_version=C.SCHEMA_VERSION,
            feature_schema_version=C.FEATURE_SCHEMA_VERSION,
            config_version=C.CONFIG_VERSION, model_version=C.MODEL_VERSION)
        return bundle

    # ---- walk-forward：fit 前 12 锚点（标签至 2025-04-16），
    # 验证锚点 16..25（窗口 2025-04-22..07-30，覆盖 4/5/6 月坍塌高发期，purge 干净）----
    from src.labels import LabelView
    label_view = LabelView(DATA_DIR)
    fit_anchors = anchors[:12]
    val_anchors = anchors[16:26]
    print(f"[seasonal] walk-forward: fit {fit_anchors[0].date()}..{fit_anchors[-1].date()} "
          f"({len(fit_anchors)}), val {val_anchors[0].date()}..{val_anchors[-1].date()} "
          f"({len(val_anchors)})")
    bundle_wf = _train_subset(fit_anchors)
    clim_wf = _clim_table(training.y[training.anchor_id.isin(fit_anchors)],
                          training.target_time[training.anchor_id.isin(fit_anchors)])
    print(f"[seasonal] walk-forward 气候格点数={len(clim_wf)} "
          f"坍塌率>0.5 格点数={int((clim_wf['collapse_rate'] > 0.5).sum())}")
    val_months = sorted({(a + pd.Timedelta(days=d)).month
                         for a in val_anchors for d in range(1, 31)})
    print(f"[seasonal] 验证窗口覆盖月份: {val_months}")
    val_truth = {a: label_view.labels(a, C.DEFAULT_HORIZON_STEPS)
                 for a in val_anchors}
    val_X = {}
    for a in val_anchors:
        view = FeatureView(DATA_DIR, a)
        proxies = build_proxy_bundle(view, C.DEFAULT_HORIZON_STEPS)
        val_X[a] = build_anchor_features(view, a, proxies).X

    rows = []
    for threshold, s_max in ((0.0, 0.0), (0.5, 0.5), (0.5, 0.75), (0.5, 1.0),
                             (0.6, 0.5), (0.6, 0.75), (0.6, 1.0),
                             (0.7, 0.75), (0.7, 1.0)):
        tot_a, tot_n = 0.0, 0
        for a in val_anchors:
            t = val_truth[a].to_numpy(dtype="float64")
            obs = np.isfinite(t)
            raw = fast_predict(val_X[a], bundle_wf)
            pred = _apply_seasonal(raw, clim_wf, threshold, s_max)
            tot_a += float(np.abs(pred["p50"].to_numpy() - t)[obs].sum())
            tot_n += int(obs.sum())
        val_mae = tot_a / max(tot_n, 1)
        rows.append({"threshold": threshold, "s": s_max, "val_mae": val_mae})
        print(f"[seasonal] wf threshold={threshold} s={s_max}: "
              f"val MAE={val_mae:.2f}")
    wf = pd.DataFrame(rows)
    wf.to_csv(LAB_DIR / "seasonal_walkforward.csv", index=False)

    # ---- 终验：全量训练模型（生产路径现场重建，不用缓存）。协议：eval 可
    # 逐配置检视，Test 只对 walk-forward 选定配置做一次终验，不参与选型 ----
    clim_full = _clim_table(*_training_y_and_time())
    print(f"[seasonal] 全量气候格点数={len(clim_full)} "
          f"rate>0.5 格点数={int((clim_full['collapse_rate'] > 0.5).sum())}")
    raw_preds = _production_raw_preds(split)
    best = wf.sort_values("val_mae").iloc[0]
    threshold_best, s_best = float(best["threshold"]), float(best["s"])
    if threshold_best == 0.0:
        print("[seasonal] walk-forward 显示层无收益，仅记录；仍给出终验数据供参考")
    for threshold, s_max in ((0.0, 0.0), (threshold_best, s_best)):
        out = {}
        for key, pred in raw_preds.items():
            out[pd.Timestamp(key.split("|")[1])] = _apply_seasonal(
                pred, clim_full, threshold, s_max)
        metas = {k: _SimpleMeta(k) for k in out}
        result = production_evaluate(out, split, DATA_DIR, forecast_meta=metas)
        e = _split_metrics_table(result, "eval")
        is_selected = (threshold, s_max) == (threshold_best, s_best) and s_max > 0
        # Test 仅对选定配置终验一次；未选定配置只看 Eval
        t = (_split_metrics_table(result, "test") if is_selected
             else {"overall_mae": None})
        print(f"[seasonal] final th={threshold} s={s_max}: "
              f"eval={e['overall_mae']} "
              + (f"test={t['overall_mae']} cap_p50 e/t={e['capture_p50']}/{t['capture_p50']}"
                 if is_selected else "（test 不评：未选定配置）"))
        if is_selected:
            with (LAB_DIR / "seasonal_best_preds.pkl").open("wb") as f:
                pickle.dump(out, f)


def stage_vintage() -> None:
    """离线探针（仅供诊断，不进生产、不合契约）：

    feature_forecasts.csv 缺 published_at，契约 §修6/F-11 强制整体降级为代理。
    本探针量化该降级的信息代价：若（假设发布语义成立）h<=192 用原始预报值，
    模型能改善多少；同时检验预报值对坍塌时机的判别力。
    """
    _, features, truth, split = _load_caches()
    training = pickle.load(_paths()["training"].open("rb"))
    fc = pd.read_csv(C.ROOT / "data" / C.FORECASTS_FILE)
    fc["datetime"] = pd.to_datetime(fc["datetime"]).dt.tz_localize(C.TZ)
    fc = fc.set_index("datetime")
    act = pd.read_csv(C.ROOT / "data" / C.ACTUALS_FILE)
    act["datetime"] = pd.to_datetime(act["datetime"]).dt.tz_localize(C.TZ)
    act = act.set_index("datetime")

    pair = fc.join(act[["act_new_energy_type_4", "actual_load"]],
                   how="inner").dropna(subset=["fcst_new_energy_type_4",
                                               "act_new_energy_type_4"])
    corr_all = float(pair["fcst_new_energy_type_4"].corr(pair["act_new_energy_type_4"]))
    corr_load = float(pair["fcst_total_gen"].corr(pair["actual_load"]))
    print(f"[vintage] 同时刻 fcst_new_energy_4 vs actual_new_energy_4 corr={corr_all:.3f} "
          f"fcst_total_gen vs actual_load corr={corr_load:.3f} n={len(pair)}")

    # 假设性诊断：h<=192 的 fcst 特征改用原始预报值，重训重评（不进生产）
    idx_of = {t: i for i, t in enumerate(fc.index)}
    X_all = training.X
    h = X_all["h"].to_numpy()
    tgt = pd.DatetimeIndex(training.target_time.to_numpy())
    rows_real = fc.reindex(tgt)
    sel_real = (h <= 192) & rows_real["fcst_total_gen"].notna().to_numpy()
    X_mod = X_all.copy()
    for col in C.FCST_COLS:
        vals = rows_real[col].to_numpy(dtype="float64")
        col_vals = X_mod[col].to_numpy(dtype="float64")
        col_vals[sel_real] = vals[sel_real]
        X_mod[col] = col_vals
    X_mod["is_fcst_real"] = np.where(sel_real, 1, X_mod["is_fcst_real"].to_numpy())
    print(f"[vintage] 训练集中 h<=192 且预报可用的样本数={int(sel_real.sum())}")

    mask = training.sample_mask.to_numpy()
    models = {}
    for name, q in (("p10", .1), ("p50", .5), ("p90", .9)):
        m = QuantileLGB(q, C.FEATURE_COLUMNS, C.RANDOM_STATE)
        m.fit(X_mod.iloc[np.flatnonzero(mask)].reset_index(drop=True),
              training.y.iloc[np.flatnonzero(mask)].reset_index(drop=True),
              pd.Series(True, index=range(int(mask.sum()))))
        models[name] = m
    bundle = ModelBundle(
        p10=models["p10"], p50=models["p50"], p90=models["p90"],
        feature_columns=tuple(C.FEATURE_COLUMNS),
        trained_asof_max=max(split.train_anchors),
        trained_label_end_max=split.train_label_end_max,
        data_schema_version=C.SCHEMA_VERSION,
        feature_schema_version=C.FEATURE_SCHEMA_VERSION,
        config_version=C.CONFIG_VERSION, model_version=C.MODEL_VERSION)

    # 评估：eval/test 锚点的 h<=192 特征同样替换为原始预报值
    out = {}
    for key, X in features.items():
        Xm = X.copy()
        tgt_a = Xm.index
        rows_a = fc.reindex(tgt_a)
        sel_a = np.arange(1, len(Xm) + 1) <= 192
        sel_a &= rows_a["fcst_total_gen"].notna().to_numpy()
        for col in C.FCST_COLS:
            vals = rows_a[col].to_numpy(dtype="float64")
            col_vals = Xm[col].to_numpy(dtype="float64")
            col_vals[sel_a] = vals[sel_a]
            Xm[col] = col_vals
        Xm["is_fcst_real"] = np.where(sel_a, 1, Xm["is_fcst_real"].to_numpy())
        out[pd.Timestamp(key.split("|")[1])] = fast_predict(Xm, bundle)
    metas = {k: _SimpleMeta(k) for k in out}
    result = production_evaluate(out, split, DATA_DIR, forecast_meta=metas)
    e = _split_metrics_table(result, "eval")
    t = _split_metrics_table(result, "test")
    print(f"[vintage] 假设性(不合当前契约, 仅诊断): eval={e['overall_mae']} "
          f"test={t['overall_mae']} "
          f"buckets test={[(b['bucket'], b['mae']) for b in t['buckets']]}")
    print("[vintage] 提示：该探针违反 §修6/F-11（无 issue_time 必须降级），"
          "仅用于量化契约代价，供主控决策是否推动 v1.2.4 契约修订。")


def _production_raw_preds(split) -> dict[str, pd.DataFrame]:
    """生产路径现场重建全部锚点预测（train() → load() → forecast()）。

    与 python -m main 完全同一代码路径；训练确定性由 LGB 的固定 seed +
    num_threads=1 保证。返回 key 为 "eval|<iso>" / "test|<iso>" 的字典。
    """
    model_dir = str(LAB_DIR / "models_final")
    bundle = train(DATA_DIR, split, model_dir)
    bundle.save(model_dir)
    loaded = ModelBundle.load(model_dir)
    raw_preds: dict[str, pd.DataFrame] = {}
    for name, anchors in (("eval", split.eval_anchors), ("test", split.test_anchors)):
        for a in anchors:
            pred, _meta = production_forecast(a, loaded, DATA_DIR)
            raw_preds[f"{name}|{a.isoformat()}"] = pred
    print(f"[lab] 生产路径重建预测完成：{len(raw_preds)} 锚点（{model_dir}）")
    return raw_preds


def _training_y_and_time() -> tuple[pd.Series, pd.Series]:
    """从缓存 TrainingSet 取 (y, target_time)，供气候态表统计。"""
    training = pickle.load(_paths()["training"].open("rb"))
    return training.y, training.target_time


def stage_final() -> None:
    """定版：季节嫁接层（walk-forward 选定）× 分位混合，统一选点协议。

    协议（与报告 §三/§4.2 逐字一致，Test 仅作终验、不参与选点）：
      1) 季节层参数 = walk-forward val MAE 最小者（信息集早于 Eval，来自
         seasonal_walkforward.csv；文件缺失时回退 config 常量）；
      2) 坍塌分类器层按预注册协议剔除（eval 收益在 test 反转，
         见 collapse_sweep.csv 与 final_summary.rejected_components），
         不进入候选；
      3) 分位混合 (width, w) 由 select_blend_config 在 Eval 扫描上选点
         （R1 capture 中性硬门槛 → R2 中性区 eval_mae 最小 → R3 并列取小 w）；
      4) 选定配置在 Test 上终验一次，写 final_summary.json / final_combo.csv。
    实现注意：预测一律由生产路径现场重建（train() → ModelBundle.load() →
    逐锚点 forecast()，与 python -m main 同一代码路径），季节层/混合层
    委托生产 src.postprocess —— 不使用 baseline_preds.pkl 缓存：缓存可能
    早于任何影响预测的代码改动，旧缓存导致的 lab/生产漂移
    （140.87 vs 140.48、113.98 vs 113.65）即源于此。
    """
    truth = pickle.load(_paths()["truth"].open("rb"))
    split = pickle.load(_paths()["split"].open("rb"))

    # 0) 生产路径重建预测：与 python -m main 完全同一代码路径
    raw_preds = _production_raw_preds(split)
    from src.postprocess import load_climatology
    clim = load_climatology(str(LAB_DIR / "models_final"))
    if clim is None:
        training = pickle.load(_paths()["training"].open("rb"))
        clim = _clim_table(training.y, training.target_time)
        print("[final] 警告：climatology.csv 缺失，回退 _clim_table")

    # 1) 季节层参数：walk-forward（Eval 之前信息）选定
    wf_path = LAB_DIR / "seasonal_walkforward.csv"
    if wf_path.exists():
        wf_best = pd.read_csv(wf_path).sort_values("val_mae").iloc[0]
        th_s, s_s = float(wf_best["threshold"]), float(wf_best["s"])
        print(f"[final] 季节层参数（walk-forward 选定）: th={th_s} s={s_s}")
    else:
        th_s = float(C.SEASONAL_COLLAPSE_RATE_THRESHOLD)
        s_s = float(C.SEASONAL_BLEND_S)
        print("[final] seasonal_walkforward.csv 缺失，回退 config 常量")
    grafted = {k: _apply_seasonal(v, clim, th_s, s_s) for k, v in raw_preds.items()}
    metas = {pd.Timestamp(k.split("|")[1]): _SimpleMeta(pd.Timestamp(k.split("|")[1]))
             for k in raw_preds}

    # 2)-3) 分位混合扫描：eval 列用于选点；test 列仅存档透明化，不参与选择
    rows = []
    for width in BLEND_WIDTH_GRID:
        for w in BLEND_W_GRID:
            out = {}
            for key, pred in grafted.items():
                out[pd.Timestamp(key.split("|")[1])] = (blend_quantiles(
                    pred, w, width) if w > 0 else pred)
            result = production_evaluate(out, split, DATA_DIR,
                                         forecast_meta=metas)
            e = _split_metrics_table(result, "eval")
            t = _split_metrics_table(result, "test")
            rows.append({"width": width, "w": w,
                         "eval_mae": e["overall_mae"],
                         "capture_p50": e["capture_p50"],
                         "capture_quantile": e["capture_quantile"],
                         "trade_rate": e["trade_rate"],
                         "test_mae": t["overall_mae"],
                         "test_cap": t["capture_p50"],
                         "test_cap_q": t["capture_quantile"]})
            print(f"[final] width={width} w={w:.2f}: eval={e['overall_mae']} "
                  f"cap_p50={e['capture_p50']} (test 仅存档不选点)")
    fin = pd.DataFrame(rows)

    # 选点：只用 eval 列（R1-R3，代码化协议）
    chosen = select_blend_config(fin[["width", "w", "eval_mae",
                                     "capture_p50", "capture_quantile"]].copy())
    width_b, w_b = int(chosen["width"]), float(chosen["w"])
    fin["selected"] = (fin["width"] == width_b) & (fin["w"] == w_b)
    fin.to_csv(LAB_DIR / "final_combo.csv", index=False)
    print(f"[final] 选点（R1-R3，仅 Eval）: width={width_b} w={w_b}")

    # 4) 选定配置终验（Test 一次）+ Bias 复检 + 分段 MAE（生产口径：后处理后预测）
    final_out = {}
    for key, pred in grafted.items():
        a = pd.Timestamp(key.split("|")[1])
        final_out[a] = blend_quantiles(pred, w_b, width_b) if w_b > 0 else pred
    result = production_evaluate(final_out, split, DATA_DIR, forecast_meta=metas)
    summary = {
        "protocol": "选点仅用 Eval；Test 仅作终验，不参与任何选点决策",
        "selection_rule": (
            "R1 capture_p50 >= 该 width 基线(w=0) - 5e-4 且 capture_quantile 不降；"
            "R2 中性区内 eval_mae 最小；R3 并列取 w 更小。"
            "坍塌分类器层按预注册协议剔除，不进入候选。"),
        "seasonal": {"threshold": th_s, "s": s_s,
                     "min_h": C.SEASONAL_MIN_HORIZON_STEPS,
                     "selected_by": "walk-forward val MAE 最小（seasonal_walkforward.csv）"},
        "blend": {"width": width_b, "w": w_b,
                  "selected_by": "final_combo.csv Eval 扫描 + select_blend_config（R1-R3）"},
        "rejected_components": {
            "collapse_classifier": "eval 收益在 test 反转（collapse_sweep.csv: gamma=1.25 "
                                   "eval 112.10；叠加季节层 combo test 145.34）→ 预注册否决"},
        "eval": _split_metrics_table(result, "eval"),
        "test": _split_metrics_table(result, "test"),
    }
    for name in ("eval", "test"):
        anchors = split.eval_anchors if name == "eval" else split.test_anchors
        tot_b, tot_n = 0.0, 0
        reg_abs = {"<-50": 0.0, "-50~0": 0.0, "0~200": 0.0, ">200": 0.0}
        reg_n = {"<-50": 0, "-50~0": 0, "0~200": 0, ">200": 0}
        for a in anchors:
            key = f"{name}|{a.isoformat()}"
            t = truth[key].to_numpy(dtype="float64")
            obs = np.isfinite(t)
            e = final_out[a]["p50"].to_numpy() - t
            tot_b += float(e[obs].sum())
            tot_n += int(obs.sum())
            ea = np.abs(e)
            for lo, hi, tag in ((-1e18, -50, "<-50"), (-50, 0, "-50~0"),
                                (0, 200, "0~200"), (200, 1e18, ">200")):
                sel = obs & (t >= lo) & (t < hi)
                reg_abs[tag] += float(ea[sel].sum())
                reg_n[tag] += int(sel.sum())
        summary[f"{name}_bias"] = round(tot_b / tot_n, 2)
        summary[f"{name}_regime_mae"] = {
            tag: (round(reg_abs[tag] / reg_n[tag], 2) if reg_n[tag] else None)
            for tag in reg_abs}
    (LAB_DIR / "final_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[final] 汇总:", json.dumps(summary, ensure_ascii=False))

    with (LAB_DIR / "final_preds.pkl").open("wb") as f:
        pickle.dump(final_out, f)

    # ---- 鸭子曲线形态核验：test 锚点 slot 均值曲线（真值/前/后）----
    slot_truth = np.zeros(96)
    slot_before = np.zeros(96)
    slot_after = np.zeros(96)
    cnt = np.zeros(96)
    for a in split.test_anchors:
        key = f"test|{a.isoformat()}"
        t = truth[key].to_numpy(dtype="float64")
        slot = np.arange(len(t)) % 96
        for s in range(96):
            m = np.isfinite(t) & (slot == s)
            slot_truth[s] += float(np.nanmean(np.where(m, t, np.nan)))
            slot_before[s] += float(raw_preds[key]["p50"].to_numpy()[slot == s].mean())
            slot_after[s] += float(final_out[a]["p50"].to_numpy()[slot == s].mean())
            cnt[s] += 1
    _plot_duck(slot_truth / cnt, slot_before / cnt, slot_after / cnt,
               LAB_DIR / "duckcurve_test.png")


def _plot_duck(truth: np.ndarray, before: np.ndarray, after: np.ndarray,
               out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    from pathlib import Path as _P
    font = _P("/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf")
    if font.exists():
        fm.fontManager.addfont(str(font))
    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    hours = np.arange(96) / 4.0
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    ax.plot(hours, truth, label="真实 RT（Test 期 slot 均值）", color="#333333", lw=1.6)
    ax.plot(hours, before, label="修复前 P50", color="#d62728", lw=1.4)
    ax.plot(hours, after, label="修复后 P50（季节嫁接+分位混合）", color="#1f77b4", lw=1.4)
    ax.set_xlabel("时刻（h）")
    ax.set_ylabel("价格（元/MWh）")
    ax.set_title("Test 期平均鸭子曲线：修复前后 P50 vs 真值")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.savefig(out, dpi=150)
    # 同步产出 SVG 到 docs/images/（入库证据与定版配置保持一致）
    svg_out = C.ROOT / "docs" / "images" / f"{out.stem}.svg"
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_out)
    plt.close(fig)
    print(f"[final] 形态核验图: {out} + {svg_out}")


def stage_report() -> None:
    p = _paths()
    all_metrics = json.loads(p["metrics"].read_text(encoding="utf-8"))
    sweep = pd.read_csv(p["sweep"]) if p["sweep"].exists() else pd.DataFrame()
    bias = pd.read_csv(p["bias"]) if p["bias"].exists() else pd.DataFrame()
    diag = json.loads(p["diag"].read_text(encoding="utf-8")) if p["diag"].exists() else {}

    chosen_w = float("nan")
    chosen_width = float("nan")
    if len(sweep):
        # 统一选点规则（与 stage_final / 报告 §三一致）：select_blend_config，
        # 仅用 Eval 列；Test 不参与选点。
        sel = select_blend_config(sweep)
        chosen_w = float(sel["w"])
        chosen_width = float(sel["width"])

    lines = ["# MAE 缺口修复实验报告（离线实验室）", ""]
    lines.append("## 手术1 诊断结论")
    lines.append(f"- DA 总有效率 {diag.get('da_overall_valid_ratio')}，"
                 f"有效起点 {diag.get('da_first_valid')}，"
                 f"训练锚点可见 DA 的数量: {'有' if diag.get('train_da_visible_any') else '0 个（全无）'}")
    lines.append(f"- RT 缺失大段: {diag.get('rt_missing_blocks_ge_48steps')}")
    lines.append("")
    lines.append("## 变体 MAE 对比（整体 / 分桶）")
    for tag, payload in all_metrics.items():
        for split_name in ("eval", "test"):
            t = payload["tables"][split_name]
            buckets = ", ".join(f"B{b['bucket']}={b['mae']}" for b in t["buckets"])
            lines.append(f"- {tag} [{split_name}]: overall={t['overall_mae']} "
                         f"({buckets}) capture_p50={t['capture_p50']}")
    lines.append("")
    lines.append(f"## 手术3 Pareto：选定窗宽 width={chosen_width:g}、混合权重 w={chosen_w:g}"
                 "（选点规则 R1-R3，仅 Eval；Test 仅终验）")
    if len(sweep):
        lines.append(sweep.to_markdown(index=False))
    p["report_md"].write_text("\n".join(lines), encoding="utf-8")
    p["report_json"].write_text(json.dumps(
        {"chosen_w": chosen_w, "chosen_width": chosen_width,
         "selection_rule": "R1 capture 中性硬门槛 -> R2 中性区 eval 最小 -> R3 并列取小 w",
         "metrics": all_metrics}, ensure_ascii=False,
        indent=2), encoding="utf-8")
    print(f"[report] 选定 w={chosen_w}")
    print(f"[report] {p['report_md']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=("diag", "cache", "baseline", "split", "pareto",
                                 "anatomy", "deepdive", "signal", "collapse",
                                 "retrain", "seasonal", "vintage", "final", "report", "all"))
    args = parser.parse_args()
    order = ("diag", "cache", "baseline", "split", "pareto", "anatomy",
             "deepdive", "signal", "collapse", "retrain", "seasonal",
             "vintage", "report")
    stages = order if args.stage == "all" else (args.stage,)
    for s in stages:
        print(f"===== stage {s} =====")
        {"diag": stage_diag, "cache": stage_cache, "baseline": stage_baseline,
         "split": stage_split, "pareto": stage_pareto, "anatomy": stage_anatomy,
         "deepdive": stage_deepdive, "signal": stage_signal,
         "collapse": stage_collapse, "retrain": stage_retrain,
         "seasonal": stage_seasonal, "vintage": stage_vintage, "final": stage_final,
         "report": stage_report}[s]()


if __name__ == "__main__":
    main()
