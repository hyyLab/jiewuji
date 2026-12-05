"""唯一全链路编排入口：python -m main（需显式提供 ASOF）。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.audit import audit_asof
from src.evaluate import evaluate
from src.eval_truth import EvalTruthView
from src.forecast import forecast
from src.model import ModelBundle, train
from src.plotting import plot_anchors
from src import postprocess
from src.split import make_split


def _parse_asof(value: str) -> pd.Timestamp:
    try:
        asof = pd.Timestamp(value)
    except Exception as exc:
        raise argparse.ArgumentTypeError(f"无法解析 ASOF: {value!r}") from exc
    try:
        # ISO 偏移写法（如 2026-03-07T23:45:00+08:00）解析出的时区是
        # FixedOffset 而非命名时区；转换为 Asia/Shanghai 后同一时刻。
        if asof.tz is not None and str(asof.tz) != C.TZ:
            asof = asof.tz_convert(C.TZ)
        return C.validate_asof(asof)
    except C.DataContractError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _capture_summary(capture) -> dict[str, object]:
    return {
        "capture_total": capture.capture_total,
        "capture_daily_mean": capture.capture_daily_mean,
        "eligible_days": capture.eligible_days,
        "total_days": capture.total_days,
        "missing_days": capture.missing_days,
        "negative_price_days": capture.negative_price_days,
        "oracle_profit_total_yuan": capture.oracle_profit_total_yuan,
        "pred_profit_total_yuan": capture.pred_profit_total_yuan,
        "eligible_oracle_profit_yuan": capture.eligible_oracle_profit_yuan,
        "eligible_pred_profit_yuan": capture.eligible_pred_profit_yuan,
        "trade_rate": capture.trade_rate,
        "trade_days": capture.trade_days,
        "no_trade_days": capture.no_trade_days,
        "neg_profit_days": capture.neg_profit_days,
        "opportunity_loss_yuan": capture.opportunity_loss_yuan,
    }


def _write_predictions_csv(
    predictions: dict[pd.Timestamp, pd.DataFrame],
    split,
    data_dir: str,
    path: Path,
) -> str:
    """交付要求：预测值/真实值 CSV（含 eval/test 全部锚点逐点记录）。"""
    truth_view = EvalTruthView(data_dir)
    frames = []
    for name, anchors in (("eval", split.eval_anchors), ("test", split.test_anchors)):
        for anchor in anchors:
            pred = predictions.get(anchor)
            if pred is None:
                continue
            truth = truth_view.truth(anchor, len(pred))
            h = np.arange(1, len(pred) + 1)
            frame = pd.DataFrame({
                "split": name,
                "anchor": anchor,
                "valid_time": pred.index,
                "h": h,
                "p10": pred["p10"].to_numpy(),
                "p50": pred["p50"].to_numpy(),
                "p90": pred["p90"].to_numpy(),
                "rt_true": truth.to_numpy(),
            })
            frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out["anchor"] = out["anchor"].astype(str)
    out["valid_time"] = out["valid_time"].astype(str)
    out.to_csv(path, index=False, encoding="utf-8")
    return str(path)


def _overall_mae_from_anchor_summary(anchor_summary: pd.DataFrame) -> float:
    """整体 MAE（按可观测点加权），与实验室 _split_metrics_table 同口径：

    overall = Σ(mae_p50 × observed_points) / Σ observed_points（逐锚点加权）。
    与 docs/surgery-data/final_summary.json 的 overall_mae 直接可比（四方
    对齐：report.json / final_summary.json / final_combo.csv / 报告文本）。
    """
    obs = anchor_summary["observed_points"].to_numpy()
    mae = anchor_summary["mae_p50"].to_numpy()
    return float(np.average(mae, weights=obs)) if obs.sum() else float("nan")


def run(
    asof: pd.Timestamp,
    data_dir: str = str(C.DATA_DIR),
    model_dir: str = str(C.MODEL_DIR),
    output_dir: str = str(C.OUTPUT_DIR),
) -> dict[str, object]:
    asof = C.validate_asof(asof)
    audit = audit_asof(data_dir, asof)
    if audit.schema_errors:
        raise C.DataContractError(
            "audit_asof schema_errors: " + "; ".join(audit.schema_errors)
        )
    if audit.fit_end > asof:
        raise C.LeakageError("audit.fit_end 越过指定 asof")

    split = make_split(data_dir)
    if not split.train_anchors or not split.eval_anchors or not split.test_anchors:
        raise C.DataContractError("train/eval/test 任一锚点集合为空")

    # M4 负责构建训练集与训练模型；主控只调用公开 train() 接口。
    bundle = train(data_dir, split, model_dir)
    saved_path = bundle.save(model_dir)
    loaded = ModelBundle.load(model_dir)

    predictions: dict[pd.Timestamp, pd.DataFrame] = {}
    forecast_meta = {}
    postprocess_stats: dict[str, dict[str, object]] = {}
    clim = postprocess.load_climatology(model_dir) if C.SEASONAL_LAYER_ENABLED else None
    for anchor in split.eval_anchors + split.test_anchors:
        pred, meta = forecast(anchor, loaded, data_dir)
        stats: dict[str, object] = {}
        if clim is not None:
            pred, seasonal_stats = postprocess.apply_seasonal_layer(
                pred, clim,
                threshold=C.SEASONAL_COLLAPSE_RATE_THRESHOLD,
                s_max=C.SEASONAL_BLEND_S)
            stats["seasonal_layer"] = seasonal_stats
        if C.PEAK_VALLEY_BLEND_W > 0:
            pred, blend_stats = postprocess.apply_peak_valley_blend(
                pred, C.PEAK_VALLEY_BLEND_W,
                width=C.PEAK_VALLEY_BLEND_WIDTH_STEPS)
            stats["peak_valley_blend"] = blend_stats
        predictions[anchor] = pred
        forecast_meta[anchor] = meta
        postprocess_stats[str(anchor)] = stats

    evaluated = evaluate(
        predictions, split, data_dir, forecast_meta=forecast_meta
    )
    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = C.ROOT / output_path
    output_path.mkdir(parents=True, exist_ok=True)
    plot_path = plot_anchors(evaluated, str(output_path / "anchors.png"))
    csv_path = _write_predictions_csv(
        predictions, split, data_dir, output_path / "predictions_truth.csv")

    report: dict[str, object] = {
        "asof_audit": {
            "fit_end": str(audit.fit_end),
            "forecast_vintage_available": audit.forecast_vintage_available,
            "schema_errors": audit.schema_errors,
            "warnings": audit.warnings,
        },
        "split": {
            "train_anchor_count": len(split.train_anchors),
            "eval_anchor_count": len(split.eval_anchors),
            "test_anchor_count": len(split.test_anchors),
            "train_label_end_max": str(split.train_label_end_max),
            "train_anchor_overlap_ratio": split.train_anchor_overlap_ratio,
            "independent_anchor_count": split.independent_anchor_count,
        },
        "model_path": str(saved_path),
        "plot_path": plot_path,
        "predictions_csv_path": str(csv_path),
        "postprocess": {
            "seasonal_layer": {
                "enabled": bool(C.SEASONAL_LAYER_ENABLED and clim is not None),
                "collapse_rate_threshold": C.SEASONAL_COLLAPSE_RATE_THRESHOLD,
                "blend_s": C.SEASONAL_BLEND_S,
            },
            "peak_valley_blend": {
                "w": C.PEAK_VALLEY_BLEND_W,
                "width_steps": C.PEAK_VALLEY_BLEND_WIDTH_STEPS,
            },
            "by_anchor": postprocess_stats,
        },
        "evaluation": {
            "anchor_count": evaluated.anchor_count,
            "valid_anchor_count": evaluated.valid_anchor_count,
            "skipped_anchor_count": evaluated.skipped_anchor_count,
            "missing_truth_count": evaluated.missing_truth_count,
            "by_split": {
                name: {
                    "anchor_count": metrics.anchor_count,
                    "independent_anchor_count": metrics.independent_anchor_count,
                    "overall_mae": round(_overall_mae_from_anchor_summary(
                        metrics.anchor_summary), 2),
                    "mae_by_horizon": metrics.mae_by_horizon.to_dict(orient="records"),
                    "quantile_calibration": metrics.quantile_calibration.to_dict(orient="records"),
                    "capture_p50": _capture_summary(metrics.capture_p50),
                    "capture_quantile": _capture_summary(metrics.capture_quantile),
                    "capture_quantile_minus_p50": metrics.capture_quantile_minus_p50,
                    "anchor_summary": metrics.anchor_summary.to_dict(orient="records"),
                }
                for name, metrics in evaluated.by_split.items()
            },
            "forecast_meta": {
                str(anchor): {
                    "forecast_start": str(meta.forecast_start),
                    "horizon_steps": meta.horizon_steps,
                    "model_version": meta.model_version,
                    "forecast_vintage_available": meta.forecast_vintage_available,
                    "real_forecast_steps": meta.real_forecast_steps,
                    "proxy_forecast_steps": meta.proxy_forecast_steps,
                    "forecast_switch_time": (
                        str(meta.forecast_switch_time)
                        if meta.forecast_switch_time is not None else None
                    ),
                    "source_max_time": {
                        key: str(value) if value is not None else None
                        for key, value in meta.source_max_time.items()
                    },
                }
                for anchor, meta in evaluated.forecast_meta.items()
            },
        },
    }
    report_file = output_path / "report.json"
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return {
        "model_path": str(saved_path),
        "plot_path": plot_path,
        "predictions_csv_path": str(csv_path),
        "report_path": str(report_file.resolve()),
        "evaluate_result": evaluated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="电力现货节点电价 30 天外推预测")
    parser.add_argument(
        "--asof",
        default=os.environ.get("ASOF"),
        help="带 +08:00 时区的锚点时间，必须为当地自然日 23:45；也可设置环境变量 ASOF",
    )
    parser.add_argument("--data-dir", default=str(C.DATA_DIR))
    parser.add_argument("--model-dir", default=str(C.MODEL_DIR))
    parser.add_argument("--output-dir", default=str(C.OUTPUT_DIR))
    args = parser.parse_args()
    if not args.asof:
        parser.error("必须显式提供 --asof 或环境变量 ASOF；禁止从系统时间推导锚点")
    asof = _parse_asof(args.asof)
    result = run(asof, args.data_dir, args.model_dir, args.output_dir)
    print(f"模型: {result['model_path']}")
    print(f"图表: {result['plot_path']}")
    print(f"预测/真值 CSV: {result['predictions_csv_path']}")
    print(f"报告: {result['report_path']}")


if __name__ == "__main__":
    main()
