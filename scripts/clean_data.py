"""离线清洗 CLI：python -m scripts.clean_data（不进预测依赖图）。

默认输出独立目录 data_cleaned/，不覆盖原始表；
--in-place 时先把原始四张表备份到 <data_dir>/raw_backup/ 再覆盖。
清洗产物写回前后均用 config.parse_table / validate_table 做 round-trip 自检。
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from src import config as C
from src.clean import DEFAULT_POLICY, CleanPolicy, clean_all_tables


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else C.ROOT / path


def _read_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for filename in C.TABLE_VALUE_COLS:
        path = data_dir / filename
        if not path.exists():
            raise C.DataContractError(f"缺失文件: {path}")
        frames[filename] = pd.read_csv(path)
    return frames


def _write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, df in tables.items():
        df.to_csv(out_dir / filename, index=False)


def _roundtrip_check(out_dir: Path) -> None:
    for filename, cols in C.TABLE_VALUE_COLS.items():
        df = C.parse_table(pd.read_csv(out_dir / filename), filename, cols)
        errors = C.validate_table(df, filename, cols)
        if errors:
            raise C.DataContractError(
                f"{filename} 写回后契约校验失败: " + " | ".join(errors)
            )


def _backup(data_dir: Path, backup_dir: Path) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    for filename in C.TABLE_VALUE_COLS:
        shutil.copy2(data_dir / filename, backup_dir / filename)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v1.2.2 配套离线数据清洗")
    parser.add_argument("--data-dir", default=str(C.DATA_DIR), help="原始四张 CSV 所在目录")
    parser.add_argument("--out-dir", default="data_cleaned", help="清洗产物目录（默认不覆盖原表）")
    parser.add_argument("--in-place", action="store_true", help="覆盖原表；覆盖前自动备份")
    parser.add_argument("--backup-dir", default=None, help="备份目录，默认 <data-dir>/raw_backup")
    parser.add_argument(
        "--report", default=str(C.OUTPUT_DIR / "cleaning_report.json"),
        help="清洗报告 JSON 路径",
    )
    parser.add_argument("--dry-run", action="store_true", help="只计算并打印，不写任何文件")
    parser.add_argument("--causal-only", action="store_true", help="禁止使用右侧（未来）观测做填充")
    parser.add_argument("--zscore-only", action="store_true", help="纯 |z|>3 模式（实验用，默认取交集）")
    parser.add_argument("--fill-forecast-gaps", action="store_true", help="允许插值 forecasts 缺失（默认关闭）")
    parser.add_argument("--jump-quantile", type=float, default=DEFAULT_POLICY.jump_quantile)
    args = parser.parse_args(argv)

    policy = CleanPolicy(
        jump_quantile=args.jump_quantile,
        zscore_only=args.zscore_only,
        allow_future_sourced_fill=not args.causal_only,
        fill_forecast_gaps=args.fill_forecast_gaps,
    )
    data_dir = _resolve(args.data_dir)
    out_dir = data_dir if args.in_place else _resolve(args.out_dir)
    report_path = _resolve(args.report)

    frames = _read_tables(data_dir)
    cleaned, report = clean_all_tables(
        frames, data_dir=str(data_dir), out_dir=str(out_dir), policy=policy
    )

    t = report.totals
    print("=== 清洗摘要 ===")
    print(f"输入目录 : {data_dir}")
    print(f"输出目录 : {out_dir}{' (dry-run, 未写入)' if args.dry_run else ''}")
    print(f"总单元格 : {t['cells']}")
    print(
        f"缺失     : {t['missing_before']} -> {t['missing_after']} "
        f"(短段填充 {t['short_filled']} / 插值 {t['interp_filled']} / "
        f"异常置 NaN 后修复 {t['outlier_points']})"
    )
    print(
        f"段级标记 : 中段(≤24h) {t['mid_gap_segments']} 段，"
        f"长段(>24h) {t['long_gap_segments']} 段 —— 一律保留 NaN，不伪造"
    )
    print(f"DA 裁决  : {report.da_long_gap_policy}，"
          f"长段保留 NaN {report.da_decision['long_gap_points_kept_as_nan']} 点")
    print(f"双侧填充 : {t['future_sourced_fill']} 点"
          f"（{'允许' if policy.allow_future_sourced_fill else 'causal-only，已禁用'}）")

    if args.dry_run:
        return 0

    if args.in_place:
        backup_dir = _resolve(args.backup_dir) if args.backup_dir else data_dir / "raw_backup"
        _backup(data_dir, backup_dir)
        print(f"原始表已备份: {backup_dir}")

    _write_tables(cleaned, out_dir)
    _roundtrip_check(out_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.to_json(), encoding="utf-8")
    print(f"清洗产物 : {out_dir}")
    print(f"清洗报告 : {report_path}")
    print("round-trip 契约校验: PASS（View / audit 可原样加载）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
