"""M6 v1.2.3: 统一储能结算、capture 指标与 eval/test 分拆评估。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src import config as C
from src.eval_truth import EvalTruthView

if TYPE_CHECKING:
    from src.forecast import ForecastMeta
    from src.split import SplitResult


@dataclass
class DailyTradeResult:
    trade_date: pd.Timestamp
    traded: bool
    charge_indices: list[pd.Timestamp]
    discharge_indices: list[pd.Timestamp]
    charge_energy_grid_mwh: float
    discharge_energy_grid_mwh: float
    soc_start_mwh: float
    soc_end_mwh: float
    gross_revenue_yuan: float
    charge_cost_yuan: float
    degradation_cost_yuan: float
    profit_yuan: float


def _validate_price_series(prices: pd.Series) -> pd.Series:
    if not isinstance(prices, pd.Series):
        raise C.DataContractError("prices 必须为 pd.Series")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise C.DataContractError("prices.index 必须为 DatetimeIndex")
    if str(prices.index.tz) != C.TZ:
        raise C.DataContractError(f"prices.index 时区必须为 {C.TZ}")
    if prices.index.name != "valid_time":
        raise C.DataContractError('prices.index.name 必须为 "valid_time"')
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise C.DataContractError("prices.index 必须唯一且严格递增")
    if len(prices) and (prices.index.asi8 % C.FREQ_DELTA.value != 0).any():
        raise C.DataContractError("prices.index 未对齐 15 分钟网格")
    return prices.astype("float64", copy=False)


def _validate_trade_date(trade_date: pd.Timestamp) -> pd.Timestamp:
    if not isinstance(trade_date, pd.Timestamp):
        raise C.DataContractError("trade_date 必须为 pd.Timestamp")
    if trade_date.tz is None or str(trade_date.tz) != C.TZ:
        raise C.DataContractError(f"trade_date 必须带 {C.TZ} 时区")
    if trade_date != trade_date.normalize():
        raise C.DataContractError("trade_date 必须为当地自然日 00:00")
    return trade_date


def _daily_prices(prices: pd.Series, trade_date: pd.Timestamp) -> pd.Series:
    trade_date = _validate_trade_date(trade_date)
    end = trade_date + pd.Timedelta(days=1) - C.FREQ_DELTA
    day = prices.loc[(prices.index >= trade_date) & (prices.index <= end)]
    expected = pd.date_range(trade_date, periods=C.STEPS_PER_DAY, freq=C.FREQ, tz=C.TZ)
    expected.name = "valid_time"
    if not day.index.equals(expected):
        raise C.DataContractError("单日价格必须具有完整 96 点索引；缺失价格值允许为 NaN")
    return day


def _check_windows(
    prices: pd.Series,
    charge_indices: list[pd.Timestamp],
    discharge_indices: list[pd.Timestamp],
) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    charge = list(charge_indices)
    discharge = list(discharge_indices)
    if not charge and not discharge:
        return charge, discharge
    n_c = C.CHARGE_WINDOW_STEPS
    n_d = C.DISCHARGE_WINDOW_STEPS
    if len(charge) != n_c or len(discharge) != n_d:
        raise C.DataContractError("充/放窗口长度必须分别等于 config 中的固定步数")
    if len(set(charge + discharge)) != len(charge) + len(discharge):
        raise C.DataContractError("充电窗与放电窗不得重叠")
    for window in (charge, discharge):
        if window != sorted(window):
            raise C.DataContractError("窗口时间戳必须升序")
        pos = prices.index.get_indexer(window)
        if (pos < 0).any() or (np.diff(pos) != 1).any():
            raise C.DataContractError("充/放窗口必须是 prices 中连续的 15 分钟点")
    if charge[-1] >= discharge[0]:
        raise C.DataContractError("充电窗必须完整早于放电窗")
    if prices.loc[charge + discharge].isna().any():
        raise C.DataContractError("所选交易窗口存在缺失 RT 真值")
    return charge, discharge


def settle_daily_trade(
    prices: pd.Series,
    charge_indices: list[pd.Timestamp],
    discharge_indices: list[pd.Timestamp],
    eta_c: float = C.ETA_C,
    eta_d: float = C.ETA_D,
    power_mw: float = C.BATTERY_POWER_MW,
    capacity_mwh: float = C.BATTERY_CAPACITY_MWH,
    c_deg_per_chg_mwh: float = C.C_DEG_PER_CHG_MWH,
) -> DailyTradeResult:
    """按电网侧电量逐点结算，SOC 日初/日末均为 0。"""
    prices = _validate_price_series(prices)
    if len(prices) != C.STEPS_PER_DAY:
        raise C.DataContractError("settle_daily_trade 只接受完整单日 96 点")
    expected_day_index = pd.date_range(
        prices.index[0].normalize(), periods=C.STEPS_PER_DAY, freq=C.FREQ, tz=C.TZ
    )
    expected_day_index.name = "valid_time"
    if not prices.index.equals(expected_day_index):
        raise C.DataContractError("settle_daily_trade 的 prices 必须是同一自然日连续 96 点")
    if not (0 < eta_c <= 1 and 0 < eta_d <= 1):
        raise C.DataContractError("eta_c / eta_d 必须在 (0, 1] 内")
    if power_mw <= 0 or capacity_mwh <= 0 or c_deg_per_chg_mwh < 0:
        raise C.DataContractError("功率、容量必须为正，退化成本不得为负")

    charge, discharge = _check_windows(prices, charge_indices, discharge_indices)
    day = prices.index[0].normalize()
    if not charge:
        return DailyTradeResult(
            trade_date=day, traded=False, charge_indices=[], discharge_indices=[],
            charge_energy_grid_mwh=0.0, discharge_energy_grid_mwh=0.0,
            soc_start_mwh=0.0, soc_end_mwh=0.0, gross_revenue_yuan=0.0,
            charge_cost_yuan=0.0, degradation_cost_yuan=0.0, profit_yuan=0.0,
        )

    dt_hours = C.FREQ_DELTA.total_seconds() / 3600.0
    step_limit = power_mw * dt_hours
    soc = 0.0
    charge_energy = 0.0
    discharge_energy = 0.0
    charge_cost = 0.0
    gross_revenue = 0.0

    for t in charge:
        p = float(prices.loc[t])
        e_grid = min(step_limit, max(0.0, (capacity_mwh - soc) / eta_c))
        soc += eta_c * e_grid
        charge_energy += e_grid
        charge_cost += p * e_grid

    for t in discharge:
        p = float(prices.loc[t])
        e_grid = min(step_limit, max(0.0, soc * eta_d))
        soc -= e_grid / eta_d
        # 浮点误差只允许在极小容差内归零。
        if abs(soc) < 1e-10:
            soc = 0.0
        discharge_energy += e_grid
        gross_revenue += p * e_grid

    if abs(soc) > 1e-8:
        raise C.DataContractError(
            f"日循环未闭合：SOC_end={soc:.12f} MWh；所选窗口未能耗尽当日充入能量"
        )
    degradation = c_deg_per_chg_mwh * charge_energy
    profit = gross_revenue - charge_cost - degradation
    return DailyTradeResult(
        trade_date=day,
        traded=True,
        charge_indices=charge,
        discharge_indices=discharge,
        charge_energy_grid_mwh=float(charge_energy),
        discharge_energy_grid_mwh=float(discharge_energy),
        soc_start_mwh=0.0,
        soc_end_mwh=float(soc),
        gross_revenue_yuan=float(gross_revenue),
        charge_cost_yuan=float(charge_cost),
        degradation_cost_yuan=float(degradation),
        profit_yuan=float(profit),
    )


def _candidate_windows(
    day_index: pd.DatetimeIndex,
) -> list[tuple[list[pd.Timestamp], list[pd.Timestamp]]]:
    n_c, n_d = C.CHARGE_WINDOW_STEPS, C.DISCHARGE_WINDOW_STEPS
    pairs = []
    for c0 in range(0, C.STEPS_PER_DAY - n_c + 1):
        c = list(day_index[c0:c0 + n_c])
        for d0 in range(c0 + n_c, C.STEPS_PER_DAY - n_d + 1):
            d = list(day_index[d0:d0 + n_d])
            pairs.append((c, d))
    return pairs


def _spread(
    p_dis: float,
    p_chg: float,
    eta_c: float = C.ETA_C,
    eta_d: float = C.ETA_D,
    degradation: float = C.C_DEG_PER_CHG_MWH,
) -> float:
    return eta_c * eta_d * p_dis - p_chg - degradation


def _prediction_day(
    pred: pd.DataFrame, trade_date: pd.Timestamp
) -> pd.DataFrame:
    if not isinstance(pred, pd.DataFrame) or list(pred.columns) != ["p10", "p50", "p90"]:
        raise C.DataContractError('pred.columns 必须严格为 ["p10", "p50", "p90"]')
    if str(pred.index.tz) != C.TZ or pred.index.name != "valid_time":
        raise C.DataContractError("pred.index 必须为 Asia/Shanghai valid_time")
    day_idx = pd.date_range(trade_date, periods=C.STEPS_PER_DAY, freq=C.FREQ, tz=C.TZ)
    day_idx.name = "valid_time"
    if not day_idx.isin(pred.index).all():
        raise C.DataContractError("预测缺少交易日的完整 96 点")
    out = pred.loc[day_idx]
    return out.astype("float64")


def select_p50_windows(
    pred: pd.DataFrame, trade_date: pd.Timestamp
) -> tuple[list[pd.Timestamp], list[pd.Timestamp], bool]:
    trade_date = _validate_trade_date(trade_date)
    day = _prediction_day(pred, trade_date)
    if not np.isfinite(day[["p50"]].to_numpy()).all():
        return [], [], False

    n_c, n_d = C.CHARGE_WINDOW_STEPS, C.DISCHARGE_WINDOW_STEPS
    values = day["p50"].to_numpy(dtype="float64", copy=False)
    charge_means = np.lib.stride_tricks.sliding_window_view(values, n_c).mean(axis=1)
    discharge_means = np.lib.stride_tricks.sliding_window_view(values, n_d).mean(axis=1)
    c_starts = np.arange(len(charge_means))
    d_starts = np.arange(len(discharge_means))
    valid = d_starts[None, :] >= c_starts[:, None] + n_c
    scores = (
        C.ETA_C * C.ETA_D * discharge_means[None, :]
        - charge_means[:, None]
        - C.C_DEG_PER_CHG_MWH
    )
    scores[~valid] = -np.inf
    best_flat = int(np.argmax(scores))
    if float(scores.flat[best_flat]) <= 0.0:
        return [], [], False
    c0, d0 = np.unravel_index(best_flat, scores.shape)
    return (
        list(day.index[c0:c0 + n_c]),
        list(day.index[d0:d0 + n_d]),
        True,
    )


def select_quantile_windows(
    pred: pd.DataFrame, trade_date: pd.Timestamp
) -> tuple[list[pd.Timestamp], list[pd.Timestamp], bool]:
    trade_date = _validate_trade_date(trade_date)
    day = _prediction_day(pred, trade_date)
    if not np.isfinite(day[["p10", "p90"]].to_numpy()).all():
        return [], [], False

    n_c, n_d = C.CHARGE_WINDOW_STEPS, C.DISCHARGE_WINDOW_STEPS
    p10 = day["p10"].to_numpy(dtype="float64", copy=False)
    p90 = day["p90"].to_numpy(dtype="float64", copy=False)
    p10_means = np.lib.stride_tricks.sliding_window_view(p10, n_c).mean(axis=1)
    p90_means = np.lib.stride_tricks.sliding_window_view(p90, n_d).mean(axis=1)
    c_starts = np.arange(len(p10_means))
    d_starts = np.arange(len(p90_means))
    valid = d_starts[None, :] >= c_starts[:, None] + n_c

    # 选窗：放电 P90 最大，充电 P10 最小；联合目标最大化。
    scores = p90_means[None, :] - p10_means[:, None]
    scores[~valid] = -np.inf
    best_flat = int(np.argmax(scores))
    c0, d0 = np.unravel_index(best_flat, scores.shape)

    # 门控采用保守分位数，不与选窗分位数混淆。
    p_dis_gate = float(
        np.lib.stride_tricks.sliding_window_view(p10, n_d)[d0].mean()
    )
    p_chg_gate = float(
        np.lib.stride_tricks.sliding_window_view(p90, n_c)[c0].mean()
    )
    if _spread(p_dis_gate, p_chg_gate) <= 0:
        return [], [], False
    return (
        list(day.index[c0:c0 + n_c]),
        list(day.index[d0:d0 + n_d]),
        True,
    )


def _oracle_window_energy_coefficients() -> tuple[np.ndarray, np.ndarray, float]:
    """复现 settle_daily_trade 的逐点 SOC 电量路径；价格仅影响线性成本/收入。"""
    eta_c, eta_d = C.ETA_C, C.ETA_D
    power_mw, capacity_mwh = C.BATTERY_POWER_MW, C.BATTERY_CAPACITY_MWH
    c_deg = C.C_DEG_PER_CHG_MWH
    if not (0 < eta_c <= 1 and 0 < eta_d <= 1):
        raise C.DataContractError("eta_c / eta_d 必须在 (0, 1]")
    if power_mw <= 0 or capacity_mwh <= 0 or c_deg < 0:
        raise C.DataContractError("功率、容量必须为正，退化成本不得为负")

    step_limit = power_mw * C.FREQ_DELTA.total_seconds() / 3600.0
    soc = 0.0
    charge_energy = []
    charge_energy_total = 0.0
    for _ in range(C.CHARGE_WINDOW_STEPS):
        e_grid = min(step_limit, max(0.0, (capacity_mwh - soc) / eta_c))
        soc += eta_c * e_grid
        charge_energy_total += e_grid
        charge_energy.append(e_grid)

    discharge_energy = []
    for _ in range(C.DISCHARGE_WINDOW_STEPS):
        e_grid = min(step_limit, max(0.0, soc * eta_d))
        soc -= e_grid / eta_d
        if abs(soc) < 1e-10:
            soc = 0.0
        discharge_energy.append(e_grid)

    if abs(soc) > 1e-8:
        raise C.DataContractError(
            f"日循环未闭合：SOC_end={soc:.12f} MWh；所选窗口未能耗尽当日充入能量"
        )
    charge_array = np.asarray(charge_energy, dtype="float64")
    discharge_array = np.asarray(discharge_energy, dtype="float64")
    degradation_cost = c_deg * charge_energy_total
    return charge_array, discharge_array, degradation_cost


def select_oracle_windows(
    rt_true: pd.Series, trade_date: pd.Timestamp
) -> tuple[list[pd.Timestamp], list[pd.Timestamp], bool]:
    """批量评估所有合法窗口对；保持旧实现的候选顺序与首个并列最优规则。"""
    trade_date = _validate_trade_date(trade_date)
    day = _daily_prices(_validate_price_series(rt_true), trade_date)
    n_c, n_d = C.CHARGE_WINDOW_STEPS, C.DISCHARGE_WINDOW_STEPS
    values = day.to_numpy(dtype="float64", copy=False)

    # 每个窗口的结算电量系数只由电池参数决定，与价格和窗口位置无关。
    charge_energy, discharge_energy, degradation_cost = (
        _oracle_window_energy_coefficients()
    )
    charge_windows = np.lib.stride_tricks.sliding_window_view(values, n_c)
    discharge_windows = np.lib.stride_tricks.sliding_window_view(values, n_d)
    charge_ok = ~np.isnan(charge_windows).any(axis=1)
    discharge_ok = ~np.isnan(discharge_windows).any(axis=1)

    # 对所有 8 点窗口一次性计算购电成本和售电收入。
    # 按 settle_daily_trade 的逐点顺序累加，避免 np.sum 的归约顺序改变
    # 浮点末位，确保非常接近的候选利润仍按原语义比较。
    with np.errstate(invalid="ignore", over="ignore"):
        charge_cost = np.zeros(len(charge_windows), dtype="float64")
        for step, energy in enumerate(charge_energy):
            charge_cost += charge_windows[:, step] * energy
        discharge_revenue = np.zeros(len(discharge_windows), dtype="float64")
        for step, energy in enumerate(discharge_energy):
            discharge_revenue += discharge_windows[:, step] * energy
        profits = (
            discharge_revenue[None, :]
            - charge_cost[:, None]
            - degradation_cost
        )

    charge_starts = np.arange(len(charge_windows))
    discharge_starts = np.arange(len(discharge_windows))
    # 与 _candidate_windows 一致：先按充电起点升序，再按放电起点升序；
    # 放电必须从充电窗结束后开始。NaN 窗口按旧逻辑跳过。
    valid_pairs = (
        charge_ok[:, None]
        & discharge_ok[None, :]
        & (discharge_starts[None, :] >= charge_starts[:, None] + n_c)
    )
    profits[~valid_pairs | np.isnan(profits)] = -np.inf

    # np.argmax 在扁平 C 顺序下返回第一个最大值，等价于旧循环的严格 >。
    best_flat = int(np.argmax(profits))
    best_profit = float(profits.flat[best_flat])
    if best_profit <= 0.0:
        return [], [], False

    charge_start, discharge_start = np.unravel_index(best_flat, profits.shape)
    charge = list(day.index[charge_start:charge_start + n_c])
    discharge = list(day.index[discharge_start:discharge_start + n_d])
    return charge, discharge, True


@dataclass
class CaptureResult:
    capture_total: float | None
    capture_daily_mean: float | None
    eligible_days: int
    total_days: int
    missing_days: int
    negative_price_days: int
    oracle_profit_total_yuan: float
    pred_profit_total_yuan: float
    eligible_oracle_profit_yuan: float
    eligible_pred_profit_yuan: float
    trade_rate: float
    trade_days: int
    no_trade_days: int
    neg_profit_days: int
    opportunity_loss_yuan: float
    daily_results: pd.DataFrame


def _capture_from_daily(daily: pd.DataFrame) -> CaptureResult:
    valid = daily.loc[daily["valid_day"].astype(bool)].copy() if len(daily) else daily.copy()
    eligible = valid.loc[valid["oracle_profit_yuan"] > C.ORACLE_PROFIT_ELIGIBLE_YUAN]
    oracle_total = float(valid["oracle_profit_yuan"].sum()) if len(valid) else 0.0
    pred_total = float(valid["pred_profit_yuan"].sum()) if len(valid) else 0.0
    eligible_oracle = float(eligible["oracle_profit_yuan"].sum()) if len(eligible) else 0.0
    eligible_pred = float(eligible["pred_profit_yuan"].sum()) if len(eligible) else 0.0
    if len(eligible) and eligible_oracle > 0:
        capture_total = eligible_pred / eligible_oracle
        capture_daily_mean = float(
            (eligible["pred_profit_yuan"] / eligible["oracle_profit_yuan"]).mean()
        )
    else:
        capture_total = None
        capture_daily_mean = None
    total_days = int(len(valid))
    trade_days = int(valid["traded"].astype(bool).sum()) if total_days else 0
    return CaptureResult(
        capture_total=float(capture_total) if capture_total is not None else None,
        capture_daily_mean=float(capture_daily_mean) if capture_daily_mean is not None else None,
        eligible_days=int(len(eligible)),
        total_days=total_days,
        missing_days=int((~daily["valid_day"].astype(bool)).sum()) if len(daily) else 0,
        negative_price_days=int(daily["negative_price_day"].astype(bool).sum()) if len(daily) else 0,
        oracle_profit_total_yuan=oracle_total,
        pred_profit_total_yuan=pred_total,
        eligible_oracle_profit_yuan=eligible_oracle,
        eligible_pred_profit_yuan=eligible_pred,
        trade_rate=(trade_days / total_days) if total_days else 0.0,
        trade_days=trade_days,
        no_trade_days=total_days - trade_days,
        neg_profit_days=int((valid["pred_profit_yuan"] < 0).sum()) if total_days else 0,
        opportunity_loss_yuan=float(
            (valid["oracle_profit_yuan"] - valid["pred_profit_yuan"]).sum()
        ) if total_days else 0.0,
        daily_results=daily.copy(),
    )


def capture_ratio(
    pred: pd.DataFrame, rt_true: pd.Series, decision: str = "p50"
) -> CaptureResult:
    pred = pred.copy()
    rt_true = _validate_price_series(rt_true)
    if not pred.index.equals(rt_true.index):
        raise C.DataContractError("capture_ratio 的预测 index 必须与真值 index 完全一致")
    if decision not in {"p50", "quantile"}:
        raise C.DataContractError("decision 只能是 p50 或 quantile")

    rows = []
    days = pd.DatetimeIndex(rt_true.index.normalize().unique()).sort_values()
    for day in days:
        day_idx = pd.date_range(day, periods=C.STEPS_PER_DAY, freq=C.FREQ, tz=C.TZ)
        day_idx.name = "valid_time"
        if not day_idx.isin(rt_true.index).all():
            raise C.DataContractError("真值缺少交易日的时间索引；不得静默补齐")
        truth_day = rt_true.loc[day_idx]
        observed_ratio = float(truth_day.notna().mean())
        negative = bool((truth_day.dropna() < 0).any())
        if observed_ratio < C.DAILY_MIN_OBSERVED_RATIO:
            rows.append({
                "anchor_id": rt_true.index[0] - C.FREQ_DELTA, "trade_date": day,
                "observed_ratio": observed_ratio, "valid_day": False,
                "negative_price_day": negative, "traded": False,
                "oracle_profit_yuan": np.nan, "pred_profit_yuan": np.nan,
            })
            continue

        oc, od, oracle_trade = select_oracle_windows(rt_true, day)
        oracle_result = (
            settle_daily_trade(truth_day, oc, od) if oracle_trade
            else settle_daily_trade(truth_day, [], [])
        )
        if decision == "p50":
            pc, pd_, pred_trade = select_p50_windows(pred, day)
        else:
            pc, pd_, pred_trade = select_quantile_windows(pred, day)
        if pred_trade and truth_day.loc[pc + pd_].isna().any():
            # 不用评估真值改选策略窗口；被选窗口缺真值则该日按未成交处理。
            pred_trade = False
        pred_result = (
            settle_daily_trade(truth_day, pc, pd_) if pred_trade
            else settle_daily_trade(truth_day, [], [])
        )
        rows.append({
            "anchor_id": rt_true.index[0] - C.FREQ_DELTA,
            "trade_date": day,
            "observed_ratio": observed_ratio,
            "valid_day": True,
            "negative_price_day": negative,
            "traded": pred_result.traded,
            "oracle_profit_yuan": oracle_result.profit_yuan,
            "pred_profit_yuan": pred_result.profit_yuan,
        })
    return _capture_from_daily(pd.DataFrame(rows))


def aggregate_capture(results: list[CaptureResult]) -> CaptureResult:
    if not results:
        return _capture_from_daily(pd.DataFrame(columns=[
            "anchor_id", "trade_date", "observed_ratio", "valid_day",
            "negative_price_day", "traded", "oracle_profit_yuan", "pred_profit_yuan",
        ]))
    daily = pd.concat([r.daily_results for r in results], ignore_index=True)
    return _capture_from_daily(daily)


@dataclass
class AnchorCurves:
    asof: pd.Timestamp
    pred: pd.DataFrame
    rt_true: pd.Series
    meta: ForecastMeta


@dataclass
class SplitMetrics:
    split_name: str
    anchor_count: int
    independent_anchor_count: int
    mae_by_horizon: pd.DataFrame
    quantile_calibration: pd.DataFrame
    capture_p50: CaptureResult
    capture_quantile: CaptureResult
    capture_quantile_minus_p50: float | None
    anchor_summary: pd.DataFrame
    curves: dict[pd.Timestamp, AnchorCurves]


@dataclass
class EvaluateResult:
    anchor_count: int
    valid_anchor_count: int
    skipped_anchor_count: int
    missing_truth_count: int
    by_split: dict[str, SplitMetrics]
    forecast_meta: dict[pd.Timestamp, ForecastMeta]


def _bucket_rows(
    pred: pd.DataFrame, truth: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = np.arange(1, len(pred) + 1)
    bucket = np.full(len(pred), -1, dtype="int8")
    for lo, hi, b in C.HORIZON_BUCKETS:
        bucket[(h >= lo) & (h <= hi)] = b
    season = np.asarray([C.SEASON_MAP[int(m)] for m in pred.index.month], dtype="int8")
    valid = truth.notna().to_numpy()
    error = np.abs(pred["p50"].to_numpy() - truth.to_numpy(dtype="float64"))
    mae_rows = []
    for b in (1, 2, 3, 4):
        sel = bucket == b
        obs = sel & valid
        mae_rows.append({
            "bucket": b,
            "mae": float(error[obs].mean()) if obs.any() else np.nan,
            "observed_points": int(obs.sum()),
            "missing_points": int((sel & ~valid).sum()),
            "total_points": int(sel.sum()),
            "valid_ratio": float(obs.sum() / sel.sum()) if sel.any() else np.nan,
        })

    crossing = (
        (pred["p10"].to_numpy() > pred["p50"].to_numpy())
        | (pred["p50"].to_numpy() > pred["p90"].to_numpy())
    )
    cal_rows = []
    for q, col in ((0.1, "p10"), (0.5, "p50"), (0.9, "p90")):
        pv = pred[col].to_numpy(dtype="float64")
        coverage = truth.to_numpy(dtype="float64") <= pv
        for b in (1, 2, 3, 4):
            for sea in (0, 1, 2):
                sel = (bucket == b) & (season == sea) & valid
                cal_rows.append({
                    "quantile": q,
                    "bucket": b,
                    "coverage": float(coverage[sel].mean()) if sel.any() else np.nan,
                    "width": float((pred["p90"] - pred["p10"]).to_numpy()[sel].mean()) if sel.any() else np.nan,
                    "crossing_rate": float(crossing[sel].mean()) if sel.any() else np.nan,
                    "_n": int(sel.sum()),
                    "season": sea,
                })
    return (
        pd.DataFrame(mae_rows, columns=[
            "bucket", "mae", "observed_points", "missing_points", "total_points", "valid_ratio"
        ]),
        pd.DataFrame(cal_rows, columns=[
            "quantile", "bucket", "coverage", "width", "crossing_rate", "_n", "season"
        ]),
    )


def _evaluate_split(
    split_name: str,
    anchors: list[pd.Timestamp],
    predictions: dict[pd.Timestamp, pd.DataFrame],
    forecast_meta: dict[pd.Timestamp, ForecastMeta],
    truth_view: EvalTruthView,
) -> tuple[SplitMetrics, dict[pd.Timestamp, ForecastMeta], int, int]:
    curves: dict[pd.Timestamp, AnchorCurves] = {}
    metas: dict[pd.Timestamp, ForecastMeta] = {}
    mae_frames = []
    cal_frames = []
    summaries = []
    p50_caps: list[CaptureResult] = []
    quant_caps: list[CaptureResult] = []
    skipped = 0
    missing_truth_count = 0

    for asof in anchors:
        pred = predictions.get(asof)
        if pred is None:
            skipped += 1
            continue
        meta = forecast_meta[asof]
        expected = C.forecast_index(asof, meta.horizon_steps)
        if list(pred.columns) != ["p10", "p50", "p90"] or not pred.index.equals(expected):
            raise C.DataContractError(f"{asof} 的预测列/index 不符合 v1.2.3")
        if pred.isna().any().any() or not np.isfinite(pred.to_numpy()).all():
            raise C.DataContractError(f"{asof} 的预测含 NaN 或 ±inf")
        truth = truth_view.truth(asof, meta.horizon_steps)
        if not truth.index.equals(pred.index):
            raise C.DataContractError(f"{asof} 的预测与真值 index 不一致")
        missing_truth_count += int(truth.isna().sum())
        if truth.notna().sum() == 0:
            skipped += 1
            continue

        curves[asof] = AnchorCurves(asof, pred.copy(), truth.copy(), meta)
        metas[asof] = meta
        mae, cal = _bucket_rows(pred, truth)
        mae_frames.append(mae)
        cal_frames.append(cal)
        cap_p50 = capture_ratio(pred, truth, "p50")
        cap_q = capture_ratio(pred, truth, "quantile")
        cap_p50.daily_results["anchor_id"] = asof
        cap_q.daily_results["anchor_id"] = asof
        p50_caps.append(cap_p50)
        quant_caps.append(cap_q)
        summaries.append({
            "anchor_id": asof,
            "observed_points": int(truth.notna().sum()),
            "missing_points": int(truth.isna().sum()),
            "mae_p50": float((pred.loc[truth.notna(), "p50"] - truth.loc[truth.notna()]).abs().mean()),
            "capture_p50": cap_p50.capture_total,
            "capture_quantile": cap_q.capture_total,
        })

    mae_all = pd.concat(mae_frames, ignore_index=True) if mae_frames else pd.DataFrame(
        columns=["bucket", "mae", "observed_points", "missing_points", "total_points", "valid_ratio"]
    )
    if len(mae_all):
        # 跨锚点按可观测点数加权，且保留四桶。
        agg = []
        for b, group in mae_all.groupby("bucket"):
            n = int(group["observed_points"].sum())
            agg.append({
                "bucket": int(b),
                "mae": float(np.average(group.loc[group["observed_points"] > 0, "mae"],
                                        weights=group.loc[group["observed_points"] > 0, "observed_points"]))
                       if n else np.nan,
                "observed_points": n,
                "missing_points": int(group["missing_points"].sum()),
                "total_points": int(group["total_points"].sum()),
                "valid_ratio": float(n / group["total_points"].sum())
                               if group["total_points"].sum() else np.nan,
            })
        mae_all = pd.DataFrame(agg)

    cal_all = pd.concat(cal_frames, ignore_index=True) if cal_frames else pd.DataFrame(
        columns=["quantile", "bucket", "coverage", "width", "crossing_rate", "season"]
    )
    if len(cal_all):
        def _weighted(group: pd.DataFrame, col: str) -> float:
            usable = group.loc[(group["_n"] > 0) & group[col].notna()]
            if usable.empty:
                return float("nan")
            return float(np.average(usable[col], weights=usable["_n"]))
        grouped = cal_all.groupby(["quantile", "bucket", "season"], sort=True)
        cal_all = pd.DataFrame([
            {"quantile": key[0], "bucket": key[1], "season": key[2],
             "coverage": _weighted(group, "coverage"),
             "width": _weighted(group, "width"),
             "crossing_rate": _weighted(group, "crossing_rate")}
            for key, group in grouped
        ], columns=["quantile", "bucket", "coverage", "width", "crossing_rate", "season"])
    cap_p50 = aggregate_capture(p50_caps)
    cap_q = aggregate_capture(quant_caps)
    delta = (
        cap_q.capture_total - cap_p50.capture_total
        if cap_q.capture_total is not None and cap_p50.capture_total is not None
        else None
    )
    summary = pd.DataFrame(summaries, columns=[
        "anchor_id", "observed_points", "missing_points", "mae_p50",
        "capture_p50", "capture_quantile",
    ])
    metrics = SplitMetrics(
        split_name=split_name,
        anchor_count=len(anchors),
        independent_anchor_count=len(curves),
        mae_by_horizon=mae_all,
        quantile_calibration=cal_all,
        capture_p50=cap_p50,
        capture_quantile=cap_q,
        capture_quantile_minus_p50=delta,
        anchor_summary=summary,
        curves=curves,
    )
    return metrics, metas, skipped, missing_truth_count


def evaluate(
    predictions: dict[pd.Timestamp, pd.DataFrame],
    split: SplitResult,
    data_dir: str,
    decision_modes: tuple[str, ...] = ("p50", "quantile"),
    *,
    forecast_meta: dict[pd.Timestamp, ForecastMeta],
) -> EvaluateResult:
    """只评估传入预测与其显式 ForecastMeta；不生成预测或训练。"""
    if set(decision_modes) != {"p50", "quantile"}:
        raise C.DataContractError("v1.2.3 要求同时评估 p50 与 quantile 两种策略")

    expected_anchors = set(split.eval_anchors) | set(split.test_anchors)
    if set(forecast_meta) != set(predictions) or set(predictions) != expected_anchors:
        raise C.DataContractError(
            "forecast_meta、predictions 与 eval/test anchors 的 key 集合必须完全一致"
        )
    for asof in expected_anchors:
        pred = predictions[asof]
        meta = forecast_meta[asof]
        if not isinstance(pred, pd.DataFrame):
            raise C.DataContractError(f"{asof} 的预测必须为 DataFrame")
        if getattr(meta, "asof", None) != asof:
            raise C.DataContractError(f"{asof} 的 ForecastMeta.asof 与 key 不一致")
        if getattr(meta, "horizon_steps", None) != len(pred):
            raise C.DataContractError(f"{asof} 的 ForecastMeta.horizon_steps 与预测长度不一致")
        expected_index = C.forecast_index(asof, meta.horizon_steps)
        if not pred.index.equals(expected_index):
            raise C.DataContractError(f"{asof} 的预测 index 与 forecast_index 不一致")
        if list(pred.columns) != ["p10", "p50", "p90"]:
            raise C.DataContractError(f"{asof} 的预测列序必须为 [p10, p50, p90]")

    truth_view = EvalTruthView(data_dir)
    by_split: dict[str, SplitMetrics] = {}
    skipped_total = 0
    missing_total = 0
    for name, anchors in (
        ("eval", split.eval_anchors),
        ("test", split.test_anchors),
    ):
        metrics, _metas, skipped, missing = _evaluate_split(
            name, anchors, predictions, forecast_meta, truth_view
        )
        by_split[name] = metrics
        skipped_total += skipped
        missing_total += missing
    requested = len(expected_anchors)
    valid = sum(len(metrics.curves) for metrics in by_split.values())
    return EvaluateResult(
        anchor_count=requested,
        valid_anchor_count=valid,
        skipped_anchor_count=skipped_total,
        missing_truth_count=missing_total,
        by_split=by_split,
        forecast_meta=forecast_meta,
    )
