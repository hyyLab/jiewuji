"""M0 数据视图与防泄漏哨兵（v1.2 冻结接口）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

# D-7 re-export：类对象唯一定义于 config.py
LeakageError = C.LeakageError
DataContractError = C.DataContractError

_INTERNAL_COLS = (C.RT_INTERNAL_COL, C.DA_INTERNAL_COL) + tuple(C.ACTUALS_COLS)
_NS_PER_STEP = 15 * 60 * 1_000_000_000


def _resolve(data_dir: str) -> Path:
    p = Path(data_dir)
    return p if p.is_absolute() else C.ROOT / p


def _check_tz(t: pd.Timestamp, label: str) -> None:
    if not isinstance(t, pd.Timestamp) or t.tz is None or str(t.tz) != C.TZ:
        raise DataContractError(f"{label} 必须是带 {C.TZ} 时区的 pd.Timestamp")


def _read_table(
    path: Path,
    value_cols: tuple[str, ...],
    unique_keys: tuple[str, ...],
    tz_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    if not path.exists():
        raise DataContractError(f"缺失文件: {path}")
    df = pd.read_csv(path)
    required = (C.DATETIME_COL,) + tuple(value_cols) + tuple(tz_cols)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataContractError(f"{path.name} 缺少字段: {missing}")

    for c in (C.DATETIME_COL,) + tuple(tz_cols):
        df[c] = pd.to_datetime(df[c], utc=True).dt.tz_convert(C.TZ)
        ns = df[c].astype("int64").to_numpy()
        if (ns % _NS_PER_STEP != 0).any():
            raise DataContractError(f"{path.name}.{c} 存在非 15 分钟对齐时间戳")

    for c in value_cols:
        s = df[c]
        if s.dtype == object:
            s = s.replace(r"^\s*$", np.nan, regex=True)
        df[c] = pd.to_numeric(s, errors="raise").astype("float64")

    if df.duplicated(subset=list(unique_keys)).any():
        raise DataContractError(f"{path.name} 唯一性键 {unique_keys} 存在重复")
    if not df[C.DATETIME_COL].is_monotonic_increasing:
        raise DataContractError(f"{path.name} 时间戳非严格升序（禁止静默排序）")
    return df


class BaseView:
    def __init__(self, data_dir: str, asof: pd.Timestamp) -> None:
        self.asof = C.validate_asof(asof)
        self.data_dir = _resolve(data_dir)
        self._cache: dict[tuple, pd.DataFrame] = {}
        self.forecast_vintage_available = False
        self.dropped_future_version_count = 0
        self._load_all()

    @property
    def forecast_start(self) -> pd.Timestamp:
        return self.asof + 97 * C.FREQ_DELTA

    def _load_all(self) -> None:
        d = self.data_dir

        rt = _read_table(d / C.RT_FILE, (C.RT_RAW_COL,), (C.DATETIME_COL,))
        rt = rt.loc[rt[C.DATETIME_COL] <= self.asof].rename(columns=C.RT_RAW_TO_INTERNAL)
        self._rt = rt.set_index(C.DATETIME_COL)[C.RT_INTERNAL_COL].astype("float64")

        da = _read_table(d / C.DA_FILE, (C.DA_RAW_COL,), (C.DATETIME_COL,))
        da = da.loc[da[C.DATETIME_COL] <= self.asof].rename(columns=C.DA_RAW_TO_INTERNAL)
        self._da = da.set_index(C.DATETIME_COL)[C.DA_INTERNAL_COL].astype("float64")

        act = _read_table(d / C.ACTUALS_FILE, tuple(C.ACTUALS_COLS), (C.DATETIME_COL,))
        act = act.loc[act[C.DATETIME_COL] <= self.asof]
        self._actuals = act.set_index(C.DATETIME_COL)[list(C.ACTUALS_COLS)].astype("float64")

        fcst_path = d / C.FORECASTS_FILE
        head = pd.read_csv(fcst_path, nrows=0)
        has_vintage = C.FCST_PUBLISHED_COL in head.columns
        if C.FORECAST_VINTAGE_POLICY == "require" and not has_vintage:
            raise DataContractError("policy=require 但 forecasts 缺少 published_at")
        self.forecast_vintage_available = has_vintage and C.FORECAST_VINTAGE_POLICY != "disable"

        if has_vintage:
            fc = _read_table(
                fcst_path,
                tuple(C.FCST_COLS),
                (C.DATETIME_COL, C.FCST_PUBLISHED_COL),
                tz_cols=(C.FCST_PUBLISHED_COL,),
            )
            # D-4 硬断言：published_at <= valid_time
            if (fc[C.FCST_PUBLISHED_COL].astype("int64").to_numpy()
                    > fc[C.DATETIME_COL].astype("int64").to_numpy()).any():
                raise DataContractError("published_at > valid_time（D-4 硬断言）")
            future_pub = fc[C.FCST_PUBLISHED_COL] > self.asof
            self.dropped_future_version_count = int(future_pub.sum())
            fc = fc.loc[~future_pub]
            fc = (fc.sort_values([C.DATETIME_COL, C.FCST_PUBLISHED_COL])
                    .groupby(C.DATETIME_COL, as_index=False).tail(1)
                    .sort_values(C.DATETIME_COL))
        else:
            fc = _read_table(fcst_path, tuple(C.FCST_COLS), (C.DATETIME_COL,))

        # D-8：历史可见段（供 fcst_proxy 模板）
        hist = fc.loc[fc[C.DATETIME_COL] <= self.asof].set_index(C.DATETIME_COL)
        self._fcst_history = hist[list(C.FCST_COLS)].astype("float64").copy()
        self._fcst_history.index.name = "valid_time"

        # 未来真实段（供 forecasts）；无 vintage 时为空
        if self.forecast_vintage_available:
            hi = self.forecast_start + (C.REAL_FCST_STEPS - 1) * C.FREQ_DELTA
            fut = fc.loc[(fc[C.DATETIME_COL] >= self.forecast_start)
                         & (fc[C.DATETIME_COL] <= hi)].set_index(C.DATETIME_COL)
            self._fcst_future = fut[list(C.FCST_COLS) + [C.FCST_PUBLISHED_COL]].copy()
            self._fcst_future.index.name = "valid_time"
        else:
            self._fcst_future = pd.DataFrame(
                columns=list(C.FCST_COLS) + [C.FCST_PUBLISHED_COL]
            )

    def _check_range(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        _check_tz(start, "start")
        _check_tz(end, "end")
        if start > end:
            raise DataContractError("start 不得晚于 end")
        if end > self.asof:
            raise LeakageError(f"请求 end={end} 越过 asof={self.asof}")

    def _get_series(self, column: str) -> pd.Series:
        if column == C.RT_INTERNAL_COL:
            return self._rt
        if column == C.DA_INTERNAL_COL:
            return self._da
        if column in C.ACTUALS_COLS:
            return self._actuals[column]
        raise DataContractError(f"非法滚动列: {column}")

    def _rolling(
        self, column: str, window_steps: int, asof: pd.Timestamp
    ) -> pd.DataFrame:
        src = self._get_series(column)
        end = asof
        start = end - (2 * window_steps - 2) * C.FREQ_DELTA
        grid = pd.date_range(start=start, end=end, freq=C.FREQ, tz=C.TZ)
        s = src.reindex(grid).astype("float64")
        r = s.rolling(window_steps, min_periods=1)
        df = pd.DataFrame(
            {
                "value": r.mean().astype("float64"),
                "valid_count": r.count().astype("int64"),
            }
        )
        df["fit_end"] = df.index
        df.index.name = "valid_time"
        return df.iloc[-window_steps:].copy()


class FeatureView(BaseView):
    """唯一具体视图类：历史读方法 + asof 侧统计 + 预计算。"""

    def rt(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        self._check_range(start, end)
        out = self._rt.loc[start:end].copy()
        out.name = C.RT_INTERNAL_COL
        return out.astype("float64")

    def da(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        self._check_range(start, end)
        out = self._da.loc[start:end].copy()
        out.name = C.DA_INTERNAL_COL
        return out.astype("float64")

    def actuals(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        self._check_range(start, end)
        return self._actuals.loc[start:end][list(C.ACTUALS_COLS)].astype("float64").copy()

    def forecasts(
        self, valid_start: pd.Timestamp, valid_end: pd.Timestamp
    ) -> pd.DataFrame:
        if not self.forecast_vintage_available:
            raise DataContractError("无 published_at，禁止冒充真实 forecast（0.4 降级）")
        _check_tz(valid_start, "valid_start")
        _check_tz(valid_end, "valid_end")
        lo = self.forecast_start
        hi = lo + (C.REAL_FCST_STEPS - 1) * C.FREQ_DELTA
        if valid_start < lo or valid_end > hi or valid_start > valid_end:
            raise LeakageError("forecasts 请求越出 [forecast_start, +191*FREQ]，不 clamp（D-9）")
        out = self._fcst_future.loc[valid_start:valid_end].copy()
        out.index.name = "valid_time"
        if (out[C.FCST_PUBLISHED_COL].astype("int64").to_numpy()
                > out.index.astype("int64").to_numpy()).any():
            raise DataContractError("published_at > valid_time（D-4 硬断言）")
        if (out[C.FCST_PUBLISHED_COL] > self.asof).any():
            raise LeakageError("存在 published_at > asof 的版本")
        return out[list(C.FCST_COLS) + [C.FCST_PUBLISHED_COL]].copy()

    def fcst_history(
        self, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        """D-8：只返回 valid_time <= asof 的历史可见版本，供 M2 构造代理模板。"""
        self._check_range(start, end)
        out = self._fcst_history.loc[start:end][list(C.FCST_COLS)].copy()
        out.index.name = "valid_time"
        return out.astype("float64")

    def asof_rolling(self, column: str, window_steps: int) -> pd.DataFrame:
        if column not in _INTERNAL_COLS:
            raise DataContractError(f"非法滚动列: {column}")
        if not isinstance(window_steps, int) or isinstance(window_steps, bool) or window_steps <= 0:
            raise DataContractError("window_steps 必须为正整数")
        return self._rolling(column, window_steps, self.asof)

    def precompute(self, anchors: list[pd.Timestamp]) -> None:
        for a in anchors:
            C.validate_asof(a)
            if a > self.asof:
                raise LeakageError(f"预计算锚点 {a} 越过当前 asof")
        for a in anchors:
            for col in (C.RT_INTERNAL_COL, C.DA_INTERNAL_COL):
                self._cache[(a, col, 7 * C.STEPS_PER_DAY)] = self._rolling(
                    col, 7 * C.STEPS_PER_DAY, a
                )


DataView = FeatureView  # 兼容别名，禁止重新定义第二个类
