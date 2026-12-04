"""M0 数据视图与防泄漏哨兵（v1.2.1 冻结接口）。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config as C

# D-7 re-export：类对象唯一定义于 config.py
LeakageError = C.LeakageError
DataContractError = C.DataContractError

_INTERNAL_COLS = (C.RT_INTERNAL_COL, C.DA_INTERNAL_COL) + tuple(C.ACTUALS_COLS)


def _read_table(path: Path, value_cols: tuple[str, ...]) -> pd.DataFrame:
    """F-01/F-03：解析与校验全部下沉到 config 公共工具，生产侧拿非空错误即抛。"""
    if not path.exists():
        raise DataContractError(f"缺失文件: {path}")
    raw = pd.read_csv(path)
    df = C.parse_table(raw, path.name, value_cols)
    errors = C.validate_table(df, path.name, value_cols)
    if errors:
        raise DataContractError(f"{path.name}: " + " | ".join(errors))
    return df


class BaseView:
    def __init__(self, data_dir: str, asof: pd.Timestamp) -> None:
        self.asof = C.validate_asof(asof)
        self.data_dir = C._resolve(data_dir)
        self._cache: dict[tuple, pd.DataFrame] = {}
        self.forecast_vintage_available = False
        self.dropped_future_version_count = 0
        self._load_all()

    @property
    def forecast_start(self) -> pd.Timestamp:
        # H-1：与 config.forecast_index(asof)[0] 严格一致 = asof + 1*FREQ = T 00:00。
        # T 当日 96 点进入预测窗口（作为目标时间），但 RT/DA/actuals 仍按 <= asof 切片。
        return self.asof + C.FREQ_DELTA

    def _load_all(self) -> None:
        d = self.data_dir

        rt = _read_table(d / C.RT_FILE, (C.RT_RAW_COL,))
        rt = rt.loc[rt[C.DATETIME_COL] <= self.asof].rename(columns=C.RT_RAW_TO_INTERNAL)
        self._rt = rt.set_index(C.DATETIME_COL)[C.RT_INTERNAL_COL].astype("float64")

        da = _read_table(d / C.DA_FILE, (C.DA_RAW_COL,))
        da = da.loc[da[C.DATETIME_COL] <= self.asof].rename(columns=C.DA_RAW_TO_INTERNAL)
        self._da = da.set_index(C.DATETIME_COL)[C.DA_INTERNAL_COL].astype("float64")

        act = _read_table(d / C.ACTUALS_FILE, tuple(C.ACTUALS_COLS))
        act = act.loc[act[C.DATETIME_COL] <= self.asof]
        self._actuals = act.set_index(C.DATETIME_COL)[list(C.ACTUALS_COLS)].astype("float64")

        # F-11 三态：物理列 / vintage_enabled / 唯一性键
        fcst_path = d / C.FORECASTS_FILE
        head = pd.read_csv(fcst_path, nrows=0)
        physical_has_col = C.FCST_PUBLISHED_COL in head.columns
        vintage_enabled = C.detect_forecast_vintage(d)
        self.forecast_vintage_available = bool(vintage_enabled)

        # 只要物理含 published_at，任何 policy 下都执行完整 vintage 校验
        # （列齐备 / tz / 网格 / 复合唯一 / 排序 / D-4 全表硬断言），
        # 保证数据契约严格度不随 policy 漂移，且事后修订回填无法绕过 D-4。
        fc = _read_table(fcst_path, tuple(C.FCST_COLS))

        if physical_has_col:
            future_pub = fc[C.FCST_PUBLISHED_COL] > self.asof
            self.dropped_future_version_count = int(future_pub.sum())
            fc = fc.loc[~future_pub]
            # F-03：输入已由 validate_table 保证复合键非降序，禁止静默 sort_values。
            # 每个 valid_time 取「asof 时已发布的最新版本」（组内最后一行）。
            fc = fc.groupby(C.DATETIME_COL, as_index=False, sort=False).tail(1)

        # 历史可见段（供 fcst_proxy 模板）：两种 policy 下逐位相同。
        hist = fc.loc[fc[C.DATETIME_COL] <= self.asof].set_index(C.DATETIME_COL)
        self._fcst_history = hist[list(C.FCST_COLS)].astype("float64").copy()
        self._fcst_history.index.name = "valid_time"

        # 未来真实段：仅由 vintage_enabled 决定是否填充。
        if vintage_enabled:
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
        # F-02：请求边界必须落在 15 分钟网格，否则 .loc 会静默返回部分数据。
        C.validate_grid(start, "start")
        C.validate_grid(end, "end")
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
            raise DataContractError("无 vintage，禁止冒充真实 forecast（0.4 降级）")
        C.validate_grid(valid_start, "valid_start")
        C.validate_grid(valid_end, "valid_end")
        lo = self.forecast_start
        hi = lo + (C.REAL_FCST_STEPS - 1) * C.FREQ_DELTA
        if valid_start < lo or valid_end > hi or valid_start > valid_end:
            raise LeakageError("forecasts 请求越出 [forecast_start, +191*FREQ]，不 clamp")
        out = self._fcst_future.loc[valid_start:valid_end].copy()
        out.index.name = "valid_time"
        if len(out):
            if (out[C.FCST_PUBLISHED_COL].astype("int64").to_numpy()
                    > out.index.astype("int64").to_numpy()).any():
                raise DataContractError("published_at > valid_time（D-4 硬断言）")
            if (out[C.FCST_PUBLISHED_COL] > self.asof).any():
                raise LeakageError("存在 published_at > asof 的版本")
        return out[list(C.FCST_COLS) + [C.FCST_PUBLISHED_COL]].copy()

    def fcst_history(
        self, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        """只返回 valid_time <= asof 的历史可见版本，供 M2 构造代理模板。"""
        self._check_range(start, end)
        out = self._fcst_history.loc[start:end][list(C.FCST_COLS)].copy()
        out.index.name = "valid_time"
        return out.astype("float64")

    def asof_rolling(self, column: str, window_steps: int) -> pd.DataFrame:
        if column not in _INTERNAL_COLS:
            raise DataContractError(f"非法滚动列: {column}")
        if not isinstance(window_steps, int) or isinstance(window_steps, bool) or window_steps <= 0:
            raise DataContractError("window_steps 必须为正整数")
        # F-04：precompute() 的产物必须被实际读取，缓存键含 asof。
        hit = self._cache.get((self.asof, column, window_steps))
        if hit is not None:
            return hit.copy()
        return self._rolling(column, window_steps, self.asof)

    def precompute(self, anchors: list[pd.Timestamp]) -> None:
        for a in anchors:
            C.validate_asof(a)
            if a > self.asof:
                raise LeakageError(f"预计算锚点 {a} 越过当前 asof")
        for a in anchors:
            for col in _INTERNAL_COLS:
                for window in C.PRECOMPUTE_WINDOWS:
                    key = (a, col, window)
                    if key not in self._cache:
                        self._cache[key] = self._rolling(col, window, a)


DataView = FeatureView  # 兼容别名，禁止重新定义第二个类
