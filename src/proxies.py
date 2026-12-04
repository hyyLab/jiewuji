"""M2 代理生成器（v1.2 冻结接口）。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config as C
from src.views import DataContractError, FeatureView, LeakageError


@dataclass
class ProxyMeta:
    source: str
    fit_end: pd.Timestamp
    valid_count: int
    fallback_used: bool
    note: str


@dataclass
class BlendResult:
    fcst: pd.DataFrame
    is_fcst_real: pd.Series
    fcst_age: pd.Series
    fcst_missing_mask: pd.DataFrame
    real_steps: int
    proxy_steps: int
    switch_time: pd.Timestamp | None


@dataclass
class ProxyBundle:
    asof: pd.Timestamp
    horizon_steps: int
    da: pd.Series
    fcst: pd.DataFrame
    is_fcst_real: pd.Series
    fcst_age: pd.Series
    fcst_missing_mask: pd.DataFrame
    forecast_switch_time: pd.Timestamp | None
    forecast_vintage_available: bool
    meta: dict[str, ProxyMeta]


def _keys(idx: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dow": idx.dayofweek.astype("int64"),
            "is_weekend": (idx.dayofweek >= 5).astype("int64"),
            "slot": (idx.hour * 4 + idx.minute // 15).astype("int64"),
        },
        index=idx,
    )


def _template(
    hist: pd.Series,
    target: pd.DatetimeIndex,
    weeks: int,
    asof: pd.Timestamp,
    min_samples: int,
) -> tuple[pd.Series, int, bool]:
    cutoff = asof - weeks * 7 * C.STEPS_PER_DAY * C.FREQ_DELTA
    h = hist.loc[hist.index >= cutoff].dropna()
    if h.empty:
        return pd.Series(np.nan, index=target, dtype="float64"), 0, True

    hk, tk = _keys(h.index), _keys(target)
    h_mi = pd.MultiIndex.from_arrays([hk["dow"], hk["is_weekend"], hk["slot"]])
    t_mi = pd.MultiIndex.from_arrays([tk["dow"], tk["is_weekend"], tk["slot"]])
    agg = h.groupby(h_mi).agg(["mean", "count"])
    vals = agg["mean"].reindex(t_mi).to_numpy(dtype="float64")
    cnts = agg["count"].reindex(t_mi).fillna(0).to_numpy(dtype="float64")

    slot_agg = h.groupby(hk["slot"].to_numpy()).mean()
    fallback = slot_agg.reindex(tk["slot"].to_numpy()).to_numpy(dtype="float64")
    raw_nan = np.isnan(vals)
    fallback_used = bool((cnts < min_samples).any() or raw_nan.any())
    vals = np.where(cnts >= min_samples, vals, fallback)
    global_med = float(h.median())
    vals = np.where(np.isnan(vals), global_med, vals)
    out = pd.Series(vals, index=target, dtype="float64")
    return out, int(len(h)), fallback_used


def _drift_cap(view: FeatureView) -> float:
    if C.DA_DRIFT_CLIP_MODE != "asof_rolling_residual":
        return 0.0
    r = view.asof_rolling(C.DA_INTERNAL_COL, 28 * C.STEPS_PER_DAY)
    v = r["value"].dropna()
    if len(v) < 2:
        return 0.0
    resid = v.diff().abs().dropna()
    return float(resid.quantile(0.9)) if len(resid) else 0.0


def da_proxy(
    view: FeatureView,
    horizon_steps: int = C.DEFAULT_HORIZON_STEPS,
) -> tuple[pd.Series, ProxyMeta]:
    asof = view.asof
    idx = C.forecast_index(asof, horizon_steps)
    hist = view.da(asof - 8 * 7 * C.STEPS_PER_DAY * C.FREQ_DELTA, asof)
    template, n, fb = _template(hist, idx, 4, asof, C.PROXY_MIN_SAMPLES)

    w7 = view.da(asof - (7 * C.STEPS_PER_DAY - 1) * C.FREQ_DELTA, asof).median()
    w28 = view.da(asof - (28 * C.STEPS_PER_DAY - 1) * C.FREQ_DELTA, asof).median()
    delta = float(w7 - w28) if pd.notna(w7) and pd.notna(w28) else 0.0
    cap = _drift_cap(view)
    drift = float(np.clip(C.LAMBDA_H_PRIOR * delta, -cap, cap)) if cap > 0 else 0.0

    out = (template + drift).astype("float64")
    out.name = "da_proxy"
    out.index.name = "valid_time"
    meta = ProxyMeta(
        source="da_template" if not fb else "fallback_da",
        fit_end=asof,
        valid_count=n,
        fallback_used=bool(fb),
        note=f"delta={delta:.4f};cap={cap:.4f};drift={drift:.4f}",
    )
    return out, meta


def fcst_proxy(
    view: FeatureView,
    horizon_steps: int = C.DEFAULT_HORIZON_STEPS,
) -> tuple[pd.DataFrame, dict[str, ProxyMeta]]:
    asof = view.asof
    idx = C.forecast_index(asof, horizon_steps)
    hist = view.fcst_history(
        asof - 8 * 7 * C.STEPS_PER_DAY * C.FREQ_DELTA, asof
    )
    out = pd.DataFrame(index=idx, columns=list(C.FCST_COLS), dtype="float64")
    metas: dict[str, ProxyMeta] = {}
    for col in C.FCST_COLS:
        s, n, fb = _template(hist[col], idx, 8, asof, C.PROXY_MIN_SAMPLES)
        out[col] = s
        metas[col] = ProxyMeta(
            source="fcst_template" if not fb else "fallback_fcst",
            fit_end=asof,
            valid_count=n,
            fallback_used=bool(fb),
            note=col,
        )
    out.index.name = "valid_time"
    return out, metas


def blend_forecasts(
    real: pd.DataFrame,
    proxy: pd.DataFrame,
    asof: pd.Timestamp,
    horizon_steps: int = C.DEFAULT_HORIZON_STEPS,
) -> BlendResult:
    asof = C.validate_asof(asof)
    idx = C.forecast_index(asof, horizon_steps)
    if list(proxy.columns) != list(C.FCST_COLS):
        raise DataContractError("fcst_proxy 列名/列序必须严格等于 FCST_COLS")
    if not proxy.index.equals(idx):
        raise DataContractError("fcst_proxy index 必须等于 forecast_index")

    has_real = (
        real is not None
        and not real.empty
        and C.FCST_PUBLISHED_COL in real.columns
        and set(C.FCST_COLS) <= set(real.columns)
    )
    fcst = pd.DataFrame(index=idx, columns=list(C.FCST_COLS), dtype="float64")
    mask = pd.DataFrame(0, index=idx, columns=list(C.FCST_COLS), dtype="int8")
    is_real = np.zeros(len(idx), dtype="int8")
    age = np.full(len(idx), C.FCST_AGE_SENTINEL, dtype="int32")

    for i, t in enumerate(idx):
        h = i + 1
        use_real = False
        vals = None
        pub = None
        if has_real and h <= C.REAL_FCST_STEPS and t in real.index:
            row = real.loc[t]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[-1]
            cand = row[list(C.FCST_COLS)]
            if cand.notna().all():
                use_real = True
                vals = cand.to_numpy(dtype="float64")
                pub = row[C.FCST_PUBLISHED_COL]
        if use_real:
            fcst.iloc[i] = vals
            a = int((asof - pub) / C.FREQ_DELTA)
            if a < 0:
                raise LeakageError("fcst_age < 0：存在 published_at > asof 的版本")
            age[i] = a
            is_real[i] = 1
            mask.iloc[i] = 0
        else:
            fcst.iloc[i] = proxy.iloc[i].to_numpy(dtype="float64")
            mask.iloc[i] = 1

    if np.any(is_real[C.REAL_FCST_STEPS:] == 1):
        raise LeakageError("h>192 出现 is_fcst_real=1")
    if np.any((age == C.FCST_AGE_SENTINEL) & (is_real == 1)):
        raise DataContractError("fcst_age=-1 时 is_fcst_real 必须为 0")

    switch = idx[C.REAL_FCST_STEPS] if has_real and horizon_steps > C.REAL_FCST_STEPS else None
    return BlendResult(
        fcst=fcst,
        is_fcst_real=pd.Series(is_real, index=idx, name="is_fcst_real", dtype="int8"),
        fcst_age=pd.Series(age, index=idx, name="fcst_age", dtype="int32"),
        fcst_missing_mask=mask,
        real_steps=int(is_real.sum()),
        proxy_steps=int(len(idx) - is_real.sum()),
        switch_time=switch,
    )


def build_proxy_bundle(
    view: FeatureView,
    horizon_steps: int = C.DEFAULT_HORIZON_STEPS,
) -> ProxyBundle:
    asof = view.asof
    idx = C.forecast_index(asof, horizon_steps)
    da, da_meta = da_proxy(view, horizon_steps)
    fproxy, fmeta = fcst_proxy(view, horizon_steps)

    vintage = bool(view.forecast_vintage_available)
    if vintage:
        hi = idx[min(C.REAL_FCST_STEPS, horizon_steps) - 1]
        real = view.forecasts(idx[0], hi)
    else:
        # P1-5：无 vintage 时跳过 view.forecasts()（该方法会抛 DataContractError）
        real = pd.DataFrame()
    br = blend_forecasts(real, fproxy, asof, horizon_steps)

    meta: dict[str, ProxyMeta] = {"da": da_meta}
    meta.update(fmeta)
    meta["blend"] = ProxyMeta(
        source="blend",
        fit_end=asof,
        valid_count=br.real_steps,
        fallback_used=not vintage,
        note=f"vintage={vintage};switch={br.switch_time}",
    )
    return ProxyBundle(
        asof=asof,
        horizon_steps=horizon_steps,
        da=da,
        fcst=br.fcst,
        is_fcst_real=br.is_fcst_real,
        fcst_age=br.fcst_age,
        fcst_missing_mask=br.fcst_missing_mask,
        forecast_switch_time=br.switch_time if vintage else None,
        forecast_vintage_available=vintage,
        meta=meta,
    )
