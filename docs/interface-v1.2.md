# 统一接口文档 v1.2.3（最终冻结版）

```
文档状态：v1.2.3 冻结。M0–M6 串行开发、模块自测、集成验收的唯一接口依据。
底稿：v1.2.2（commit 1a0b9ab 及后续 B/C 交付）；本版落实 H-1（预测窗口自 T+0 起算）、
      H-2（取消 CLIP_MIN 硬裁剪）两处接口修正，并合并交付离线数据清洗模块（信息性，见 docs/CLEANING.md）。
效力：未在本文件出现的签名、列名、常量、类型一律不存在；实现者不得自行补全语义。
运行入口：python -m main
注意：本版改了时间起点、PURGE 常量、CLIP 常量与四个版本号，B/C 必须按 §8 重写清单调整 M3–M6。
```

## 0.0 v1.2 → v1.2.3 变更索引（F / G / H 系列）

| 编号 | 修订章节 | 代码落点 |
|---|---|---|
| F-01 | §0.3 / §1.1 / §1.4 / §4.2 | `config.validate_timestamp_series` / `NAIVE_TIMESTAMP_POLICY`；`views`、`audit`、`fixtures`、`scripts/audit_full` 同源解析 |
| F-02 | §1.3 断言清单 | `config.validate_grid`；`FeatureView._check_range` / `forecasts` |
| F-03 | §0.3 / §1.3 / §1.4 | `config.validate_table`；去除 `_load_all` 静默 `sort_values`；audit 顺序违例独立报告 |
| F-04 | §0.6 / §1.3 | `config.PRECOMPUTE_WINDOWS`；`asof_rolling` 读缓存、`precompute` 覆盖全列全窗口 |
| F-05 | §1.5 | `proxies._validate_real` 入口断言 |
| F-06 | §0.4 / §1.5 | `vintage_schema` 与 `use_real_rows` 拆分；`switch_time` 只由结构可用性决定 |
| F-07 | §1.4 | `AuditResult` 增 `ordering_violation_count` / `multi_version_time_count`；多版本不计 datetime 重复 |
| F-08 | §1.4 / §4.6 | D-4 违例升级进 `schema_errors`（截断前全表统计）；`main.py` 第 2 步 `schema_errors` 非空即硬失败 |
| F-09 | §0.4 / §1.3 / §1.4 | `config.detect_forecast_vintage` 唯一 vintage 判定入口 |
| F-10 | §4.2 | `fixtures.validate_schema` 与生产加载器同源 |
| F-11 | §0.4 / §1.3 | `physical_has_col` / `vintage_enabled` / `read_keys` 三态；校验严格度不随 policy 漂移 |
| F-12 | §4.3 / §4.4 | `tests/test_m0m2.py` 新增 14 组契约反例 |
| F-13 | §0.6 / §1.6 | `HOLIDAY_UNKNOWN` / `HOLIDAY_FALLBACK_CALENDAR*`；`is_holiday` / `is_makeup_workday` 值域 `{-1,0,1}` |

**v1.2.2 补充（G-1 / G-2 / G-3，均为「已有签名的语义与持久化布局澄清」）**

| 编号 | 提出方 | 修订章节 | 代码落点（三处全部落在 B / C 自有文件，A 零改动） |
|---|---|---|---|
| G-1 | B | §0.2 / §1.7 / §3 / D-6 | `src/labels.py` 新增 `LabelView.label_coverage()`；`src/split.py` 仅调用该方法与 `label_index()` |
| G-2 | B | §1.7 | `src/model.py` 的 `ModelBundle.save/load` 四文件布局与 `metadata.json` 字段清单 |
| G-3 | C | §1.9 / §2 / §4.6 | `src/evaluate.py` 新增 keyword-only 必填参数 `forecast_meta`；`main.py` 第 7/8 步累积并传入 |

**v1.2.3 补充（H-1 / H-2，两处由模拟环境考核口径触发的接口修正）**

| 编号 | 修订章节 | 代码落点 |
|---|---|---|
| H-1 | §0.1 / §0.2 / §0.4 / §0.6 / §1.1 / §1.3 / §1.5 / §1.6 / §1.7 / §1.8 / §1.9 / §2 / §4.3 / §4.4 / §4.6 / §6 / §7 / §8 | `config.forecast_index` 起点 `asof+97*FREQ` → `asof+FREQ`；`views.forecast_start` 同步；`PURGE_LABEL_END_STEPS` 2976 → 2880；`label_end(a)=a+2880*FREQ`；`evaluate` 区间含 T+0 当日 96 点 |
| H-2 | §0.6 / §1.8 / §2 / §4.3 / §4.4 / §8 | `CLIP_MIN` -50.0 → `None`；`CLIP_MIN_CONFIRMED` True → `False`（兼容保留、不生效）；`CLIP_MAX` 保持 `None`；`ForecastMeta.clip_min/clip_max` 恒 `None`、`clip_changed_count` 恒 0 |
| H-3 | `docs/CLEANING.md`（信息性）+ `src/clean.py` / `scripts/clean_data.py` / `tests/test_clean.py` | 离线数据清洗模块随本版交付；**零新增公共签名、零改 M3–M6 文件**（DA 长段 mask_proxy 等详见 CLEANING.md） |

**版本策略（v1.2.3 改判，覆盖 v1.2.2 的裁决）**：H-1 改了时间起点与 purge 常量、H-2 改了输出裁剪常量，且 37 列中所有 horizon 相关特征（`h` / `h_days` / `h_bucket` / 各类 slot 索引）的**目标时刻语义**随起点变化，故 `SCHEMA_VERSION` / `FEATURE_SCHEMA_VERSION` / `CONFIG_VERSION` / `MODEL_VERSION` **四个代码常量统一升 `1.2.3`**。`ModelBundle.load()` 校验 `model_version == "1.2.3"`，v1.2.2 及更早的模型目录一律拒绝加载（该阶段 B 尚未产出模型文件，无兼容负担）。四表 SCHEMA 的列数 / dtype / 唯一键 / 排序 / D-4 全部不变。

定稿人裁决（沿用 v1.2，不重开；D-6 / D-11 / D-12 / D-13 为新增或更新）：D-1 来源集合断言、D-2 `CATEGORICAL_FEATURES`、D-3 门控显式公式、D-4 `published_at<=valid_time` 硬断言、D-5 切换点公式、**D-6 `label_index()` + `label_coverage()`（二者均不返回标签数值）**、D-7 异常类唯一定义、D-8 `fcst_history()`、D-9 forecasts 越界不 clamp、D-10 文档升版不改签名、**D-11（`G-3`）`ForecastMeta` 只经 `forecast_meta` 显式参数传递，拒绝 `DataFrame.attrs`、独立注册表 / 全局变量、返回值带出、以及改 `predictions` 的 value 类型四条替代路径**、**D-12（H-1）`t(h)=asof+h*FREQ`，T 当日 96 点进入预测窗口但训练/特征构造时 RT 真实值仍不可见（信息集 <= asof），评估按 eval truth 读取属另一信息集，不构成泄露**、**D-13（H-2）外推期 p10/p50/p90 输出不得做任何边界裁剪，极值由模型与分位数区间自行学习；训练集 winsorize 本版不引入，如需须升 v1.2.4**。

---

## 0 全局契约

### 0.1 时间坐标（唯一采用 `asof`）

- 时区 `Asia/Shanghai`；粒度 15 min；时间戳表示区间**开始时刻**；必须对齐 `00/15/30/45` 分。
- 禁止 naive datetime；所有接口入参必须是带 `Asia/Shanghai` 时区的 `pd.Timestamp`。
- 时间索引唯一、严格递增；禁止静默去重、补齐、截断、reindex。

**唯一公式（H-1 修订，v1.2.3 起）**：

```
forecast_start = asof + 1 * FREQ = T 当日 00:00
t(h)          = asof + h * FREQ ,  h = 1 .. 2880
label_end     = t(2880) = asof + 2880 * FREQ = T+29 23:45
```

`asof` 固定为业务锚点日 `T` 的前一自然日 `23:45`，**这一条 H-1 未改**。`T` 当日 96 点**进入预测窗口**（作为预测目标时间），但 `T` 当日 RT/DA/actuals 真实值在训练与特征构造时**仍然不可见**（信息集 `<= asof`，Lag ≥ 1 天的防泄露限制不变）；预测 T 当天用的是 T−1 及更早的数据，不构成泄露。评估期读取 T 当日真实 RT 属 `eval truth` 信息集，与训练信息集分离。

`T` 仅为业务名称，任何模块不得由系统时间推导 `asof`，必须由调用方显式传入。h=1 → **T 00:00**；h=96 → T 23:45；h=97 → T+1 00:00；h=192 → T+1 23:45；h=193 → T+2 00:00；h=2880 → T+29 23:45。共 2880 点 = 30 个完整自然日（T+0 ~ T+29），对应本模拟环境考核口径「整体外推期间（T+0 至 T+30）」。

> **H-1 口径自洽性说明（接口作者裁决）**：修正要求中「h=1 → T 00:15」与「h=2880 → T+29 23:45」「共 2880 点」三者不自洽——2880 点自 T 00:15 起算终点为 T+30 00:00。本版以**「2880 点完整覆盖 T+0 ~ T+29 三十个自然日 + 终点 T+29 23:45」**为准，取 `t(h)=asof+h*FREQ`（h=1 → T 00:00）。若确需 00:15 起点，须再升 v1.2.4 并同步重算 2880 点末点。

禁止以自然语言推导时间坐标；「预测目标日前一自然日」「origin−96 步」「预测从其后第 97 个点开始」「T 当日不进入预测窗口」等别名全部作废（P0-1 / H-1）。所有模块一律调用 `config.forecast_index()`，禁止自行拼 `+97*FREQ` 或 `+2880*FREQ`。

### 0.2 信息可见性边界

| 数据 | 允许读取的有效时间 | 说明 |
|---|---|---|
| RT / DA / actuals | `datetime <= asof` | **H-1 不改**：T 日及以后在训练/特征构造时全部不可见 |
| forecasts（真实） | `forecast_start <= valid_time <= forecast_start + 191*FREQ` 且 `published_at <= asof` | 每 `valid_time` 只取已发布的最新一版；H-1 后窗口为 `[T 00:00, T+1 23:45]` |
| forecast proxy | 仅由 `valid_time <= asof` 的历史数据构造 | 不使用未来实际值 |
| labels | 训练时读取目标时间真实 RT | 仅 `dataset.py` / `split.py`（限 `label_index` / `label_coverage`，G-1） |
| eval truth | 评估时读取目标时间真实 RT | 仅 `evaluate.py`；**H-1 后覆盖 T 当日 96 点**，见 D-12 |

硬约束：① 真实 forecast 共 192 点，`h>192` 强制代理；②「有效时间在未来窗口内」不得代替发布时间可见性检查；③ `published_at <= valid_time` 为硬断言（D-4），`published_at <= asof` 是主防线，二者不互相替代；④ 禁止使用后来修订的 forecast 版本；⑤ **（H-1 / D-12）T 当日 96 点是「预测目标」而非「可见输入」**：`FeatureView` 仍按 `<= asof` 物理切片，训练/外推特征构造不得读取 T 当日 RT/DA/actuals；评估时 `EvalTruthView.truth()` 读取同一区间的真实 RT 计算误差，两个信息集分离，不构成泄露。

### 0.3 SCHEMA（`src/config.py` 唯一定义）

```python
DATETIME_COL        = "datetime"
FCST_VALID_TIME_COL = "datetime"
FCST_PUBLISHED_COL  = "published_at"
RT_FILE / DA_FILE / ACTUALS_FILE / FORECASTS_FILE = (
    "target_rt_price.csv", "feature_da_price.csv",
    "feature_actuals.csv", "feature_forecasts.csv")
RT_RAW_COL = "rt_node_price_2B";  DA_RAW_COL = "da_price"
RT_INTERNAL_COL = "rt";           DA_INTERNAL_COL = "da"
ACTUALS_COLS  = (...8 列，见 config.py...)
FCST_COLS     = (...6 列，见 config.py...)
TABLE_VALUE_COLS = {四张文件 -> 各自 value_cols}
```

| 文件 | 总列数 | 数据列 | 唯一性键 |
|---|---|---|---|
| `target_rt_price.csv` | 2 | 1 | `datetime` |
| `feature_da_price.csv` | 2 | 1 | `datetime` |
| `feature_actuals.csv` | 9 | 8 | `datetime` |
| `feature_forecasts.csv`（有 vintage） | 8 | 6 + `published_at` | `(datetime, published_at)` 复合唯一 |
| `feature_forecasts.csv`（无 vintage） | 7 | 6 | `datetime` |

**forecast 单独采用复合唯一**：同一 `valid_time` 允许多个 `published_at` 版本，由 `DataView.forecasts()` 按 `asof` 折叠为每 `valid_time` 一行后返回唯一 index。RT/DA/actuals 的 `datetime` 唯一性要求不变。

数据类型：`datetime` / `valid_time` / `published_at` 均为 `datetime64[ns, Asia/Shanghai]`，唯一（按上表键）、升序、15 min 对齐；RT/DA/actuals/forecasts 数值列强制 `float64`，允许负价与 NaN；无法转换的非空字符串属数据错误，禁止静默转 NaN（F-01 运行时链路统一 raise，离线诊断须在 `diagnostics` 报 `coerced_value_count`）。

**CSV 时间戳解析语义（F-01，本版新增）**：所有加载器必须调用 `config.validate_timestamp_series()`；带 offset 字符串 → `tz_convert(TZ)`；naive 字符串 → `NAIVE_TIMESTAMP_POLICY="localize"`（默认，`tz_localize(TZ)`）或 `"reject"`（抛 `DataContractError`）。**禁止 `utc=True`**：naive 本地时间会被解释为 UTC 并整体错移 8 小时，且 8h = 32×15min，网格断言无法发现。

**表级契约校验（F-03/F-10，本版新增）**：`config.validate_table(df, filename, value_cols) -> list[str]` 是唯一校验器，覆盖列齐备与列数、唯一性键、`datetime` 非降序 + 复合键 `(datetime, published_at)` 非降序、唯一 datetime 序列相邻差 `== FREQ`、**截断前全表 D-4**、数值 dtype。调用策略：`FeatureView` 非空即抛 `DataContractError`；`audit_asof` 记入 `schema_errors`；`fixtures.validate_schema` 返回错误列表。**禁止任何模块自行 `sort_values` 洗掉输入顺序。**

### 0.4 Forecast vintage 缺失降级（F-06 / F-09 / F-11 修订）

vintage 可用性由 `config.detect_forecast_vintage(data_dir) -> bool` **运行时探测**（唯一入口，禁止硬编码）：

```
physical_has_col = FCST_PUBLISHED_COL in CSV 表头
vintage_enabled  = physical_has_col and FORECAST_VINTAGE_POLICY != "disable"
policy="require" 且缺列 -> DataContractError
```

config 只提供先验 `FORECAST_VINTAGE_POLICY ∈ {"require","auto","disable"}`（默认 `"auto"`）。

- **F-11 三态**：只要 `physical_has_col`，**任何 policy 下都执行完整 vintage 校验**（列齐备、tz/网格、复合唯一、排序、D-4 全表硬断言、`published_at > asof` 版本剔除）；`vintage_enabled` 只决定 `_fcst_future` 是否填充、`forecast_vintage_available`、`forecasts()` 是否可调用。`_fcst_history` 在两种 policy 下逐位相同。理由：`disable` 的语义只能是「不使用未来 192 点真实 forecast」，跳过校验会让事后修订回填绕过 D-4 静默进训练集。
- 无 `published_at` 或 `policy="disable"` 时：`h=1..192` 同样使用 `fcst_proxy`；`is_fcst_real` 全 0；`fcst_age` 全 `-1`；`build_proxy_bundle()` **跳过** `view.forecasts()`；`forecast_switch_time = None`；报告声明「本次回测不具备历史 forecast vintage」。
- 有 vintage：同一 `valid_time` 多版本取 `published_at <= asof` 的最新版；无可见版本 → 该时刻**整行**六列回退代理；禁止用未来发布修订版补齐。
- **F-06 切换点公式（D-5 落地）**：`forecast_switch_time = forecast_index(asof, horizon_steps)[192]` 当且仅当 `vintage_enabled` 且 `horizon_steps > 192`；否则 `None`。切换点是**信息可用性分界**，不由「是否真的取到真实行」决定。`blend_forecasts` 内部拆 `vintage_schema`（只看列结构，允许 0 行）与 `use_real_rows`（逐行判定）；实际使用条数由 `real_steps` / `proxy_steps` 单独报。`build_proxy_bundle()` 无 vintage 分支传「无列的空 DataFrame」作为唯一合法降级哨兵（`vintage_schema=False`）。
- 图表判定只允许读 `ForecastMeta.forecast_vintage_available`，禁止用 `switch_time is None` 反推「无 vintage」。
- **H-1 联动**：`forecast_index(asof, 2880)[192]` 由 v1.2.2 的 `T+3 00:00` 变为 **`T+2 00:00`**；`forecasts()` 的真实值窗口由 `[T+1 00:00, T+2 23:45]` 变为 **`[T 00:00, T+1 23:45]`**。`REAL_FCST_STEPS=192`、`h>192` 强制代理、切换点公式本身、vintage 三态与降级路径全部不变。

### 0.5 索引契约

所有预测、特征、代理、融合结果：`pd.DatetimeIndex`，tz `Asia/Shanghai`，唯一、严格递增、`freq="15min"`，长度 `horizon_steps`；禁止静默 reindex / 截断 / 补齐。

**例外（P1-4）**：`TrainingSet.X / y / sample_mask / anchor_id / target_time` 统一 `RangeIndex`，时间身份由 `anchor_id` + `target_time` 承载；禁止任何 pandas 自动对齐、reindex、去重。

### 0.6 `src/config.py` 单一常量表（v1.2.3 变更项以 `[H]` 标注）

```python
TZ / FREQ / FREQ_DELTA / STEPS_PER_DAY / DEFAULT_HORIZON_DAYS
DEFAULT_HORIZON_STEPS = 2880; REAL_FCST_STEPS = 192; FCST_AGE_SENTINEL = -1
FORECAST_VINTAGE_POLICY = "auto"        # F-09
NAIVE_TIMESTAMP_POLICY  = "localize"    # [新] F-01  "localize" | "reject"
PRECOMPUTE_WINDOWS      = (96, 672, 2688)  # [新] F-04
DATA_DIR / MODEL_DIR / OUTPUT_DIR
CLIP_MIN = None              # [H] H-2：-50.0 -> None，取消输出硬裁剪
CLIP_MIN_CONFIRMED = False   # [H] H-2：True -> False，仅为兼容 M5 现有读取保留，不生效
CLIP_MAX = None              # 不变；H-2 后上下界恒为 None
SEASON_MAP = {1..12 -> 0 dry / 1 normal / 2 wet}   # 12 个月齐备
HORIZON_BUCKETS = ((1,96,1),(97,672,2),(673,1440,3),(1441,2880,4))
LAMBDA_H_PRIOR = 0.0; DA_DRIFT_CLIP_MODE = "asof_rolling_residual"
PROXY_MIN_SAMPLES = 8
TRAIN_ANCHOR_STEP_DAYS = 7; EVAL_ANCHOR_STEP_DAYS = 31
PURGE_LABEL_END_STEPS = 2880  # [H] H-1：2976 -> 2880，= t(2880) = label_end
SPLIT_RATIOS = (0.70,0.15,0.15)
RANDOM_STATE = 42; LGB_PARAMS = {...冻结字典...}
BATTERY_POWER_MW=1.0; BATTERY_CAPACITY_MWH=2.0; ETA_C=ETA_D=0.95
CHARGE_WINDOW_STEPS=8; DISCHARGE_WINDOW_STEPS=8
C_DEG_PER_CHG_MWH=0.0; ORACLE_PROFIT_ELIGIBLE_YUAN=10.0
DAILY_MIN_OBSERVED_RATIO=0.80
HOLIDAY_UNKNOWN = -1                                   # [新] F-13
HOLIDAY_FALLBACK_CALENDAR = {"holidays": (), "makeup_workdays": ()}  # [新]
HOLIDAY_FALLBACK_CALENDAR_PATH = DATA_DIR / "holiday_calendar.csv"    # [新]
SCHEMA_VERSION / FEATURE_SCHEMA_VERSION / CONFIG_VERSION / MODEL_VERSION = "1.2.3"  # [H] H-1/H-2 统一升版
CATEGORICAL_FEATURES = (dow, is_weekend, is_holiday, is_makeup_workday,
                        month, season, h_bucket, is_fcst_real)
```

节假日固定日历（F-13）语义：`is_holiday` / `is_makeup_workday` 值域 `{-1, 0, 1}`，`-1 = 日历未覆盖`；两者同时在 `CATEGORICAL_FEATURES`，LGB 把 `-1` 当独立类别，**不得静默当普通工作日**；不接受空字典兜底以外的编造未来年份法定节假日；权威数据由 `data/holiday_calendar.csv` 提供，缺失即填 `-1` 并在报告声明未覆盖日期数。

配置项分 `prior_fixed` 与 `asof_only`（必须记录 `fit_end <= asof`）。路径解析由 `config._resolve` 统一，相对项目根目录。

**H-2 约束（冻结）**：`config.py` import 期断言 `CLIP_MIN is None and CLIP_MAX is None and not CLIP_MIN_CONFIRMED`；任何把输出裁剪改回来的改动都会在 import 期失败。`ForecastMeta.clip_min / clip_max` 恒 `None`，`clip_changed_count` 恒 0。本模拟环境考核要求「捕获极值」「曲线形态不严重失真」：真实 RT 最低 −100，低于 −50 的点 8244 个、占非空值 19%，硬裁剪会把这 19% 全部截成 −50。**本版不引入训练集 winsorize**（quantile loss 对尾部天然稳健）；如需须升 v1.2.4。

### 0.7 完整 `FEATURE_COLUMNS`（唯一定义在 `src/config.py`，37 列顺序冻结）

```python
FEATURE_COLUMNS = (
  "dow","is_weekend","is_holiday","is_makeup_workday","month","season","h",
  "rt_lag_96","rt_lag_192","rt_lag_672","rt_roll_mean_7d_asof",
  "rt_q10_same_dow_asof","rt_q50_same_dow_asof","rt_q90_same_dow_asof",
  "rt_missing_mask_lag","rt_missing_run_length_asof",
  "da_lag_96","da_proxy",
  "actual_load_asof","act_new_energy_type_0_asof","act_new_energy_type_2_asof",
  "act_new_energy_type_4_asof","act_new_energy_type_12_asof","act_gen_type_1_asof",
  "sys_reserve_type_2_asof","sys_reserve_type_3_asof",
  "fcst_total_gen","fcst_non_market","fcst_new_energy_type_4",
  "fcst_new_energy_type_13","fcst_new_energy_type_14","fcst_water",
  "is_fcst_real","fcst_age","fcst_missing_mask",
  "h_days","h_bucket",
)
```

`features.py` 只做 re-export，禁止复制第二份。任何变更必须同步升级四个版本号。

**H-1 对 37 列的影响（精确）**：列名与列序**一个不变**，但所有 horizon 相关列的**目标时刻**随起点前移 96 步——`h=1` 由 `T+1 00:00` 变为 `T 00:00`，`h_days=(h-1)//96+1` 与 `HORIZON_BUCKETS` 的「第 1 天 / 第 1 桶」现在指 **T+0 当日**（公式本身不变）。`slot` 类确定性索引仍按 D-1 允许，但**查询基准必须是 `<= asof` 的历史信息集**，不得因目标日变成 T 当日就越界读 T 当日实际值（`source_max_time` 断言不变）。

---

## 1 公共类型与完整函数签名（冻结，可直接复制为 stub）

### 1.1 时间与契约工具（`src/config.py` 独家实现）

```python
class LeakageError(RuntimeError): ...
class DataContractError(RuntimeError): ...

def _resolve(data_dir: str | Path) -> Path: ...
def validate_grid(t: pd.Timestamp, label: str) -> pd.Timestamp: ...          # [新] F-02
def validate_asof(asof: pd.Timestamp) -> pd.Timestamp: ...
def validate_timestamp_series(s: pd.Series, label: str) -> pd.Series: ...    # [新] F-01
def parse_table(df: pd.DataFrame, filename: str, value_cols: tuple[str, ...]) -> pd.DataFrame: ...  # [新]
def validate_table(df: pd.DataFrame, filename: str, value_cols: tuple[str, ...]) -> list[str]: ... # [新]
def detect_forecast_vintage(data_dir: str | Path) -> bool: ...                # [新] F-09
def forecast_index(asof: pd.Timestamp, horizon_steps: int = 2880) -> pd.DatetimeIndex: ...
```

`forecast_index` 独家实现；返回长度 `horizon_steps`、`DatetimeIndex(name="valid_time")`、`tz=Asia/Shanghai`、唯一严格递增 15min；**H-1：`idx[0] = asof + 1*FREQ = T 00:00`**（v1.2.2 为 `asof+97*FREQ`）；`idx[2879] = asof + 2880*FREQ = T+29 23:45`；越界抛 `DataContractError`。`validate_asof` 仍要求「自然日 23:45」，**未改**。

### 1.2 异常 re-export

`views.py` / `audit.py` re-export `LeakageError` / `DataContractError`（类对象唯一定义于 config，D-7）；`labels.py` 定义 `LabelAccessError`；`model.py` 定义 `ModelContractError`。

### 1.3 M0 `src/views.py`（完整签名 + F-01/02/03/04/09/11 修订）

```python
def _read_table(path: Path, value_cols: tuple[str, ...]) -> pd.DataFrame: ...

class BaseView:
    def __init__(self, data_dir: str, asof: pd.Timestamp) -> None: ...
    @property
    def forecast_start(self) -> pd.Timestamp: ...

class FeatureView(BaseView):
    def rt(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series: ...
    def da(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series: ...
    def actuals(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...
    def forecasts(self, valid_start: pd.Timestamp, valid_end: pd.Timestamp) -> pd.DataFrame: ...
    def fcst_history(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...
    def asof_rolling(self, column: str, window_steps: int) -> pd.DataFrame: ...
    def precompute(self, anchors: list[pd.Timestamp]) -> None: ...

DataView = FeatureView   # 兼容别名，禁止重新定义第二个类
```

- **构造期物理切片（P2-1）**：RT/DA/actuals 只保留 `datetime <= asof` 的副本；forecast 只保留 `published_at <= asof` 且 `forecast_start <= valid_time <= forecast_start+191*FREQ` 的版本；labels / eval truth 各自独立读原始文件，不进入本对象。
- `_read_table` = `C.parse_table` + `C.validate_table`，错误非空即抛 `DataContractError`；所有 tz/网格/唯一性/排序/D-4 校验同源（F-01/F-03）。
- `rt/da/actuals/fcst_history/forecasts` 的所有 `start/end` 经 `C.validate_grid`（F-02）；`end > asof` 抛 `LeakageError`，**禁止 clamp**；返回独立副本；`rt/da` → `float64 Series`；`actuals` → 8 列 `ACTUALS_COLS`；`fcst_history` → 6 列 `FCST_COLS`、`index.name="valid_time"`。
- **H-1**：`BaseView.forecast_start` 由 `asof + 97*FREQ` 改为 **`asof + 1*FREQ`**（与 `forecast_index(asof)[0]` 严格一致）。RT/DA/actuals 的物理切片仍为 `datetime <= asof`，**一条未动**；`FeatureView` 不知道数据是否被离线清洗过（见 `docs/CLEANING.md`）。
- `forecasts()`：`index` 唯一严格递增、`columns == list(FCST_COLS)+["published_at"]`；每 `valid_time` 单版本；无可见版本的时刻**不返回该行**（由 M2 整行回退）；无 vintage 直接抛 `DataContractError`；请求越出 **`[T 00:00, T+1 23:45]`**（= `[forecast_start, +191*FREQ]`）抛 `LeakageError`，不 clamp（D-9）。
- `asof_rolling(column, window_steps)`：`columns == ["value","valid_count","fit_end"]`，dtype `float64/int64/datetime64[ns, Asia/Shanghai]`；`index` 共 `window_steps` 行、右端点 `asof`、全部 `<= asof`；**M3 只允许消费 `.iloc[-1]`**；缓存键 `(asof, column, window_steps)`；**F-04：必须优先读 `precompute()` 缓存并返回副本**，未命中才实时计算。
- `precompute(anchors)`：**F-04：遍历 `_INTERNAL_COLS`（rt/da/8 个 actuals）× `PRECOMPUTE_WINDOWS`** 填缓存；任一 anchor `> self.asof` 抛 `LeakageError`；返回 `None`，不暴露内部对象。
- `_load_all` 三态与 `groupby(...).tail(1)` 禁止 `sort_values`（F-03/F-11），输入顺序由 `validate_table` 保证。

### 1.4 M1 `src/audit.py` / `scripts/audit_full.py`（F-07/F-08/F-09 修订）

```python
@dataclass
class AuditResult:
    fit_end: pd.Timestamp
    row_count: dict[str, int]
    time_range: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    duplicate_datetime_count: dict[str, int]
    duplicate_version_count: dict[str, int]
    ordering_violation_count: dict[str, int]        # [新] F-07
    multi_version_time_count: int                  # [新] F-07
    invalid_interval_count: dict[str, int]
    missing_rate_per_column: dict[str, float]
    valid_count_per_column: dict[str, int]
    rt_missing_rate_by_observed_price_quantile: dict[str, float]
    rt_observed_price_range: tuple[float, float] | None
    missing_by_calendar: pd.DataFrame
    missing_by_slot: pd.DataFrame
    missing_adjacent_price: pd.DataFrame
    forecast_vintage_available: bool
    vintage_backfill_violation_count: int
    schema_errors: list[str]
    warnings: list[str]

@dataclass
class FullAuditResult:
    generated_at: pd.Timestamp
    full_time_range: tuple[pd.Timestamp, pd.Timestamp]
    rt_full_price_range: tuple[float, float] | None
    missing_rate_full: dict[str, float]
    rt_missing_by_full_price_quantile: dict[str, float]
    seasonal_missing: pd.DataFrame
    diagnostics: dict[str, object]

def audit_asof(data_dir: str, asof: pd.Timestamp) -> AuditResult: ...
# scripts/audit_full.py —— 物理移出 src/，不进预测依赖图
def audit_full(data_dir: str) -> FullAuditResult: ...
```

- `audit_asof` 只检查 `<= asof` 的统计量（`fit_end <= asof`），但**契约校验在 asof 截断前的全表执行**（F-08）；与 FeatureView 共用 `C.parse_table` / `C.validate_table` / `C.detect_forecast_vintage`（F-09），违规写进 `schema_errors` **而非抛错**（诊断定位不变）。
- **F-07**：forecast 的合法多版本不计入 `duplicate_datetime_count`（恒 0），另由 `duplicate_version_count` 记复合键重复、`multi_version_time_count` 记合法多版本时刻数；`ordering_violation_count` 独立报告顺序违例，`invalid_interval_count` 不排序计算。
- **F-08**：D-4 违例从 `warnings` **升级进 `schema_errors`**，`vintage_backfill_violation_count` 全表统计；`main.py` 第 2 步对 `schema_errors` 非空即 `raise DataContractError`。独立审计不再与 View 给出相反结论。
- `audit_full()` 返回独立类型，禁止被 M2–M5 **及 `main.py`** 导入；离线 coerce 必须在 `diagnostics["coerced_value_count"]` 报数。

### 1.5 M2 `src/proxies.py`（F-05/F-06 修订）

```python
@dataclass
class ProxyMeta:
    source: str; fit_end: pd.Timestamp; valid_count: int
    fallback_used: bool; note: str

@dataclass
class BlendResult:
    fcst: pd.DataFrame; is_fcst_real: pd.Series; fcst_age: pd.Series
    fcst_missing_mask: pd.DataFrame; real_steps: int; proxy_steps: int
    switch_time: pd.Timestamp | None

@dataclass
class ProxyBundle:
    asof: pd.Timestamp                 # P0-4
    horizon_steps: int
    da: pd.Series; fcst: pd.DataFrame
    is_fcst_real: pd.Series; fcst_age: pd.Series
    fcst_missing_mask: pd.DataFrame
    forecast_switch_time: pd.Timestamp | None
    forecast_vintage_available: bool
    meta: dict[str, ProxyMeta]
    @property
    def fcst_missing_mask_compressed(self) -> pd.Series: ...   # any(axis=1).astype("int8")

def da_proxy(view: FeatureView, horizon_steps: int = 2880) -> tuple[pd.Series, ProxyMeta]: ...
def fcst_proxy(view: FeatureView, horizon_steps: int = 2880) -> tuple[pd.DataFrame, dict[str, ProxyMeta]]: ...
def _validate_real(real: pd.DataFrame, asof: pd.Timestamp, idx: pd.DatetimeIndex) -> None: ...  # [新] F-05
def blend_forecasts(real: pd.DataFrame, proxy: pd.DataFrame, asof: pd.Timestamp,
                    horizon_steps: int = 2880) -> BlendResult: ...
def build_proxy_bundle(view: FeatureView, horizon_steps: int = 2880) -> ProxyBundle: ...
```

- 所有代理 `index == forecast_index(asof, horizon_steps)`；`fcst_proxy` / `BlendResult.fcst` 列序严格 `== FCST_COLS`；`ProxyBundle.asof == view.asof`；所有 `ProxyMeta.fit_end <= asof`。
- `da_proxy`：`Template(h) + LAMBDA_H_PRIOR*Δ_recent`，限幅由 `<= asof` 的 DA 历史滚动残差确定（P1-1 固定先验，取消历史标签校准链）；Template 近零/为负仍可执行加性漂移。
- `fcst_proxy`：6 列各自独立，近 8 周同 `dow`/工作日·周末/slot 均值，只用 `valid_time <= asof` 的历史 `fcst_history()`；不足回退同刻均值，仍不足 NaN。
- **F-05 `_validate_real`**：`real` 不得为 `None`；「无列 0 行」是 `build_proxy_bundle()` 无 vintage 的唯一合法降级哨兵；否则列序必须 `== FCST_COLS + ["published_at"]`（允许 0 行），index 必须 `DatetimeIndex` / `Asia/Shanghai` / 唯一 / 严格升序，`published_at` 必须 `datetime64[ns, TZ]`，全表 `published_at <= valid_time` 且 `<= asof`，`valid_time` 落在 `[forecast_start, +191*FREQ]`；违规抛 `DataContractError` / `LeakageError`。
- **H-1 联动（M2 零代码改动）**：`da_proxy` / `fcst_proxy` / `blend_forecasts` / `build_proxy_bundle` 全部通过 `C.forecast_index()` 取目标 idx，起点自动变为 T 00:00；`build_proxy_bundle()` 的真实段 hi 仍取 `idx[min(192, horizon_steps)-1]`，即现在的 `[T 00:00, T+1 23:45]`；`switch_time` 仍为 `idx[192]`，值由 T+3 00:00 变为 **T+2 00:00**。所有 `ProxyMeta.fit_end <= asof`、历史模板只用 `<= asof` 的约束**不变**。
- **F-06**：`vintage_schema`（列结构，允许 0 行）决定 `switch_time`；`use_real_rows` 逐行判定。`h<=192` 且该时刻有可见真实值 → 真实；任一列缺失 → **整行六列全代理**；`h>192` 强制代理。`is_fcst_real∈{0,1}`；`fcst_age = floor((asof-published_at)/FREQ)`，代理为 `-1`；`fcst_missing_mask` 6 列，代理段全 1；M3 单列压缩口径 `mask_df.any(axis=1).astype("int8")`。

### 1.6 M3 `src/features.py`（F-13 唯一改动）

```python
@dataclass
class FeatureMeta:
    asof: pd.Timestamp
    feature_schema_version: str
    horizon_steps: int
    source_max_time: dict[str, pd.Timestamp | None]
    historical_source_max_time: pd.Timestamp
    slot_indexed_columns: tuple[str, ...]
    holiday_calendar_coverage: tuple[pd.Timestamp, pd.Timestamp] | None
    holiday_fallback_dates: tuple[pd.Timestamp, ...]
    categorical_features: tuple[str, ...]

@dataclass
class FeatureResult:
    X: pd.DataFrame
    meta: FeatureMeta

def build_features(view: FeatureView, asof: pd.Timestamp, proxies: ProxyBundle,
                   horizon_steps: int = 2880) -> FeatureResult: ...
```

- 断言 `view.asof == asof`、`proxies.asof == asof`、`proxies.horizon_steps == horizon_steps`；`X.index == forecast_index`，`X.columns == FEATURE_COLUMNS`（37 列顺序冻结）；缺失保留 NaN，禁止插值；禁止 `DataFrame.attrs` 作为唯一元数据通道。
- 历史特征**信息集固定于 asof**：允许按目标日历 / `slot` 确定性索引（D-1），禁止以未来目标时刻 `t` 为基准查询 RT/DA/actuals；断言 `max(source_time) <= asof`。
- **F-13 节假日**：`chinese_calendar` 版本锁定；调休工作日优先于周末；`is_holiday` / `is_makeup_workday` 值域 `{-1,0,1}`，`-1 = 日历未覆盖`（两者同时为 `-1` 不算冲突）；不支持年份**不抛异常**，改用 `HOLIDAY_FALLBACK_CALENDAR` / `..._PATH`，把**本次 2880 行中实际命中未覆盖的目标日期**（去重升序）记入 `FeatureMeta.holiday_fallback_dates`，`holiday_calendar_coverage` 填已覆盖与 fallback 覆盖的并集边界（全未覆盖填 `None`）；`CATEGORICAL_FEATURES` 必须传给 LGB（D-2）。
- `fcst_missing_mask` 单列 = `proxies.fcst_missing_mask_compressed`；`season` / `h_bucket` 整数编码；`h_days=(h-1)//96+1`。
- **H-1 对 M3 的约束**：`X.index` 必须等于 `C.forecast_index(asof, horizon_steps)`（自动变为 T 00:00 起），**禁止**在 `features.py` 内硬编码 `+97*FREQ` 或任何自然语言推导的起点。`h=1..96` 现在是 T+0 当日，但所有历史特征仍须满足「信息集固定于 asof」与 `max(source_time) <= asof`（D-1 / D-12）：**T 当日 RT/DA/actuals 不得进入特征计算**。37 列列序、dtype、`FeatureMeta` 字段全部不变。

### 1.7 M4（G-1 / G-2 修订）

```python
# src/labels.py
class LabelAccessError(RuntimeError): ...
class LabelView:
    def __init__(self, data_dir: str) -> None: ...
    def labels(self, asof: pd.Timestamp, horizon_steps: int = 2880) -> pd.Series: ...
    def label_index(self, asof: pd.Timestamp, horizon_steps: int = 2880) -> pd.DatetimeIndex: ...
    def label_coverage(self) -> tuple[pd.Timestamp, pd.Timestamp]: ...   # [新] G-1

# src/split.py
@dataclass
class SplitResult:
    train_anchors: list[pd.Timestamp]; eval_anchors: list[pd.Timestamp]
    test_anchors: list[pd.Timestamp]; train_label_end_max: pd.Timestamp
    eval_forecast_start_min: pd.Timestamp; test_forecast_start_min: pd.Timestamp
    asof_range: tuple[pd.Timestamp, pd.Timestamp]
    train_anchor_overlap_ratio: float; independent_anchor_count: int
    config_version: str
def make_split(data_dir: str, anchor_step_days: int = 7, train_ratio: float = 0.70,
               eval_ratio: float = 0.15, purge_days: int = 30) -> SplitResult: ...

# src/dataset.py
@dataclass
class TrainingSet:
    X: pd.DataFrame; y: pd.Series; sample_mask: pd.Series
    anchor_id: pd.Series; target_time: pd.Series
    feature_meta: dict[pd.Timestamp, FeatureMeta]
    missing_rate_per_anchor: dict[pd.Timestamp, float]
    total_missing_rate: float; effective_sample_count: int
def build_training_set(data_dir: str, split: SplitResult,
                       feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
                       horizon_steps: int = 2880) -> TrainingSet: ...

# src/model.py
class ModelContractError(RuntimeError): ...
class QuantileLGB:
    def __init__(self, quantile: float, feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
                 random_state: int = 42) -> None: ...
    def fit(self, X: pd.DataFrame, y: pd.Series, sample_mask: pd.Series | None = None) -> "QuantileLGB": ...
    def predict(self, X: pd.DataFrame) -> pd.Series: ...
    def save(self, path: str) -> str: ...
    @classmethod
    def load(cls, path: str) -> "QuantileLGB": ...
@dataclass
class ModelBundle:
    p10: QuantileLGB; p50: QuantileLGB; p90: QuantileLGB
    feature_columns: tuple[str, ...]
    trained_asof_max: pd.Timestamp; trained_label_end_max: pd.Timestamp
    data_schema_version: str; feature_schema_version: str
    config_version: str; model_version: str
    def save(self, model_dir: str = str(MODEL_DIR)) -> str: ...
    @classmethod
    def load(cls, model_dir: str = str(MODEL_DIR)) -> "ModelBundle": ...
def train(data_dir: str, split: SplitResult, model_dir: str = str(MODEL_DIR)) -> ModelBundle: ...
```

#### G-1：`LabelView.label_coverage()` 语义（冻结）

```python
def label_coverage(self) -> tuple[pd.Timestamp, pd.Timestamp]: ...
```

- 返回 `(first_label_time, last_label_time)`，均为 `pd.Timestamp`、`tz=Asia/Shanghai`、15 min 对齐、`first <= last`，表示 `target_rt_price.csv` 中**存在索引行**的时间闭区间端点。
- **只返回两个时间标量，不返回任何价格数值、Series 或 DataFrame**；因此不违反 D-6「`split.py` 不得读取标签数值」。
- 构造时按 §0.3 的 `C.parse_table` / `C.validate_table` 校验 RT 表后取 `datetime` 列的 `min()` / `max()`；**价格 NaN 行仍算存在索引行**，不影响边界。因 §0.3 保证唯一 datetime 序列相邻差 `== FREQ`，闭区间内每个 15 min 网格点均有索引行；中间空洞在构造期已被 `validate_table` 判为契约违规，本方法不另行报告。
- 文件为空或契约校验失败 → 抛 `LabelAccessError`（`RuntimeError` 子类）；不得静默返回 `(NaT, NaT)`。
- **`make_split()` 的唯一合规用法**（锚点生成主体仍是 `split.py`，不新增 config 业务函数、不重开「`make_split()` 为唯一锚点切分与 purge 执行主体」的裁决）：
  ```
  first, last = LabelView(data_dir).label_coverage()
  候选 asof：自然日 23:45，间隔 anchor_step_days，升序，且满足
             asof >= first  AND  asof + PURGE_LABEL_END_STEPS * FREQ <= last
             （H-1：PURGE_LABEL_END_STEPS = 2880，末点 = T+29 23:45）
  逐个再调 label_index(asof, horizon_steps) 确认 2880 点索引覆盖（NaN 允许）
  ```
- **明确禁止**：`split.py` 直接读 RT CSV；访问 `LabelView._df` 等私有字段；调用 `LabelView.labels()`；借 `FeatureView` 绕过（FeatureView 按 asof 物理切片，看不到未来标签）。
- **明确不新增** `MIN_HISTORY_DAYS` 之类早期锚点过滤常量：历史窗口不足不构成锚点剔除理由，按 M2 的 `fallback_used=True` 与 M3 的 NaN 传播契约处理（F-12 反例已测），本版不重开架构。
- §3 依赖表同步放宽为「`split.py` 可调用 `label_index()` 与 `label_coverage()`，仍不得调用 `labels()`」。

#### G-2：`ModelBundle` 磁盘布局（冻结）

一个 bundle 目录内**恰好 4 个文件**，文件名逐字固定，禁止增加任何第五个文件：

```
<model_dir>/
  p10.txt          # LightGBM Booster 原生文本，quantile alpha=0.1
  p50.txt          # LightGBM Booster 原生文本，quantile alpha=0.5
  p90.txt          # LightGBM Booster 原生文本，quantile alpha=0.9
  metadata.json    # UTF-8 JSON，字段见下表
```

- 三个 `.txt` 由 `QuantileLGB.save(path)` 各自写入（`Booster.save_model()` 原生文本，无额外包装），`QuantileLGB.load(path)` 各自读回；**不得把元数据写进 `.txt`，不得用 pickle / joblib 替代**。
- `metadata.json`（`json.dump(..., ensure_ascii=False, sort_keys=True, indent=2)`）必填字段：

| 字段 | 类型 | 取值 |
|---|---|---|
| `model_version` | str | `config.MODEL_VERSION` |
| `data_schema_version` | str | `config.SCHEMA_VERSION` |
| `feature_schema_version` | str | `config.FEATURE_SCHEMA_VERSION` |
| `config_version` | str | `config.CONFIG_VERSION` |
| `feature_columns` | list[str] | `list(FEATURE_COLUMNS)`，37 项，**顺序敏感** |
| `categorical_features` | list[str] | `list(CATEGORICAL_FEATURES)` |
| `quantiles` | dict | `{"p10": 0.1, "p50": 0.5, "p90": 0.9}` |
| `lgb_params` | dict | `config.LGB_PARAMS` 快照（基础参数；三个 alpha 由 `quantiles` 记录） |
| `model_files` | dict | `{"p10": "p10.txt", "p50": "p50.txt", "p90": "p90.txt"}` |
| `trained_asof_max` | str | ISO 8601，带 `+08:00` 偏移 |
| `trained_label_end_max` | str | ISO 8601，带 `+08:00` 偏移 |
| `random_state` | int | `config.RANDOM_STATE` |
| `saved_at` | str | ISO 8601，带 `+08:00` 偏移 |

- 时间戳序列化统一 `ts.isoformat()`；反序列化 `pd.Timestamp(s)` 后必须 tz-aware 且 `tz_convert(TZ)`，naive 字符串抛 `ModelContractError`。`trained_label_end_max` 是 `forecast()` 训练边界断言（P2-3）的唯一读取来源。
- **原子保存**：在目标目录同父目录下建 `.{name}.tmp-{uuid}` 临时目录 → 写满 4 文件 → 逐文件 flush + fsync → 若目标已存在先 `os.replace(target, target + ".bak")` → `os.replace(tmp, target)` → 删除 `.bak`。任一步异常须清理临时目录、并在已移走时把 `.bak` 还原，**原目录保持不变，绝不出现只写入一部分的 bundle**。`save()` 返回 `str(model_dir)`。
- **`ModelBundle.load()` 校验顺序**（任一步失败抛 `ModelContractError`，禁止静默加载）：
  1. 目录存在且 4 个文件齐备；
  2. `metadata.json` 可解析、必填字段齐备、时间戳 tz-aware；
  3. 四个版本号逐字等于当前 `config` 对应常量；
  4. `feature_columns == list(FEATURE_COLUMNS)`（顺序敏感）；
  5. `model_files` 的值恰好为三个固定文件名；
  6. 三个 `.txt` 均可由 `lightgbm.Booster(model_file=...)` 加载，且各自 `num_feature() == 37`、列顺序与 metadata 一致；
  7. 用 metadata 回填 `ModelBundle` 全部字段并返回。
- 禁止加载缺少 `metadata.json` 的旧目录；禁止从 `DataFrame.attrs`、环境变量、模块级字典读取元信息。

规则更新（H-1）：purge 唯一由 `make_split()` 执行，**`label_end(a) = a + 2880*FREQ`**（v1.2.2 为 `a + 2976*FREQ`，因 `t(2880)` 由 `asof+2976*FREQ` 前移为 `asof+2880*FREQ`）；`train_label_end_max < min(eval_anchor.asof)` 与 `max(label_end(eval)) < min(test_anchor.asof)` **两处严格小于不变**；`purge_days=30` 恰好等于 2880 步；eval/test 锚点默认 ≥31 天不变；`split.py` 只调 `LabelView.label_index()` 与 `LabelView.label_coverage()`（D-6 / G-1）；`TrainingSet` 用 `RangeIndex` + 纯位置拼接；`QuantileLGB` 三模型 pinball、`categorical_feature=CATEGORICAL_FEATURES`、只喂 mask=True 且 y 有限的样本；`ModelBundle` 按 G-2 四文件布局原子保存 + 逐项版本校验。

### 1.8 M5 `src/forecast.py`（签名不变）

```python
@dataclass
class ForecastMeta:
    asof: pd.Timestamp; forecast_start: pd.Timestamp; horizon_steps: int
    model_version: str; config_version: str; feature_schema_version: str
    forecast_vintage_available: bool
    real_forecast_steps: int; proxy_forecast_steps: int
    forecast_switch_time: pd.Timestamp | None
    clip_min: float | None; clip_max: float | None
    quantile_crossing_count_before_fix: int
    p50_altered_count: int; p50_altered_max_abs: float
    clip_changed_count: int
    source_max_time: dict[str, pd.Timestamp | None]

def predict_quantiles(X: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame: ...
def forecast(asof: pd.Timestamp, bundle: ModelBundle, data_dir: str = str(DATA_DIR),
             horizon_steps: int = 2880) -> tuple[pd.DataFrame, ForecastMeta]: ...
```

规则更新（H-1 / H-2）：起始断言 `asof > bundle.trained_label_end_max`（P2-3）；保 P50 原值的夹逼修复；**H-2：取消 clip，`pred` 即夹逼后的原值，不做任何上下界截断**，`ForecastMeta.clip_min / clip_max` 恒 `None`、`clip_changed_count` 恒 0；`pred` 固定 `["p10","p50","p90"]`、无 NaN/±inf、单调；`source_max_time` 唯一来自 `FeatureResult.meta`；`forecast_switch_time` 来自 `ProxyBundle`；**H-1**：`forecast_start = expected_index[0]` 由 T+1 00:00 变为 **T 00:00**。`forecast()` 唯一读取 `C.forecast_index()` 作为 `expected_index`，禁止硬编码 `+97*FREQ`。

### 1.9 M6（G-3 修订）

```python
# src/eval_truth.py
class EvalTruthView:
    def __init__(self, data_dir: str) -> None: ...
    def truth(self, asof: pd.Timestamp, horizon_steps: int = 2880) -> pd.Series: ...

# src/evaluate.py
@dataclass class DailyTradeResult: ...      # 字段同 v1.2
def settle_daily_trade(prices: pd.Series, charge_indices: list[pd.Timestamp],
    discharge_indices: list[pd.Timestamp], eta_c: float = ETA_C, eta_d: float = ETA_D,
    power_mw: float = BATTERY_POWER_MW, capacity_mwh: float = BATTERY_CAPACITY_MWH,
    c_deg_per_chg_mwh: float = C_DEG_PER_CHG_MWH) -> DailyTradeResult: ...
def select_p50_windows(pred: pd.DataFrame, trade_date: pd.Timestamp) -> tuple[list, list, bool]: ...
def select_quantile_windows(pred: pd.DataFrame, trade_date: pd.Timestamp) -> tuple[list, list, bool]: ...
def select_oracle_windows(rt_true: pd.Series, trade_date: pd.Timestamp) -> tuple[list, list, bool]: ...
@dataclass class CaptureResult: ...        # 字段同 v1.2
def capture_ratio(pred: pd.DataFrame, rt_true: pd.Series, decision: str = "p50") -> CaptureResult: ...
def aggregate_capture(results: list[CaptureResult]) -> CaptureResult: ...
@dataclass class AnchorCurves: ...
@dataclass class SplitMetrics: ...
@dataclass class EvaluateResult: ...       # 含 by_split，无 plot_path
def evaluate(predictions: dict[pd.Timestamp, pd.DataFrame], split: SplitResult,
             data_dir: str, decision_modes: tuple[str, ...] = ("p50","quantile"),
             *, forecast_meta: dict[pd.Timestamp, ForecastMeta]) -> EvaluateResult: ...   # [新] G-3

# src/plotting.py
def plot_anchors(result: EvaluateResult, out_path: str) -> str: ...
```

#### G-3：`ForecastMeta` 传递通道（冻结）

`forecast_meta` 为 **keyword-only、必填、无默认值**；保留原四个参数的位置与默认值，`main.py` 与测试只需追加一次关键字传参，`predictions` 的类型契约不变。

- **唯一来源**：`forecast()` 返回的 `ForecastMeta`。`evaluate()` **不得调用 `forecast()` 重新生成**（§3 ③ / P2-4），不得从 `audit_full()`、环境变量、模块级注册表、`DataFrame.attrs` 或 `predictions` 的 value 隐式取回。`evaluate.py` 对 `forecast.py` 的依赖仍严格限定为「仅类型导入 `ForecastMeta`」。
- **入口断言**（任一失败抛 `DataContractError`，禁止静默丢弃或补默认 meta）：
  1. `set(forecast_meta) == set(predictions) == set(split.eval_anchors) | set(split.test_anchors)`；
  2. 每个 `meta.asof == key`；`meta.horizon_steps == len(predictions[key])`；
  3. `predictions[key].index.equals(forecast_index(key, meta.horizon_steps))`；
  4. `predictions[key].columns == ["p10","p50","p90"]`。
- **回填链路**：`EvaluateResult.forecast_meta` 直接由入参回填（不是 evaluate 重新生成）；`SplitMetrics.curves[asof].meta` 取 `forecast_meta[asof]`；`plot_anchors` 的切换点标注仍只来自该 meta 的 `forecast_switch_time`（§1.9 图表规则），不另开通道。
- **`main.py` 配合**（§4.6）：第 7 步逐锚点 `pred, meta = forecast(asof, bundle, data_dir)` 后同时写 `predictions[asof] = pred` 与 `forecast_meta[asof] = meta`；第 8 步 `evaluate(predictions, split, data_dir, forecast_meta=forecast_meta)`，`decision_modes` 保持默认。C 侧除 F-08 一行外新增这两处累积 + 一次传参，**不改任何其他模块签名**。

规则更新（H-1 / H-2）：SOC 电网侧方程 `SOC_{t+1}=SOC_t+η_c·E_c,grid−E_d,grid/η_d`；门控 `Spread = η_cη_d·P̄_dis − P̄_chg − C_DEG_PER_CHG_MWH > 0`；负价带符号且**不得裁剪**（H-2）；`oracle_same_rule` 不称理论上限；capture 分子分母同批 eligible 日；eval/test 分开报；画图只消费 `by_split[*].curves`，切换点只来自 meta，无 vintage 时标「全 horizon 使用代理」。
- **H-1 评估区间（对应本模拟环境考核口径）**：「整体外推期间」= **全部 2880 点，含 T+0 当日 96 点**（T 00:00 ~ T+29 23:45）。`EvalTruthView.truth()` 必须返回与 `forecast_index` 完全一致的 2880 点真值；`mae_by_horizon` / capture / 结算按此区间计算，不得丢弃 T 当日。`trade_date` 分组必须包含 T 当日且 `pd.date_range(day, periods=96)` 不越界。
- **H-1 唯一硬编码修正点**：`evaluate.py::capture_ratio()` 内 `anchor_id = rt_true.index[0] - 97 * C.FREQ_DELTA` 必须改为 **`rt_true.index[0] - C.FREQ_DELTA`**（否则 anchor_id 偏移 96 步）。G-3 入口断言 `predictions[key].index.equals(forecast_index(key, meta.horizon_steps))` 与 `meta.forecast_start` 自动跟随，不需改文本。
- **H-2**：`evaluate.py` / `plotting.py` 不得对 `pred` 或真值做任何 `-50` 边界截断；报错文案里的 `v1.2.2` 统一改 `v1.2.3`。

---

## 2 模块规则

1. **M0**：构造期物理切片；`end > asof` 抛 `LeakageError`；所有请求边界过 `validate_grid`；输入顺序禁止静默排序；`FeatureView` 是唯一具体视图类；`asof_rolling` 必须读 `precompute` 缓存。
2. **M1**：`audit_asof()` 只进训练/预测前质检；契约校验在截断前全表执行，D-4 违例进 `schema_errors`；`audit_full()` 物理位于 `scripts/`，`main.py` 亦不得导入。
3. **M2**：所有模板 / 漂移 / 限幅参数仅由 `<= asof` 数据计算；`ProxyMeta.fit_end <= asof`；`build_proxy_bundle()` 是 M3 获取代理的唯一通道；`real` 入口断言不得绕过。
4. **M3**：输出 `FeatureResult`；历史信息集固定 asof（H-1 后 T 当日仍不可见）；37 列顺序冻结；节假日历未覆盖填 `-1`；元数据走 `FeatureMeta`；禁止硬编码 `+97*FREQ`。
5. **M4**：锚点只来自 `SplitResult`；标签只经 `labels.py`；`split.py` 只取 `label_index()` / `label_coverage()` 两个非数值接口（G-1）；`label_end(a)=a+2880*FREQ`（H-1）；`RangeIndex` + 位置断言；三模型 + `ModelBundle` 按 G-2 四文件布局保存并校验，四个版本号 `1.2.3`。
6. **M5**：训练边界断言；保 P50 夹逼；**H-2 无 clip**（输出不截断）；输出 `(pred, ForecastMeta)`；`forecast_start = forecast_index(asof)[0] = T 00:00`。
7. **M6**：`oracle_same_rule` 口径声明；eval/test 分开；整体区间含 T+0 当日 96 点（H-1）；画图只消费 `AnchorCurves`。
8. 所有模块不得通过全局变量共享预测数据、标签或 View 对象；不得 import 其他模块下划线开头的内部函数。

---

## 3 依赖图与静态检查

| 模块 | 可以 import |
|---|---|
| `config.py` | 标准库、pandas、numpy（不得 import 任何 `src.*`） |
| `views.py` / `audit.py` / `labels.py` / `eval_truth.py` | `config.py` |
| `proxies.py` | `config.py`, `views.py` |
| `features.py` | `config.py`, `views.py`, `proxies.py` |
| `split.py` | `config.py`, `views.py`, `labels.py`（仅 `label_index()` / `label_coverage()`，D-6 / G-1） |
| `dataset.py` | `config.py`, `views.py`, `proxies.py`, `features.py`, `labels.py`, `split.py` |
| `model.py` | `config.py`, `features.py`, `dataset.py`, `split.py` |
| `forecast.py` | `config.py`, `views.py`, `proxies.py`, `features.py`, `model.py` |
| `evaluate.py` | `config.py`, `eval_truth.py`, `split.py`, `forecast.py`（仅类型导入） |
| `plotting.py` | `evaluate.py`, `forecast.py`（仅类型） |
| `main.py` | 所有公开入口，**不含 `scripts/audit_full.py`** |
| `scripts/audit_full.py` | `src.config`, `src.audit.FullAuditResult` |
| `tests/fixtures.py` | `src.config`（F-10 同源） |

CI 静态检查（失败即阻断）：① `features/proxies/forecast` 依赖闭包不含 `labels.py`；② `features/proxies/dataset/forecast` 不含 `eval_truth.py`；③ `evaluate.py` 不得调用 `LabelView` / `forecast()`；④ `audit_full` 不进入 M2–M5 **及 `main.py`**；⑤ `features.py` 不得直接读 CSV；⑥ `split.py` 不得引用 `LabelView.labels()`、不得读 RT CSV、不得访问 `LabelView` 私有字段（G-1）；⑦ `forecast.py` 不得现场训练；⑧ 只允许 import 本文档列出的公开符号；⑨ `main.py` 第 8 步必须显式传 `forecast_meta`，`evaluate.py` 不得调用 `forecast()` 或读 `DataFrame.attrs`（G-3）。

---

## 4 仓库、fixture、测试与编排

### 4.1 仓库布局

```
jiewuji/
  docs/interface-v1.2.md
  data/                       # 4 张 CSV，不入库
  artifacts/models/  artifacts/outputs/
  src/__init__.py  config.py  views.py  audit.py  proxies.py  features.py
      labels.py  eval_truth.py  split.py  dataset.py  model.py
      forecast.py  evaluate.py  plotting.py
  scripts/__init__.py  audit_full.py
  tests/__init__.py  fixtures.py  test_m0m2.py  test_m3m4.py  test_m5m6.py
  main.py  requirements.txt  .gitignore
```

所有模块使用包绝对导入 `from src.config import ...`；`data_dir` 默认相对项目根目录。

### 4.2 共享 fixture（`tests/fixtures.py`，A 负责；F-10 修订）

```python
def synthetic_data_dir(tmp_path, days: int = 463,
    start: str = "2025-01-01 00:00:00+08:00",
    with_forecast_vintage: bool = True, revision_versions: bool = True,
    backfill_violation: bool = False, naive_timestamps: bool = False) -> str: ...
def validate_schema(data_dir: str) -> list[str]: ...
```

生成规则同 v1.2，另支持 `naive_timestamps` 与 `backfill_violation` 反例。`validate_schema()` **必须调用 `C.parse_table` + `C.validate_table`**（F-10 同源），覆盖：必需列与文件列数（2/2/9/7|8）、`datetime` 与 `published_at` 解析及 15 min 网格、`published_at <= valid_time`、forecast 复合键排序与唯一性、网格连续性、数值 dtype。返回错误列表，不抛；**仅作 fixture 自检，运行时合格性唯一以 `FeatureView` 构造为准**。

### 4.3 最低自测

| 模块 | 必须通过 |
|---|---|
| M0 | 正常历史读取、越界抛错、网格请求拒绝、naive localize/reject、vintage 过滤、D-4 硬失败、复合键排序/连续性、重复键报错、物理切片不变性、precompute 缓存命中 |
| M1 | 缺失率、重复时间、间隔异常、顺序违例、多版本计数、字段缺失、`fit_end <= asof`、D-4 进 `schema_errors` |
| M2 | DA 代理、forecast 代理、真实/代理切换、0 行 real 切换点、整行回退、无 vintage 降级、real 入口断言、历史为空传播 |
| M3–M6 | 同 v1.2（37 列列序、purge、SOC、保 P50 夹逼、capture 分母、多锚点图） |
| G-1 | `label_coverage()` 端点 tz/网格/顺序正确；`make_split()` 仅凭该方法 + `label_index()` 生成的锚点满足 `asof + 2880*FREQ <= last`（H-1）；读 CSV / 访问私有字段被 CI 拦截 |
| G-2 | 四文件齐备、`metadata.json` 字段完整、缺任一文件或版本不匹配时 `load()` 抛错、save→load 往返后 `trained_label_end_max` 可被 `forecast()` 消费、中断写入不产生半份 bundle |
| G-3 | 缺 `forecast_meta` 时调用签名报错；key 集合不一致 / `meta.asof` 不匹配 / 预测 index 不一致均抛 `DataContractError`；`EvaluateResult.forecast_meta` 与 `curves[*].meta` 逐锚点同源 |
| H-1 | `forecast_index(asof)[0] == asof+FREQ`（T 00:00）、`[95]==asof+96*FREQ`、`[96]==asof+97*FREQ`、`[2879]==asof+2880*FREQ`（T+29 23:45）；`ForecastMeta.forecast_start` 同步；`label_end(a)==a+2880*FREQ`；两处 purge 严格小于；`EvalTruthView.truth()` 覆盖 T 当日 96 点；整体 MAE 用满 2880 点 |
| H-2 | `CLIP_MIN/CLIP_MAX is None`、`CLIP_MIN_CONFIRMED is False`；`ForecastMeta.clip_min/clip_max` 恒 `None`、`clip_changed_count==0`；构造 −100 的 p10/p50/p90 时输出不被抬到 −50；import 期断言不可被绕过 |
| H-3 | `tests/test_clean.py` 12 项（DA mask_proxy、长段保留 NaN、尖峰∩稳健 z、负价不裁剪、契约 round-trip），见 `docs/CLEANING.md` |

### 4.4 发布阻断防泄漏测试（17 项，同 v1.2；另加 F-01~F-13 契约反例）

原 17 项不变（越界抛错、vintage 过滤、修改未来数据特征值不变、`h>192` 无真实标记、`make_split` purge、依赖闭包、历史来源时间、D-4 硬断言、`forecast` 训练边界）。新增反例：vintage disable 不读真实 forecast；同一 `valid_time` 多版本可见性边界；单列缺失整行回退；RT 历史不足缺失传播；乱序/非网格；audit↔View 一致性；`policy=require` 缺列双抛；0 行 real 切换点；缓存命中；`validate_schema` 覆盖全部契约项。v1.2.2 另加 3 项：`forecast_meta` 缺传被 `main.py` 入口阻断；修改 `ForecastMeta.forecast_switch_time` 后图上标注同步变化（证明未走行号猜测）；删除 `metadata.json` 后 `ModelBundle.load()` 拒绝加载。v1.2.3 另加 4 项：把 T 当日 RT 真实值改成任意数后 `FeatureView.rt()/actuals()` 与 `build_features()` 输出逐位不变（证明 H-1 未放宽物理切片）；`forecast_index(asof)[0]` 断言为 T 00:00；`pred` 含 −100 时不触发任何裁剪；`PURGE_LABEL_END_STEPS` 与 `label_end(a)` 一致且两处 purge 严格小于仍成立。

### 4.5 `requirements.txt`

锁定同一份：Python 3.11、pandas、numpy、lightgbm、scikit-learn、chinese-calendar、matplotlib、pytest。

### 4.6 `main.py` 唯一编排（F-08 / G-3 两处 C 侧改动；H-1/H-2 不改编排）

```
1  读取配置、检查数据
2  audit_asof(data_dir, asof) / 数据契约检查
   -> if audit.schema_errors: raise DataContractError(...)   # F-08，一行
3  make_split
4  train
5  ModelBundle.save        # 按 G-2 写四文件
6  ModelBundle.load        # 按 G-2 逐项校验；以下预测必须使用重新加载的 bundle
7  predictions, forecast_meta = {}, {}
   for asof in split.eval_anchors + split.test_anchors:
       pred, meta = forecast(asof, bundle, data_dir)        # G-3：meta 不丢弃
       predictions[asof] = pred
       forecast_meta[asof] = meta
8  evaluate(predictions, split, data_dir,
           forecast_meta=forecast_meta)                    # G-3：keyword-only 必填
9  plot_anchors
10 输出报告与模型元信息
```

训练先于预测；预测使用已保存并重新加载的 `ModelBundle`；评估只消费预测结果、`forecast_meta` 与 `EvalTruthView`；`main.py` 不实现特征、代理、模型或结算逻辑，不直接读 CSV，不导入 `audit_full`，不缓存 `ForecastMeta` 到模块级全局字典。`forecast_meta` 的 key 集合由 `evaluate()` 在入口按 §1.9 G-3 断言，不在 `main.py` 内另行补默认值。

**H-1/H-2 对编排的影响**：编排**一行不改**。`forecast()` 返回的 `ForecastMeta.forecast_start` 自动变为 T 00:00，report.json 里 `forecast_start`、`real_forecast_steps`、`forecast_switch_time` 随之更新；`evaluate()` 的整体区间自动含 T 当日 96 点。**可选前置**：若使用清洗后的数据，把 `--data-dir` 指向 `data_cleaned/`（§4.6 已有该参数），`python -m scripts.clean_data --data-dir data --out-dir data_cleaned` 与 `python -m main` 是两个独立命令，A 不改 `main.py`。

---

## 5 冻结规则

v1.2.3 冻结后：不允许私自增删参数、改变返回类型、改变列名或列序、改变时间边界、绕过 M0 / 标签隔离 / purge、改变储能结算口径、重新引入输出硬裁剪、通过模块内部 import 绕开公开接口。

确需修改：① 提出变更项；② 说明受影响模块；③ 升级文档版本；④ 更新共享 fixture 与契约测试；⑤ 三位实现者确认后合并。

**冻结标准**：三位实现者只依据本文件及公共 `config.py`，不需要互相询问参数含义、时间边界、数据列名、模型路径或收益口径，即可完成各自模块；所有模块通过共享 fixture 自测后 `python -m main` 能完整执行训练、预测、评估、画图。

---

## 6 实现者 A 开工确认清单（v1.2.3 全部落实声明）

| # | 放行条件 | 落实位置 | 状态 |
|---|---|---|---|
| 1 | P0-1 删时间别名，唯一公式 `t(h)=asof+h*FREQ`（H-1 更新） | §0.1 | 已落实 |
| 2 | P0-3 补全全部签名 + 37 列 + `forecast_index` 独家归 config | §1.1–1.9 / §0.7 | 已落实 |
| 3 | P0-4 `ProxyBundle.asof` + `FeatureMeta`/`FeatureResult` | §1.5 / §1.6 | 已落实 |
| 4 | P0-2 forecast 复合唯一 + 列名映射 | §0.3 | 已落实 |
| 5 | P1-5 vintage 运行时探测 + 切换点 Optional + 降级跳过 `forecasts()` | §0.4 / §1.3 / §1.5 | 已落实 |
| 6 | P0-5 储能门控/结算统一 `η_cη_d` 与单一 `c_deg_per_chg_mwh` | §0.6 / §1.9 / D-3 | 已落实 |
| 7 | P2-1/P2-3 物理切片 + `forecast()` 训练边界断言 | §1.3 / §1.8 | 已落实 |
| 8 | F-01~F-13 共 13 项修复（B/C 两轮审查 + 自查） | §0.0 变更索引 | 已落实，M0–M2 自测 28 passed |
| 9 | G-1 `LabelView.label_coverage()` | §1.7 / §3 / D-6 | 已裁决，A 零改动，B 在 `labels.py` / `split.py` 实现 |
| 10 | G-2 `ModelBundle` 四文件布局与 `metadata.json` | §1.7 | 已裁决，A 零改动，B 在 `model.py` 实现 |
| 11 | G-3 `evaluate(..., *, forecast_meta)` + `main.py` 累积传参 | §1.9 / §4.6 / D-11 | 已裁决，A 零改动，C 在 `evaluate.py` / `main.py` 实现 |
| 12 | H-1 `t(h)=asof+h*FREQ`、`forecast_index()[0]=asof+FREQ`、`PURGE_LABEL_END_STEPS=2880`、四个版本号 `1.2.3` | §0.1 / §0.6 / §1.1 / §1.3 / §1.7 / §8 | A 已落实（`config.py` / `views.py` / `test_m0m2.py`），B/C 按 §8 重写 |
| 13 | H-2 `CLIP_MIN=None` / `CLIP_MIN_CONFIRMED=False` / `CLIP_MAX=None` + import 期断言 | §0.6 / §1.8 / §8 | A 已落实（`config.py`）；M5 现有代码零改动即生效 |
| 14 | H-3 离线清洗模块（DA 长段 mask_proxy / 尖峰∩稳健 z / 长段保留 NaN） | `docs/CLEANING.md` / §8 | A 已落实，零新增公共签名，M0–M2 回归 40 passed |

A 另确认：`ACTUALS_COLS` 8 列、`FCST_COLS` 6 列；历史可见最晚 = `asof`；**`forecast_index()[0] = asof+FREQ = T 00:00`（H-1）**；`label_end(a)=a+2880*FREQ`；无 vintage 不猜测发布时间；节假日常量由 A 在 `config.py` 提供，B 只消费不写入；`CLIP_MIN/CLIP_MAX` 恒 `None`，外推期输出不截断（H-2）。

**声明：A 的 M0–M2 与清洗模块已按 v1.2.3 落实，可集成；B/C 需按 §8 完成 M3–M6 的重写后全链路才成立。**

---

## 7 三人串行开发顺序

| 阶段 | 负责人 | 交付物 | 下游可开工条件 |
|---|---|---|---|
| 一 | A（M0+M1+M2） | `src/config.py`、`views.py`、`audit.py`、`proxies.py`、`scripts/audit_full.py`、`tests/fixtures.py`、`tests/test_m0m2.py`、`docs/interface-v1.2.md` | B/C 拿到 config + View + `ProxyBundle` 完整签名即可并行编码 |
| 二 | B（M3+M4） | `features.py`、`labels.py`、`split.py`、`dataset.py`、`model.py` | C 拿到 `ModelBundle` / `FEATURE_COLUMNS` / `train()` |
| 三 | C（M5+M6+入口） | `eval_truth.py`、`forecast.py`、`evaluate.py`、`plotting.py`、`main.py` | 集成 |
| 四 | 三方 | `python -m main` 全链路 + 17 项防泄漏测试 + F-01~F-13 / G-1~G-3 / H-1~H-3 契约反例全绿 | 交付 |

硬规则：任何模块不得以临时修改其他模块签名的方式解决集成问题；A 不得修改 `features.py`/`dataset.py`/`model.py`/`forecast.py`/`evaluate.py`；B 不得修改 `views.py`/`proxies.py`/`forecast.py`/`evaluate.py`/`eval_truth.py`/`config.py`；C 不得修改 A、B 的任何文件，仅按 §4.6 在 `main.py` 落 F-08 一行与 G-3 的 `forecast_meta` 累积/传参。**v1.2.3 起该硬规则不变：H-1/H-2 的代码改动全部落在 A 的 `src/config.py` / `src/views.py` / `tests/test_m0m2.py`，A 未改任何 B/C 文件；B/C 必须按 §8 在各自文件内重写，不得以「等 A 改」为由停工。**


---

## 8 v1.2.3 影响面与 B/C 重写清单（H-1 / H-2）

> 本节是 v1.2.3 的**可执行改动清单**。B（M3+M4）与 C（M5+M6）按 v1.2.2 写的代码必须按下表调整；A 已完成自己的部分并推送，不会等待。

### 8.1 时间公式与常量：逐项对照

| 量 | v1.2.2 | **v1.2.3** | 影响 |
|---|---|---|---|
| `t(h)` | `asof + (96+h)*FREQ` | **`asof + h*FREQ`** | §0.1 唯一公式 |
| `forecast_start` / `idx[0]` | `asof+97*FREQ` = T+1 00:00 | **`asof+FREQ` = T 00:00** | `config.forecast_index`、`views.forecast_start` |
| `h=96` | T+1 23:45 | **T 23:45** | `HORIZON_BUCKETS` 第 1 桶现在 = T+0 当日 |
| `h=97` | T+2 00:00 | **T+1 00:00** | — |
| `h=192` | T+2 23:45 | **T+1 23:45** | 真实 forecast 末点 |
| `idx[192]` 切换点 | T+3 00:00 | **T+2 00:00** | `ForecastMeta.forecast_switch_time` |
| `t(2880)` / `label_end` | `asof+2976*FREQ` = T+30 23:45 | **`asof+2880*FREQ` = T+29 23:45** | purge、锚点、评估末点 |
| 真实 forecast 窗口 | `[T+1 00:00, T+2 23:45]` | **`[T 00:00, T+1 23:45]`** | `views.forecasts()`、`proxies._validate_real` |
| `PURGE_LABEL_END_STEPS` | `2976` | **`2880`** | `config.py`；`make_split()` 候选锚点条件 |
| `CLIP_MIN` | `-50.0` | **`None`** | 外推期输出不截断 |
| `CLIP_MIN_CONFIRMED` | `True` | **`False`**（兼容保留、不生效） | M5 现有分支读到 False → `clip_min=None` |
| `CLIP_MAX` | `None` | `None`（不变） | — |
| 四个版本号 | `1.2.1` | **`1.2.3`** | `ModelBundle.load()` 拒绝旧模型 |
| `DEFAULT_HORIZON_STEPS` / `REAL_FCST_STEPS` / `HORIZON_BUCKETS` / `EVAL_ANCHOR_STEP_DAYS` / `SPLIT_RATIOS` | 不变 | 不变 | — |
| `validate_asof`（自然日 23:45） | 不变 | 不变 | asof 定义未动 |

### 8.2 A 已完成（commit 已推送，B/C 不用管）

| 文件 | 改动 |
|---|---|
| `src/config.py` | `forecast_index` 起点 `+FREQ`；`PURGE_LABEL_END_STEPS=2880`；`CLIP_MIN=None` / `CLIP_MIN_CONFIRMED=False` / `CLIP_MAX=None`；四个版本号 `1.2.3`；import 期断言钉死无裁剪 |
| `src/views.py` | `forecast_start` = `asof + C.FREQ_DELTA`；物理切片 `<= asof` 不变 |
| `tests/test_m0m2.py` | `forecast_index` 起点 / 末点断言更新（h=1/96/97/2880） |
| `src/clean.py` / `scripts/clean_data.py` / `tests/test_clean.py` / `docs/CLEANING.md` | 离线清洗模块（H-3），零新增公共签名 |
| `docs/interface-v1.2.md` | 本文件升 v1.2.3 |

`src/audit.py` / `src/proxies.py` / `scripts/audit_full.py` / `tests/fixtures.py` **一行未改**（它们全部通过 `C.forecast_index()` / 常量取值，自动跟随）。

### 8.3 B（M3+M4）必须改

| 文件 | 改动点 | 不改的部分 |
|---|---|---|
| `src/features.py` | **禁止硬编码 `+97*FREQ`**；一律调 `C.forecast_index()` 取目标 index。`h` / `h_days` / `h_bucket` / slot 公式本身不变，只是 h=1 现在指 T 00:00。**所有历史特征仍须满足 `max(source_time) <= asof`**，T 当日 RT/DA/actuals 不得进入特征计算（D-12） | 37 列列序、dtype、`FeatureMeta` 字段、`build_features()` 签名 |
| `src/labels.py` | `label_index(asof, horizon_steps)` 必须返回 `C.forecast_index(asof, horizon_steps)`（自动跟随）；`label_coverage()` 不变 | `LabelView` 三个方法签名、D-6 |
| `src/split.py` | **`label_end(a) = a + C.PURGE_LABEL_END_STEPS * FREQ`（= 2880，原 2976）**；候选锚点条件 `asof + C.PURGE_LABEL_END_STEPS*FREQ <= last`；`purge_days=30` 与 2880 步一致；两处 `train_label_end_max < min(eval_anchor.asof)` / `max(label_end(eval)) < min(test_anchor.asof)` **严格小于不变** | `make_split()` 签名、`SplitResult` 字段、purge 唯一执行主体 |
| `src/dataset.py` | 无公式变化；`RangeIndex` + 纯位置拼接不变 | 全部 |
| `src/model.py` | `metadata.json` 四个版本号写 `config.*_VERSION`（现为 `1.2.3`）；`load()` 校验 `model_version == config.MODEL_VERSION`；旧目录一律拒绝 | G-2 四文件布局、`CATEGORICAL_FEATURES` 传给 LGB、`train()` 签名 |

### 8.4 C（M5+M6）必须改

| 文件 | 改动点 | 不改的部分 |
|---|---|---|
| `src/forecast.py` | `expected_index = C.forecast_index(...)` 自动跟随（`forecast_start` 变 T 00:00）；**H-2 现有代码零改动即生效**（`CLIP_MIN_CONFIRMED=False` → `clip_min=None` → 不裁剪、`clip_changed_count=0`）；可删除 `CLIP_MIN_CONFIRMED` 分支（v1.2.4 计划删常量）；**不得重新引入任何输出截断** | `forecast()` / `predict_quantiles()` 签名、`ForecastMeta` 字段、保 P50 夹逼、训练边界断言 |
| `src/eval_truth.py` | `truth()` 返回与 `forecast_index` 完全一致的 2880 点，**现含 T 当日 96 点**；评估期读 T 当日真实 RT 合法（D-12） | 签名 |
| `src/evaluate.py` | **① `capture_ratio()` 内 `anchor_id = rt_true.index[0] - 97 * C.FREQ_DELTA` → `rt_true.index[0] - C.FREQ_DELTA`**（唯一硬编码旧起点，不改会偏移 96 步）；② 报错文案 `v1.2.2` → `v1.2.3`；③ 整体 MAE / capture 用满 2880 点、含 T+0 当日；④ `trade_date` 分组必须包含 T 当日且 96 点不越界；⑤ 不得对 `pred` 或真值做 `-50` 裁剪 | G-3 keyword-only `forecast_meta`、入口断言、`evaluate()` 签名、SOC/门控/capture 口径 |
| `src/plotting.py` | `curve.meta.forecast_start` 自动跟随；切换点标注仍只来自 meta | 签名、消费 `by_split[*].curves` |
| `main.py` | **编排一行不改**；F-08 一行、G-3 累积与传参不变；`report.json` 的 `forecast_start` 自动变 T 00:00 | `run()` / `--asof` / `--data-dir` |
| `tests/test_m5m6.py` | 按新起点更新 `forecast_index` 相关断言；`clip_min=C.CLIP_MIN` 现为 `None`，若有断言裁剪行为必须改 | 其余 |

> **顺带提醒（与 H-1/H-2 无关的既有缺陷）**：`src/evaluate.py::_evaluate_split()` 内的 `_weighted()` 引用了 `cal_all` 中不存在的列 `_n`，导致 `tests/test_m5m6.py::test_evaluate_keeps_eval_and_test_separate` 抛 `KeyError: '_n'`。该失败在 **v1.2.2 基线（commit b0f7eae）同样复现**，不是 v1.2.3 引入的。C 重写 M6 时请一并修复，否则全链路 `python -m main` 会在聚合 `by_split` 阶段阻断。A 侧 40 项测试全绿，全仓库 51 passed / 1 failed（仅此一项）。

### 8.5 H-3 清洗模块对 B/C 的影响：**无**

`src/clean.py` 不被任何预测模块 import、不进 §3 依赖表、不写入 `config.py`；清洗产物是普通 CSV，通过 `--data-dir` 接入（`main.py` 已有该参数）。**B/C 不需要 import 清洗模块、不需要改任何签名、不需要重跑清洗**。DA 长段 mask_proxy 的三个裁决与全部阈值见 `docs/CLEANING.md`，一个都没变。

### 8.6 一句口径（写进代码注释也行）

> H-1 变的是**预测覆盖范围**（T+0 当日 96 点成为预测目标），不是**信息可见性**（训练/特征仍 `<= asof`）；H-2 变的是**输出不截断**（极值交给模型），不是**输入不清洗**（清洗层仍做统计异常点剔除）。本模拟环境考核要求「整体外推期间（T+0 至 T+30）的 MAE」「捕获极值」「曲线形态不严重失真」，两条修正直接对齐该口径。

---

## 9 未升版增量登记（M7 后处理层；本节不属于冻结范围）

> **状态声明**：v1.2.3 冻结正文（§0–§8）一字未改。本节登记的是冻结之后、
> 主控未裁决升版前的**未升版增量**：新增行为不触碰任何冻结项（签名、37 列、
> 时间边界、purge、结算口径、H-2 裁剪断言均零改动），但冻结文档未覆盖它们；
> 消费方若依赖「predictions == 模型原始输出」的旧语义，须知悉下述第 4 点。
> **选型理由（二选一裁决）**：按 §5 程序升版 v1.2.4 需「四位版本常量统一升版 +
> `ModelBundle.load()` 校验改判 + 共享 fixture/契约测试更新 + 三位实现者确认」，
> 属契约级行为变更流程，不能由单方实施；而 M7 增量按 D-10 之精神（文档升版
> 不改签名）属向后兼容附加物。故选择**显式登记为未升版增量**而非私下升版：
> 冻结面保持 v1.2.3，增量的存在与边界在此如实声明。若主控批准，可将本节
> 收编为正式 v1.2.4（把下表并入 §0.6、把第 2/3 点并入 §1.7/§4.6，四位版本
> 常量随 §5 程序统一升版）。

### 9.1 新增 `src/config.py` 常量（9 个，模块级新增，不改动任何既有常量）

| 常量 | 值 | 语义 |
|---|---|---|
| `POSTPROCESS_DIR_SUFFIX` | `"_post"` | 气候态表存放于 `<model_dir>_post/` 兄弟目录，G-2 四文件 bundle 布局不受影响 |
| `CLIMATOLOGY_COLUMNS` | `("month","slot","median","collapse_rate","n")` | 气候态表固定列 |
| `SEASONAL_LAYER_ENABLED` | `True` | 季节嫁接层总开关 |
| `SEASONAL_MIN_CELL_SAMPLES` | `20` | 格点收录最小样本数（不足不收录、不外推） |
| `SEASONAL_COLLAPSE_RATE_THRESHOLD` | `0.5` | 格点坍塌(RT<0)占比门槛 |
| `SEASONAL_BLEND_S` | `1.0` | 嫁接强度 s：`p50' = (1-s)*p50 + s*格点中位数` |
| `SEASONAL_MIN_HORIZON_STEPS` | `97` | 嫁接仅作用于 h≥97（T+0 不触碰） |
| `PEAK_VALLEY_BLEND_W` | `0.15` | 峰掺 P90 / 谷掺 P10 的混合权重（0=层关闭） |
| `PEAK_VALLEY_BLEND_WIDTH_STEPS` | `16` | 峰/谷选窗滑动均值窗宽（步） |

参数来源与选点协议（R1-R3，仅 Eval；Test 仅终验）见 `docs/mae-surgery-report.md` §三/§4.2，
与 `scripts/mae_surgery_lab.py::select_blend_config` 为同一条规则。

### 9.2 新增模块 `src/postprocess.py`

职责：`build_climatology_table` / `save_climatology` / `load_climatology` /
`apply_seasonal_layer` / `apply_peak_valley_blend`。依赖只允许 `src.config`，
不被 `src/features.py`、`src/model.py` 等冻结模块反向依赖；两层只改 P50、
显式拷贝防 to_numpy 视图写穿、保序 p10≤p50≤p90、不读真值、不读未来信息。

### 9.3 `main.py` 编排插入点（对 §4.6 十步编排的增量）

在 §4.6 第 7 步（逐锚点 `forecast`）与第 8 步（`evaluate`）之间，对每个锚点的
`pred` 依次应用：① 季节嫁接层（读 `train()` 落盘的气候态表）；② 分位混合层。
§4.6 其余步骤、`forecast_meta` 累积语义、G-3 keyword-only 传参零改动。

### 9.4 语义关系（消费方须知）

- `forecast()` 返回值与 `ForecastMeta` 仍是**模型原始口径**（未后处理）；
  `report.json` 的 `forecast_meta` 节亦然。
- `predictions`（传入 `evaluate`）、`report.json` 的评估数字、
  `predictions_truth.csv` 均为**后处理后口径**。
- `report.json` 新增 `postprocess` 节（两层开关、参数、逐锚点 altered_points/cells_used）
  与 `by_split[*].overall_mae` 字段（逐锚点按可观测点加权，与实验室同口径）。

### 9.5 关闭与回滚

`SEASONAL_LAYER_ENABLED = False` 关闭季节层；`PEAK_VALLEY_BLEND_W = 0` 关闭混合层；
两者全关后管线行为与冻结版 v1.2.3 完全一致。删除 `<model_dir>_post/` 不影响
`ModelBundle.load()`（bundle 四文件布局独立）。
