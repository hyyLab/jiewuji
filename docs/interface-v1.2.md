# 统一接口文档 v1.2（最终定稿 · 接口冻结版）

```
文档状态：v1.2 冻结。M0–M6 串行开发、模块自测、集成验收的唯一接口依据。
效力：未在本文件出现的签名、列名、常量、类型一律不存在；实现者不得自行补全语义。
运行入口：python -m main
```

---

## 0.0 落实矩阵（v1.1 评审 21 条 + GPT 补充 2 条）

| 编号 | 落实 | 落位 |
|---|---|---|
| P0-1 | 删除全部「预测目标日前一自然日 23:45」自然语言别名；唯一公式 `forecast_start = asof + 97 * FREQ` | 0.1 |
| P0-2 | forecast 采用 `(valid_time, published_at)` 复合唯一；RT/DA/actuals 按 `datetime` 唯一 | 0.3 |
| P0-3 | 补全全部公共函数签名、返回类型、列名、index 契约；`forecast_index()` 独家归 `src/config.py` | 第 1 章 |
| P0-4 | `ProxyBundle.asof`；新增 `FeatureMeta` / `FeatureResult`；禁止 `DataFrame.attrs` 作唯一元数据通道 | 1.5 / 1.6 |
| P0-5 | 门控与结算统一按每 MWh 电网侧充电量归一化，唯一参数 `C_DEG_PER_CHG_MWH` | 0.6 / 2.4 |
| P0-6 | 保 P50 原值的夹逼修复，弃用 `np.sort`；meta 记录 P50 改动量 | 1.8 |
| P0-7 | eval/test 分开报；新增 `SplitMetrics` / `aggregate_capture()` / `AnchorCurves`；删除 `plot_path` | 1.9 |
| P0-8 | purge 唯一由 `make_split()` 执行，按 `label_end = asof + 2976*FREQ` 精确比较；删 `embargo_steps` | 1.7 |
| P1-1 | `LAMBDA_H_PRIOR` 固定先验，取消历史标签校准链；限幅仅由 `<asof` 数据计算 | 0.6 / 1.5 |
| P1-2 | 整行回退；`fcst_missing_mask = mask_df.any(axis=1).astype("int8")` | 1.5 / 1.6 |
| P1-3 | 允许按目标 `slot` 索引历史模板；信息集固定 asof | 1.6 |
| P1-4 | `TrainingSet` 统一 `RangeIndex`；禁止 align/reindex/去重 | 0.5 / 1.7 |
| P1-5 | vintage 运行时探测；无 vintage 跳过 `view.forecasts()`；`forecast_switch_time` 可为 `None` | 0.4 / 1.5 |
| P1-6 | `season`/`h_bucket` 整数编码 + `CATEGORICAL_FEATURES`；`SEASON_MAP` 补齐 12 月；统一收 `FeatureView`；节假日固定日历 | 0.6 / 1.3 / 1.6 |
| P1-7 | `AuditResult` 增 `fit_end` 与结构化缺失统计；`FullAuditResult` 独立类型、`audit_full()` 移出 `src/` | 1.4 |
| P1-8 | `EvaluateResult` 内嵌 `AnchorCurves`；fixture 由 A 负责；A 先交 stub + config + fixture | 1.9 / 第 4 / 7 章 |
| P2-1 | `BaseView` 构造期按表分治物理切片；labels / eval truth 独立读原始文件 | 1.3 / 2.1 |
| P2-2 | `published_at <= valid_time` 硬断言，违例抛 `DataContractError` | 2.1 |
| P2-3 | `forecast()` 起始断言 `asof > bundle.trained_label_end_max`，否则 `LeakageError` | 1.8 / 2.3 |
| P2-4 | `evaluate.py` 仅类型导入 `forecast.py` 且不得调用 `forecast()`；`split.py` 只经 `LabelView.label_index()` 取索引 | 第 3 章 |
| P2-5 | Oracle 更名 `oracle_same_rule`；capture 分子分母同批 eligible 日；负价日无独立排除规则 | 1.9 / 2.4 |
| GPT-补 1 | `train_label_end_max < eval_asof` 严格小于；eval/test 锚点默认间隔 ≥31 天；训练锚点 7 天但报重叠程度与独立锚点数 | 1.7 |
| GPT-补 2 | 电网侧 SOC 方程；收益不在门控与结算中重复折算效率 | 1.9 / 2.4 |

### 定稿人裁决（以本裁决为准）

**D-1**｜删除 v1.1 §4.8「任何历史特征来源时间不得随 h 增大而向未来移动」，改为「来源集合锚点内固定，且 `max(source_time) <= asof`」。理由：按目标 slot 索引同类日模板时来源样本时间必然随 slot 变化，原断言会误杀合法实现。

**D-2**｜整数编码之外，必须在 `config.py` 声明 `CATEGORICAL_FEATURES` 并传给 LightGBM `categorical_feature`。理由：整数编码只解决 dtype；未声明时 `dow=6/0` 被切开、丰平枯被隐含为序数假设。

**D-3**｜门控必须给出显式公式 `Spread = η_c·η_d·P̄_dis − P̄_chg − C_DEG_PER_CHG_MWH > 0`，不接受「不能重复折算效率」这类原则表述；`/η_c` 写法一律删除。理由：原则不是接口，显式公式与结算式逐项同除 `E_c,grid` 严格等价，可单测。

**D-4**｜`published_at <= valid_time` 定为**硬断言**，违例抛 `DataContractError`；不采纳「记 warning」。理由：事后修订回填一旦发生，warning 可被忽略而 M0 其余断言全绿，污染静默进入训练集。本题防泄露优先级高于数据可用性。

**D-5**｜有 vintage 时 `forecast_switch_time = forecast_index(asof, horizon_steps)[192]`（h=193 首点）；`horizon_steps <= 192` 或无 vintage 时为 `None`。forecast 物理切片补下界 `valid_time >= forecast_start`。

**D-6**｜`split.py` 对 `labels.py` 的调用限定为 `LabelView.label_index(...) -> pd.DatetimeIndex`（只返回索引，不返回数值）。`split.py` 不得引用 `LabelView.labels()`。

**D-7**（实现归属澄清，不改变对外签名）｜`LeakageError` / `DataContractError` 的类对象唯一定义于 `src/config.py`，`src/views.py` 以 re-export 提供同名公开符号；两者 `is` 同一对象。`LabelAccessError` / `ModelContractError` 仍各自定义于 `labels.py` / `model.py`。理由：按第 3 章依赖图 `config.py` 不得 import `views.py`，而 `forecast_index()` / `validate_asof()` 必须抛 `DataContractError`。补登记公开函数 `validate_asof(asof: pd.Timestamp) -> pd.Timestamp`（1.1）。

**D-8**（M0 补签名）｜`FeatureView` 新增 `fcst_history(start, end) -> pd.DataFrame`：`index=valid_time`、`columns == FCST_COLS`（6 列 `float64`）、只返回 `valid_time <= asof` 的历史可见版本，供 `fcst_proxy()` 构造同类日模板。`forecasts()` 契约不变（仅未来 192 点窗口）。物理切片据此分治：`_fcst_history`（代理模板）与 `_fcst_future`（真实前瞻）两份只读副本，绝不保留 `published_at > asof` 的版本或窗口外的未来行。

**D-9**｜1.3 中 `forecasts()` 的 `max/min` 表述仅为结果区间描述；实现以「请求越界抛 `LeakageError`，不 clamp」为准。

---

## 0 全局契约

### 0.1 时间坐标（唯一采用 `asof`）

- 时区 `Asia/Shanghai`；粒度 15 min；时间戳表示区间**开始时刻**；必须对齐 `00/15/30/45` 分。
- 禁止 naive datetime；所有接口入参必须是带 `Asia/Shanghai` 时区的 `pd.Timestamp`。
- 时间索引唯一、严格递增；禁止静默去重、补齐、截断、reindex。

**唯一公式：**

```
forecast_start = asof + 97 * FREQ
t(h)          = asof + (96 + h) * FREQ ,  h = 1 .. 2880
```

`asof` 固定为业务锚点日 `T` 的前一自然日 `23:45`；`T` 当日 96 点全部不可见且不进入预测窗口。`T` 仅为业务名称，任何模块不得由系统时间推导 `asof`，必须由调用方显式传入。

| h | 时刻 |
|---|---|
| 1 | T+1 日 00:00 |
| 96 | T+1 日 23:45 |
| 97 | T+2 日 00:00 |
| 192 | T+2 日 23:45 |
| 193 | T+3 日 00:00 |
| 2880 | T+30 日 23:45 |

禁止以自然语言推导时间坐标。「预测目标日前一自然日」「origin−96 步」「预测从其后第 97 个点开始」等别名全部作废。

### 0.2 信息可见性边界

| 数据 | 允许读取的有效时间 | 说明 |
|---|---|---|
| RT / DA / actuals | `datetime <= asof` | T 日及以后全部不可见 |
| forecasts（真实） | `forecast_start <= valid_time <= forecast_start + 191*FREQ` 且 `published_at <= asof` | 每 `valid_time` 只取已发布的最新一版 |
| forecast proxy | 仅由 `valid_time <= asof` 的历史数据构造 | 不使用未来实际值 |
| labels | 训练时读取目标时间真实 RT | 仅 `dataset.py` / `split.py`（限 `label_index`）可读 |
| eval truth | 评估时读取目标时间真实 RT | 仅 `evaluate.py` 可读 |

硬约束：① 真实 forecast 下界 `forecast_start`、上界 `forecast_start + 191*FREQ`，共 192 点对应 `h=1..192`；`h>192` 强制代理。② 「有效时间在未来窗口内」不得代替发布时间可见性检查。③ `published_at <= valid_time` 为硬断言（D-4）。④ 禁止使用后来修订的 forecast 版本。

### 0.3 SCHEMA（`src/config.py` 唯一定义）

```python
DATETIME_COL        = "datetime"
FCST_VALID_TIME_COL = "datetime"
FCST_PUBLISHED_COL  = "published_at"
RT_FILE    = "target_rt_price.csv"
DA_FILE    = "feature_da_price.csv"
ACTUALS_FILE   = "feature_actuals.csv"
FORECASTS_FILE = "feature_forecasts.csv"
RT_RAW_COL = "rt_node_price_2B"
DA_RAW_COL = "da_price"
RT_INTERNAL_COL = "rt"
DA_INTERNAL_COL = "da"
RT_RAW_TO_INTERNAL = {RT_RAW_COL: RT_INTERNAL_COL}
DA_RAW_TO_INTERNAL = {DA_RAW_COL: DA_INTERNAL_COL}

ACTUALS_COLS = (
    "actual_load",
    "act_new_energy_type_0", "act_new_energy_type_2",
    "act_new_energy_type_4", "act_new_energy_type_12",
    "act_gen_type_1",
    "sys_reserve_type_2", "sys_reserve_type_3",
)   # 8 列

FCST_COLS = (
    "fcst_total_gen", "fcst_non_market",
    "fcst_new_energy_type_4", "fcst_new_energy_type_13",
    "fcst_new_energy_type_14", "fcst_water",
)   # 6 列
```

| 文件 | 总列数 | 数据列 | 唯一性键 |
|---|---|---|---|
| `target_rt_price.csv` | 2 | 1 | `datetime` |
| `feature_da_price.csv` | 2 | 1 | `datetime` |
| `feature_actuals.csv` | 9 | 8 | `datetime` |
| `feature_forecasts.csv`（有 vintage） | 8 | 6 + `published_at` | `(datetime, published_at)` 复合唯一 |
| `feature_forecasts.csv`（无 vintage） | 7 | 6 | `datetime` |

forecast 单独采用复合唯一：同一 `valid_time` 允许多个 `published_at` 版本，由 `DataView.forecasts()` 按 `asof` 折叠为每 `valid_time` 一行后返回唯一 index。`AuditResult.duplicate_datetime_count` 对 forecast 不计重复版本，另设 `duplicate_version_count`。

| 字段 | 类型 | 规则 |
|---|---|---|
| `datetime` / `valid_time` | `datetime64[ns, Asia/Shanghai]` | 唯一（按上表键）、升序、15 min 对齐 |
| `published_at` | `datetime64[ns, Asia/Shanghai]` | `<= valid_time` 且 `<= asof` |
| RT / DA | `float64` | 允许负价、允许 NaN |
| actuals / forecasts | `float64` | 允许 NaN |

所有数值列加载后强制 `float64`；无法转换的非空字符串属数据错误，禁止静默转 NaN。除 SCHEMA 映射外禁止自行起别名。

### 0.4 Forecast vintage 缺失降级

vintage 可用性由 `DataView` / `audit_asof()` **运行时探测**，禁止硬编码进 config。config 只提供先验策略 `FORECAST_VINTAGE_POLICY ∈ {"require", "auto", "disable"}`（默认 `"auto"`）。

无 `published_at` 时：① `forecast_vintage_available = False`；`policy="require"` 抛 `DataContractError`，`auto`/`disable` 走降级。② `h=1..192` 同样使用 `fcst_proxy`。③ `is_fcst_real` 全 horizon 为 `0`，`fcst_age` 全为 `FCST_AGE_SENTINEL = -1`。④ `build_proxy_bundle()` **跳过** `view.forecasts()` 调用（该方法在无 vintage 时抛 `DataContractError`）。⑤ `forecast_switch_time = None`。⑥ `ForecastMeta.forecast_vintage_available = False`，报告必须声明「本次回测不具备历史 forecast vintage」。

有 `published_at` 时：同一 `valid_time` 多版本取 `published_at <= asof` 的最新版；无可见版本则该时刻**整行**回退代理；禁止用未来发布的修订版补齐；`forecast_switch_time = forecast_index(asof, horizon_steps)[192]`（D-5）。

### 0.5 索引契约

所有预测、特征、代理、融合结果：`pd.DatetimeIndex`，tz `Asia/Shanghai`，`name="valid_time"`，唯一、严格递增、`freq="15min"`，长度 `horizon_steps`；禁止静默 reindex / 截断 / 补齐。

**例外（P1-4）**：`TrainingSet.X / y / sample_mask / anchor_id / target_time` 统一 `RangeIndex`（行号），时间身份由 `anchor_id` + `target_time` 两列承载；禁止任何 pandas 自动对齐、reindex、去重。同一目标时间在不同锚点下重复出现是合法样本。

### 0.6 `src/config.py` 单一常量表

```python
TZ  = "Asia/Shanghai"
FREQ = "15min"
FREQ_DELTA = pd.Timedelta(minutes=15)
STEPS_PER_DAY = 96
DEFAULT_HORIZON_DAYS  = 30
DEFAULT_HORIZON_STEPS = 2880
REAL_FCST_STEPS   = 192
FCST_AGE_SENTINEL = -1
FORECAST_VINTAGE_POLICY = "auto"

DATA_DIR   = Path("data")
MODEL_DIR  = Path("artifacts/models")
OUTPUT_DIR = Path("artifacts/outputs")

CLIP_MIN = -50.0
CLIP_MIN_CONFIRMED = True
CLIP_MAX: Optional[float] = None     # None = 不裁上限；禁止用历史最大价替代

SEASON_MAP = {
    1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 2, 7: 2, 8: 2,
    9: 2, 10: 2, 11: 1, 12: 0,
}   # 0=dry 1=normal 2=wet；assert set(SEASON_MAP)==range(1,13)
HORIZON_BUCKETS = ((1, 96, 1), (97, 672, 2), (673, 1440, 3), (1441, 2880, 4))

LAMBDA_H_PRIOR = 0.0
DA_DRIFT_CLIP_MODE = "asof_rolling_residual"
PROXY_MIN_SAMPLES = 8

TRAIN_ANCHOR_STEP_DAYS = 7
EVAL_ANCHOR_STEP_DAYS  = 31
PURGE_LABEL_END_STEPS  = 2976
SPLIT_RATIOS = (0.70, 0.15, 0.15)
RANDOM_STATE = 42
LGB_PARAMS = {...}    # 冻结字典，三模型共用

BATTERY_POWER_MW     = 1.0
BATTERY_CAPACITY_MWH = 2.0
ETA_C = 0.95
ETA_D = 0.95
CHARGE_WINDOW_STEPS    = 8
DISCHARGE_WINDOW_STEPS = 8
C_DEG_PER_CHG_MWH = 0.0
ORACLE_PROFIT_ELIGIBLE_YUAN = 10.0
DAILY_MIN_OBSERVED_RATIO = 0.80

SCHEMA_VERSION = "1.2.0"
FEATURE_SCHEMA_VERSION = "1.2.0"
CONFIG_VERSION = "1.2.0"
MODEL_VERSION  = "1.2.0"

CATEGORICAL_FEATURES = (
    "dow", "is_weekend", "is_holiday", "is_makeup_workday",
    "month", "season", "h_bucket", "is_fcst_real",
)
```

配置项分两类：`prior_fixed`（业务先验固定值）、`asof_only`（只能用 ≤asof 数据估计，必须记录 `fit_end <= asof`）。任何数据驱动参数不得跨锚点复用未重新校验的缓存。路径解析统一由 config 提供（`ROOT = Path(__file__).resolve().parents[1]`），相对项目根目录，不相对 cwd。

### 0.7 完整 `FEATURE_COLUMNS`（唯一定义在 `src/config.py`）

```python
FEATURE_COLUMNS: tuple[str, ...] = (
    # 日历与目标 horizon（7）
    "dow", "is_weekend", "is_holiday", "is_makeup_workday",
    "month", "season", "h",
    # RT 历史（9）
    "rt_lag_96", "rt_lag_192", "rt_lag_672",
    "rt_roll_mean_7d_asof",
    "rt_q10_same_dow_asof", "rt_q50_same_dow_asof", "rt_q90_same_dow_asof",
    "rt_missing_mask_lag", "rt_missing_run_length_asof",
    # DA 历史与代理（2）
    "da_lag_96", "da_proxy",
    # actuals 的 asof 侧特征（8）
    "actual_load_asof",
    "act_new_energy_type_0_asof", "act_new_energy_type_2_asof",
    "act_new_energy_type_4_asof", "act_new_energy_type_12_asof",
    "act_gen_type_1_asof",
    "sys_reserve_type_2_asof", "sys_reserve_type_3_asof",
    # forecast 融合（6）
    "fcst_total_gen", "fcst_non_market",
    "fcst_new_energy_type_4", "fcst_new_energy_type_13",
    "fcst_new_energy_type_14", "fcst_water",
    # forecast 元信息（3）
    "is_fcst_real", "fcst_age", "fcst_missing_mask",
    # horizon（2）
    "h_days", "h_bucket",
)   # 共 37 列，顺序冻结；assert len == len(set) == 37
```

`features.py` 只做 `from src.config import FEATURE_COLUMNS` 的 re-export，禁止复制第二份列表。任何变更须同步升级三个版本号。

---

## 1 公共类型与完整函数签名

> 本节所有签名为冻结契约，可直接复制为 stub。所有 dict / DataFrame / Series 的列名、index、dtype 契约随签名一并生效。

### 1.1 时间工具（`src/config.py` 独家实现）

```python
def validate_asof(asof: pd.Timestamp) -> pd.Timestamp: ...
def forecast_index(
    asof: pd.Timestamp,
    horizon_steps: int = DEFAULT_HORIZON_STEPS,
) -> pd.DatetimeIndex: ...
```

- `validate_asof`：校验 `pd.Timestamp`、tz 为 `Asia/Shanghai`、15 min 网格对齐、自然日 `23:45`；违例抛 `DataContractError`，通过返回原值。
- `forecast_index`：独家实现，其他模块一律 `from src.config import forecast_index`；返回长度 `horizon_steps`、`DatetimeIndex`、`tz=Asia/Shanghai`、`freq="15min"`、`name="valid_time"`、唯一严格递增；`idx[0] = asof + 97*FREQ`；`idx[h-1] = asof + (96+h)*FREQ`；`horizon_steps <= 0` 或 `> 2880` 抛 `DataContractError`；`< 2880` 时 `h_bucket` 按 `HORIZON_BUCKETS` 截断，不新增桶。

### 1.2 异常与基础类型

```python
class LeakageError(RuntimeError): ...            # 类对象定义于 config.py，views.py re-export（D-7）
class DataContractError(RuntimeError): ...       # 同上
class LabelAccessError(RuntimeError): ...        # src/labels.py
class ModelContractError(RuntimeError): ...      # src/model.py
```

### 1.3 M0 `src/views.py`（完整签名）

```python
class BaseView:
    def __init__(self, data_dir: str, asof: pd.Timestamp) -> None: ...

class FeatureView(BaseView):
    """唯一具体视图类：历史读方法 + asof 侧统计 + 预计算。"""
    def rt(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series: ...
    def da(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series: ...
    def actuals(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...
    def forecasts(self, valid_start: pd.Timestamp, valid_end: pd.Timestamp) -> pd.DataFrame: ...
    def fcst_history(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...  # D-8
    def asof_rolling(self, column: str, window_steps: int) -> pd.DataFrame: ...
    def precompute(self, anchors: list[pd.Timestamp]) -> None: ...

DataView = FeatureView   # 兼容别名，禁止重新定义第二个类
```

`rt` / `da` / `actuals`（闭区间 `[start, end]`）：
- `end > asof` 立即抛 `LeakageError`，**禁止 clamp**；返回 `index.max() <= asof`；
- `rt` / `da` → `pd.Series`，`name` 为 `rt` / `da`，`float64`；
- `actuals` → `pd.DataFrame`，`columns == list(ACTUALS_COLS)`（8 列、顺序冻结），`float64`；
- 返回独立副本。

`forecasts(valid_start, valid_end) -> pd.DataFrame`：
- `index`：`DatetimeIndex(name="valid_time")`，tz `Asia/Shanghai`，唯一严格递增，全部落在 `[forecast_start, forecast_start + 191*FREQ]`；
- `columns == list(FCST_COLS) + ["published_at"]`（6 个 `float64` + 1 个 `datetime64[ns, Asia/Shanghai]`），顺序冻结；
- 每个 `valid_time` 只保留 `published_at <= asof` 的最新一版；无可见版本的时刻**不返回该行**（由 M2 整行回退代理）；
- 硬断言 `published_at <= valid_time`（D-4）与 `published_at <= asof`；违例抛 `DataContractError` / `LeakageError`；
- 无 vintage 时直接抛 `DataContractError`；`build_proxy_bundle()` 降级分支跳过本方法；
- 请求越界抛 `LeakageError`，不 clamp（D-9）；返回独立副本。

`fcst_history(start, end) -> pd.DataFrame`（D-8）：
- `end > asof` 抛 `LeakageError`；`index.name="valid_time"`，全部 `<= asof`；
- `columns == list(FCST_COLS)`（6 列 `float64`）；仅返回历史可见版本；返回副本。

`asof_rolling(column, window_steps) -> pd.DataFrame`：
- `column` ∈ `{rt, da} ∪ ACTUALS_COLS`，否则 `DataContractError`；`window_steps > 0` 整数；
- `index`：右端点序列 `[asof-(window_steps-1)*FREQ, ..., asof]`，共 `window_steps` 行，升序，全部 `<= asof`；
- `columns == ["value", "valid_count", "fit_end"]`，dtype `float64` / `int64` / `datetime64[ns, Asia/Shanghai]`；
- `value[i]` 为以 `index[i]` 为右端点、回溯 `window_steps` 步的滚动均值；`fit_end[i] = index[i]`；
- M3 只允许消费 `.iloc[-1]`；禁止居中窗口、双向填充、以未来目标时刻为 index；
- 缓存键含 `(asof, column, window_steps)`，禁止跨 asof 复用；返回副本。

`precompute(anchors) -> None`：逐个 `validate_asof(a)` 且 `a <= self.asof`（否则 `LeakageError`）；按 `(anchor_asof, column, window_steps)` 缓存独立切片；不暴露内部对象。

**构造规则（`BaseView.__init__`，P2-1 物理切片）**：
```
RT / DA / actuals : 只保留 datetime <= asof 的副本（未来行根本不在对象内）
forecast          : 只保留 published_at <= asof 的版本，且分两份：
                    _fcst_history : valid_time <= asof（D-8，供代理模板）
                    _fcst_future  : forecast_start <= valid_time <= forecast_start+191*FREQ
labels / eval truth: 各自独立读原始文件，不进入本对象
```
`FeatureView` 运行时属性（0.4 探测结果的唯一读取来源）：`forecast_vintage_available: bool`、`dropped_future_version_count: int`、`asof: pd.Timestamp`、`forecast_start: pd.Timestamp`。M2 只读这些属性，不重复探测 CSV。

断言：输入 tz 正确；所有请求 `end <= asof`；历史返回 `index.max() <= asof`；返回无重复、无乱序；`published_at <= valid_time` 且 `<= asof`；同 `valid_time` 单版本；数值 `float64`；返回副本；越界一律 `LeakageError`。

### 1.4 M1 `src/audit.py` / `scripts/audit_full.py`

```python
@dataclass
class AuditResult:
    fit_end: pd.Timestamp
    row_count: dict[str, int]
    time_range: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    duplicate_datetime_count: dict[str, int]
    duplicate_version_count: dict[str, int]
    invalid_interval_count: dict[str, int]
    missing_rate_per_column: dict[str, float]
    valid_count_per_column: dict[str, int]
    rt_missing_rate_by_observed_price_quantile: dict[str, float]
    rt_observed_price_range: tuple[float, float] | None
    missing_by_calendar: pd.DataFrame        # columns: month, season, missing_rate, observed_count
    missing_by_slot: pd.DataFrame            # columns: slot, missing_rate, observed_count
    missing_adjacent_price: pd.DataFrame     # columns: side, q10, q50, q90, count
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
```

`audit_asof` 只检查 `<= asof` 数据；`fit_end <= asof`；禁止计算全量价格极值，禁止把全量统计量返回 M2–M5；分位边界由 `<= asof` 数据计算；`rt_missing_rate_by_observed_price_quantile` 不得解释为缺失 RT 的真实价格分布；三项结构化缺失统计为 v1.1 §2.5 落地，禁止塞进 `warnings`。

```python
# scripts/audit_full.py —— 离线诊断，物理移出 src/
def audit_full(data_dir: str) -> FullAuditResult: ...
```

不得被 `proxies.py` / `features.py` / `dataset.py` / `model.py` / `forecast.py` / `evaluate.py` / `main.py` 导入；返回类型与 `AuditResult` 不兼容，无法误传。CI 对 `main.py` 同样检查。

### 1.5 M2 `src/proxies.py`

```python
@dataclass
class ProxyMeta:
    source: str                 # "da_template" | "fcst_template" | "fallback_*" | "blend"
    fit_end: pd.Timestamp       # <= asof
    valid_count: int
    fallback_used: bool
    note: str

@dataclass
class BlendResult:
    fcst: pd.DataFrame                    # index=forecast_index, columns=FCST_COLS(6), float64
    is_fcst_real: pd.Series              # int8, {0,1}
    fcst_age: pd.Series                  # int32, >=0 或 FCST_AGE_SENTINEL
    fcst_missing_mask: pd.DataFrame      # 6 列原始掩码, int8
    real_steps: int
    proxy_steps: int
    switch_time: pd.Timestamp | None

@dataclass
class ProxyBundle:
    asof: pd.Timestamp                   # P0-4
    horizon_steps: int
    da: pd.Series                        # index=forecast_index, name="da_proxy", float64
    fcst: pd.DataFrame                   # index=forecast_index, columns=FCST_COLS(6), float64
    is_fcst_real: pd.Series              # int8, {0,1}
    fcst_age: pd.Series                  # int32
    fcst_missing_mask: pd.DataFrame      # 6 列原始掩码, int8
    forecast_switch_time: pd.Timestamp | None
    forecast_vintage_available: bool
    meta: dict[str, ProxyMeta]           # key: "da" + 6 个 FCST_COLS + "blend"

def da_proxy(view: FeatureView, horizon_steps: int = DEFAULT_HORIZON_STEPS) -> tuple[pd.Series, ProxyMeta]: ...
def fcst_proxy(view: FeatureView, horizon_steps: int = DEFAULT_HORIZON_STEPS) -> tuple[pd.DataFrame, dict[str, ProxyMeta]]: ...
def blend_forecasts(real: pd.DataFrame, proxy: pd.DataFrame, asof: pd.Timestamp, horizon_steps: int = DEFAULT_HORIZON_STEPS) -> BlendResult: ...
def build_proxy_bundle(view: FeatureView, horizon_steps: int = DEFAULT_HORIZON_STEPS) -> ProxyBundle: ...
```

- `da_proxy`：近 4 周同 `dow`/工作日·周末/slot 的 DA 均值模板；样本 `<= asof`；不足回退「近 4 周同刻均值」→「近 28 天全局中位数」→ `NaN` + `fallback_used=True`。`Δ_recent = Median(DA_7d) − Median(DA_28d)`，窗口右端点 `asof`。`DA_proxy(h) = Template(h) + LAMBDA_H_PRIOR * Δ_recent`（P1-1）；限幅由 `<= asof` 的历史滚动残差确定，不以 `abs(Template)` 为唯一依据，Template 近零/为负仍可执行加性漂移。
- `fcst_proxy`：6 列各自独立，近 8 周同 `dow`/工作日·周末/slot 均值，只用 `valid_time <= asof` 的历史数据（`view.fcst_history()`）；不足回退同刻均值，仍不足返回 NaN；禁止用未来 actuals 填补。
- `blend_forecasts`：`real` 为 `view.forecasts()` 输出（或空 DataFrame），`proxy` 为 `fcst_proxy` 输出。`h<=192` 且该 `valid_time` 存在可见真实值且 6 列全非 NaN → 真实；否则**整行六列全代理**（P1-2）；`h>192` 强制代理。`is_fcst_real ∈ {0,1}`；`fcst_age = floor((asof − published_at)/FREQ)`（真实，非负）或 `-1`（代理）；禁止以未来目标时刻减发布时间计算。`fcst_missing_mask` 6 列：真实行全 0，代理行六列统一 1（含代理本身缺失）。`switch_time = forecast_index(asof, horizon_steps)[192]`（有 vintage 且 `horizon_steps > 192`）/ `None`。断言 `h>192` 无 `is_fcst_real=1`；`fcst_age=-1` 时 `is_fcst_real=0`；所有 `fit_end <= asof`。
- `build_proxy_bundle`：有 vintage 时调 `view.forecasts(forecast_start, min(forecast_start+191*FREQ, idx[-1]))` 再 `blend_forecasts`；**无 vintage 时跳过 `view.forecasts()`**，直接构造全代理 `BlendResult`。`ProxyBundle.asof = view.asof`；`meta` 共 8 个 key。

### 1.6 M3 `src/features.py`

```python
@dataclass
class FeatureMeta:
    asof: pd.Timestamp
    feature_schema_version: str
    horizon_steps: int
    source_max_time: dict[str, pd.Timestamp | None]
    historical_source_max_time: pd.Timestamp          # <= asof
    slot_indexed_columns: tuple[str, ...]
    holiday_calendar_coverage: tuple[pd.Timestamp, pd.Timestamp] | None
    holiday_fallback_dates: tuple[pd.Timestamp, ...]
    categorical_features: tuple[str, ...]            # = config.CATEGORICAL_FEATURES

@dataclass
class FeatureResult:
    X: pd.DataFrame
    meta: FeatureMeta

def build_features(
    view: FeatureView,
    asof: pd.Timestamp,
    proxies: ProxyBundle,
    horizon_steps: int = DEFAULT_HORIZON_STEPS,
) -> FeatureResult: ...
```

- `assert view.asof == asof`；`assert proxies.asof == asof`（P0-4）；`assert proxies.horizon_steps == horizon_steps`；
- `X.index == forecast_index(asof, horizon_steps)`；`X.columns == FEATURE_COLUMNS`（37 列、顺序冻结）；数值列 `float64`，类别列 `int8`；缺失保留 NaN，禁止插值；
- 历史特征**信息集固定于 asof**：允许按目标日历 / `slot` 做确定性索引（P1-3），禁止以未来目标时刻 `t` 为基准查询 RT/DA/actuals；断言为 `max(source_time) <= asof` 且「来源集合锚点内固定」（D-1）；
- `fcst_missing_mask` 单列特征 = `proxies.fcst_missing_mask.any(axis=1).astype("int8")`（P1-2）；
- `season` / `h_bucket` 为 `int8`；`CATEGORICAL_FEATURES` 传给 LGB `categorical_feature`（D-2）；
- 节假日：`chinese_calendar` 版本锁定；调休工作日优先于周末；`is_holiday` 与 `is_makeup_workday` 不得同时为 1；不支持年份**不抛异常**，改用 config 固定日历并记入 `FeatureMeta.holiday_fallback_dates` / `holiday_calendar_coverage`；
- `h_days = (h-1)//96 + 1`；`h_bucket` 由 `HORIZON_BUCKETS` 映射，短 horizon 截断不新增桶；
- 禁止 import `labels.py` / `eval_truth.py`；禁止直接读 CSV；禁止 `DataFrame.attrs` 传递元数据；禁止临时列残留；
- `FeatureResult.meta.source_max_time` 是 `ForecastMeta.source_max_time` 的唯一来源。

| 组 | 列 | 来源时间 | 值域 / 缺失 |
|---|---|---|---|
| 目标日历 | `dow` `is_weekend` `is_holiday` `is_makeup_workday` `month` `season` | 目标时刻（日历先验，非观测） | `int8`；`season∈{0,1,2}` |
| RT 历史 | `rt_lag_96/192/672` `rt_roll_mean_7d_asof` `rt_q10/50/90_same_dow_asof` `rt_missing_mask_lag` `rt_missing_run_length_asof` | `<= asof`；`rt_q*_same_dow_asof` 按目标 slot 索引近 8 周同星期几分布 | roll 至少 80% 有效点否则 NaN；分位有效样本 <8 为 NaN；游程上限 672 |
| DA | `da_lag_96` | `<= asof` | NaN 保留 |
| DA 代理 | `da_proxy` | `ProxyBundle.da` | NaN 保留 |
| actuals | 8 个 `*_asof` | `<= asof` 最近有效值，广播全 2880 行 | 无有效值 NaN |
| forecast | 6 个 `fcst_*` | `ProxyBundle.fcst`，逐目标时刻对齐 | NaN 保留 |
| forecast 元 | `is_fcst_real` `fcst_age` `fcst_missing_mask` | `ProxyBundle` | `{0,1}` / `>=0 或 -1` / `{0,1}` |
| horizon | `h` `h_days` `h_bucket` | 由 `h` 确定性生成 | `1..2880` / `1..30` / `{1,2,3,4}` |

---

## 1.7 M4：训练标签、锚点切分、训练集、模型产物

### `src/labels.py`

```python
class LabelAccessError(RuntimeError): ...

class LabelView:
    def __init__(self, data_dir: str) -> None: ...
    def labels(self, asof: pd.Timestamp, horizon_steps: int = DEFAULT_HORIZON_STEPS) -> pd.Series: ...
    def label_index(self, asof: pd.Timestamp, horizon_steps: int = DEFAULT_HORIZON_STEPS) -> pd.DatetimeIndex: ...
```

- `labels()`：`index == forecast_index(asof, horizon_steps)`，`name="rt"`，`float64`；目标区间真实 RT；NaN 保留；禁止插值 / ffill / DA 补标签。仅 `dataset.py` 可导入调用。
- `label_index()`：**只返回索引，不返回任何数值**（D-6）；仅 `split.py` 可调用，用于锚点标签窗口覆盖检查。
- `labels.py` 不向 `FeatureView` 暴露任何方法；`features.py` / `proxies.py` / `forecast.py` 的依赖闭包不得包含它。

### `src/split.py`

```python
@dataclass
class SplitResult:
    train_anchors: list[pd.Timestamp]
    eval_anchors: list[pd.Timestamp]
    test_anchors: list[pd.Timestamp]
    train_label_end_max: pd.Timestamp
    eval_forecast_start_min: pd.Timestamp
    test_forecast_start_min: pd.Timestamp
    asof_range: tuple[pd.Timestamp, pd.Timestamp]
    train_anchor_overlap_ratio: float
    independent_anchor_count: int
    config_version: str

def make_split(
    data_dir: str,
    anchor_step_days: int = TRAIN_ANCHOR_STEP_DAYS,
    train_ratio: float = SPLIT_RATIOS[0],
    eval_ratio: float = SPLIT_RATIOS[1],
    purge_days: int = DEFAULT_HORIZON_DAYS,
) -> SplitResult: ...
```

- 候选锚点均为自然日 `23:45`，按 `anchor_step_days`（默认 7）升序生成，按时间顺序 70/15/15 切分，禁止随机打乱。
- 锚点合格条件（P0-8 修正）：**目标时间索引完整覆盖 2880 点，允许 NaN**；不得要求「完整 2880 点真实 RT 非缺失标签」。最后标签不完整的锚点剔除。
- eval / test 锚点再按 `EVAL_ANCHOR_STEP_DAYS = 31` 稀疏化（GPT-补 1）；训练锚点保留 7 天，但必须计算 `train_anchor_overlap_ratio` 与 `independent_anchor_count`（按独立目标日去重）并在评估报告披露。
- `label_end(a) = a + PURGE_LABEL_END_STEPS * FREQ = a + 2976 * FREQ`（h=2880 的 `t(2880)`）。
- **Purge（唯一执行主体）**：`train_label_end_max < min(eval_anchor.asof)` 且 `max(label_end(a) for a in eval_anchors) < min(test_anchor.asof)`，均为**严格小于**，按精确时间戳比较；违反抛 `LeakageError`。`purge_days` 仅作锚点候选上限提示，**不参与判定**。
- `embargo_steps` 字段删除；禁止 `max(train_anchor)+30天` 日期近似。
- purge 后任一集合为空抛 `DataContractError`，不得自动缩小 purge。
- `build_training_set()` 与 `evaluate()` 必须接收**同一个** `SplitResult`；M4 / M6 不得自行生成或修改锚点。

### `src/dataset.py`

```python
@dataclass
class TrainingSet:
    X: pd.DataFrame
    y: pd.Series
    sample_mask: pd.Series
    anchor_id: pd.Series
    target_time: pd.Series
    feature_meta: dict[pd.Timestamp, FeatureMeta]
    missing_rate_per_anchor: dict[pd.Timestamp, float]
    total_missing_rate: float
    effective_sample_count: int

def build_training_set(
    data_dir: str,
    split: SplitResult,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    horizon_steps: int = DEFAULT_HORIZON_STEPS,
) -> TrainingSet: ...
```

- 遍历 `split.train_anchors`：`FeatureView(data_dir, asof=anchor)` → `build_proxy_bundle()` → `build_features()` → `LabelView.labels()`。
- `X` / `y` / `sample_mask` / `anchor_id` / `target_time` 全部 `RangeIndex`，长度 = `len(train_anchors) * horizon_steps`；**只允许位置断言，禁止任何 index 对齐 / reindex / 去重**（P1-4）。
- `X.columns == FEATURE_COLUMNS`；`y` 为 `float64`（NaN 保留）；`sample_mask` 为 `bool`（标签有效 = True）；`anchor_id` / `target_time` 为 `datetime64[ns, Asia/Shanghai]`。
- 同一目标时间在不同锚点下多次出现是合法样本，不得静默去重；缺失标签行保留在 X/y 中，由 `QuantileLGB.fit()` 按 mask 过滤。
- 报告每个锚点标签缺失率、总缺失率、有效训练样本数。

### `src/model.py`

```python
class ModelContractError(RuntimeError): ...

class QuantileLGB:
    def __init__(self, quantile: float, feature_columns: tuple[str, ...] = FEATURE_COLUMNS, random_state: int = RANDOM_STATE) -> None: ...
    def fit(self, X: pd.DataFrame, y: pd.Series, sample_mask: pd.Series | None = None) -> "QuantileLGB": ...
    def predict(self, X: pd.DataFrame) -> pd.Series: ...
    def save(self, path: str) -> str: ...
    @classmethod
    def load(cls, path: str) -> "QuantileLGB": ...

@dataclass
class ModelBundle:
    p10: QuantileLGB
    p50: QuantileLGB
    p90: QuantileLGB
    feature_columns: tuple[str, ...]
    trained_asof_max: pd.Timestamp
    trained_label_end_max: pd.Timestamp
    data_schema_version: str
    feature_schema_version: str
    config_version: str
    model_version: str
    def save(self, model_dir: str = str(MODEL_DIR)) -> str: ...
    @classmethod
    def load(cls, model_dir: str = str(MODEL_DIR)) -> "ModelBundle": ...

def train(data_dir: str, split: SplitResult, model_dir: str = str(MODEL_DIR)) -> ModelBundle: ...
```

- `quantile ∈ {0.1, 0.5, 0.9}`；objective 固定 LightGBM quantile，`alpha = quantile`；三模型独立训练；不使用 MSE 替代 pinball；不在模型内部构造特征。
- `fit()` 不静默排序 / 重排 / 删除 X/y；`X.columns`（含顺序）必须等于 `feature_columns`；`sample_mask` 按**位置**对齐；仅对 `mask=True` 且 `y` 有限的样本拟合；X 的 NaN 由 LGB 原生处理，不做全量插值；无穷值训练前抛 `ModelContractError`。
- `categorial_feature` 必须传 `config.CATEGORICAL_FEATURES`（D-2）；其余参数唯一来自 `LGB_PARAMS`。
- `predict()` → `pd.Series(index=X.index, dtype="float64")`，禁止裸 ndarray。
- `ModelBundle.save()`：目录内 `p10.txt` / `p50.txt` / `p90.txt`（LGB 原生文本）+ `metadata.json`；临时目录写入后原子替换；`load()` 校验三文件齐备、元信息齐备、列顺序与 `FEATURE_COLUMNS` 一致、版本匹配；不匹配不得静默加载。
- `trained_label_end_max = max(label_end(a) for a in split.train_anchors)`，必须 `<=` 切分允许的标签截止。

---

## 1.8 M5：`src/forecast.py`

```python
@dataclass
class ForecastMeta:
    asof: pd.Timestamp
    forecast_start: pd.Timestamp
    horizon_steps: int
    model_version: str
    config_version: str
    feature_schema_version: str
    forecast_vintage_available: bool
    real_forecast_steps: int
    proxy_forecast_steps: int
    forecast_switch_time: pd.Timestamp | None
    clip_min: float | None
    clip_max: float | None
    quantile_crossing_count_before_fix: int
    p50_altered_count: int
    p50_altered_max_abs: float
    clip_changed_count: int
    source_max_time: dict[str, pd.Timestamp | None]

def predict_quantiles(X: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame: ...
def forecast(
    asof: pd.Timestamp,
    bundle: ModelBundle,
    data_dir: str = str(DATA_DIR),
    horizon_steps: int = DEFAULT_HORIZON_STEPS,
) -> tuple[pd.DataFrame, ForecastMeta]: ...
```

调用顺序：`FeatureView(data_dir, asof)` → `build_proxy_bundle()` → `build_features()` → `predict_quantiles()` → 分位数单调性修复 → 市场规则 clip → 输出。`forecast()` 不调用 `train()`、不读训练标签、不读评估真值。

- **P2-3 起始断言**：`assert asof > bundle.trained_label_end_max`，否则抛 `LeakageError`。
- `predict_quantiles`：检查 X 列名与列序；分别调用 p10/p50/p90；`columns == ["p10","p50","p90"]`，`index == X.index`，`float64`；禁止模型内部重排特征列。
- **P0-6 单调性修复（保 P50 原值）**：
  ```
  p10 = np.minimum(p10_raw, p50_raw)
  p90 = np.maximum(p90_raw, p50_raw)
  p50 = p50_raw                       # 原值不动
  crossing_before = count(p10_raw > p50_raw) + count(p90_raw < p50_raw)
  ```
  禁止 `np.sort` 逐点重排。`ForecastMeta.p50_altered_count = 0`（本方案恒为 0，用于回归检测），`p50_altered_max_abs = 0.0`。clip 后必须再次检查 `p10 <= p50 <= p90`；若 clip 破坏顺序，按同样夹逼规则再修一次并记入 `clip_changed_count`。
- **Clip**：下限 `config.CLIP_MIN`（`CLIP_MIN_CONFIRMED=False` 时必须为 `None`）；上限 `config.CLIP_MAX`，`None` 时不裁；禁止用历史观测最大价、禁止按评估集真实价修改；clip 只针对最终预测价格，不改训练标签；`clip_changed_count` 记录前后变化点数。
- **输出契约**：`pred` 为 `pd.DataFrame`，`index == forecast_index(asof, horizon_steps)`，`columns == ["p10","p50","p90"]`，`float64`，唯一升序 15 min，长度 `horizon_steps`，无 NaN / 无 ±inf，`p10 <= p50 <= p90`。同时返回独立 `ForecastMeta`；**不使用 `DataFrame.attrs` 作为唯一元信息通道**。`source_max_time` 唯一来自 `FeatureResult.meta.source_max_time`。`forecast_switch_time` 来自 `ProxyBundle.forecast_switch_time`（图表标注唯一来源）。

---

## 1.9 M6：`src/eval_truth.py` / `src/evaluate.py` / `src/plotting.py`

### `src/eval_truth.py`

```python
class EvalTruthView:
    def __init__(self, data_dir: str) -> None: ...
    def truth(self, asof: pd.Timestamp, horizon_steps: int = DEFAULT_HORIZON_STEPS) -> pd.Series: ...
```

`index == forecast_index(asof, horizon_steps)`，`name="rt"`，`float64`，缺失保留 NaN，禁止插值；只允许 `evaluate.py` 导入。

### `src/evaluate.py`

```python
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

def settle_daily_trade(
    prices: pd.Series,
    charge_indices: list[pd.Timestamp],
    discharge_indices: list[pd.Timestamp],
    eta_c: float = ETA_C,
    eta_d: float = ETA_D,
    power_mw: float = BATTERY_POWER_MW,
    capacity_mwh: float = BATTERY_CAPACITY_MWH,
    c_deg_per_chg_mwh: float = C_DEG_PER_CHG_MWH,
) -> DailyTradeResult: ...

def select_p50_windows(pred: pd.DataFrame, trade_date: pd.Timestamp) -> tuple[list[pd.Timestamp], list[pd.Timestamp], bool]: ...
def select_quantile_windows(pred: pd.DataFrame, trade_date: pd.Timestamp) -> tuple[list[pd.Timestamp], list[pd.Timestamp], bool]: ...
def select_oracle_windows(rt_true: pd.Series, trade_date: pd.Timestamp) -> tuple[list[pd.Timestamp], list[pd.Timestamp], bool]: ...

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
    daily_results: pd.DataFrame      # 必含 anchor_id 列

def capture_ratio(pred: pd.DataFrame, rt_true: pd.Series, decision: str = "p50") -> CaptureResult: ...
def aggregate_capture(results: list[CaptureResult]) -> CaptureResult: ...

@dataclass
class AnchorCurves:
    asof: pd.Timestamp
    pred: pd.DataFrame               # p10/p50/p90
    rt_true: pd.Series
    meta: ForecastMeta

@dataclass
class SplitMetrics:
    split_name: str                  # "eval" | "test"
    anchor_count: int
    independent_anchor_count: int
    mae_by_horizon: pd.DataFrame     # columns: bucket, mae, observed_points, missing_points, total_points, valid_ratio
    quantile_calibration: pd.DataFrame  # columns: quantile, bucket, coverage, width, crossing_rate, season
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
    # 无 plot_path（P0-7）

def evaluate(
    predictions: dict[pd.Timestamp, pd.DataFrame],
    split: SplitResult,
    data_dir: str,
    decision_modes: tuple[str, ...] = ("p50", "quantile"),
) -> EvaluateResult: ...
```

**SOC 与结算（GPT-补 2 / D-3，唯一口径）**：

```
SOC_{t+1} = SOC_t + η_c·E_{c,grid,t} − E_{d,grid,t}/η_d
0 <= SOC_t <= E_capacity
0 <= E_{c,grid,t}, E_{d,grid,t} <= P·Δt
日循环闭合：SOC_day_end = SOC_day_start = 0  ⇒  ΣE_{d,grid} = η_c·η_d·ΣE_{c,grid}
profit = Σ_t p_t·E_{d,grid,t} − Σ_t p_t·E_{c,grid,t}
         − c_deg_per_chg_mwh · Σ_t E_{c,grid,t}
```

- `p_t` 带符号，负价充电为收益、负价放电为亏损，禁止取绝对值（P2-5）。
- 充 / 放窗口各连续 8 点，互不重叠，充电窗早于放电窗；逐点更新 SOC；最后一点允许部分充放电，禁止向上取整均分造成超额放电；`assert SOC_end == SOC_start`。
- `c_deg_per_chg_mwh` 是**唯一**退化成本参数（元 / MWh 电网侧充电量）；`DailyTradeResult.degradation_cost_yuan = c_deg_per_chg_mwh * charge_energy_grid_mwh`；门控与结算不得重复折算效率。

**门控（D-3 显式公式，两个策略共用同一结算执行器）**：

```
Spread = η_c·η_d·P̄_dis − P̄_chg − C_DEG_PER_CHG_MWH > 0  才交易
p50      : P̄_dis = mean(P50_dis),  P̄_chg = mean(P50_chg)
quantile : 选窗 放窗=argmax mean(P90)、充窗=argmin mean(P10)
           门控 P̄_dis = mean(P10_dis)、P̄_chg = mean(P90_chg)（保守）
```

- `oracle_same_rule`（P2-5 更名）：只使用当日真实 RT，枚举所有合法窗口组合，使用**完全相同**的 SOC 执行器 / 功率 / 容量 / 效率 / 退化成本，取实际收益最大组合；不访问预测值、不跨日携带能量。报告中声明「同规则最优收益」，**不得称为理论收益上限**。
- `capture_ratio`：`eligible = {d : profit_oracle_same_rule,d > ORACLE_PROFIT_ELIGIBLE_YUAN}`；`capture_total = Σ_eligible profit_pred / Σ_eligible profit_oracle`（分子分母**同一批 eligible 日**）；`capture_daily_mean = mean(profit_pred,d / profit_oracle,d)` over eligible；`eligible_days=0` 时两者为 `None`，不得返回 0；`oracle_profit_total_yuan` / `pred_profit_total_yuan` / `opportunity_loss_yuan` 按**全部有效日**统计，`eligible_*_yuan` 单列避免误除。
- `trade_rate = trade_days / total_days`；`neg_profit_days` 为预测策略实际收益 <0 的日数；`negative_price_days` 单列（当日真实 RT 出现负价），**不因收益为负而自动剔除**（P2-5）；`missing_days` 单列。
- 逐日有效性：当日 96 点可观测比例 `>= DAILY_MIN_OBSERVED_RATIO` 才计入 `total_days`；缺失日不计入策略收益与 Oracle 比值，不得当作零收益日。锚点级与日级共用同一阈值。
- `daily_results` 必含 `anchor_id`；`aggregate_capture()` 按同批 eligible 日汇总多锚点，`capture_quantile_minus_p50` = 两策略 `capture_total` 之差（任一为 `None` 则 `None`）。

**MAE / 校准**：`MAE = Σ|P50 − y| / N_observed`，按 `HORIZON_BUCKETS` 四桶各报 MAE、可观测点数、缺失点数、总点数、有效样本比例；分位数覆盖率按分位 × 桶 × 季节报，并检查 P10/P50/P90 交叉率与区间宽度；跨锚点按可观测点数加权并报分母。

**`evaluate()` 规则**：只评估 `split.eval_anchors` 与 `split.test_anchors`；不得自行生成锚点、不得自行拟合全局阈值、不得使用 `audit_full()`；每锚点真值只由 `EvalTruthView` 读取；预测 index 与真值 index 必须完全一致；必须报告独立锚点数；`by_split` 分别给出 eval / test 的 `SplitMetrics`，不得混成一个指标；`forecast_meta` 按锚点保存。

### `src/plotting.py`

```python
def plot_anchors(result: EvaluateResult, out_path: str) -> str: ...
```

- 数据源为 `result.by_split[*].curves`（`AnchorCurves`），**不重新读 CSV、不调用 `forecast()`**；
- PNG；至少展示多锚点真实 RT 与 P50、P10–P90 区间；缺失真实值处断线，禁止插值；每锚点独立标注 `forecast_start` 与 `ForecastMeta.forecast_switch_time`；切换点只来自 meta，禁止按行号猜测；
- 无 vintage 时图例标注「全 horizon 使用代理」；返回实际保存路径。

---

## 2 模块规则

1. **M0**：构造期物理切片；所有读方法 `end > asof` 抛 `LeakageError`；forecast 按 `published_at <= asof` 折叠单版本；`published_at <= valid_time` 硬断言（D-4）；返回独立副本；`FeatureView` 是唯一具体视图类。
2. **M1**：`audit_asof()` 只进训练/预测前质检；`audit_full()` 物理位于 `scripts/`，与 `src/` 预测链无依赖。
3. **M2**：所有模板 / 漂移 / 限幅参数仅由 `<= asof` 数据计算，`ProxyMeta.fit_end <= asof`；`build_proxy_bundle()` 是 M3 获取代理的**唯一**通道。
4. **M3**：输出 `FeatureResult`；历史特征信息集固定 asof；禁止按目标时刻回看真实 RT；37 列顺序冻结；元数据走 `FeatureMeta`，不走 `attrs`。
5. **M4**：锚点只来自 `SplitResult`；标签只经 `labels.py`；训练集 `RangeIndex` + 位置断言；三模型 + `ModelBundle` 版本齐备。
6. **M5**：`forecast()` 先做训练边界断言；保 P50 的夹逼修复；clip 不改标签；输出 `(pred, ForecastMeta)`。
7. **M6**：`oracle_same_rule` 口径声明；capture 分子分母同批 eligible；负价带符号；eval/test 分开；画图只消费 `AnchorCurves`。
8. 所有模块不得通过全局变量共享预测数据、标签或 View 对象；不得 import 其他模块以下划线开头的内部函数。

---

## 3 依赖图与静态检查

| 模块 | 可以 import |
|---|---|
| `config.py` | 标准库、pandas、numpy（不得 import 任何 `src.*`） |
| `views.py` | `config.py` |
| `audit.py` | `config.py` |
| `proxies.py` | `config.py`, `views.py` |
| `features.py` | `config.py`, `views.py`, `proxies.py` |
| `labels.py` | `config.py` |
| `eval_truth.py` | `config.py` |
| `split.py` | `config.py`, `views.py`, `labels.py`（**仅 `LabelView.label_index()`**，D-6） |
| `dataset.py` | `config.py`, `views.py`, `proxies.py`, `features.py`, `labels.py`, `split.py` |
| `model.py` | `config.py`, `features.py`, `dataset.py`, `split.py` |
| `forecast.py` | `config.py`, `views.py`, `proxies.py`, `features.py`, `model.py` |
| `evaluate.py` | `config.py`, `eval_truth.py`, `split.py`, `forecast.py`（**仅类型导入 `ForecastMeta`**） |
| `plotting.py` | `evaluate.py`, `forecast.py`（仅类型） |
| `main.py` | 所有公开入口 |
| `scripts/audit_full.py` | `src.audit.FullAuditResult` |

CI 静态检查（失败即阻断）：
1. `features.py` / `proxies.py` / `forecast.py` 依赖闭包不得含 `labels.py`；
2. `features.py` / `proxies.py` / `dataset.py` / `forecast.py` 依赖闭包不得含 `eval_truth.py`；
3. `evaluate.py` 不得调用 `LabelView`，不得调用 `forecast()` 重新生成预测（P2-4）；
4. `audit_full` 不得进入 M2–M5 **及 `main.py`** 依赖闭包；
5. `features.py` 不得直接读取 CSV；`forecast.py` 不得现场训练模型；
6. `split.py` 不得引用 `LabelView.labels()`（仅 `label_index()`）；
7. `evaluate.py` 不得修改模型或重新拟合特征统计量；
8. 只允许 import 本文档列出的公开类型与公开函数。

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
  tests/__init__.py  fixtures.py  test_*.py
  main.py  requirements.txt  .gitignore
```

所有模块使用包绝对导入 `from src.config import ...`；禁止 `from views import ...`。`data_dir` 默认相对项目根目录，路径解析由 `config.ROOT` 提供。

### 4.2 共享 fixture（`tests/fixtures.py`，A 负责）

```python
def synthetic_data_dir(
    tmp_path,
    days: int = 463,
    start: str = "2025-01-01 00:00:00+08:00",
    with_forecast_vintage: bool = True,
    revision_versions: bool = True,
    backfill_violation: bool = False,
) -> str: ...

def validate_schema(data_dir: str) -> list[str]: ...
```

生成规则：tz `Asia/Shanghai`、15 min、唯一连续升序；RT 含正价 / 负价 / 缺失；DA 平滑日内曲线；actuals 全 8 列；forecasts 全 6 列；`with_forecast_vintage=True` 时生成 `published_at`（`<= valid_time`），同一 `valid_time` 可有多个发布版本；`revision_versions=True` 时追加「`published_at > asof` 的晚期修订版」用于剔除测试；`backfill_violation=True` 时注入一行 `published_at > valid_time` 用于 D-4 硬断言测试；`validate_schema()` 按 0.3 校验并返回错误列表。测试必须覆盖节假日、周末、调休工作日、跨季节。

### 4.3 最低自测

| 模块 | 必须通过 |
|---|---|
| M0 | 正常历史读取、越界抛错、vintage 过滤、`published_at>valid_time` 硬失败、重复时间戳报错、物理切片不变性 |
| M1 | 缺失率、重复时间、间隔异常、字段缺失、`fit_end <= asof` |
| M2 | DA 代理、forecast 代理、真实/代理切换、无 vintage 降级、整行回退 |
| M3 | 37 列列序、输出行数、来源时间检查、缺失掩码 |
| M4 | purge（2976 步精确边界）、X/y 位置对齐、缺失标签 mask、save/load |
| M5 | 三分位预测、列序检查、保 P50 夹逼、clip、训练边界断言 |
| M6 | SOC 闭合、负价结算、Oracle 同规则、capture 分母、缺失真值处理 |
| 图表 | 多锚点、切换点标注、缺失 RT 断线 |

### 4.4 发布阻断防泄漏测试（17 项）

1. `rt(end=asof+15min)` 抛 `LeakageError`；2. `da(...)` 同；3. `actuals(...)` 同；
4. `published_at = asof+15min` 的版本不得进入真实 forecast；
5. 同一 `valid_time` 多版本取 `asof` 时已发布的最新版；
6. 修改 `asof` 之后 RT/DA/actuals，当前锚点特征值完全不变；
7. 修改 `asof` 之后发布的 forecast 版本，当前锚点特征值完全不变；
8. 修改未来真实 RT 标签，`build_features()` 输出完全不变；
9. `h>192` 时 `is_fcst_real == 0`；
10. `forecast_vintage_available=False` 时全 horizon `is_fcst_real == 0`；
11. `make_split()` 在训练标签窗口侵入评估信息集时抛 `LeakageError`；
12. `features.py` 依赖闭包不含 `labels.py` / `eval_truth.py`；
13. `forecast.py` 依赖闭包不含 `labels.py` / `eval_truth.py`；
14. `audit_full()` 不进入 M2–M5 及 `main.py` 依赖闭包；
15. 任何历史特征 `max(source_time) <= asof`；
16. `published_at > valid_time` 构造视图抛 `DataContractError`（D-4）；
17. `forecast(asof <= bundle.trained_label_end_max, bundle)` 抛 `LeakageError`（P2-3）。

第 6–8 项必须用「修改未来数据后重新计算」验证，不能只检查最终 DataFrame 的 index。

### 4.5 `requirements.txt`

锁定同一份：Python 3.11、pandas、numpy、lightgbm、scikit-learn、chinese-calendar、matplotlib、pytest。CI 与本地使用相同 Python 次版本与依赖版本。

### 4.6 `main.py` 唯一编排

```
1 读取配置、检查数据
2 audit_asof / 数据契约检查
3 make_split
4 train
5 ModelBundle.save
6 ModelBundle.load
7 对 eval/test 锚点逐个 forecast
8 evaluate
9 plot_anchors
10 输出报告与模型元信息
```

训练先于预测；预测使用**已保存并重新加载**的 `ModelBundle`；评估只消费预测结果和 `EvalTruthView`；画图只消费 `EvaluateResult`；`main.py` 不实现特征、代理、模型或结算逻辑，不直接读 CSV。

---

## 5 冻结规则

v1.2 冻结后：不允许私自增删参数、改变返回类型、改变列名或列序、改变时间边界、绕过 M0 / 标签隔离 / purge、改变储能结算口径、通过模块内部 import 绕开公开接口。

确需修改：① 提出变更项；② 说明受影响模块；③ 升级文档版本；④ 更新共享 fixture 与契约测试；⑤ 三位实现者确认后合并。

**冻结标准**：三位实现者只依据本文件及公共 `config.py`，不需要互相询问参数含义、时间边界、数据列名、模型路径或收益口径，即可完成各自模块；所有模块通过共享 fixture 自测后 `python -m main` 能完整执行训练、预测、评估、画图。

---

## 6 实现者 A 开工确认清单（7 条放行条件已全部落实声明）

| # | 放行条件 | 落实位置 | 状态 |
|---|---|---|---|
| 1 | P0-1 删时间别名，唯一公式 `asof + 97*FREQ` | 0.1 / 12.1 改写 | 已落实 |
| 2 | P0-3 补全全部被截断签名 + 完整 37 列 `FEATURE_COLUMNS` + `forecast_index()` 独家归 `config.py` | 1.1–1.9 / 0.7 | 已落实 |
| 3 | P0-4 `ProxyBundle.asof` + `FeatureMeta` / `FeatureResult` 数据通道 | 1.5 / 1.6 | 已落实 |
| 4 | P0-2 forecast 复合唯一 + `valid_time` / `published_at` 列名映射 | 0.3 | 已落实 |
| 5 | P1-5 vintage 运行时探测 + `forecast_switch_time` Optional + 降级跳过 `forecasts()` | 0.4 / 1.5 | 已落实 |
| 6 | P0-5 储能门控/结算统一 `η_cη_d` 与单一 `c_deg_per_chg_mwh` | 0.6 / 1.9 / D-3 | 已落实 |
| 7 | P2-1 / P2-3 `BaseView` 物理切片 + `forecast()` 训练边界断言 | 1.3 / 1.8 | 已落实 |

A 另需确认（v1.1 §11.2 保留）：`ACTUALS_COLS` 为 8 列、`FCST_COLS` 为 6 列；历史 RT/DA/actuals 最晚可见时间就是 `asof`；`forecast_index()` 首点为 `asof+97*FREQ`；无 vintage 不猜测发布时间。

**声明：7 条放行条件全部落实，A 可开工，无需向 B/C 询问任何语义。**

---

## 7 三人串行开发顺序

| 阶段 | 负责人 | 交付物 | 下游可开工条件 |
|---|---|---|---|
| 一 | A（M0+M1+M2） | `src/config.py`（冻结 SCHEMA/常量/`forecast_index`）、`src/views.py`、`src/audit.py`、`scripts/audit_full.py`、`src/proxies.py`、`tests/fixtures.py`、`tests/test_m0m2.py` | B/C 拿到 config + View + `ProxyBundle` 完整签名即可并行编码，无需等实现体 |
| 二 | B（M3+M4） | `src/features.py`、`labels.py`、`split.py`、`dataset.py`、`model.py` | C 拿到 `ModelBundle` / `FEATURE_COLUMNS` / `train()` |
| 三 | C（M5+M6+入口） | `src/eval_truth.py`、`forecast.py`、`evaluate.py`、`plotting.py`、`main.py` | 集成 |
| 四 | 三方 | `python -m main` 全链路 + 17 项防泄漏测试全绿 | 交付 |

硬规则：任何模块不得以临时修改其他模块签名的方式解决集成问题；接口确需变更须按第 5 章升级文档版本并更新共享测试。A 不得修改 `features.py` / `dataset.py` / `model.py` / `forecast.py` / `evaluate.py`；B 不得修改 `views.py` / `proxies.py` / `forecast.py` / `evaluate.py` / `eval_truth.py`；C 不得修改 A、B 的任何文件。
