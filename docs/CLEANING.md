# 离线数据清洗说明（v1.2.3 配套，信息性文档）

> **本文件不是冻结接口文档**。随 v1.2.3 一同交付：`docs/interface-v1.2.md` 已升 v1.2.3，
> 落实 H-1（预测窗口自 T+0 起算）与 H-2（取消 CLIP_MIN 硬裁剪）两处接口修正；
> 清洗模块本身不新增公共签名。本文件说明「清洗怎么用、为什么这么定、与 H-1/H-2 的关系」。

## 1 定位：清洗在哪一层

```
[ 原始 CSV ]  ──►  【离线预处理层：scripts/clean_data.py + src/clean.py】  ──►  [ 清洗后 CSV 目录 ]
                              （一次性、可重跑、可审计、可开关）
                                          │
                                          ▼
                    config.parse_table / validate_table（§0.3 契约校验，未改）
                                          │
                                          ▼
                    FeatureView 按 asof 物理切片（§1.3，未改）──► M2 / M3 / M4 …
```

**裁决：清洗既不在加载层，也不在 View 层，而是独立的第三层（离线预处理层）。**

| 候选层 | 为什么不放 |
|---|---|
| `config.parse_table` 加载层 | 它是 §0.3 唯一契约校验器，`FeatureView` / `audit_asof` / `fixtures.validate_schema` 三处共用。塞进业务策略会把「合格性判定」和「数值加工」混在一起，且任何阈值调整都会同时改变三处行为。 |
| `FeatureView` 层 | View 的职责是「按 asof 物理切片 + 防泄漏」（P2-1）。分段插值、长段统计、跳点检测都需要全表视野，放进去必然破坏物理切片；更要命的是它会被 B/C 的 M3–M6 直接依赖，改它等于让两人写到一半的接口变脸。 |
| **离线预处理层（采纳）** | 一次性处理、产物是普通 CSV、`FeatureView` 完全不知道数据被洗过。清洗可用全表视野做训练数据准备，而外推期特征仍由 View 按 `<= asof` 切开，`> asof` 的真实值进不了模型输入。 |

**边界口径**：清洗是训练集数据处理，允许用双侧邻点做短段填充，不被防泄露规则捆住；防泄露只约束外推期特征构造。清洗后 `FeatureView` 的 `end > asof → LeakageError`、`forecasts()` 越界不 clamp、vintage 可见性判定**一条未动**。

**与 H-1 的交接点（唯一一处）**：v1.2.3 把 `forecast_index` 起点从 `asof + 97*FREQ` 改为 `asof + FREQ`（T 当日 00:00 起算），`FeatureView.forecast_start` 同步改为 `asof + FREQ`。清洗产物是**普通 CSV、不含任何目标窗口概念**，因此 H-1 不需要重跑清洗、不需要改清洗代码；`clean_table` / `clean_all_tables` 签名与行为完全不变。T 当日 RT 真实值在训练/特征构造时仍不可见（View 仍按 `<= asof` 切片），变的只是预测覆盖范围。

## 2 真实数据实测（远端 `data/` 四张表，各 44448 行）

时间范围 2024-12-30 00:15 ~ 2026-04-07 00:00，15 min 网格。四表**全部通过** v1.2.3 `parse_table` + `validate_table`（0 errors），因此清洗不需要修时间轴。

| 表 | 列 | 缺失率 | 连续缺口段（点数） |
|---|---|---|---|
| `target_rt_price.csv` | 1 | 864 / 44448 = **1.944%** | 3 段：192 / 192 / 480 |
| `feature_da_price.csv` | 1 | 35424 / 44448 = **79.698%** | 2 段：35232（367 天）/ 192（2 天） |
| `feature_actuals.csv` | 8 | 0.864% ~ 7.775% | 2~4 段/列，最长 3072（32 天） |
| `feature_forecasts.csv` | 6 | 0.216% ~ 0.648% | 1~2 段/列，96~192 点 |

**最重要的一条实测结论**：这份数据的缺失**不是散布的 1~2 点，而是整段整段的连续大块**。所有缺口 ≥96 点（24 小时），DA 最长一段 35232 点（367 天）。

所以笔记里「1~2 条前后向填充 / ≤3h 插值」在这份数据上**一个点都不会触发**，照抄分级策略等于什么都不做。清洗的主战场必须改成：

1. **长段分级标记**（不伪造、保留 NaN、把段清单写进报告）
2. **孤立尖峰异常值修复**（这是清洗真正改变数值的地方）
3. **按表分配下游消费者**（M2 代理 / M3 NaN 传播 / M4 sample_mask）

另外：`feature_forecasts.csv` 是 **7 列、无 `published_at`**，走 v1.2.3 §0.4 的无 vintage 全代理降级路径；清洗不新增该列，也不改变这一点。

## 3 DA 80% 缺失：三选一裁决 = **标记 + 代理（mask_proxy）**

| 方案 | 裁决 | 理由 |
|---|---|---|
| 分段插值 | ❌ 否决 | 有值段只有 2026-01-01 ~ 2026-04-05（9024 点 ≈ 94 天），前面 **367 天整段为空**。跨越 367 天做直线插值会把两个不相干时期的价格连成一条假斜坡，模型会学到根本不存在的趋势，比 NaN 更毒。 |
| 拆模型 | ❌ 否决 | v1.2.3 冻结 37 列 `FEATURE_COLUMNS` + 单一 `ModelBundle`（P10/P50/P90）；B/C 正在按 v1.2.3 写 M3–M6。拆模型要动特征列、训练集、模型签名，属于接口变更，本轮不做。 |
| **标记 + 代理** | ✅ **采纳** | 长段**一个点都不填**，保留 NaN；「标记」是 `CleanReport` 里的段级元数据（JSON 落盘），**不进特征矩阵、不加列、不改 SCHEMA**；「代理」是接口里已经存在的消费者链。 |

**消费者链（全部是 v1.2.3 已有能力，零新增签名）**：

```
清洗层：DA 长段保留 NaN + 段级标记
   ↓
M2 da_proxy：只用 <= asof 的可见 DA 历史模板；历史为空时按 F-12 反例
             返回全 NaN + ProxyMeta.fallback_used=True（不抛错、不插值）
   ↓
M3 build_features：da_proxy 列按「缺失保留 NaN，禁止插值」传播
   ↓
M4 sample_mask：排除标签/样本不可用的行
```

报告里附了 DA 有值段的稳健基线（`observed_rows=9024`、`median=340.0`、q10=-61.0、q90=458.35、按 dow 中位数），供将来评估「是否值得给 da_proxy 加长尺度季节性兜底」。**本版只给数，不接入**，不写任何 CSV、不进特征。

**必须如实说明的限制**：由于 DA 前 367 天全空，落在这一区间的 `asof` 会让 `da_proxy` 整列 2880 点全 NaN。实测 `asof=2025-06-01 23:45` 时：

```
FeatureView OK / audit_asof schema_errors=[] / build_proxy_bundle OK
da_proxy NaN count = 2880, meta["da"].fallback_used = True
```

这是「不伪造」裁决 + 接口既有 NaN 传播的**预期行为，不是 bug**；LightGBM 原生支持 NaN 缺失。若要改善，需让 `da_proxy` 在无历史时回退到跨锚点季节性基线 —— 那会动 `src/proxies.py` 的模板逻辑或新增 config 常量，**属于公共接口变更，必须升 v1.2.4 并走 §5 三人确认**。本轮明确不做。

## 4 异常值：为什么纯 `|z|>3` 被默认关闭

笔记建议「diff 超阈值置 NaN 再插值、滚动 z-score |z|>3 置 NaN」。在真实数据上直接套用会大规模误杀：

| 表/列 | 纯 `|z|>3` 命中 | 占该列 |
|---|---|---|
| RT | 5419 | 12.2% |
| `act_new_energy_type_12` | 15096 | 34.0% |
| `fcst_new_energy_type_13` | 16699 | 37.6% |

原因是多列滚动 MAD 退化为 0（DA、fcst_water、fcst_new_energy_type_14 的 MAD≈0），z 的分母趋零，任何微小波动都 >3；同时真实电价/负荷本身波动幅度大。这正撞在笔记「噪声平滑别过度」的警告上。

**采纳的规则（默认）**：`孤立单点尖峰 ∩ 滚动稳健 z>3`

- 「孤立尖峰」= 前后 **3h 内**各有一个有效观测，且该点相对**两侧都**偏离分位数阈值（`jump_quantile=0.995`）。这样真实的电价阶跃（A 跳到 B 并保持）和连续负价段都不会被误判。
- 滚动 z 用 `median + MAD`，并对 MAD 加量级下限 `2% × (q99−q01)`，防分母退化。
- 两者**取交集**后四表合计命中 **852 点 / 711168 单元格 = 0.12%**，量级合理。
- `--zscore-only` 保留纯 z 模式供实验对比，默认关闭。
- 命中点置 NaN 后交由短段填充修复（笔记的「置 NaN 再插值」）。

**CLIP_MIN 硬裁剪已随 v1.2.3 / H-2 取消**：`CLIP_MIN = None`、`CLIP_MAX = None`、`CLIP_MIN_CONFIRMED = False`（后者仅为兼容 M5 现有读取而保留，不生效），外推期输出**不得截断**，`ForecastMeta.clip_min / clip_max` 恒为 `None`、`clip_changed_count` 恒 0。依据是本模拟环境的考核要求「捕获极值」「曲线形态不严重失真」：真实 RT 最低 -100，低于 -50 的点 8244 个、占非空值 19%，硬裁剪会把这 19% 全部截成 -50。极值交给模型与分位数区间自行学习（quantile loss 对尾部天然稳健），**本版不引入 winsorize**——它是训练集侧的软处理，但会改变标签分布、且与「极值交给模型」冲突；若将来确需，必须走 v1.2.4 升版。

清洗层同样**不做任何硬上下界裁剪**：`RT min=-100`、`DA min=-80` 是合法负电价（§0.3 明确「允许负价」），本层的「异常值裁剪」专指统计异常点剔除（孤立尖峰 ∩ 稳健 z），不是边界 clamp。

## 5 缺失分级（保留笔记框架，但按实况调整主战场）

| 连续缺口 | 处理 | 本数据是否触发 |
|---|---|---|
| 1~2 点 | 前向填充；段首才允许后向（`--causal-only` 可禁用） | 用于修复 852 个异常点产生的洞，✅ 310 点 |
| 3~12 点（≤3h） | 两侧线性插值 | ✅ 99 点 |
| 13~96 点（≤24h） | **保留 NaN + 标记该日不可用**（交 `sample_mask`） | 7 段 |
| >96 点（>24h） | **保留 NaN + 标记长段**；DA 走 `mask_proxy` 硬保护 | 22 段 |
| forecasts 任意长度 | **保持 NaN 不插值** → M2「任一列缺失即整行六列回退代理」 | 443 个异常点 |

forecasts 不插值的理由：复合版本键语义 + §1.5 已有整行回退；用别的时刻/别的版本的值去填，会污染版本纯度。

**清洗前后缺失数解释**（诚实口径，别只看「缺失率下降」）：

```
44256 → 44699（+443）
  短段填充 310 + 插值 99 = 409 个异常点被修复
  852 个异常点中 443 个落在长缺口边界、无可靠邻点 → 按「不伪造」保留 NaN
  这 443 个全部来自 forecasts（设计上就不插值，交 M2 整行回退）
  原始 44256 个长段缺失，一个都没被伪造填充
```

清洗的目标不是降低缺失率，而是**消除统计异常尖峰 + 把长段缺失结构化标记出来**。

## 6 audit 统计口径：不改代码

`src/audit.py` 一行未改。理由：

1. `audit_asof` 的语义是「当前 `data_dir` 指向的数据集在 `<= asof` 的摄入质量 + 契约校验」。对清洗后目录跑，它报清洗后的读数；对原始目录跑，它报原始读数 —— **同一份代码对同一份数据的正确读数**，不存在口径分裂。
2. 因为 DA 长段保留 NaN，清洗后 audit 对 `asof=2025-06-01` 仍如实报 `feature_da_price.csv:da_price` 缺失率 1.0、`schema_errors=[]`，没有出现「清洗把缺失洗没了、审计看不见」的假象。
3. 原始质量不丢失：默认输出到独立目录 `data_cleaned/`，原始 `data/` 不动；`--in-place` 时先备份到 `data/raw_backup/`。想看 1.9% / 80% 的原始分布，对原始目录跑 `audit_asof` 即可；`CleanReport.tables[*].missing_before` 也永久留档。
4. 若给 `AuditResult` 加 `pre_clean_missing_rate` 之类字段，会动公共签名 → 触发升版 → B/C 停工。不值得。

`schema_errors` / D-4 / 15min 网格 / 唯一键 / 复合键排序 / 数值 dtype 全部不变：清洗写回前用 `parse_table` + `validate_table` 自检，写回后再做一次 round-trip 自检，两次都 PASS 才算完成。

## 7 对 v1.2.3 接口的影响评估：**清洗零新增签名，随 H-1/H-2 一同升版**

| 文件 | 状态 |
|---|---|
| `docs/interface-v1.2.md` | 升 **v1.2.3**（H-1 / H-2）；四个代码版本号统一升 `1.2.3` |
| `src/config.py` / `views.py` | 按 H-1 / H-2 改（`forecast_index` 起点、`PURGE_LABEL_END_STEPS=2880`、`CLIP_MIN=None`、版本号）；`audit.py` / `proxies.py` 未改 |
| `scripts/audit_full.py` / `tests/fixtures.py` | **未改** |
| `tests/test_m0m2.py` | 仅更新 `forecast_index` 起点与末点断言（H-1） |
| M3–M6 全部文件（`features.py` … `plotting.py`、`main.py`） | **A 未改**；B/C 需按 §8 重写清单自行调整 |
| `src/clean.py` / `scripts/clean_data.py` / `tests/test_clean.py` | 新增（清洗模块，仅版本措辞随 v1.2.3 对齐） |
| `docs/CLEANING.md` | 新增（本文件，信息性） |

**为什么清洗模块的新增公开符号本身不触发升版**（本次升版由 H-1/H-2 触发）：§5 约束的是 §1.1–§1.9 / §0.3 / §0.6 里**被 M0–M6 跨模块消费的公共接口**。`clean.py` 不被任何预测模块 import，不进 §3 依赖表（只 import `config`，且只用文档已列出的 `parse_table` / `validate_table` / `TABLE_VALUE_COLS` / `SCHEMA_VERSION`）；它的策略参数只作为函数默认值与 CLI flag，**不写入 `config.py`**，不构成 §0.6 公共常量。这与当年新增 `scripts/audit_full.py` 不升版是同一个先例。清洗产物写回前后各做一次 `parse_table`+`validate_table` 自检，两次 PASS 才落盘，所以 §0.3 的列数/dtype/唯一键/排序/D-4/网格全部保持。

**给 B / C 的明确结论**：清洗模块本身零新增签名、零改 M3–M6 文件；但 v1.2.3 的 H-1 / H-2 改了时间起点与 purge/clip 常量，**必须按 `docs/interface-v1.2.md` §8 的重写清单调整 M3–M6**。清洗层与 H-1 的交接点只有一处：`FeatureView.forecast_start` 改为 `asof + FREQ`，清洗产物（普通 CSV）不受影响，不用重跑清洗。

## 8 使用方式

```bash
# 1) 默认：输出到独立目录，不覆盖原始表
python -m scripts.clean_data --data-dir data --out-dir data_cleaned

# 2) 只看统计、不写任何文件
python -m scripts.clean_data --data-dir data --dry-run

# 3) 原地覆盖（先把四张原表备份到 data/raw_backup/）
python -m scripts.clean_data --data-dir data --in-place

# 4) 严格因果模式（禁止用右侧/未来观测做短段填充）
python -m scripts.clean_data --data-dir data --causal-only
```

报告默认落在 `artifacts/outputs/cleaning_report.json`，含逐列 `missing_before/after`、异常命中数、所有中段/长段清单、DA 裁决与基线、`policy` 快照、`notes`。

**接入全链路（零改代码）**：`main.py` 已有 `--data-dir`（v1.2.3 §4.6 未改），直接

```bash
python -m main --asof "2026-03-01 23:45:00+08:00" --data-dir data_cleaned
```

`config.DATA_DIR`、`run()` 签名、`audit_asof()` / `make_split()` / `train()` / `forecast()` / `evaluate()` 的调用形态全部不变。

## 9 自测与实跑结果

- `python -m pytest tests/test_clean.py -q` → **12 passed**（短段/段首、插值、长段、DA 裁决、尖峰修复、z 模式对比、负价不裁剪、forecasts 不插值、契约与形状保持、无 vintage 兼容、报告、round-trip）
- `python -m pytest tests/test_m0m2.py -q` → **28 passed**（v1.2.3 起点/末点断言已更新）
- 合计 **40 passed**；全仓库 51 passed / 1 failed，唯一失败是 C 侧 `evaluate.py::_weighted()` 引用不存在列 `_n` 的既有缺陷（v1.2.2 基线同样失败，与 H-1/H-2/清洗无关），C 按 `docs/interface-v1.2.md` §8.4 重写 M6 时一并修复
- 真实数据 dry-run + 真实写入 + `validate_schema([])` + `FeatureView(...)` 构造 + `audit_asof(...)` + `build_proxy_bundle(...)` 全链路 PASS，`round-trip 契约校验: PASS`

## 10 与 v1.2.3 两处接口修正的关系（一句话版）

| 修正 | 清洗模块要不要动 |
|---|---|
| **H-1 预测窗口自 T+0 起算** | **不要**。清洗产物是普通 CSV，不含目标窗口；`forecast_index` / `FeatureView.forecast_start` 的变化在下游 View 层生效。 |
| **H-2 取消 CLIP_MIN 硬裁剪** | **只改说明文字**。清洗层本来就不做硬裁剪，现与 `CLIP_MIN=None` 的全局口径一致；负价 -100 / -80 原样保留，正好服务本模拟环境「捕获极值」的考核要求。 |

`src/clean.py` 的 `CleanPolicy`、`clean_table()`、`clean_all_tables()`、`DA_LONG_GAP_POLICY="mask_proxy"` 三个裁决与全部阈值**一个都没变**。
