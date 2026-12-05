# jiewuji · 电力现货节点电价 30 天外推预测

预测未来 30 天（T+0 ~ T+29，每天 96 点、15 分钟网格）的实时电价 RT，
输出 P10/P50/P90 三分位并评估储能套利捕获率。接口契约见
`docs/interface-v1.2.md`（v1.2.3 冻结版 + 文末 §9 未升版增量登记），
MAE 缺口修复的完整实验记录见 `docs/mae-surgery-report.md`，
Task1 理论答题稿见 `docs/task1-theory-answer.md`。

## 环境（先装再跑，缺包会静默改变结果）

```bash
pip install -r requirements.txt   # Python 3.11/3.12，版本锁定
```

**必须按锁定版本安装**（含 `chinesecalendar==1.12.1`、`lightgbm==4.7.0`）。
缺少 `chinese_calendar` 时节假日特征会静默降级为全未知（−1），基线即从
114.94/150.38 漂移到 114.37/…（本次评审发现的数字漂移即源于环境缺包）。

## 运行（生产链路）

```bash
# 全链路（训练 -> 逐锚点预测 -> 后处理层 -> 评估）：
python -m main --asof "2026-03-07T23:45:00+08:00"
# 或环境变量：ASOF="2026-03-07T23:45:00+08:00" python -m main
# asof 必须为自然日 23:45、带 Asia/Shanghai 时区（接受 ISO 偏移写法，会自动转换）。

# 自定义目录时，--model-dir 与 --output-dir 必须指向不同目录：
python -m main --asof "2026-03-07T23:45:00+08:00" \
  --model-dir artifacts/models --output-dir artifacts/outputs
```

**目录约束**：`--model-dir` 存放 G-2 四文件 bundle（`metadata.json` +
p10/p50/p90.txt），`ModelBundle.load()` 按四文件布局逐项校验——不要把
`--output-dir` 指到 `--model-dir` 或其子目录，避免多余文件混入 bundle 目录
导致加载校验失败；气候态表自动写兄弟目录 `<model-dir>_post/climatology.csv`。

**Windows 注意事项**：模型保存已修复为以 `r+b` 重新打开文件句柄再 `fsync`
（commit `1d556f8`，需文件以可写模式打开）；若保存仍报句柄/占用错误，
检查杀毒软件/同步盘（OneDrive 等）是否锁住了 `artifacts/models/` 下的
`.txt` 模型文件，或将 `--model-dir` 指向本地排除目录。

产物（`artifacts/outputs/`）：

| 文件 | 内容 |
|---|---|
| `report.json` | 审计、切分、`by_split.overall_mae`（整体 MAE）、分桶 MAE、分位数校准、capture 双口径、后处理层统计 |
| `predictions_truth.csv` | 逐点预测值/真实值（eval+test 全部锚点，交付要求项；后处理后口径） |
| `anchors.png` | 多锚点 RT/P50/P10-P90 对比图 |

## 后处理层（M7，v1.2.3 未升版增量，见 interface §9）

`forecast()` 之后、`evaluate()` 之前由 `main` 编排应用（`src/postprocess.py`）：

1. **季节条件中位数嫁接层**：训练标签中坍塌(RT<0)占比 ≥
   `SEASONAL_COLLAPSE_RATE_THRESHOLD`(0.5) 的 (month, slot) 格点，把
   h≥`SEASONAL_MIN_HORIZON_STEPS`(97) 的 P50 拉向该格点训练中位数。
   动机与全部证据：`docs/mae-surgery-report.md` §一/§四。
2. **分时段分位混合层**：当日 P50 滑动均值 argmax/argmin 选峰/谷窗，
   峰掺 P90、谷掺 P10，`PEAK_VALLEY_BLEND_W`(0.15)、窗宽
   `PEAK_VALLEY_BLEND_WIDTH_STEPS`(16)——由统一选点协议 R1-R3 在 Eval
   中性区内选定（`scripts/mae_surgery_lab.py::select_blend_config`），Test 仅终验。

两层只改 P50、保序、不读真值、不读未来信息；`PEAK_VALLEY_BLEND_W = 0`
或删除 `models_post/` 即可整体关闭对应层（全关后行为与冻结版 v1.2.3 一致）。

## 实验室（离线选型）与生产链路的边界

`scripts/mae_surgery_lab.py` 是**离线选型实验**：它读取 Eval 真值做选点
（季节层 walk-forward、分位混合 R1-R3 扫描），Test 只作终验；缓存与产物在
`artifacts/lab/`（gitignore，不入库），其中 `stage_final` 的预测由生产路径
现场重建（train → load → forecast），定版数字与 `python -m main` 逐位一致。

**生产链路（`src/` + `main.py`）零泄露**：特征/训练只用 `<= asof` 信息，
后处理层只读训练标签统计（气候态表）与预测自身分位数，不读任何评估真值、
不读未来信息；实验室的任何代码都不在 `src/` 的预测依赖图里。

## 复现 MAE 修复实验（可选，离线）

```bash
python -m scripts.mae_surgery_lab --stage all   # 诊断/对照/扫图（约 30-40 分钟）
python -m scripts.mae_surgery_lab --stage final # 定版（生产路径重建 + 选点 + 终验）
```

阶段：diag（数据覆盖诊断）→ cache（特征/标签缓存）→ baseline（基线复现+Bias
分解）→ split（拆模型对照）→ pareto（分位混合扫图）→ anatomy/deepdive/signal
（误差解剖/坍塌深挖/时机可学习性）→ collapse（坍塌层对照）→ retrain（过采样与
容量对照）→ seasonal（季节层 walk-forward）→ vintage（契约代价探针）→ final
（统一协议定版）→ report（汇总）。单阶段可用 `--stage <name>` 单独运行。
