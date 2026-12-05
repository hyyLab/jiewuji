# jiewuji · 电力现货节点电价 30 天外推预测

预测未来 30 天（T+0 ~ T+29，每天 96 点、15 分钟网格）的实时电价 RT，
输出 P10/P50/P90 三分位并评估储能套利捕获率。接口契约见
`docs/interface-v1.2.md`（v1.2.3 冻结版），MAE 缺口修复的完整实验记录见
`docs/mae-surgery-report.md`。

## 运行

```bash
pip install -r requirements.txt   # Python 3.11/3.12

# 全链路（训练 -> 逐锚点预测 -> 后处理层 -> 评估）：
python -m main --asof "2026-03-07T23:45:00+08:00"
# 或环境变量：ASOF="2026-03-07T23:45:00+08:00" python -m main
# asof 必须为自然日 23:45、带 Asia/Shanghai 时区（接受 ISO 偏移写法，会自动转换）。
```

产物（`artifacts/outputs/`）：

| 文件 | 内容 |
|---|---|
| `report.json` | 审计、切分、分桶 MAE、分位数校准、capture 双口径、后处理层统计 |
| `predictions_truth.csv` | 逐点预测值/真实值（eval+test 全部锚点，交付要求项） |
| `anchors.png` | 多锚点 RT/P50/P10-P90 对比图 |

模型与气候态资产：`artifacts/models/`（G-2 四文件 bundle）与
`artifacts/models_post/climatology.csv`（季节嫁接层资产，训练时自动生成）。

## 后处理层（M7，v1.2.3 增量）

`forecast()` 之后、`evaluate()` 之前由 `main` 编排应用（`src/postprocess.py`）：

1. **季节条件中位数嫁接层**：训练标签中坍塌(RT<0)占比 ≥
   `SEASONAL_COLLAPSE_RATE_THRESHOLD`(0.5) 的 (month, slot) 格点，把
   h≥`SEASONAL_MIN_HORIZON_STEPS`(97) 的 P50 拉向该格点训练中位数。
   动机与全部证据：`docs/mae-surgery-report.md` §一/§四。
2. **分时段分位混合层**：当日 P50 滑动均值 argmax/argmin 选峰/谷窗，
   峰掺 P90、谷掺 P10，`PEAK_VALLEY_BLEND_W`(0.15)、窗口 8 步（Eval Pareto 拐点）。

两层只改 P50、保序、不读真值、不读未来信息；`PEAK_VALLEY_BLEND_W = 0`
或删除 `models_post/` 即可整体关闭对应层。

## 复现 MAE 修复实验（可选，离线）

```bash
python -m scripts.mae_surgery_lab --stage all
```

阶段：diag（数据覆盖诊断）→ cache（特征/标签缓存）→ baseline（基线复现+Bias
分解）→ split（拆模型对照）→ pareto（分位混合扫图）→ anatomy/deepdive/signal
（误差解剖/坍塌深挖/时机可学习性）→ collapse（坍塌层对照）→ retrain（过采样与
容量对照）→ seasonal（季节层 walk-forward）→ vintage（契约代价探针）→ final
（定版组合）。缓存与产物在 `artifacts/lab/`（不入库）。单阶段可用
`--stage <name>` 单独运行。
