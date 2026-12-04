# 电价预测模型拆解（2）— 10 个常用 EDA 方法与数据清洗

> 来源：微信公众号「深入理解电力交易与Python」，作者 CL
> 链接：https://mp.weixin.qq.com/s/d-coGcFa9_Hh9Xl_C2IZEQ（2026-12-04 抓取全文）
> 背景：界无际实习笔试相关材料（笔试题可用 AI 辅助完成，3 天内交）

## 核心观点
决定电价预测模型好不好用的不是模型（XGBoost/LightGBM/深度学习都行），而是**数据质量**：特征错位、时间戳不一致、缺失跳点、天气/负荷/电价对不上、噪声大。

## 一、数据清洗
电力数据特点：格式不统一、缺失多、跳点/断崖多、时间粒度不一致、负荷风光噪声大。
清洗目标：让数据贴近真实系统行为，不是"变干净"。

### 缺失值处理（按严重程度）
| 缺失程度 | 策略 |
|---|---|
| 1~2 条 | 前向/后向填充 |
| ≤3 小时 | 插值（线性/spline） |
| >6 小时 | 当天剔除 / 备份数据源 |
| >24 小时 | 特征弃用 / 模型拆多版本 |

### 异常值与跳点
- 裁剪：`df['price'].clip(lower=40, upper=600)`
- 差分检测：diff 超阈值置 NaN 再插值
- 滚动窗口 z-score：`(x - rolling_mean) / rolling_std`，|z|>3 置 NaN

### 噪声平滑
- 滚动均值 `rolling(3).mean()` 或指数加权 `ewm(alpha=0.2).mean()`
- ⚠️ 不能过度平滑，否则学不到真实波动

## 二、数据对齐（易踩坑）
电价 1h/15min、负荷 15min、天气 1h，格式还不同。
标准流程：①统一时间格式 `pd.to_datetime` → ②统一粒度 `resample("1H").mean()` → ③按 datetime merge 所有源 → ④再查缺失；缺失 >10~20% 的字段：插补/拆模型/弃用，**不推荐硬填全部缺失**。

## 三、10 类 EDA 方法（电价预测专用）
1. **趋势分析**：全年 rolling 均线 + 周期平均图（weekday 分组）→ 决定长周期特征、weekday/holiday 特征
2. **季节性分析**：小时均值（典型双峰：早高峰/晚高峰）+ `seasonal_decompose` 拆趋势/季节/残差
3. **波动性分析**：日内波动 `diff().abs().rolling(24).sum()` → 决定波动特征、是否分类建模（高/低波动）
4. **分布分析**：直方图 + KDE → 多峰/长尾 → 决定分箱、log 转换、分类模型
5. **异常结构分析**：连续 0 价、拥塞尖峰、jump → `itertools.groupby` 检测连续区间 → segment length 特征、分段建模
6. **相关性分析**：`df.corr()['price']` → 负荷强正相关、温度间接、新能源出力与低价相关
7. **滞后相关**：`autocorrelation_plot` → Lag 1~3 强、Lag 24 强、Lag 168（周）中等 → 决定滞后特征数量
8. **跨变量滞后**：CCF 交叉相关 → 负荷领先电价 2 小时？温度滞后 1 天？
9. **分时段结构**：按小时 agg mean/std → 07-11 波动大、18-21 高峰、02-05 平稳 → 分时段模型/分段训练
10. **市场结构分析**：火电竞价空间 vs 电价、新能源出力 vs 电价散点 → 低负荷区看新能源、高负荷区看火电 → 机制特征、两段式关系

## 附：可直接用的代码
- `DataCleaner` 类：unify_datetime / fill_missing / clip_outliers / clean_price（0~1000 裁剪+孤立尖峰修复）/ clean_supply_demand（非负+5σ跳变）/ clean_weather（温度 -20~50 等）/ resample_align / merge_all
- `PowerEDA` 类：missing_report / plot_trend / daily_profile / weekly_pattern / distribution / volatility 等

## 与笔试的关系
- 微信里对方说：「笔试题你可以用AI辅助做了，最好三天之内完成，如果忙的话一周之内交给我」
- 相关文件：算法笔试题目-5.0.zip（2.5M，微信收到）
- 这篇是笔试的知识储备：电价预测 = 数据清洗 + 对齐 + EDA + 模型
