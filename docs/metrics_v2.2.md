# 评测指标修订 v2.2

修订日期：2026-11-05
修订范围：`bsllm/metrics.py`、`evaluate_generation.py`、`tests/test_metrics.py`
修订前快照：`../BS_Backup_20261105`（源码备份，58 个文件）

## 一、为什么要改

对 `outputs/` 下 15 份历史评测做复盘后，发现三处指标问题会影响结论。

### 1. BSI 存在 intensity 泄漏

旧公式：

```python
bsi = 0.6 * low_info_score + 0.4 * intensity
```

`intensity` 来自 prompt 输入，不是模型产出。近一半权重与文本质量无关，
不同强度下的分数不可比。

### 2. BSI 的 `1 - unique_char_ratio` 在方向上奖励"变笨"

词汇越窄、用字越集中，分数越高。实测 BSI 最高的检查点（v2.1, 0.7687）
恰好是 repeat=0 但主题命中仅 0.1 的那个 —— 无法区分"荒诞得好"与"坏掉了"。

### 3. `topic_hit` 判定过松

`hit >= len(topic) // 2` 是字符级判定，主题 7 个字命中 3 个即算通过。
需要保留旧口径以对齐历史报告，但必须同时提供一个更严的判定。

## 二、改了什么

### `bsllm/metrics.py`

| 符号 | 说明 |
|---|---|
| `compute_bsi(text, intensity)` | 返回旧 `bsi`（公式不变，历史可比）+ 新 `bsi_v2` |
| `bsi_v2` | 剔除 intensity；对退化施加 `(1 - 0.7 * degeneracy)` 惩罚 |
| `degeneracy_score(text)` | 基于 repeated-4gram rate 与 distinct-2，见下方校准 |
| `repeated_ngram_rate(text, n)` | 被复用（≥2 次）的 n-gram 位置占比 |
| `topic_coverage(text, topic)` | 主题字符覆盖率，连续值 |
| `topic_hit_legacy / topic_hit_strict` | 旧判定（0.5 覆盖）与新判定（0.8 覆盖或整串命中） |
| `length_bucket_of / length_bucket_match` | 与 `build_dataset.get_length_bucket` 共用定义 |

### `evaluate_generation.py`

- 新增样本级字段：`topic_coverage`、`topic_hit_strict`、`degenerate`
- 新增聚合指标：`topic_hit_strict_rate`、`topic_coverage_mean`、
  `degenerate_rate`、`distinct2_mean`、`degeneracy_mean`、`bsi_v2_mean`
- 报告 md 中注明新旧指标口径，并给出长度档位定义
- **历史指标全部保留**，可与 `outputs/` 下旧报告直接对比

## 三、退化指标的校准过程（重要）

最初用"最高频 4-gram 占比"做退化判据，实测在真实生成文本上全部失效：

| 文本 | distinct-2 | 最高频4gram占比 | 至少复用一次的4gram占比 |
|---|---|---|---|
| 真实生成样本（n=8） | 0.82–1.00 | 0.009–0.062 | 0.00–0.12 |
| 多样参考文本 | 1.00 | 0.026 | 0.00 |
| 句式复用参考文本 | 0.79 | 0.058 | **0.42** |
| 逐字循环参考文本 | 0.36 | 0.071 | **0.98** |

结论：该模型的病不是**连续复读**，而是**短语复用后打乱重排**；
"最高频占比"对短文本几乎无分辨力。改用 `repeated_ngram_rate`，
阈值取 0.15（开始扣分）→ 0.60（打满）。

## 四、一处被证伪的假设（记录在案）

原以为 `target_length=128` 会让 `long > 120` 不可达，因而把长度阈值
改成按预算的比例制。**该判断错误**：

- `target_length` 是隐变量序列长度（token），BPE 存在多字符合并，
  解码字符数可远超 128；
- 实测 long 档输出均值 142.3 字、上限 220（由 `STYLE_PRESETS.max_chars` 控制）。

故长度阈值**回退**为与数据集一致的 `<60 / ≤120 / >120`，并抽成
`length_bucket_of` 供数据侧与评测侧共用，防止两处定义漂移。

## 五、修订后的实测结论

用新口径重新给 15 份历史报告打分：

| 指标 | 旧口径 | 新口径 |
|---|---|---|
| topic 命中 | 0.080 | **strict 0.000**（覆盖率均值 0.114） |
| 长度匹配 | 0.500 | 0.500（口径未变） |
| 退化度 | 未测量 | 均值 0.019 |

**最关键的结论：`topic_hit_strict_rate` 在 15 次评测中恒为 0。**
旧口径的 0.08 完全是"命中一半字符即通过"的产物 —— 模型从未真正控制过主题。

按请求档位的实际输出长度（16 份报告合计）：

| 请求 | n | 均值 | 最短 | 最长 |
|---|---|---|---|---|
| short | 64 | 65.5 | 3 | 220 |
| medium | 144 | 119.8 | 15 | 220 |
| long | 112 | 142.3 | 3 | 220 |

单调递增说明 `[LEN]` 标签**部分生效**，但整体系统性偏长
（short 请求均值 65.5 已越界到 medium），且方差极大（3–220）。

## 六、后续建议

1. **主题控制**是首要问题，且指标已能干净地反映它（恒为 0）。建议把
   `[TOPIC]` 从条件串中抽出，单独池化后注入 AdaLN，或提高其 token 权重。
2. **长度校准**：模型对 `[LEN]` 有响应但整体偏移，可在解码时按档位
   设置 `max_chars` 与长度惩罚，而非依赖模型自发收敛。
3. **需要一个真正的质量判据**：现有指标只能测"是否退化/是否跑题"，
   测不出"荒诞得好不好"。建议引入 LLM-as-judge 或小规模人工评分。
