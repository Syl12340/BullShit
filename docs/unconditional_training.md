# 无标签中文训练指南

ELF 和自回归对照通过同一个入口运行。两者共用字符词表、数据划分和混合采样规则。语料池只影响抽样，模型从正文中构造自监督目标。

## 准备语料

把筛选好的完整文本分别保存到目标风格、正常中文和相近幽默三个语料池。每个文件可以是 JSONL，每行包含一个 `text` 对象，也可以是 TXT，每行一篇。正文有换行时使用 JSONL。

```json
{"text":"一篇完整的短文。"}
```

同一篇原文和它的改写可以带上 `id` 与 `parent_id`，或者使用相同的 `group_id`。这些标识在一次准备中全局有效。只有能确认表示同一来源或同一家族时才复用。旧语料的 `style`、`topic`、`source` 等字段不会传给模型。

```powershell
python -X utf8 unconditional.py prepare --target data/unlabeled/target.jsonl --general data/unlabeled/general.jsonl --adjacent data/unlabeled/adjacent.jsonl --output data/processed/unlabeled_v1
```

以上三个输入路径是示例。可重复传入同一个池的文件选项。准备程序会清除无效文本、做精确去重，并根据原文关系和字符 3-gram 相似度分组，再做约 90/5/5 划分。每个来源仍需提前筛掉广告、模板、导航等内容。默认接受最多 127 个字符的正文并保留 EOS 位置，超长样本从此数据版本排除。查看 `manifest.json` 的拒绝计数和验证／测试未登录字符率后再开始正式训练。

## 训练与续跑

```powershell
python -X utf8 unconditional.py train --model elf --corpus data/processed/unlabeled_v1 --output runs/elf_unlabeled_v1 --device cuda --ratios 70 20 10
python -X utf8 unconditional.py train --model ar --corpus data/processed/unlabeled_v1 --output runs/ar_unlabeled_v1 --device cuda --ratios 70 20 10
```

比例表示预期正文字符 token 曝光份额。只准备了目标池时传 `--ratios 1 0 0`。配置了正权重的池需要有数据进入训练集。训练结束后可在 `summary.json` 检查实际池占比、各池重复曝光次数及停止原因。

默认 micro batch 为 8，累计 8 次，最多 2,000 次 optimizer 更新、20 次唯一训练正文 token 曝光或 4 小时。三个预算先到者停止。显存不足时可改为 `--micro-batch 4 --accumulation 16` 以保持有效 batch。可用 `--steps 200` 做短训练测量。每次运行使用独立目录。

使用 `--stop-after 100` 可以在第 100 步保存并退出，同时保留原学习率计划。续跑时重复原训练命令，使用同一个输出目录，加上 `--resume` 并去掉或提高 `--stop-after`。续跑要求模型、语料、设备和训练参数一致。使用 `--sample-every 0` 可关闭训练期间的固定种子样本导出。

`best.pt` 依据原始权重的验证损失选择，`last.pt` 保存最近训练状态。启用 EMA 时可通过 `--ema-decay 0.999` 在同一个检查点保存两组权重，验证日志会分别报告。比较生成结果时使用 `--weights raw` 或 `--weights ema`。ELF 的流匹配 MSE、解码 CE 与 AR 的 NLL 各自用于对应模型的诊断，质量对照统一使用生成评估。

`--target` 选择流匹配的回归目标：`velocity`（默认，回归 `dz/dt`）或 `x`（直接回归干净端点）。两者在理论上等价，但原生损失量纲不同，不能直接比较。验证日志因此额外记录 x 空间恢复误差 `x_mse`、基线 `x_baseline`（"什么都不减"时的误差）和 `x_gain_body = 1 - x_mse / x_baseline`。**跨参数化比较时只看这三项**；`x_gain_body` 接近 0 表示速度场没有学到方向，此时无论解码器多准，生成结果都只是随机字符。

但 `x_mse` **不能单独作为验收标准**。实测 x 参数化的 `x_mse` 明显更低（0.327 对 0.537），生成却是标点占 53%、重复片段占 30% 的塌陷串。验证损失与生成质量必须一起看，见下节的门槛。

PAD 位置有两套独立权重：`--flow-pad-weight` 作用于流匹配，`--decode-pad-weight` 作用于字符交叉熵，`--pad-weight` 可一次设置两者。分开是因为两个目标看到的 PAD 并不相同：已知某位置是 PAD 时它的干净向量为零，`z_t = (1-t)ε`，目标速度恰好是 `-z_t/(1-t)`，所以速度并非不可预测，真正的困难是推理时不知道哪些位置属于 PAD；而解码端只需要输出 PAD 符号本身。

注意分母也随权重变化，所以 `x_mse` 与 `x_baseline` 在**不同 `flow_pad_weight` 之间不可直接比较**（同一权重内部仍可比）。跨配置只看 `x_gain_body`，它只在正文字符上计算。

## 生成与评估

```powershell
python -X utf8 unconditional.py generate --checkpoint runs/elf_unlabeled_v1/best.pt --seed 20042 --steps 32 --count 3
python -X utf8 unconditional.py evaluate --checkpoint runs/elf_unlabeled_v1/best.pt --corpus data/processed/unlabeled_v1 --output outputs/elf_unlabeled_v1 --count 200
python -X utf8 unconditional.py evaluate --checkpoint runs/ar_unlabeled_v1/best.pt --corpus data/processed/unlabeled_v1 --output outputs/ar_unlabeled_v1 --count 200 --temperature 0.8
python -X utf8 demo_gradio.py --checkpoint runs/elf_unlabeled_v1/best.pt
```

生成记录包含原始 token 序列、首次 EOS 位置、前向次数和耗时。ELF 在 EOS 前预测出 PAD 时会保留该位置并标记格式错误。评估会保留所有样本并统计格式失败、重复、训练集匹配和延迟。使用随机排序后的 `blind_review.csv` 做人工评分，评分前只分发 CSV。比较不同候选时，可以将评分表拼接并重新打乱，保留各自的报告用于回查。最终选定设置后，用 `--reference-split test` 读取测试集参考长度分布。

## 生成门槛

`evaluate` 会自动把样本送进格式／塌陷门槛，结果写在 `report.json` 的 `gate` 字段。也可以对任意历史输出单独回放：

```powershell
python -X utf8 unconditional.py gate --input runs/elf_a/gen.jsonl --input runs/elf_b/report.json --corpus data/processed/unlabeled_v1 --output runs/gate.json
```

判定分三类。`format`：EOS 缺失、非法特殊符、空文本，说明采样本身有问题。`collapse`：标点暴涨、片段复用、多样性过低、长度顶格，说明分布塌了。`review`：以上都没触发——**这不等于通过**，字词多样但不成句的情况必须靠人工盲评，自动指标区分不了"有趣"和"每个字都对但连起来没意思"。

阈值锚定在校准语料的分位数上（标点以参考 `max`/`p99` 为界），换语料自动跟着变。参考行数少于 50 时会附带 `reference_warning`，因为几条文本的 p99 没有统计意义。

长度与标点分位一律使用线性插值定义。此前用就近取整，20 条样本中间两项为 23 和 44 时会报 44，正确的中位数是 33.5。历史报告里的分位数不要再与新数据直接比较，必要时用 `gate` 从 `raw_ids` 重新计算。

模型应首先通过可读性、完整性和原创性检查，再分析笑点及目标风格。具体评分和实验顺序见[训练改进方案](unlabeled_training_improvement_plan.md)。

`diagnose_decoder.py` 是只读诊断，不需要重训：它把已知正确向量分别交给解码器和固定字符表的最近邻查表，再把同一个终点向量的两种解码结果并列，从而区分"解码器读不准"和"速度场没写对"。输出同时包含终点向量到字符表的最近距离与字符表自身间距，二者接近即说明终点落在字符表之外。
