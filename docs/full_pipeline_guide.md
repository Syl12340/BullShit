# BS-ELF 全流程训练生成指南

本指南用于从 `data/raw` 语料开始，完整跑通 BS-ELF 的数据构建、tokenizer 训练、模型训练、生成、评估和 demo。

## 0. 环境

进入项目根目录：

```powershell
cd D:\Shaoyilei\Desktop\Workspace\code\BS
```

确认默认 Python 和 CUDA：

```powershell
python --version
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

## 1. Raw 语料准备

推荐把原始语料放在：

```text
data/raw/
```

当前推荐输入源：

```text
data/raw/real_bullshit_zh.md
data/raw/formatted_corpus_1625.jsonl
data/raw/generated_target_texts_153315_gemini.jsonl
data/raw/generated_target_texts_161000_deepseek.md
```

`build_dataset.py` 会自动跳过：

```text
text_generation_technique.md
low_info_zh.jsonl
*smoke*
```

不要把提示词说明、技术规范、训练命令说明混进训练语料，否则模型会学会输出“项目目标、输出格式、重要要求”之类文本。

## 2. 构建训练数据

生成 5000 条混合语料：

```powershell
python build_dataset.py `
  --raw-dir data/raw `
  --style-corpus data/raw/real_bullshit_zh.md `
  --output data/raw/low_info_zh.jsonl `
  --num-samples 5000 `
  --seed 42
```

默认比例：

```text
真实/LLM 清洗语料: 18%
风格变体扩增: 57%
逻辑中文底座: 20%
纯合成荒诞: 5%
```

如果想更像弱智吧/平台抽象语料：

```powershell
python build_dataset.py `
  --real-ratio 0.25 `
  --variant-ratio 0.60 `
  --logic-ratio 0.10 `
  --absurd-ratio 0.05
```

如果生成结果太乱，增加逻辑底座：

```powershell
python build_dataset.py `
  --real-ratio 0.20 `
  --variant-ratio 0.45 `
  --logic-ratio 0.30 `
  --absurd-ratio 0.05
```

## 3. 训练 tokenizer

```powershell
python train_tokenizer.py `
  --input data/raw/low_info_zh.jsonl `
  --output artifacts/tokenizer/tokenizer.json `
  --vocab-size 8192
```

检查 tokenizer：

```powershell
python -c "from tokenizers import Tokenizer; t=Tokenizer.from_file('artifacts/tokenizer/tokenizer.json'); print(t.get_vocab_size()); print(t.decode(t.encode('意大利面就应该拌42号混凝土。').ids, skip_special_tokens=True))"
```

期望：

```text
8192
意大利面就应该拌42号混凝土。
```

## 4. Tokenize 数据

```powershell
python tokenize_dataset.py `
  --input data/raw/low_info_zh.jsonl `
  --tokenizer artifacts/tokenizer/tokenizer.json `
  --output data/tokenized/elf_train.jsonl `
  --target-length 128 `
  --condition-length 64
```

## 5. 跑测试

```powershell
python -m pytest -q tests
```

如果因为 Windows 路径权限导致 pytest rootdir 探测失败，可以先只跑功能脚本，或在可访问目录里复制测试运行。正常项目环境下应当全绿。

## 6. 训练 BS-ELF

RTX 4060 Laptop 8GB 推荐从 batch size 8 开始：

```powershell
python train_elf.py `
  --data data/tokenized/elf_train.jsonl `
  --output-dir checkpoints/bs-elf-toy `
  --batch-size 8 `
  --epochs 3 `
  --device cuda `
  --loss-mode mixed `
  --t-min 0.02 `
  --t-max 0.95 `
  --grad-clip 1.0 `
  --log-every 50
```

训练日志会输出：

```text
loss
denoise_loss
decode_loss
tokens/sec
gpu_mem_mb
```

如果显存不足：

```powershell
python train_elf.py --batch-size 4 --epochs 3 --device cuda
```

如果只是快速验证：

```powershell
python train_elf.py `
  --data data/tokenized/elf_train.jsonl `
  --output-dir checkpoints/smoke `
  --batch-size 4 `
  --epochs 1 `
  --device cuda `
  --log-every 20
```

## 7. 生成文本

弱智吧式荒诞推理：

```powershell
python generate_elf.py `
  --checkpoint checkpoints/bs-elf-toy/model.pt `
  --tokenizer artifacts/tokenizer/tokenizer.json `
  --topic "意大利面拌42号混凝土" `
  --style "弱智吧式荒诞推理" `
  --intensity 0.9 `
  --steps 16 `
  --device cuda `
  --temperature 0.85 `
  --top-k 50 `
  --top-p 0.92 `
  --repetition-penalty 1.15 `
  --max-chars 220 `
  --seed 31
```

平台黑话：

```powershell
python generate_elf.py `
  --topic "复杂系统的价值流动" `
  --style "平台黑话式一本正经" `
  --intensity 0.8 `
  --device cuda `
  --seed 32
```

微博短梗：

```powershell
python generate_elf.py `
  --topic "生鱼片是死鱼片" `
  --style "微博热评式短梗" `
  --intensity 0.75 `
  --device cuda `
  --temperature 0.9 `
  --top-k 40 `
  --seed 7
```

## 8. 生成参数怎么调

更稳定、更保守：

```text
temperature: 0.65 - 0.80
top-k: 20 - 40
top-p: 0.85 - 0.90
repetition-penalty: 1.15 - 1.30
```

更抽象、更发散：

```text
temperature: 0.90 - 1.15
top-k: 50 - 100
top-p: 0.92 - 0.98
repetition-penalty: 1.05 - 1.15
```

如果重复严重：

```powershell
--repetition-penalty 1.25 --temperature 0.75 --top-k 30
```

如果太无聊：

```powershell
--temperature 1.0 --top-k 80 --top-p 0.96
```

如果太短：

```powershell
--max-chars 300
```

## 9. 评估

评估当前 raw 数据：

```powershell
python evaluate.py `
  --input data/raw/low_info_zh.jsonl `
  --output outputs/eval.json
```

指标说明：

```text
bsi: 简单风格指数，越高越偏低信息密度/抽象废话
unique_char_ratio: 字符多样性
avg_sentence_len: 平均句长
length: 文本长度
```

BSI 只是 toy 指标，不能替代人工评估。最终仍要看：

```text
1. 是否像目标平台语体
2. 是否有荒诞逻辑链
3. 是否可读
4. 是否过度重复
5. 是否跑偏到危险/阴暗方向
```

## 10. Gradio Demo

```powershell
python demo_gradio.py
```

启动后打开终端显示的本地 URL。

Demo 支持：

```text
topic
style
intensity
Euler steps
temperature
top-k
top-p
repetition penalty
```

## 11. 推荐实验记录

每次训练记录：

```text
数据版本:
raw 文件:
build_dataset 参数:
tokenizer vocab_size:
训练 epochs:
batch size:
最终 loss:
gpu_mem_mb:
生成样例:
问题:
下一步:
```

可以复制 `docs/experiment_log_template.md` 来写每次实验。

## 12. 常见问题

### 生成乱码

重训 tokenizer，并确认 ByteLevel decoder 正常：

```powershell
python train_tokenizer.py --input data/raw/low_info_zh.jsonl --output artifacts/tokenizer/tokenizer.json --vocab-size 8192
```

### 模型一直复读

优先调生成参数：

```powershell
--temperature 0.75 --top-k 30 --top-p 0.88 --repetition-penalty 1.25
```

然后检查 raw 语料是否有大量重复。

### 输出太像说明文

降低逻辑底座比例：

```powershell
--logic-ratio 0.10
```

### 输出太阴间

减少 raw 中暗黑短梗，或提高逻辑底座比例：

```powershell
--logic-ratio 0.30
```

### 输出不够弱智吧

提高真实/变体比例：

```powershell
--real-ratio 0.25 --variant-ratio 0.60 --logic-ratio 0.10
```

## 13. 推荐完整命令

```powershell
cd D:\Shaoyilei\Desktop\Workspace\code\BS

python build_dataset.py `
  --raw-dir data/raw `
  --style-corpus data/raw/real_bullshit_zh.md `
  --output data/raw/low_info_zh.jsonl `
  --num-samples 5000 `
  --seed 42

python train_tokenizer.py `
  --input data/raw/low_info_zh.jsonl `
  --output artifacts/tokenizer/tokenizer.json `
  --vocab-size 8192

python tokenize_dataset.py `
  --input data/raw/low_info_zh.jsonl `
  --tokenizer artifacts/tokenizer/tokenizer.json `
  --output data/tokenized/elf_train.jsonl

python train_elf.py `
  --data data/tokenized/elf_train.jsonl `
  --output-dir checkpoints/bs-elf-toy `
  --batch-size 8 `
  --epochs 3 `
  --device cuda `
  --loss-mode mixed `
  --t-min 0.02 `
  --t-max 0.95 `
  --grad-clip 1.0

python generate_elf.py `
  --checkpoint checkpoints/bs-elf-toy/model.pt `
  --tokenizer artifacts/tokenizer/tokenizer.json `
  --topic "意大利面拌42号混凝土" `
  --style "弱智吧式荒诞推理" `
  --intensity 0.9 `
  --steps 16 `
  --device cuda `
  --seed 31
```

