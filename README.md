# bs-llm

## 无标签中文训练

`unconditional.py` 支持从随机初始化训练字符级 ELF 和自回归模型。把完整正文按来源放进语料池，训练时按正文 token 比例抽样。每条 JSONL 最少只需一个 `text` 字段。

从整理语料到训练、续跑、生成和评估的命令见[无标签训练指南](docs/unconditional_training.md)。

## 历史条件生成

ELF-first toy project for small Chinese Embedded Language Flow / Diffusion Language Model experiments. GPT is intentionally deferred to a later baseline.

## Phase 1 Scope

- Mixed Chinese style dataset generation, 5000 samples by default.
- Local real-style seed corpus ingestion from `data/raw/real_bullshit_zh.md`.
- Generated absurd/platform-jargon style variants plus a small logical Chinese base corpus.
- BPE tokenizer training with `vocab_size=8192`.
- Fixed-length tokenization for condition and target sequences.
- BS-ELF toy model with denoising and decoding branches.
- Training logs for `loss`, `tokens/sec`, and `GPU memory`.
- Euler ODE generation plus simple BSI metrics.
- Gradio demo.
- Pytest coverage for data helpers, dataset generation, metrics, and model shapes when PyTorch is installed.

No large pretrained model or online API is used.

## Setup

```bash
pip install -r requirements.txt
```

Recommended hardware target: RTX 4060 Laptop 8GB VRAM and 32GB RAM. Start with `--batch-size 8` or `16` if VRAM is tight.

## Pipeline

```bash
python build_dataset.py --style-corpus data/raw/real_bullshit_zh.md --output data/raw/low_info_zh.jsonl --num-samples 5000
python train_tokenizer.py --input data/raw/low_info_zh.jsonl --output artifacts/tokenizer/tokenizer.json --vocab-size 8192
python tokenize_dataset.py --input data/raw/low_info_zh.jsonl --tokenizer artifacts/tokenizer/tokenizer.json --output data/tokenized/elf_train.jsonl
python train_elf.py --data data/tokenized/elf_train.jsonl --batch-size 16 --epochs 3
python generate_elf.py --topic 雨后的窗边 --style 轻柔散文 --intensity 0.7 --steps 16
python evaluate.py --input data/raw/low_info_zh.jsonl
python demo_gradio.py
```

Generated data, checkpoints, and artifacts are ignored by Git.

`build_dataset.py` does not scrape Tieba/Zhihu/Weibo/Xiaohongshu by default. Put legally collected or manually curated style snippets into `data/raw/real_bullshit_zh.md`; the script will mix exact local seeds, generated style variants, generated platform-jargon absurd text, and a smaller logical Chinese base. Defaults:

- `--real-ratio 0.25`
- `--variant-ratio 0.45`
- `--logic-ratio 0.20`
- remaining ratio: generated absurd/platform-jargon data

## BS-ELF Toy Config

```yaml
vocab_size: 8192
target_length: 128
embedding_dim: 256
hidden_size: 384
n_layer: 4
n_head: 6
dropout: 0.1
denoise_ratio: 0.8
decode_ratio: 0.2
```

`embedding_dim=256` is used for token/noise embeddings. The Transformer internally uses `hidden_size=384`, so `n_head=6` is valid.

## ELF Optimizations

`train_elf.py` defaults to a weighted mixed objective:

- `--loss-mode mixed`: computes denoising and decoding losses on each batch.
- `--t-min 0.02 --t-max 0.95`: avoids timesteps too close to 1, where velocity loss can spike.
- `--grad-clip 1.0`: clips gradients for toy stability.

`generate_elf.py` uses sampled decoding instead of pure argmax:

- `--temperature 0.9`
- `--top-k 40`
- `--top-p 0.92`
- `--repetition-penalty 1.15`
- `--max-chars 220`

The generator also masks special/unused tokens and cleans repeated Chinese punctuation and short repeated phrases.

## Experiment Log

Use [docs/experiment_log_template.md](docs/experiment_log_template.md) for each run.
