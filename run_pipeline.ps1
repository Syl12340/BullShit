echo "Running build_dataset.py"
python build_dataset.py --raw-dir data/raw --style-corpus data/raw/real_bullshit_zh.md --output data/raw/low_info_zh.jsonl --num-samples 5000 --seed 42
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

echo "Running train_tokenizer.py"
python train_tokenizer.py --input data/raw/low_info_zh.jsonl --output artifacts/tokenizer/tokenizer.json --vocab-size 8192
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

echo "Running tokenize_dataset.py"
python tokenize_dataset.py --input data/raw/low_info_zh.jsonl --tokenizer artifacts/tokenizer/tokenizer.json --output data/tokenized/elf_train.jsonl
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

echo "Running train_elf.py"
python train_elf.py --data data/tokenized/elf_train.jsonl --output-dir checkpoints/bs-elf-toy --batch-size 8 --epochs 3 --device cuda --loss-mode mixed --t-min 0.02 --t-max 0.95 --grad-clip 1.0
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

echo "Running evaluate_generation.py"
python evaluate_generation.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

echo "Pipeline finished successfully!"
