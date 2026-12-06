from __future__ import annotations

import argparse
import json
from pathlib import Path

from bsllm.data import SPECIAL_TOKENS, read_jsonl


def require_tokenizers():
    try:
        from tokenizers import Tokenizer
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.processors import TemplateProcessing
        from tokenizers.trainers import BpeTrainer
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: tokenizers. Install with `pip install -r requirements.txt`."
        ) from exc
    return Tokenizer, BPE, ByteLevel, ByteLevelDecoder, TemplateProcessing, BpeTrainer


def iter_corpus(jsonl_path: Path):
    for row in read_jsonl(jsonl_path):
        yield row["condition"]
        yield row["text"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BPE tokenizer for BS-ELF.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/low_info_zh.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/tokenizer/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=8192)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    Tokenizer, BPE, ByteLevel, ByteLevelDecoder, TemplateProcessing, BpeTrainer = require_tokenizers()
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(vocab_size=args.vocab_size, special_tokens=SPECIAL_TOKENS)
    tokenizer.train_from_iterator(iter_corpus(args.input), trainer=trainer)
    if tokenizer.get_vocab_size() < args.vocab_size:
        missing = args.vocab_size - tokenizer.get_vocab_size()
        tokenizer.add_special_tokens([f"[UNUSED_{i}]" for i in range(missing)])
    tokenizer.decoder = ByteLevelDecoder()
    tokenizer.post_processor = TemplateProcessing(
        single="[BOS] $A [EOS]",
        special_tokens=[
            ("[BOS]", tokenizer.token_to_id("[BOS]")),
            ("[EOS]", tokenizer.token_to_id("[EOS]")),
        ],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.output))
    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "requested_vocab_size": args.vocab_size,
        "special_tokens": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
        "unused_special_tokens": max(tokenizer.get_vocab_size() - len(SPECIAL_TOKENS), 0),
    }
    args.output.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote tokenizer to {args.output} with vocab_size={meta['vocab_size']}")


if __name__ == "__main__":
    main()
