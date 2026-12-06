from __future__ import annotations

import argparse
import json
from pathlib import Path

from bsllm.data import fixed_length, read_jsonl, write_jsonl


def require_tokenizers():
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: tokenizers. Install with `pip install -r requirements.txt`."
        ) from exc
    return Tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenize BS-ELF JSONL data.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/low_info_zh.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer/tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("data/tokenized/elf_train.jsonl"))
    parser.add_argument("--target-length", type=int, default=128)
    parser.add_argument("--condition-length", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    Tokenizer = require_tokenizers()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        raise SystemExit("Tokenizer is missing [PAD]. Re-train with train_tokenizer.py.")

    rows = []
    for row in read_jsonl(args.input):
        condition_ids, condition_mask = fixed_length(
            tokenizer.encode(row["condition"]).ids,
            args.condition_length,
            pad_id,
        )
        target_ids, target_mask = fixed_length(
            tokenizer.encode(row["text"]).ids,
            args.target_length,
            pad_id,
        )
        rows.append(
            {
                "id": row["id"],
                "condition_ids": condition_ids,
                "condition_mask": condition_mask,
                "target_ids": target_ids,
                "target_mask": target_mask,
                "topic": row.get("topic", ""),
                "style": row.get("style", ""),
                "intensity": row.get("intensity", 0.0),
                "length": row.get("length", ""),
                "source": row.get("source", ""),
            }
        )

    write_jsonl(args.output, rows)
    meta = {
        "input": str(args.input),
        "tokenizer": str(args.tokenizer),
        "num_samples": len(rows),
        "target_length": args.target_length,
        "condition_length": args.condition_length,
        "pad_token_id": pad_id,
    }
    args.output.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} tokenized samples to {args.output}")


if __name__ == "__main__":
    main()

