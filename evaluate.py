from __future__ import annotations

import argparse
import json
from pathlib import Path

from bsllm.data import read_jsonl
from bsllm.metrics import compute_bsi


def evaluate_rows(rows: list[dict]) -> dict:
    scores = []
    lengths = []
    unique_ratios = []
    for row in rows:
        metrics = compute_bsi(row["text"], float(row.get("intensity", 0.5)))
        scores.append(metrics["bsi"])
        lengths.append(metrics["length"])
        unique_ratios.append(metrics["unique_char_ratio"])
    count = len(rows)
    return {
        "count": count,
        "bsi_mean": round(sum(scores) / max(count, 1), 4),
        "length_mean": round(sum(lengths) / max(count, 1), 2),
        "unique_char_ratio_mean": round(sum(unique_ratios) / max(count, 1), 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate low-information style metrics.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/low_info_zh.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/eval.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = list(read_jsonl(args.input))
    metrics = evaluate_rows(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
