from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator


SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]", "[TOPIC]", "[STYLE]", "[INTENSITY]", "[LEN]", "[SOURCE]"]


@dataclass(frozen=True)
class TokenIds:
    pad: int
    unk: int
    bos: int
    eos: int
    sep: int


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def fixed_length(ids: list[int], length: int, pad_id: int) -> tuple[list[int], list[int]]:
    ids = ids[:length]
    mask = [1] * len(ids)
    if len(ids) < length:
        pad_count = length - len(ids)
        ids = ids + [pad_id] * pad_count
        mask = mask + [0] * pad_count
    return ids, mask

