"""Versioned, unlabeled character corpora shared by ELF and AR."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import unicodedata

from bsllm.data import read_jsonl, write_jsonl

POOLS = ("target", "general", "adjacent")
SPLITS = ("train", "validation", "test")
PAD, UNK, BOS, EOS = range(4)
SPECIAL = ("[PAD]", "[UNK]", "[BOS]", "[EOS]")


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def normalize(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def invalid_text(text):
    return "\ufffd" in text or any(
        unicodedata.category(char) in {"Cc", "Cs"} and char not in "\n\t"
        for char in text
    )


def grams(text):
    key = "".join(c for c in text.casefold()
                  if not c.isspace() and not unicodedata.category(c).startswith("P"))
    if len(key) < 3:
        return {key} if key else set()
    return {key[i:i + 3] for i in range(len(key) - 2)}


def similarity(left, right):
    return len(left & right) / max(len(left | right), 1)


def quantile(values, p):
    """Linear-interpolation quantile (the usual definition).

    Nearest-rank rounding was used before, which reports the upper median for
    an even sample count: 20 lengths whose middle pair is 23 and 44 came out as
    44 instead of 33.5. Every length/punctuation figure goes through here.
    """
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile of an empty sequence")
    if len(ordered) == 1:
        return ordered[0]
    position = p * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass
class CharacterVocabulary:
    tokens: list[str]

    def __post_init__(self):
        if (tuple(self.tokens[:4]) != SPECIAL or len(set(self.tokens)) != len(self.tokens)
                or any(len(char) != 1 for char in self.tokens[4:])):
            raise ValueError("Invalid character vocabulary")
        self.ids = {char: i for i, char in enumerate(self.tokens)}

    def encode(self, text):
        return [self.ids.get(char, UNK) for char in text] + [EOS]

    def decode_body(self, ids):
        return "".join(self.tokens[token] for token in ids)


def source_rows(path):
    if path.suffix.lower() == ".jsonl":
        yield from read_jsonl(path)
    elif path.suffix.lower() == ".txt":
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            yield {"text": line}
    else:
        raise ValueError(f"Expected JSONL or TXT: {path}")


def merge_families(rows, threshold):
    """Join explicit families, duplicates, and all qualifying 3-gram pairs."""
    parents = list(range(len(rows)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        a, b = sorted((root(i), root(j)))
        parents[b] = a

    seen = {}
    for i, row in enumerate(rows):
        keys = [("text", row["text"])]
        keys.extend(("family", str(row[k])) for k in ("id", "parent_id") if row.get(k))
        if row.get("group_id"):
            keys.append(("group", str(row["group_id"])))
        for key in keys:
            join(i, seen.setdefault(key, i))

    # Prefix filtering: two sets meeting the threshold must share an
    # element in their prefixes in a common global ordering.
    gram_sets = [grams(row["text"]) for row in rows]
    frequencies = Counter(g for words in gram_sets for g in words)
    postings = defaultdict(list)
    for i, words in sorted(enumerate(gram_sets), key=lambda pair: len(pair[1])):
        prefix_len = len(words) - math.ceil(len(words) * threshold - 1e-10) + 1
        prefix = sorted(words, key=lambda g: (frequencies[g], g))[:prefix_len]
        candidates = {j for g in prefix for j in postings[g]
                      if len(gram_sets[j]) >= len(words) * threshold - 1e-10}
        for j in candidates:
            if root(i) != root(j) and similarity(words, gram_sets[j]) >= threshold:
                join(i, j)
        for gram in prefix:
            postings[gram].append(i)
    return [root(i) for i in range(len(rows))]


def prepare(sources, output, max_length=128, seed=42, threshold=0.85):
    if max_length < 2 or not 0 < threshold <= 1:
        raise ValueError("Need max length >= 2 and similarity threshold in (0, 1]")
    if output.exists():
        raise ValueError(f"Corpus already exists: {output}")
    rows, provenance = [], []
    rejected = Counter()
    for pool in POOLS:
        for path in sources.get(pool, []):
            path = Path(path)
            provenance.append({"pool": pool, "name": path.name, "sha256": digest(path)})
            for record in source_rows(path):
                if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                    rejected["missing_text"] += 1
                    continue
                body = normalize(record["text"])
                if not body or invalid_text(body):
                    rejected["empty_or_invalid"] += 1
                    continue
                # Keep long originals in the family graph so that short
                # siblings cannot be separated when their parent is excluded.
                rows.append({"text": body, "pool": pool, "source_file": path.name,
                             **{k: record[k] for k in ("id", "parent_id", "group_id", "source_id")
                                if k in record}})

    families = merge_families(rows, threshold)
    groups = defaultdict(list)
    seen_text = set()
    for row, family in zip(rows, families):
        if len(row["text"]) >= max_length:
            rejected["over_length"] += 1
        elif row["text"] in seen_text:
            rejected["duplicate"] += 1
        else:
            seen_text.add(row["text"])
            groups[family].append({**row, "group_id": f"group_{family:08d}"})

    if len(groups) < 3:
        raise ValueError("Need at least three retained families for train/validation/test")
    rng = random.Random(seed)
    strata = defaultdict(list)
    for group in groups.values():
        dominant_pool = Counter(row["pool"] for row in group).most_common(1)[0][0]
        strata[dominant_pool].append(group)
    splits = {split: [] for split in SPLITS}
    for pool in POOLS:
        stratum = strata[pool]
        rng.shuffle(stratum)
        holdout = max(1, round(len(stratum) * .05)) if len(stratum) >= 3 else 0
        splits["validation"].extend(stratum[:holdout])
        splits["test"].extend(stratum[holdout:2 * holdout])
        splits["train"].extend(stratum[2 * holdout:])
    for split in SPLITS[1:]:
        if not splits[split]:
            splits[split].append(splits["train"].pop())
    splits = {split: [row for group in split_groups for row in group]
              for split, split_groups in splits.items()}

    vocab = CharacterVocabulary(list(SPECIAL) + sorted({
        char for row in splits["train"] for char in row["text"]
    }))
    output.mkdir(parents=True)
    write_json(output / "tokenizer.json", {"type": "character", "tokens": vocab.tokens})
    manifest = {
        "version": 1, "seed": seed, "max_length": max_length, "similarity": threshold,
        "sources": provenance, "rejected": dict(rejected),
        "tokenizer_sha256": digest(output / "tokenizer.json"), "splits": {},
    }
    for split, items in splits.items():
        filename = f"{split}.jsonl"
        write_jsonl(output / filename, items)
        counts = Counter(row["pool"] for row in items)
        lengths = sorted(len(row["text"]) for row in items)
        chars = sum(lengths)
        pool_tokens = Counter()
        for row in items:
            pool_tokens[row["pool"]] += len(row["text"])
        manifest["splits"][split] = {
            "file": filename, "sha256": digest(output / filename),
            "rows": len(items), "characters": chars, "unique_body_tokens": chars,
            "pool_rows": dict(counts), "pool_body_tokens": dict(pool_tokens),
            "length_percentiles": {
                str(p): quantile(lengths, p) for p in (.1, .5, .9)
            },
            "unknown_character_rate": sum(
                c not in vocab.ids for row in items for c in row["text"]
            ) / chars,
        }
    write_json(output / "manifest.json", manifest)
    return manifest


class Corpus:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest_hash = digest(self.directory / "manifest.json")
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        tokenizer = self.directory / "tokenizer.json"
        if self.manifest["version"] != 1 or digest(tokenizer) != self.manifest["tokenizer_sha256"]:
            raise ValueError("Corpus manifest and tokenizer do not match")
        self.vocab = CharacterVocabulary(json.loads(tokenizer.read_text(encoding="utf-8"))["tokens"])
        self.max_length = self.manifest["max_length"]

    def rows(self, split):
        entry = self.manifest["splits"][split]
        path = self.directory / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"{split} data does not match the manifest")
        return list(read_jsonl(path))

    def examples(self, split):
        return [(row["pool"], self.vocab.encode(row["text"])) for row in self.rows(split)]
