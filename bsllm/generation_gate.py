"""生成门槛：先判格式与塌陷，再交人工评可读性。

为什么需要它：x 参数化在验证集上的 x 空间误差更好（0.327 对 0.537），
实际生成却是 53% 标点、30% 重复片段的塌陷串。任何只看损失的验收都会
重复这个误判，所以先立一道能自动判死的门。

这道门只回答"这段输出还能不能读"，不回答"读得通不通"：
- ``format``   ：EOS 缺失、非法特殊符、空文本 —— 采样过程本身有问题。
- ``collapse`` ：标点暴涨、片段复用、多样性过低、长度顶格 —— 分布塌了。
- ``review``   ：以上都没触发。字词多样但不成句的情况**必须**靠人工盲评，
  自动指标区分不了"有趣"和"每个字都对但连起来没意思"。

阈值锚定在校准语料的分位数上，而不是手调常数：参考 p99 与 max 都随语料
变化，用绝对阈值会在换语料时失效。
"""

from dataclasses import dataclass

from bsllm.corpus import EOS, quantile
from bsllm.metrics import distinct_n, repeated_ngram_rate

PUNCTUATION = frozenset("，。！？；：、,.!?;:…—“”‘’（）《》·")

# 来自 bsllm.metrics.degeneracy_score 的既定起点：复用率 0.15 开始视为退化。
REUSE_LIMIT = .15
# distinct-2 低于 0.50 视为词汇塌缩（同上），门槛取略宽的 0.60。
DIVERSITY_FLOOR = .60

FORMAT_LIMITS = {"eos_missing": .10, "invalid_special": .05, "empty": .05}
# A handful of reference rows cannot define a p99: four texts produce a "max"
# that is simply one sample. Below this, the verdict still prints but is flagged.
MIN_REFERENCE_ROWS = 50


@dataclass(frozen=True)
class Reference:
    """校准语料的经验分布，作为异常判定的锚点。"""

    rows: int
    length_p99: float
    length_max: float
    punctuation_p99: float
    punctuation_max: float

    @classmethod
    def from_rows(cls, rows):
        texts = [row["text"] for row in rows if row.get("text")]
        if not texts:
            raise ValueError("Calibration needs non-empty reference texts")
        lengths = [len(text) for text in texts]
        punctuation = [punctuation_share(text) for text in texts]
        return cls(len(texts), quantile(lengths, .99), max(lengths),
                   quantile(punctuation, .99), max(punctuation))

    def as_dict(self):
        return {"rows": self.rows, "length_p99": self.length_p99,
                "length_max": self.length_max, "punctuation_p99": self.punctuation_p99,
                "punctuation_max": self.punctuation_max}


def punctuation_share(text):
    return sum(char in PUNCTUATION for char in text) / max(len(text), 1)


def body_text(ids, tokens):
    """Reproduce the body string from raw token ids (specials stripped)."""
    stop = ids.index(EOS) if EOS in ids else len(ids)
    return "".join(tokens[token] for token in ids[:stop] if token >= 4)


def inspect(records, tokens):
    """Per-sample text health derived from raw ids, not from rendered text."""
    samples = []
    for record in records:
        ids = record["raw_ids"]
        text = body_text(ids, tokens)
        samples.append({
            "characters": len(text),
            "punctuation_share": punctuation_share(text),
            "repeated_4gram": repeated_ngram_rate(text),
            "distinct_2": distinct_n(text),
            "eos": EOS in ids,
            "invalid_special": bool(record.get("invalid_special")),
            "text": text,
        })
    return samples


def aggregate(samples):
    if not samples:
        raise ValueError("No samples to aggregate")
    count = len(samples)
    characters = [sample["characters"] for sample in samples]
    punctuation = [sample["punctuation_share"] for sample in samples]
    return {
        "samples": count,
        "eos_missing_rate": sum(not sample["eos"] for sample in samples) / count,
        "invalid_special_rate": sum(sample["invalid_special"] for sample in samples) / count,
        "empty_rate": sum(sample["characters"] == 0 for sample in samples) / count,
        "characters": {str(p): quantile(characters, p) for p in (.1, .5, .9)},
        "punctuation_share": {str(p): quantile(punctuation, p) for p in (.1, .5, .9)},
        "repeated_4gram_median": quantile([s["repeated_4gram"] for s in samples], .5),
        "distinct_2_median": quantile([s["distinct_2"] for s in samples], .5),
    }


def judge(stats, reference, *, max_length):
    """Return the gate verdict; ``review`` means "format is fine, judge by hand"."""
    format_failures = []
    if stats["eos_missing_rate"] > FORMAT_LIMITS["eos_missing"]:
        format_failures.append("eos_missing")
    if stats["invalid_special_rate"] > FORMAT_LIMITS["invalid_special"]:
        format_failures.append("invalid_special")
    if stats["empty_rate"] > FORMAT_LIMITS["empty"]:
        format_failures.append("empty")

    collapse = []
    if stats["punctuation_share"]["0.5"] > reference.punctuation_max:
        collapse.append("punctuation_flood")
    if stats["punctuation_share"]["0.9"] > reference.punctuation_p99:
        collapse.append("punctuation_flood_tail")
    if stats["repeated_4gram_median"] > REUSE_LIMIT:
        collapse.append("repeated_phrases")
    if stats["distinct_2_median"] < DIVERSITY_FLOOR:
        collapse.append("low_diversity")
    if stats["characters"]["0.5"] > reference.length_max:
        collapse.append("length_blowup")
    if max_length and stats["characters"]["0.9"] >= max_length - 1:
        collapse.append("pinned_at_max_length")

    rejected = bool(format_failures or collapse)
    return {
        "verdict": "reject" if rejected else "review",
        "failure_kind": "collapse" if collapse else ("format" if format_failures else None),
        "format_failures": format_failures,
        "collapse_signals": collapse,
        "note": ("自动门槛只判死；review 不等于通过，仍需人工判断成句与笑点。"
                 if not rejected else "先修生成，再谈可读性。"),
    }


def evaluate(records, tokens, reference, *, max_length):
    samples = inspect(records, tokens)
    stats = aggregate(samples)
    gate = judge(stats, reference, max_length=max_length)
    if reference.rows < MIN_REFERENCE_ROWS:
        gate["reference_warning"] = (f"Only {reference.rows} reference rows; "
                                     "the quantile anchors are too noisy to trust.")
    return {"reference": reference.as_dict(), "stats": stats, "gate": gate, "samples": samples}
