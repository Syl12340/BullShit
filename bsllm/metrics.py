from __future__ import annotations

"""v2.2 指标层修订

修订动机（评测复盘结论）：
1. 旧 BSI 把 ``0.4 * intensity`` 直接计入分数。intensity 是**输入给定的常数**，
   不是模型产出，导致同一模型在不同 prompt 强度下分数不可比，且近一半权重
   与文本质量无关。
2. 旧 BSI 中的 ``1 - unique_char_ratio`` 在方向上**奖励退化**：词汇越窄、
   字越重复，分数越高。实测 BSI 最高的检查点（v2.1, 0.7687）恰好是
   repeat=0 但主题命中仅 0.1 的那个 —— 它靠"变笨"拿分，而不是"变荒诞"。
3. 长度判定阈值（short<60 / medium 60-120 / long>120）与
   ``target_length=128`` 的生成预算冲突，"long" 档位在物理上几乎不可达。

因此这里保留 ``bsi`` 字段的**旧公式**（保证历史报告可比、旧测试不破），
新增纯文本侧的 ``bsi_v2`` / ``degeneracy`` / ``distinct_2``，并把长度判定
改为相对 ``target_length`` 的比例制。
"""

from collections import Counter

_PUNCT = "，。！？；：、,.!?;:…—"


def _chars(text: str) -> list[str]:
    """去掉所有空白后的字符序列。"""
    return [ch for ch in text if not ch.isspace()]


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def distinct_n(text: str, n: int = 2) -> float:
    """字符级 distinct-n：不重复 n-gram 占比，越高越多样。"""
    chars = _chars(text)
    if len(chars) < n:
        return 0.0
    grams = ["".join(chars[i : i + n]) for i in range(len(chars) - n + 1)]
    return len(set(grams)) / len(grams)


def max_ngram_share(text: str, n: int = 4) -> float:
    """出现次数最多的 n-gram 占全部 n-gram 的比例。

    注意：该统计量对短文本不敏感（单个 n-gram 很少超过 10%），因此
    ``degeneracy_score`` 不直接使用它，仅作为诊断字段输出。
    """
    chars = _chars(text)
    if len(chars) < n:
        return 0.0
    grams = ["".join(chars[i : i + n]) for i in range(len(chars) - n + 1)]
    counts = Counter(grams)
    return counts.most_common(1)[0][1] / len(grams)


def repeated_ngram_rate(text: str, n: int = 4) -> float:
    """被复用（出现 ≥2 次）的 n-gram 位置占比。

    比 "最高频 n-gram 占比" 更适合捕捉**非连续短语复用**：
    模型把同一批短语打乱重排时，最高频占比仍然很低，但复用率会显著上升。
    实测校准值（本仓库 outputs/ 真实生成）：正常样本 0.00–0.12，
    句式复用样本 ≈0.42，逐字循环样本 ≈0.98。
    """
    chars = _chars(text)
    if len(chars) < n:
        return 0.0
    grams = ["".join(chars[i : i + n]) for i in range(len(chars) - n + 1)]
    counts = Counter(grams)
    repeats = sum(c for c in counts.values() if c >= 2)
    return repeats / len(grams)


def degeneracy_score(text: str) -> float:
    """退化程度 ∈ [0,1]：0 = 表达多样，1 = 明显复读/循环。

    两条独立线索取最大值：
    - 片段复用（repeated-4gram rate 超过 0.15 开始扣分，0.60 打满）
    - 词汇塌缩（distinct-2 低于 0.50 视为退化，0.20 打满）
    """
    d2 = distinct_n(text, 2)
    reuse_rate = repeated_ngram_rate(text, 4)
    reuse = _clamp((reuse_rate - 0.15) / 0.45)
    collapse = _clamp((0.50 - d2) / 0.30)
    return round(max(reuse, collapse), 4)


def compute_bsi(text: str, intensity: float) -> dict:
    """返回旧 BSI（兼容）+ 新 BSI_v2（推荐使用）。

    - ``bsi``    : 旧公式 0.6 * low_info + 0.4 * intensity（保留，勿用于新实验）
    - ``bsi_v2`` : 纯文本侧，剔除 intensity 泄漏，并对退化施加惩罚
    """
    chars = _chars(text)
    unique_ratio = len(set(chars)) / max(len(chars), 1)
    punctuation = sum(ch in "，。！？；：、" for ch in text)
    avg_sentence_len = len(chars) / max(punctuation, 1)

    # ---- 旧公式（保持不变，保证历史可比） ----
    low_info_score = _clamp(1.0 - unique_ratio + min(avg_sentence_len, 80) / 160)
    bsi_legacy = round(0.6 * low_info_score + 0.4 * intensity, 4)

    # ---- 新公式：只看文本本身 ----
    # drag：长句黏连（"信息密度低、但还在说话"）—— 这是低信息密度的正向信号
    drag = _clamp(min(avg_sentence_len, 80) / 160 / 0.5)
    # flatness：词汇平坦（用字集中）
    flatness = _clamp((1.0 - unique_ratio) / 0.5)
    info_deficit = 0.4 * drag + 0.6 * flatness

    degeneracy = degeneracy_score(text)
    # 退化惩罚：复读越重，"荒诞"分被压得越低，避免把"坏掉了"计成"荒诞"
    bsi_v2 = round(_clamp(info_deficit * (1.0 - 0.7 * degeneracy)), 4)

    return {
        "bsi": bsi_legacy,
        "bsi_v2": bsi_v2,
        "degeneracy": degeneracy,
        "distinct_2": round(distinct_n(text, 2), 4),
        "repeated_4gram_rate": round(repeated_ngram_rate(text, 4), 4),
        "unique_char_ratio": round(unique_ratio, 4),
        "avg_sentence_len": round(avg_sentence_len, 2),
        "length": len(chars),
    }


# ---------------------------------------------------------------------------
# 主题 / 长度判定（从 evaluate_generation.py 抽出，便于单测）
# ---------------------------------------------------------------------------

def topic_coverage(text: str, topic: str) -> float:
    """主题字符在生成文本中的覆盖率 ∈ [0,1]。"""
    chars = [c for c in topic if c.strip()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if c in text) / len(chars)


def topic_hit_legacy(text: str, topic: str) -> bool:
    """旧判定：命中一半字符即算通过（保留以对齐历史报告）。"""
    chars = [c for c in topic if c.strip()]
    if not chars:
        return False
    return sum(1 for c in chars if c in text) >= len(chars) // 2


def topic_hit_strict(text: str, topic: str, min_coverage: float = 0.8) -> bool:
    """新判定：覆盖率达标，或主题整串原样出现。"""
    if topic and topic in text:
        return True
    return topic_coverage(text, topic) >= min_coverage


# 长度档位阈值：必须与 build_dataset.get_length_bucket 保持一致。
#
# 曾尝试改为"按 target_length 比例"判定（如 short < 0.35*128），实测证明是错的：
# target_length 是**隐变量序列长度**（token 数），而 BPE 存在多字符合并，
# 解码出的字符数可以远超 128（实测 long 档均值为 143 字，上限 220 由
# STYLE_PRESETS.max_chars 控制）。因此 old "long > 120 不可达" 的推断不成立。
# 正确做法不是重定阈值，而是与数据构造侧共用同一份定义，避免两处漂移。
SHORT_BUCKET_MAX = 60    # len < 60  → short
MEDIUM_BUCKET_MAX = 120  # len ≤ 120 → medium


def length_bucket_of(text_length: int) -> str:
    """数据侧与评测侧共用的长度档位定义。"""
    if text_length < SHORT_BUCKET_MAX:
        return "short"
    if text_length <= MEDIUM_BUCKET_MAX:
        return "medium"
    return "long"


def length_bucket_match(text_length: int, bucket: str) -> bool:
    """请求档位与实际文本长度档位是否一致。"""
    if bucket not in ("short", "medium", "long"):
        return False
    return length_bucket_of(text_length) == bucket
