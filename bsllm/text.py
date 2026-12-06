from __future__ import annotations

import re


PUNCTUATION = "，。！？；：、"


def cleanup_chinese_text(text: str, max_chars: int = 220) -> str:
    """Clean fixed-length toy generations into a shorter Chinese snippet."""
    text = re.sub(r"\s+", "", text)
    text = text.strip("'\"“”‘’`")
    text = re.sub(r"[，、]{2,}", "，", text)
    text = re.sub(r"[。！？；：]{2,}", "。", text)
    text = re.sub(r"，([。！？；：])", r"\1", text)

    # Collapse immediate repeated short phrases, common in early toy checkpoints.
    for phrase_len in range(16, 1, -1):
        pattern = re.compile(rf"(.{{{phrase_len}}})\1+")
        previous = None
        while previous != text:
            previous = text
            text = pattern.sub(r"\1", text)

    if len(text) > max_chars:
        cut = max(text.rfind(mark, 0, max_chars) for mark in "。！？")
        if cut >= max_chars // 2:
            text = text[: cut + 1]
        else:
            text = text[:max_chars]

    text = re.sub(r"[，、]?[A-Za-z0-9\u200b-\u200f\ufeff]+$", "", text)
    last_good = -1
    for index, char in enumerate(text):
        if "\u4e00" <= char <= "\u9fff" or char in PUNCTUATION:
            last_good = index
    if last_good >= 0:
        text = text[: last_good + 1]
    return text.strip(PUNCTUATION + " '\"“”‘’`")
