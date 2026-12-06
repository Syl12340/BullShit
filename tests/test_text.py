from bsllm.text import cleanup_chinese_text


def test_cleanup_chinese_text_collapses_repetition_and_punctuation():
    text = "很多话没有说完。很多话没有说完。。。。只是这样，，，，也好。"
    cleaned = cleanup_chinese_text(text, max_chars=80)
    assert "。。" not in cleaned
    assert "，，" not in cleaned
    assert cleaned.count("很多话没有说完") == 1


def test_cleanup_chinese_text_respects_max_chars():
    text = "雨很轻。" * 80
    cleaned = cleanup_chinese_text(text, max_chars=40)
    assert len(cleaned) <= 40

