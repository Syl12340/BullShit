from bsllm.metrics import (
    compute_bsi,
    degeneracy_score,
    distinct_n,
    length_bucket_match,
    length_bucket_of,
    topic_coverage,
    topic_hit_legacy,
    topic_hit_strict,
)


def test_compute_bsi_bounds():
    metrics = compute_bsi("雨很轻。风也很轻。", 0.7)
    assert 0.0 <= metrics["bsi"] <= 1.0
    assert metrics["length"] > 0
    assert "unique_char_ratio" in metrics


def test_bsi_v2_bounds_and_fields():
    metrics = compute_bsi("雨很轻。风也很轻。", 0.7)
    assert 0.0 <= metrics["bsi_v2"] <= 1.0
    assert 0.0 <= metrics["degeneracy"] <= 1.0
    assert 0.0 <= metrics["distinct_2"] <= 1.0


def test_bsi_v2_ignores_intensity_leakage():
    """核心回归：intensity 是输入常数，不得影响纯文本侧评分。"""
    text = "因为混凝土一旦开始影响肉夹馍，所以螺丝钉并不是孤立存在的。"
    low = compute_bsi(text, 0.1)
    high = compute_bsi(text, 0.9)
    assert low["bsi_v2"] == high["bsi_v2"], "bsi_v2 不应随 intensity 变化"
    # 旧公式仍保留 intensity 项，两者应当不同（仅在 intensity=0.5 时重合）
    assert low["bsi"] != high["bsi"], "旧 bsi 保留 intensity 项以兼容历史报告"


def test_degeneracy_detects_looping():
    diverse = "雨落在窗台上，声音很轻。远处有人翻书，纸页沙沙响。楼下自行车铃响了一下，又归于安静。"
    looping = "因为混凝土一旦开始影响肉夹馍，因为混凝土一旦开始影响肉夹馍，因为混凝土一旦开始影响肉夹馍。"
    assert degeneracy_score(looping) >= 0.8
    assert degeneracy_score(diverse) <= 0.2
    assert degeneracy_score(looping) > degeneracy_score(diverse)


def test_degeneration_is_penalised():
    """退化文本的 bsi_v2 应低于"不做惩罚时的信息缺失度"。"""
    looping = "因为混凝土一旦开始影响肉夹馍，因为混凝土一旦开始影响肉夹馍，因为混凝土一旦开始影响肉夹馍。"
    m = compute_bsi(looping, 0.5)
    assert m["degeneracy"] > 0.5
    # 惩罚项 (1 - 0.7*degeneracy) 生效时，分数必低于 0.31
    assert m["bsi_v2"] < 0.31


def test_distinct_n_bounds():
    assert distinct_n("", 2) == 0.0
    assert distinct_n("雨", 2) == 0.0
    assert 0.0 < distinct_n("雨落在窗台上", 2) <= 1.0
    assert distinct_n("雨雨雨雨雨", 2) < 0.5


def test_topic_metrics_contrast():
    topic = "外星人与微波炉"
    loose = "外面有星星和微波炉"  # 覆盖 5/7 = 0.714
    exact = "外星人与微波炉其实是一种厨房现象"

    assert topic_coverage(exact, topic) == 1.0
    assert topic_coverage(loose, topic) == round(5 / 7, 10) or abs(topic_coverage(loose, topic) - 5 / 7) < 1e-9

    # 旧判定"命中一半字符"会放过 loose，新判定不会
    assert topic_hit_legacy(loose, topic) is True
    assert topic_hit_strict(loose, topic) is False

    assert topic_hit_strict(exact, topic) is True
    assert topic_hit_legacy(exact, topic) is True


def test_topic_coverage_empty_topic():
    assert topic_coverage("随便什么文本", "") == 0.0
    assert topic_hit_legacy("随便什么文本", "") is False


def test_length_bucket_follows_dataset_definition():
    """档位阈值必须与 build_dataset.get_length_bucket 一致：<60 / ≤120 / >120。"""
    assert length_bucket_of(59) == "short"
    assert length_bucket_of(60) == "medium"
    assert length_bucket_of(120) == "medium"
    assert length_bucket_of(121) == "long"

    assert length_bucket_match(30, "short") is True
    assert length_bucket_match(30, "long") is False
    assert length_bucket_match(80, "medium") is True
    assert length_bucket_match(143, "long") is True
    assert length_bucket_match(60, "whatever") is False
