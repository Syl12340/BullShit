from build_dataset import build_dataset, load_style_corpus
from bsllm.data import fixed_length


def test_build_dataset_count_and_fields():
    rows = build_dataset(num_samples=12, seed=123)
    assert len(rows) == 12
    assert {"id", "topic", "style", "intensity", "condition", "text"} <= set(rows[0])
    assert "[TOPIC]" in rows[0]["condition"]
    assert "[STYLE]" in rows[0]["condition"]
    assert rows[0]["text"]
    assert "source" in rows[0]


def test_build_dataset_can_mix_local_style_corpus(tmp_path):
    corpus = tmp_path / "real.md"
    corpus.write_text("- 一个半小时是几个半小时？\n\n- 生鱼片是死鱼片。", encoding="utf-8")
    rows = build_dataset(
        num_samples=30,
        seed=123,
        style_corpus=corpus,
        real_ratio=0.4,
        variant_ratio=0.4,
        logic_ratio=0.1,
    )
    sources = {row["source"] for row in rows}
    assert "real" in sources
    assert "variant" in sources
    assert all(row["condition"].startswith("[TOPIC]") for row in rows)


def test_load_style_corpus_parses_markdown_blocks(tmp_path):
    corpus = tmp_path / "style.md"
    corpus.write_text("- 第一段很抽象。\n\n- 第二段也很抽象。", encoding="utf-8")
    assert load_style_corpus(corpus) == ["第一段很抽象。", "第二段也很抽象。"]


def test_fixed_length_pads_and_masks():
    ids, mask = fixed_length([1, 2, 3], length=5, pad_id=0)
    assert ids == [1, 2, 3, 0, 0]
    assert mask == [1, 1, 1, 0, 0]


def test_fixed_length_truncates():
    ids, mask = fixed_length([1, 2, 3, 4], length=2, pad_id=0)
    assert ids == [1, 2]
    assert mask == [1, 1]
