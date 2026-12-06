from collections import Counter
import json

import pytest

torch = pytest.importorskip("torch")

from bsllm.corpus import (EOS, PAD, SPECIAL, UNK, CharacterVocabulary, Corpus, merge_families,
                         prepare, quantile)
from bsllm.data import write_jsonl
from bsllm.models.unconditional import ModelConfig, make_model
from bsllm.unconditional_generation import choose_token, generate
from bsllm.unconditional_training import Mixture, TrainConfig, decoder_logits, load_generator, train


def tiny_corpus(tmp_path):
    source = tmp_path / "target.jsonl"
    write_jsonl(source, [{"text": f"月亮在看第{i}次日出。"} for i in range(45)])
    directory = tmp_path / "corpus"
    prepare({"target": [source]}, directory, max_length=16)
    return Corpus(directory)


def test_family_links_and_character_split(tmp_path):
    rows = [
        {"id": "original", "text": "一个非常长的笑话通常需要非常完整的铺垫才能找到那个漂亮的包袱。"},
        {"parent_id": "original", "text": "同一原文的变体。"},
        {"text": "一个非常长的笑话通常需要非常完整的铺垫才能找到那个漂亮的包袱！"},
        {"text": "雨下到了树上。"},
    ]
    groups = merge_families(rows, .85)
    assert groups[0] == groups[1] == groups[2] != groups[3]
    corpus = tiny_corpus(tmp_path)
    splits = [corpus.rows(split) for split in ("train", "validation", "test")]
    groups = [{row["group_id"] for row in split} for split in splits]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert any(row for row in splits[0])
    for row in splits[0]:
        tokens = corpus.vocab.encode(row["text"])
        assert tokens[-1] == EOS
        assert corpus.vocab.decode_body(tokens[:-1]) == row["text"]
    with (corpus.directory / "validation.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"text": "unexpected"}) + "\n")
    with pytest.raises(ValueError, match="manifest"):
        corpus.rows("validation")


def test_endpoint_is_trainable_and_forbidden_logits_stay_masked():
    model = make_model(ModelConfig("elf", 10, 4, 16, 1, 2, 8, 0))
    targets = torch.tensor([[4, 5, EOS, PAD], [6, 7, EOS, PAD]])
    logits = decoder_logits(model, targets, corrupt=False)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten()).backward()
    for parameter in (model.decoder_head.weight, model.input.weight):
        assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0
    assert model.target_vectors.grad is None
    assert model.flow_head.weight.grad is None
    rng = torch.Generator().manual_seed(3)
    logits = torch.tensor([[-20., 1e7, -20., -20., 0.]]).repeat(1024, 1)
    sampled = choose_token(logits, rng, temperature=.5, top_p=.9, forbidden=(PAD, UNK, 2))
    assert (sampled == 4).all()
    with pytest.raises(ValueError, match="Non-finite"):
        choose_token(torch.full((1, 5), float("nan")), rng, temperature=.5,
                     top_p=.9, forbidden=(PAD, UNK, 2))


def test_lengths_ignore_rendered_special_tokens():
    from bsllm.unconditional_generation import summarize

    def sample(text, body_text, invalid_special):
        return {"text": text, "body_text": body_text, "body_characters": len(body_text),
                "invalid_characters": False, "invalid_special": invalid_special,
                "eos_index": 1, "training_exact_match": False, "training_similarity": 0.,
                "distinct_2": 1., "repeated_4gram": 0., "nfe": 1, "latency_seconds": .1}

    # One illegal token renders as five visible characters; it must not count as
    # five characters of text.
    rendered = sample("[PAD][PAD]雨停了", "雨停了", True)
    clean = sample("月亮出来了今天", "月亮出来了今天", False)
    metrics = summarize([rendered, clean])
    assert metrics["invalid_special_rate"] == .5
    assert metrics["length_percentiles"]["0.5"] == 5.  # interpolated over 3 and 7, not the rendered 9
    assert metrics["empty_rate"] == 0.
    assert metrics["mean_distinct_2"] == 1.


def test_generated_body_characters_match_body_text():
    vocab = CharacterVocabulary(list(SPECIAL) + list("月亮日出了"))
    model = make_model(ModelConfig("elf", len(vocab.tokens), 4, 16, 1, 2, 8, 0)).eval()
    result = generate(model, vocab, 42, steps=2)
    assert result["body_characters"] == len(result["body_text"])
    assert result["body_characters"] <= len(result["text"])


def test_parameterisations_agree_in_x_space():
    from bsllm.unconditional_training import as_velocity, recover_endpoint

    z = torch.randn(2, 4, 8)
    weight = torch.full((2, 1, 1), .4)
    target_velocity = torch.randn(2, 4, 8)
    # A velocity prediction and the x prediction it is equivalent to must map
    # onto each other under both conversions.
    x_prediction = recover_endpoint("velocity", z, weight, target_velocity)
    torch.testing.assert_close(recover_endpoint("x", z, weight, x_prediction), x_prediction)
    torch.testing.assert_close(as_velocity("velocity", z, weight, target_velocity), target_velocity)
    torch.testing.assert_close(as_velocity("x", z, weight, x_prediction), target_velocity)


def test_x_target_trains_and_generates(tmp_path):
    corpus = tiny_corpus(tmp_path)
    vocab = corpus.vocab
    model_config = ModelConfig("elf", len(vocab.tokens), corpus.max_length, 16, 1, 2, 8, .1,
                               target="x")
    config = TrainConfig(steps=2, micro_batch=2, accumulation=2, validation_rows=2,
                         validate_every=2, exposure_limit=100, bf16=False)
    result = train(corpus, tmp_path / "x-run", model_config, config,
                   {"target": 1., "general": 0., "adjacent": 0.}, "cpu")
    assert result["step"] == 2
    model, loaded, _ = load_generator(tmp_path / "x-run" / "last.pt", "cpu")
    assert model.config.target == "x"
    sample = generate(model, loaded, 7, steps=2)
    assert sample["body_characters"] == len(sample["body_text"])


def test_quantile_reports_the_lower_median_definition():
    # Middle pair 23/44 must give 33.5, not the upper median 44.
    assert quantile([23, 44], .5) == 33.5
    assert quantile([1, 2, 3, 4], .5) == 2.5
    assert quantile([7], .9) == 7


def test_gate_separates_collapse_from_reviewable_output():
    from bsllm.generation_gate import Reference, evaluate

    tokens = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"] + list("，。的了是我们今天气不错公园散步去")
    normal = "今天天气不错，我们去公园散步了。"
    reference = Reference.from_rows([{"text": normal} for _ in range(60)])
    readable = {"raw_ids": [tokens.index(char) for char in normal] + [EOS],
                "invalid_special": False}
    flood = {"raw_ids": [tokens.index("，")] * 120 + [EOS], "invalid_special": False}

    allowed = evaluate([readable], tokens, reference, max_length=160)
    assert allowed["gate"]["verdict"] == "review"
    assert allowed["gate"]["collapse_signals"] == []
    rejected = evaluate([flood], tokens, reference, max_length=160)
    assert rejected["gate"]["verdict"] == "reject"
    assert rejected["gate"]["failure_kind"] == "collapse"
    assert "punctuation_flood" in rejected["gate"]["collapse_signals"]


def test_self_condition_uses_endpoint_conversion_for_x():
    from types import SimpleNamespace

    from bsllm.unconditional_training import flow_errors

    class Stub(torch.nn.Module):
        def __init__(self, target):
            super().__init__()
            self.config = SimpleNamespace(target=target, self_condition=True)
            self.register_buffer("target_vectors", torch.randn(100, 8))
            self.previous = []

        def forward(self, z, t, *, decode=False, previous=None):
            self.previous.append(previous)
            return torch.zeros_like(z)

    ids = torch.arange(4, 68).reshape(1, 64)
    velocity, endpoint = Stub("velocity"), Stub("x")
    for stub in (velocity, endpoint):
        flow_errors(stub, ids, torch.Generator().manual_seed(0))
    # The first pass outputs zeros. For an x-target model that *is* the
    # endpoint estimate, so the carried state must be zero; for a velocity
    # model it must still contain z.
    assert torch.count_nonzero(endpoint.previous[-1]) == 0
    assert torch.count_nonzero(velocity.previous[-1]) > 0


def test_mixture_counts_body_tokens_instead_of_examples():
    rows = [("target", [4] * 10 + [EOS]), ("general", [5] * 40 + [EOS]),
            ("adjacent", [6] * 20 + [EOS])]
    ratios = {"target": .7, "general": .2, "adjacent": .1}
    observed = Counter()
    for pool, ids in Mixture(rows, ratios, seed=42).draw(20000):
        observed[pool] += len(ids) - 1
    for pool, ratio in ratios.items():
        assert observed[pool] / sum(observed.values()) == pytest.approx(ratio, abs=.02)


def test_ar_cannot_see_future():
    model = make_model(ModelConfig("ar", 10, 4, 16, 1, 2, 8, 0)).eval()
    with torch.inference_mode():
        logits = model(torch.tensor([[2, 4, 5], [2, 4, 6]]))
    torch.testing.assert_close(logits[0, :2], logits[1, :2])


def test_training_resume_matches_uninterrupted_run(tmp_path):
    corpus = tiny_corpus(tmp_path)
    model = ModelConfig("elf", len(corpus.vocab.tokens), corpus.max_length, 16, 1, 2, 8, .1)
    config = TrainConfig(steps=3, micro_batch=2, accumulation=2, validation_rows=2,
                         validate_every=2, exposure_limit=100, bf16=False, ema_decay=.9)
    ratios = {"target": 1., "general": 0., "adjacent": 0.}
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        full, paused = tmp_path / "full", tmp_path / "paused"
        train(corpus, full, model, config, ratios, "cpu")
        train(corpus, paused, model, config, ratios, "cpu", stop_after=1)
        train(corpus, paused, model, config, ratios, "cpu", resume=True)
        for weights in ("raw", "ema"):
            expected, vocab, _ = load_generator(full / "last.pt", "cpu", weights)
            actual, _, _ = load_generator(paused / "last.pt", "cpu", weights)
            for name, value in expected.state_dict().items():
                torch.testing.assert_close(actual.state_dict()[name], value, atol=0, rtol=0)
        first = generate(actual, vocab, 42, steps=2, sampler="midpoint")
        second = generate(actual, vocab, 42, steps=2, sampler="midpoint")
        assert first["raw_ids"] == second["raw_ids"]
        assert first["nfe"] == 5
    finally:
        torch.set_num_threads(previous_threads)
