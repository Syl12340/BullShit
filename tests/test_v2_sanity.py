import math

import pytest

torch = pytest.importorskip("torch")

from bsllm.models.elf import BSELLFConfig, BSELLFModel, DiTBlock


def test_legacy_v2_model_sanity():
    config = BSELLFConfig(
        vocab_size=64, target_length=8, max_condition_length=4,
        embedding_dim=16, hidden_size=24, n_layer=1, n_head=6,
        use_self_cond=True,
    )
    model = BSELLFModel(config).eval()
    with torch.inference_mode():
        out = model(torch.randint(10, 64, (2, 4)), torch.randn(2, 8, 16),
                    torch.rand(2), torch.ones(2, 4), target_mask=torch.ones(2, 8))
    assert out.x_pred.shape == out.v_pred.shape == (2, 8, 16)
    assert out.logits.shape == (2, 8, 64)
    assert out.style_logits.shape == (2, config.num_style_labels)
    assert out.length_logits.shape == (2, config.num_length_labels)
    assert out.source_logits.shape == (2, config.num_source_labels)
    blocks = [block for block in model.modules() if isinstance(block, DiTBlock)]
    assert len(blocks) == config.n_layer
    assert torch.count_nonzero(blocks[0].adaLN_mod[-1].weight) == 0
    assert model.copy_gate.sigmoid().item() == pytest.approx(1 / (1 + math.exp(3)))
