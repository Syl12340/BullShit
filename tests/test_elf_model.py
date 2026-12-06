import importlib.util

import pytest


pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed")


def test_elf_forward_shapes():
    import torch

    from bsllm.models.elf import BSELLFConfig, BSELLFModel

    config = BSELLFConfig(vocab_size=128, target_length=16, max_condition_length=8)
    model = BSELLFModel(config)
    condition_ids = torch.randint(0, config.vocab_size, (2, 8))
    condition_mask = torch.ones(2, 8, dtype=torch.long)
    z_t = torch.randn(2, 16, config.embedding_dim)
    t = torch.rand(2)

    output = model(condition_ids, z_t, t, condition_mask)

    assert output.x_pred.shape == (2, 16, config.embedding_dim)
    assert output.logits.shape == (2, 16, config.vocab_size)
    
    if config.use_direct_velocity:
        assert output.v_pred.shape == (2, 16, config.embedding_dim)
        
    if config.use_aux_heads:
        assert output.style_logits.shape == (2, config.num_style_labels)
        assert output.length_logits.shape == (2, config.num_length_labels)
        assert output.source_logits.shape == (2, config.num_source_labels)

