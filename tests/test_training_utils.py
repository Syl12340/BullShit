import importlib.util

import pytest


pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed")


def test_sample_timesteps_bounds():
    import torch

    from train_elf import sample_timesteps

    t = sample_timesteps(1024, "cpu", 0.02, 0.95)
    assert torch.all(t >= 0.02)
    assert torch.all(t < 0.95)

