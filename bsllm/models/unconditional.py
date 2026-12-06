from dataclasses import dataclass

import torch
from torch import nn

from bsllm.corpus import PAD
from bsllm.models.elf import DiTBlock, DiTTransformer, TimestepEmbedding

VERSION = "unconditional_v1"


@dataclass(frozen=True)
class ModelConfig:
    kind: str
    vocab_size: int
    max_length: int
    width: int = 384
    layers: int = 4
    heads: int = 6
    embedding_dim: int = 256
    dropout: float = 0.1
    self_condition: bool = False
    embedding_seed: int = 42
    # "velocity" regresses dz/dt; "x" regresses the clean endpoint directly.
    # Both are exact in theory; the ablation uses x-space recovery as the
    # common yardstick because native loss scales differ.
    target: str = "velocity"

    def __post_init__(self):
        if self.kind not in {"ar", "elf"}:
            raise ValueError("Model kind must be ar or elf")
        if self.target not in {"velocity", "x"}:
            raise ValueError("Target must be velocity or x")
        if (min(self.width, self.heads, self.layers) < 1 or self.width % self.heads
                or self.vocab_size <= 4 or self.max_length < 2 or self.embedding_dim < 1
                or not 0 <= self.dropout < 1):
            raise ValueError("Invalid model dimensions or dropout")
        if self.self_condition and self.kind != "elf":
            raise ValueError("Self-conditioning is available for ELF only")


class UnconditionalELF(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        rng = torch.Generator().manual_seed(config.embedding_seed)
        vectors = torch.randn(config.vocab_size, config.embedding_dim, generator=rng)
        body = vectors[4:]
        if len(body) > 1:
            vectors = (vectors - body.mean(dim=0)) / body.std(dim=0, correction=0).clamp_min(.1)
        vectors[PAD].zero_()
        self.register_buffer("target_vectors", vectors)
        self.position = nn.Embedding(config.max_length, config.width)
        self.time = TimestepEmbedding(128, config.width)
        self.mode = nn.Embedding(2, config.width)
        self.input = nn.Linear(config.embedding_dim * (1 + config.self_condition), config.width)
        self.blocks = DiTTransformer([
            DiTBlock(config.width, config.heads, config.width * 4, config.dropout, config.width)
            for _ in range(config.layers)
        ])
        self.norm = nn.LayerNorm(config.width)
        self.flow_head = nn.Linear(config.width, config.embedding_dim)
        self.decoder_head = nn.Linear(config.width, config.vocab_size)

    def forward(self, z, t, *, decode=False, previous=None):
        if self.config.self_condition:
            z = torch.cat((z, torch.zeros_like(z) if previous is None else previous), dim=-1)
        h = self.input(z)
        positions = torch.arange(z.size(1), device=z.device)
        h = h + self.position(positions)
        control = self.time(t.float() * 1000) + self.mode.weight[int(decode)]
        h = self.norm(self.blocks(h, cond=control))
        return self.decoder_head(h) if decode else self.flow_head(h)


class Autoregressive(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token = nn.Embedding(config.vocab_size, config.width)
        self.position = nn.Embedding(config.max_length, config.width)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                config.width, config.heads, config.width * 4, config.dropout,
                activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(config.layers)
        ])
        self.norm = nn.LayerNorm(config.width)
        self.head = nn.Linear(config.width, config.vocab_size, bias=False)
        nn.init.normal_(self.token.weight, std=.02)
        nn.init.normal_(self.position.weight, std=.02)
        self.head.weight = self.token.weight
        self.register_buffer("causal_mask", torch.ones(
            config.max_length, config.max_length, dtype=torch.bool).triu(1), persistent=False)

    def forward(self, inputs):
        length = inputs.size(1)
        h = self.token(inputs) + self.position(torch.arange(length, device=inputs.device))
        # Padding follows EOS, so the causal mask protects valid positions.
        mask = self.causal_mask[:length, :length]
        for block in self.blocks:
            h = block(h, src_mask=mask, is_causal=True)
        return self.head(self.norm(h))


def make_model(config):
    return UnconditionalELF(config) if config.kind == "elf" else Autoregressive(config)
