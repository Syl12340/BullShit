from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, List

try:
    import torch
    import torch.nn.functional as F
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "BS-ELF requires PyTorch. Install project dependencies with "
        "`pip install -r requirements.txt` before importing bsllm.models.elf."
    ) from exc


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BSELLFConfig:
    vocab_size: int = 8192
    target_length: int = 128
    max_condition_length: int = 64
    embedding_dim: int = 256
    hidden_size: int = 384
    n_layer: int = 4
    n_head: int = 6
    dropout: float = 0.1
    denoise_ratio: float = 0.65
    decode_ratio: float = 0.35
    pad_token_id: int = 0

    # v1.1 flags — kept for forward-compat; old checkpoints load fine with defaults.
    use_film: bool = True
    use_direct_velocity: bool = True
    use_self_cond: bool = False          # v1.3

    # v1.4 Cross-Attention & Aux Heads
    use_cross_attention: bool = True
    cross_attention_heads: int = 6
    cross_attention_dropout: float = 0.1
    cross_attention_gate_init: float = 0.1
    use_aux_heads: bool = True
    num_style_labels: int = 8
    num_length_labels: int = 3
    num_source_labels: int = 4
    aux_loss_weight: float = 0.05
    condition_copy_logit_bias: float = 0.3
    condition_copy_ignore_token_ids_lt: int = 10

    # ── v2.0 A: DiTBlock AdaLN-Zero (per-sublayer, 6 params per block) ────────
    # Theory: Peebles & Xie (DiT, ICCV 2023, Table 2) — per-sublayer AdaLN-Zero
    # achieves FID 23.3 vs 173.1 for plain AdaLN, a >7× improvement.
    use_adaLN_zero: bool = True

    # ── v2.0 B: Sinusoidal timestep embedding ────────────────────────────────
    # Theory: DDPM (Ho et al., 2020), DiT (2023) — sinusoidal encoding expands
    # scalar t into a high-dim frequency vector so the network can distinguish
    # fine-grained timestep differences across multiple frequency scales.
    use_sinusoidal_t: bool = True
    timestep_emb_dim: int = 256          # sinusoidal dim before MLP projection

    # ── v2.0 C: Learnable Copy Mechanism ─────────────────────────────────────
    # Theory: Pointer Networks (Vinyals 2015), Copy Mechanism (See et al. 2017).
    # Replaces static uniform bias with attention-based pointer that learns
    # *which* condition tokens (topic words vs style markers) to copy.
    use_copy_mechanism: bool = True
    # gate init: sigmoid(-3) ≈ 0.047, starts nearly closed.
    copy_gate_bias: float = -3.0


@dataclass
class ELFForwardOutput:
    x_pred: Tensor          # (batch, target_length, embedding_dim)
    logits: Tensor          # (batch, target_length, vocab_size)
    v_pred: Optional[Tensor] = None         # (batch, target_length, embedding_dim)
    style_logits: Optional[Tensor] = None   # (batch, num_style_labels)
    length_logits: Optional[Tensor] = None  # (batch, num_length_labels)
    source_logits: Optional[Tensor] = None  # (batch, num_source_labels)


# ─────────────────────────────────────────────────────────────────────────────
# v2.0-B: Sinusoidal Timestep Embedding
# ─────────────────────────────────────────────────────────────────────────────

class TimestepEmbedding(nn.Module):
    """Sinusoidal positional encoding for scalar timestep t ∈ [0, 1].

    Following DDPM (Ho et al., 2020) and DiT (Peebles & Xie, 2023):
      1. Expand t → sinusoidal vector of shape (batch, emb_dim).
      2. Project through 2-layer MLP → hidden_size.

    This allows the model to distinguish fine-grained timestep differences
    across multiple frequency scales, unlike a single raw scalar.
    """

    def __init__(self, emb_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def sinusoidal(self, t: Tensor) -> Tensor:
        """t: (batch,) → (batch, emb_dim)"""
        half = self.emb_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=t.dtype, device=t.device) / half
        )                                         # (half,)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)  # (batch, half)
        return torch.cat([args.sin(), args.cos()], dim=-1)  # (batch, emb_dim)

    def forward(self, t: Tensor) -> Tensor:
        """t: (batch,) or (batch, 1) → (batch, hidden_size)"""
        t1d = t.squeeze(-1) if t.dim() == 2 else t
        return self.proj(self.sinusoidal(t1d))


# ─────────────────────────────────────────────────────────────────────────────
# v2.0-A: DiTBlock — per-sublayer AdaLN-Zero
# ─────────────────────────────────────────────────────────────────────────────

class DiTBlock(nn.Module):
    """Transformer block with per-sublayer AdaLN-Zero conditioning.

    Unlike the v2.0 initial implementation which wrapped the entire
    TransformerEncoderLayer as a black-box and applied a single (scale, shift,
    gate) triplet to the combined output, this block explicitly separates the
    Self-Attention and FFN sublayers and applies **independent** modulation
    parameters to each — matching the DiT paper exactly.

    Per DiT (Peebles & Xie, ICCV 2023, Table 2):
      • AdaLN-Zero per-sublayer (6 params/block): FID 23.3
      • AdaLN at block output   (3 params/block): FID 173.1  ← old v2.0
      • Cross-attention conditioning:              FID 27.4

    Architecture per block:
      c_vec → adaLN_mod → [α_attn, β_attn, γ_attn, α_ffn, β_ffn, γ_ffn]

      h = src + γ_attn * Attn(AdaLN(src, α_attn, β_attn))
      h = h   + γ_ffn  * FFN( AdaLN(h,   α_ffn,  β_ffn))

    All six parameters are zero-initialised so the block starts as identity.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        cond_dim: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Self-Attention sublayer
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn  = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead,
            dropout=dropout, batch_first=True,
        )
        self.attn_drop = nn.Dropout(dropout)

        # Feed-Forward sublayer
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

        # AdaLN-Zero modulator: cond_dim → 6 × d_model
        # Output layout: [α_attn, β_attn, γ_attn, α_ffn, β_ffn, γ_ffn]
        self.adaLN_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, d_model * 6),
        )
        # Zero-init: at start all modulations are identity / gates are 0.
        nn.init.zeros_(self.adaLN_mod[-1].weight)
        nn.init.zeros_(self.adaLN_mod[-1].bias)

    def forward(
        self,
        src: Tensor,
        cond: Tensor,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        src:  (batch, seq_len, d_model)
        cond: (batch, cond_dim)
        """
        mod = self.adaLN_mod(cond)  # (batch, 6 * d_model)
        (alpha_attn, beta_attn, gamma_attn,
         alpha_ffn,  beta_ffn,  gamma_ffn) = mod.chunk(6, dim=-1)  # each (batch, d_model)

        # Unsqueeze for sequence-dim broadcast: (batch, 1, d_model)
        alpha_attn = alpha_attn.unsqueeze(1)
        beta_attn  = beta_attn.unsqueeze(1)
        gamma_attn = torch.tanh(gamma_attn.unsqueeze(1))   # gate ∈ (-1, 1)
        alpha_ffn  = alpha_ffn.unsqueeze(1)
        beta_ffn   = beta_ffn.unsqueeze(1)
        gamma_ffn  = torch.tanh(gamma_ffn.unsqueeze(1))

        # ── Self-Attention sublayer ──────────────────────────────────────────
        # AdaLN: modulate the pre-normalised input
        normed1 = self.norm1(src) * (1.0 + alpha_attn) + beta_attn
        attn_out, _ = self.attn(
            normed1, normed1, normed1,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )
        attn_out = self.attn_drop(attn_out)
        h = src + gamma_attn * attn_out  # gated residual

        # ── Feed-Forward sublayer ────────────────────────────────────────────
        normed2 = self.norm2(h) * (1.0 + alpha_ffn) + beta_ffn
        ffn_out = self.ffn(normed2)
        h = h + gamma_ffn * ffn_out      # gated residual

        return h


class DiTTransformer(nn.Module):
    """Stack of DiTBlock, each conditioned on the same `cond` vector."""

    def __init__(self, layers: List[DiTBlock]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        src: Tensor,
        cond: Tensor,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        h = src
        for layer in self.layers:
            h = layer(h, cond=cond, src_key_padding_mask=src_key_padding_mask)
        return h


# ─────────────────────────────────────────────────────────────────────────────
# Main Model
# ─────────────────────────────────────────────────────────────────────────────

class BSELLFModel(nn.Module):
    """BS-ELF v2.1 — Full-Spec Condition-Aware Flow Denoiser.

    Changelog over v2.0:
    ─────────────────────────────────────────────────────────────────────────
    v2.1-A  DiTBlock per-sublayer AdaLN-Zero (Defect 1 fix).
            Each Transformer block now applies INDEPENDENT scale/shift/gate
            triplets to its Self-Attention and FFN sublayers (6 params/block
            vs 3 in v2.0). Matches DiT exactly. FID 23.3 vs 173.1.

    v2.1-B  Sinusoidal Timestep Embedding (Defect 2 fix).
            Scalar t is expanded via sinusoidal frequencies then projected
            through a 2-layer MLP → hidden_size before being added to the
            condition vector. Allows multi-scale timestep discrimination.

    v2.1-C  Copy Mechanism Special-Token Filtering (Defect 3 fix).
            Attention scores for condition tokens with ID <
            condition_copy_ignore_token_ids_lt are masked to -inf before
            softmax, preventing [PAD]/[TOPIC]/[STYLE] from polluting the
            copy distribution.

    v2.1-D  Dead control_mlp Removed (Defect 4 fix).
            control_mlp is only instantiated when use_film=True AND
            use_adaLN_zero=False, eliminating ~590K wasted parameters.
    ─────────────────────────────────────────────────────────────────────────
    """

    def __init__(self, config: BSELLFConfig) -> None:
        super().__init__()
        if config.hidden_size % config.n_head != 0:
            raise ValueError("hidden_size must be divisible by n_head")

        self.config = config

        # ── Token & Position Embeddings ──────────────────────────────────────
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.embedding_dim,
            padding_idx=config.pad_token_id,
        )
        self.target_position_embedding    = nn.Embedding(config.target_length, config.embedding_dim)
        self.condition_position_embedding = nn.Embedding(config.max_condition_length, config.embedding_dim)

        # Input projections
        self.condition_in = nn.Linear(config.embedding_dim, config.hidden_size)
        target_in_dim = config.embedding_dim * 2 if config.use_self_cond else config.embedding_dim
        self.target_in = nn.Linear(target_in_dim, config.hidden_size)

        # ── v2.1-B: Sinusoidal Timestep Embedding ────────────────────────────
        if getattr(config, "use_sinusoidal_t", True):
            self.timestep_emb = TimestepEmbedding(
                emb_dim=getattr(config, "timestep_emb_dim", 256),
                hidden_size=config.hidden_size,
            )
            self._use_sinusoidal_t = True
        else:
            # Fallback: scalar timestep MLP (v1.x)
            self.timestep_mlp = nn.Sequential(
                nn.Linear(1, config.hidden_size),
                nn.SiLU(),
                nn.Linear(config.hidden_size, config.hidden_size),
            )
            self._use_sinusoidal_t = False

        # ── Condition Pooling (used by FiLM and AdaLN) ───────────────────────
        if config.use_film:
            self.cond_pool_proj = nn.Linear(config.embedding_dim, config.hidden_size)

        # ── v2.1-D: control_mlp only when NOT using AdaLN-Zero ───────────────
        _use_adaLN = getattr(config, "use_adaLN_zero", True) and config.use_film
        if config.use_film and not _use_adaLN:
            # Plain FiLM (v1.x): single modulation before Transformer
            self.control_mlp = nn.Sequential(
                nn.Linear(config.hidden_size + 1, config.hidden_size),
                nn.SiLU(),
                nn.Linear(config.hidden_size, config.hidden_size * 2),
            )

        # ── v2.1-A: DiTBlock Transformer (or vanilla fallback) ────────────────
        # AdaLN cond_dim = hidden_size (sinusoidal t is already projected to hidden_size)
        adaLN_cond_dim = config.hidden_size

        if _use_adaLN:
            dit_blocks = [
                DiTBlock(
                    d_model=config.hidden_size,
                    nhead=config.n_head,
                    dim_feedforward=config.hidden_size * 4,
                    dropout=config.dropout,
                    cond_dim=adaLN_cond_dim,
                )
                for _ in range(config.n_layer)
            ]
            self.transformer = DiTTransformer(dit_blocks)
            self._use_adaLN = True
        else:
            layer = nn.TransformerEncoderLayer(
                d_model=config.hidden_size, nhead=config.n_head,
                dim_feedforward=config.hidden_size * 4,
                dropout=config.dropout, activation="gelu",
                batch_first=True, norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=config.n_layer)
            self._use_adaLN = False

        self.output_norm = nn.LayerNorm(config.hidden_size)
        self.to_embedding = nn.Linear(config.hidden_size, config.embedding_dim)
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # weight tying

        # ── v1.4: Cross-Attention ─────────────────────────────────────────────
        if config.use_cross_attention:
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=config.hidden_size,
                num_heads=config.cross_attention_heads,
                dropout=config.cross_attention_dropout,
                batch_first=True,
            )
            self.cross_attn_gate = nn.Parameter(torch.tensor(config.cross_attention_gate_init))
            self.cross_attn_norm = nn.LayerNorm(config.hidden_size)

        # ── v1.4: Aux Heads ───────────────────────────────────────────────────
        if config.use_aux_heads:
            self.style_head  = nn.Linear(config.hidden_size, config.num_style_labels)
            self.length_head = nn.Linear(config.hidden_size, config.num_length_labels)
            self.source_head = nn.Linear(config.hidden_size, config.num_source_labels)

        # ── v1.1: Direct Velocity Head ────────────────────────────────────────
        if config.use_direct_velocity:
            self.velocity_head = nn.Sequential(
                nn.Linear(config.hidden_size, config.hidden_size),
                nn.SiLU(),
                nn.Linear(config.hidden_size, config.embedding_dim),
            )

        # ── v2.1-C: Learnable Copy Mechanism ─────────────────────────────────
        if getattr(config, "use_copy_mechanism", True):
            self.copy_q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.copy_k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            copy_gate_bias = getattr(config, "copy_gate_bias", -3.0)
            self.copy_gate = nn.Parameter(torch.tensor(copy_gate_bias))
            self._use_copy = True
        else:
            self._use_copy = False

    # ── Helpers ───────────────────────────────────────────────────────────────

    def clean_target_embeddings(self, target_ids: Tensor) -> Tensor:
        batch_size, target_length = target_ids.shape
        if target_length > self.config.target_length:
            raise ValueError("target length exceeds config.target_length")
        pos = torch.arange(target_length, device=target_ids.device).unsqueeze(0).expand(batch_size, -1)
        return self.token_embedding(target_ids) + self.target_position_embedding(pos)

    def _learnable_copy_logits(
        self,
        h_target_out: Tensor,
        h_cond_out: Tensor,
        condition_ids: Tensor,
        condition_mask: Optional[Tensor],
        dtype: torch.dtype,
    ) -> Tensor:
        """Attention-based copy pointer (v2.0-C / v2.1-C with special-token filter).

        Changes in v2.1 (Defect 3 fix):
          Masks attention scores for tokens with ID < condition_copy_ignore_token_ids_lt
          (e.g. [PAD], [UNK], [TOPIC], [STYLE] special tokens) before softmax,
          preventing them from leaking noise into the copy distribution.
        """
        batch, tgt_len, _ = h_target_out.shape
        cond_len = h_cond_out.shape[1]

        Q = self.copy_q_proj(h_target_out)   # (batch, tgt_len, hidden)
        K = self.copy_k_proj(h_cond_out)     # (batch, cond_len, hidden)

        scale  = Q.size(-1) ** -0.5
        scores = torch.bmm(Q, K.transpose(1, 2)) * scale  # (batch, tgt_len, cond_len)

        # ── v2.1-C: mask padding positions ───────────────────────────────────
        if condition_mask is not None:
            pad_mask = (condition_mask == 0).unsqueeze(1)   # (batch, 1, cond_len)
            scores = scores.masked_fill(pad_mask, float("-inf"))

        # ── v2.1-C: mask special tokens (ID < threshold) ─────────────────────
        thresh = int(getattr(self.config, "condition_copy_ignore_token_ids_lt", 10))
        if thresh > 0:
            special_mask = (condition_ids < thresh).unsqueeze(1)  # (batch, 1, cond_len)
            scores = scores.masked_fill(special_mask, float("-inf"))

        alpha = torch.softmax(scores, dim=-1)          # (batch, tgt_len, cond_len)
        alpha = torch.nan_to_num(alpha, nan=0.0)        # guard all-masked rows

        # Scatter into vocab space
        copy_logits = torch.zeros(
            batch, tgt_len, self.config.vocab_size,
            dtype=dtype, device=h_target_out.device,
        )
        ids_expanded = condition_ids.unsqueeze(1).expand(batch, tgt_len, cond_len)
        ids_safe     = ids_expanded.clamp(0, self.config.vocab_size - 1)
        copy_logits.scatter_add_(2, ids_safe, alpha.to(dtype))

        gate = torch.sigmoid(self.copy_gate).to(dtype)
        return gate * copy_logits

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        condition_ids: Tensor,
        z_t: Tensor,
        t: Tensor,
        condition_mask: Optional[Tensor] = None,
        x_self_cond: Optional[Tensor] = None,
        target_mask: Optional[Tensor] = None,
    ) -> ELFForwardOutput:
        """Run the BS-ELF v2.1 denoiser/decoder."""
        batch_size, condition_length = condition_ids.shape
        z_batch, target_length, embedding_dim = z_t.shape
        if z_batch != batch_size:
            raise ValueError("condition_ids and z_t batch sizes must match")
        if embedding_dim != self.config.embedding_dim:
            raise ValueError("z_t last dimension must equal config.embedding_dim")
        if condition_length > self.config.max_condition_length:
            raise ValueError("condition length exceeds config.max_condition_length")
        if target_length > self.config.target_length:
            raise ValueError("target length exceeds config.target_length")

        # Timestep normalisation
        t_1d = t.squeeze(-1) if t.dim() == 2 else t   # (batch,)
        t_2d = t_1d.unsqueeze(-1)                      # (batch, 1) for v1.x fallback

        # ── Embeddings ────────────────────────────────────────────────────────
        cond_pos   = torch.arange(condition_length, device=condition_ids.device).unsqueeze(0).expand(batch_size, -1)
        target_pos = torch.arange(target_length,    device=z_t.device).unsqueeze(0).expand(batch_size, -1)

        cond_emb   = self.token_embedding(condition_ids) + self.condition_position_embedding(cond_pos)
        target_emb = z_t + self.target_position_embedding(target_pos)

        # v1.3: self-conditioning
        if self.config.use_self_cond:
            if x_self_cond is None:
                x_self_cond = torch.zeros_like(z_t)
            target_emb = torch.cat([target_emb, x_self_cond], dim=-1)

        # ── Condition vector & Timestep embedding ─────────────────────────────
        if self.config.use_film:
            cond_proj = self.cond_pool_proj(cond_emb)           # (batch, cond_len, hidden)
            if condition_mask is not None:
                mask_f   = condition_mask.unsqueeze(-1).to(dtype=cond_proj.dtype)
                cond_vec = (cond_proj * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            else:
                cond_vec = cond_proj.mean(dim=1)                # (batch, hidden)

            # ── v2.1-B: sinusoidal t → hidden_size, then add to cond_vec ─────
            if self._use_sinusoidal_t:
                t_emb    = self.timestep_emb(t_1d.to(dtype=cond_vec.dtype))   # (batch, hidden)
                ctrl_vec = cond_vec + t_emb                                    # (batch, hidden)
            else:
                # v1.x fallback: scalar t scalar
                t_for_ctrl = t_2d.to(dtype=cond_vec.dtype)
                ctrl_vec   = torch.cat([cond_vec, t_for_ctrl], dim=-1)

            h_cond   = self.condition_in(cond_emb)
            h_target = self.target_in(target_emb)

            if not self._use_adaLN:
                # v1.x FiLM: single modulation before Transformer
                ctrl      = self.control_mlp(ctrl_vec)
                scale, shift = ctrl.chunk(2, dim=-1)
                h_target  = h_target * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        else:
            # v1.0 fallback: additive time embedding
            time_emb = self.timestep_mlp(t_2d.to(dtype=z_t.dtype)).unsqueeze(1)
            h_cond   = self.condition_in(cond_emb)   + time_emb
            h_target = self.target_in(target_emb)    + time_emb
            ctrl_vec = None

        # ── Transformer ───────────────────────────────────────────────────────
        h = torch.cat([h_cond, h_target], dim=1)

        key_padding_mask = None
        if condition_mask is not None:
            cond_padding   = (condition_mask.to(device=condition_ids.device) == 0)
            target_padding = torch.zeros(batch_size, target_length, dtype=torch.bool, device=condition_ids.device)
            key_padding_mask = torch.cat([cond_padding, target_padding], dim=1)

        if self._use_adaLN and ctrl_vec is not None:
            # v2.1-A: DiTTransformer — per-sublayer AdaLN-Zero
            h = self.transformer(h, cond=ctrl_vec, src_key_padding_mask=key_padding_mask)
        else:
            h = self.transformer(h, src_key_padding_mask=key_padding_mask)

        h_cond_out   = h[:, :condition_length, :]
        h_target_out = h[:, condition_length:, :]

        # ── v1.4: Cross-Attention ─────────────────────────────────────────────
        if self.config.use_cross_attention:
            cross_attn_out, _ = self.cross_attention(
                query=h_target_out, key=h_cond_out, value=h_cond_out,
                key_padding_mask=(condition_mask == 0) if condition_mask is not None else None,
                need_weights=False,
            )
            gate_val     = torch.tanh(self.cross_attn_gate)
            h_target_out = h_target_out + gate_val * cross_attn_out
            h_target_out = self.cross_attn_norm(h_target_out)

        h_target_out = self.output_norm(h_target_out)

        # ── v1.4: Aux Heads ───────────────────────────────────────────────────
        style_logits = length_logits = source_logits = None
        if self.config.use_aux_heads:
            if target_mask is not None:
                mask_f      = target_mask.unsqueeze(-1).to(dtype=h_target_out.dtype)
                target_pool = (h_target_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            else:
                target_pool = h_target_out.mean(dim=1)
            style_logits  = self.style_head(target_pool)
            length_logits = self.length_head(target_pool)
            source_logits = self.source_head(target_pool)

        # ── v1.1: Velocity prediction ─────────────────────────────────────────
        if self.config.use_direct_velocity:
            v_pred = self.velocity_head(h_target_out)
            x_pred = z_t + (1.0 - t_1d)[:, None, None].to(z_t.dtype) * v_pred
        else:
            x_pred = self.to_embedding(h_target_out)
            v_pred = None

        # ── Token decoding ────────────────────────────────────────────────────
        logits = self.lm_head(x_pred)

        if self._use_copy:
            # v2.1-C: Learnable copy with special-token masking
            logits = logits + self._learnable_copy_logits(
                h_target_out=h_target_out,
                h_cond_out=h_cond_out,
                condition_ids=condition_ids,
                condition_mask=condition_mask,
                dtype=logits.dtype,
            )
        else:
            # Fallback: static non-parametric copy bias (v1.4)
            logits = logits + self.condition_copy_logits(
                condition_ids=condition_ids,
                target_length=target_length,
                dtype=logits.dtype,
            )

        return ELFForwardOutput(
            x_pred=x_pred, logits=logits, v_pred=v_pred,
            style_logits=style_logits, length_logits=length_logits, source_logits=source_logits,
        )

    def condition_copy_logits(
        self, condition_ids: Tensor, target_length: int, dtype: torch.dtype
    ) -> Tensor:
        """Static non-parametric copy bias — v1.4 fallback only."""
        bias_value = float(getattr(self.config, "condition_copy_logit_bias", 0.0))
        if bias_value <= 0.0:
            return torch.zeros(condition_ids.size(0), target_length, self.config.vocab_size,
                               dtype=dtype, device=condition_ids.device)
        valid    = condition_ids >= int(getattr(self.config, "condition_copy_ignore_token_ids_lt", 10))
        valid    = valid & (condition_ids < self.config.vocab_size)
        if not valid.any():
            return torch.zeros(condition_ids.size(0), target_length, self.config.vocab_size,
                               dtype=dtype, device=condition_ids.device)
        token_bias = torch.zeros(condition_ids.size(0), self.config.vocab_size,
                                 dtype=dtype, device=condition_ids.device)
        safe_ids   = condition_ids.masked_fill(~valid, 0)
        token_bias.scatter_add_(1, safe_ids, valid.to(dtype=dtype))
        token_bias = (token_bias > 0).to(dtype=dtype) * bias_value
        return token_bias.unsqueeze(1).expand(-1, target_length, -1)
