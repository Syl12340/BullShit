from __future__ import annotations

import argparse
import json
import sys
import re
from pathlib import Path

from bsllm.metrics import compute_bsi
from bsllm.text import cleanup_chinese_text


def require_deps():
    try:
        import torch
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: torch and/or tokenizers. Install with `pip install -r requirements.txt`."
        ) from exc
    return torch, Tokenizer


torch, Tokenizer = require_deps()

from bsllm.models.elf import BSELLFConfig, BSELLFModel

STYLE_PRESETS = {
    "弱智吧式荒诞推理": {"temperature": 0.85, "top_k": 50, "top_p": 0.92, "repetition_penalty": 1.2, "max_chars": 220},
    "商业黑话": {"temperature": 0.65, "top_k": 30, "top_p": 0.88, "repetition_penalty": 1.25, "max_chars": 180},
    "微博热评式短梗": {"temperature": 0.9, "top_k": 40, "top_p": 0.92, "repetition_penalty": 1.35, "max_chars": 60},
    "default": {"temperature": 0.8, "top_k": 40, "top_p": 0.9, "repetition_penalty": 1.15, "max_chars": 220}
}

def load_model(checkpoint_path: Path, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    saved_cfg = checkpoint["config"]

    # Backward-compat defaults for each version's new config keys.
    _COMPAT_DEFAULTS = {
        "use_film":            False,
        "use_direct_velocity": False,
        "use_self_cond":       False,
        "use_cross_attention": False,
        "use_aux_heads":       False,
        # v2.0
        "use_adaLN_zero":      False,
        "use_copy_mechanism":  False,
        "copy_gate_bias":      -3.0,
        # v2.1
        "use_sinusoidal_t":    False,
        "timestep_emb_dim":    256,
    }
    for k, v in _COMPAT_DEFAULTS.items():
        saved_cfg.setdefault(k, v)

    config = BSELLFConfig(**saved_cfg)
    model  = BSELLFModel(config).to(device)

    # v2.1 (Defect 7): prefer EMA weights when available — they are smoother
    # and consistently outperform raw weights on generation quality.
    state_key = "ema_state_dict" if "ema_state_dict" in checkpoint else "model_state_dict"
    if state_key == "ema_state_dict":
        print("[load_model] Loading EMA weights (preferred).")
    try:
        model.load_state_dict(checkpoint[state_key], strict=True)
    except RuntimeError as e:
        print(f"Warning: strict load failed ({e}), retrying with strict=False.")
        model.load_state_dict(checkpoint[state_key], strict=False)

    model.eval()
    return model, config


def build_condition(topic: str, style: str, intensity: float, length: str, source: str) -> str:
    return f"[TOPIC] {topic} [STYLE] {style} [INTENSITY] {intensity:.2f} [LEN] {length} [SOURCE] {source}"


def encode_condition(tokenizer, condition: str, length: int, pad_id: int, device: str):
    ids = tokenizer.encode(condition).ids[:length]
    mask = [1] * len(ids)
    if len(ids) < length:
        pad_count = length - len(ids)
        ids += [pad_id] * pad_count
        mask += [0] * pad_count
    return (
        torch.tensor([ids], dtype=torch.long, device=device),
        torch.tensor([mask], dtype=torch.long, device=device),
    )


def special_token_ids(tokenizer) -> set[int]:
    ids = set()
    for token in ["[PAD]", "[UNK]", "[BOS]", "[SEP]"]:
        token_id = tokenizer.token_to_id(token)
        if token_id is not None:
            ids.add(token_id)
    for token, token_id in tokenizer.get_vocab().items():
        if token.startswith("[UNUSED_"):
            ids.add(token_id)
    return ids


def mask_bad_token_logits(logits, tokenizer, config):
    vocab_size = tokenizer.get_vocab_size()
    if logits.size(-1) > vocab_size:
        logits[..., vocab_size:] = -torch.inf
    for token_id in special_token_ids(tokenizer):
        if token_id < logits.size(-1):
            logits[..., token_id] = -torch.inf
    return logits


def top_k_top_p_filter(logits, top_k: int, top_p: float):
    if top_k > 0 and top_k < logits.size(-1):
        threshold = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, -torch.inf)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = sorted_probs.cumsum(dim=-1)
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove = torch.zeros_like(sorted_remove).scatter(-1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove, -torch.inf)

    return logits


def decode_logits_parallel(
    logits,
    tokenizer,
    config,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> list[int]:
    """Parallel non-autoregressive decode (v2.1 Defect 12 fix).

    ELF generates all tokens simultaneously. The old left-to-right greedy decoding
    artificially introduced causal bias. This computes probabilities and samples
    all positions in parallel.
    """
    logits = mask_bad_token_logits(logits.clone(), tokenizer, config)
    # Scale by temperature
    logits = logits / max(temperature, 1e-4)

    # Note: rep_penalty is harder to apply globally without autoregressive loops,
    # but since ELF is continuous, repetition is mostly solved by the vector field
    # rather than discrete search. We skip rep_penalty here for pure parallel sampling.

    # Filter top-k / top-p
    logits = top_k_top_p_filter(logits, top_k, top_p)
    probs = torch.softmax(logits, dim=-1)

    # Sample all positions in parallel
    # probs: (batch, seq, vocab_size)
    b, s, v = probs.shape
    probs_flat = probs.view(-1, v)
    
    # Handle NaN/zero-sum edge cases caused by aggressive top-p/top-k filtering
    invalid = torch.isnan(probs_flat).any(dim=-1) | (probs_flat.sum(dim=-1) <= 0)
    if invalid.any():
        fallback_ids = torch.argmax(logits.view(-1, v), dim=-1)
        
    ids_flat = torch.multinomial(probs_flat.clamp_min(1e-8), num_samples=1).squeeze(-1)
    
    if invalid.any():
        ids_flat[invalid] = fallback_ids[invalid]
        
    ids = ids_flat.view(b, s)

    # Find first EOS token if present and truncate
    out_ids = ids[0].tolist()
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id in out_ids:
        out_ids = out_ids[:out_ids.index(eos_id)]
        
    return out_ids


def post_process_generation(text: str, style: str) -> str:
    if style == "微博热评式短梗":
        match = re.search(r'[^。！？]+[。！？]?', text)
        if match:
            text = match.group(0)
        text = text[:60]
    elif style == "清晰说明文":
        for word in ["混凝土", "挖掘机", "高能蛋白", "秦始皇", "UFO", "42号"]:
            text = text.replace(word, "")
    elif style == "商业黑话":
        for word in ["42", "UFO", "78", "92", "外星人"]:
            text = text.replace(word, "")
    elif style == "弱智吧式荒诞推理":
        text = re.sub(r'(?<!\d)(42|78|92)(?!\d|号|°|#|%)', '', text)
    return text.strip()


def score_candidate(text: str, topic: str, style: str) -> int:
    score = 0
    topic_chars = [char for char in topic if char.strip()]
    topic_hit = sum(1 for char in topic_chars if char in text)
    if topic in text:
        score += 5
    elif topic_chars and topic_hit >= max(1, len(topic_chars) // 2):
        score += 4
        
    style_kws = {
        "商业黑话": ["闭环", "赋能", "抓手", "沉淀", "逻辑", "网络"],
        "弱智吧式荒诞推理": ["因为", "所以", "个人认为", "影响", "导致"],
        "知乎长答式伪逻辑": ["底层逻辑", "本质", "认知", "系统", "框架"],
        "小红书方法论式废话": ["普通人", "情绪", "松弛感", "集美", "价值"],
    }
    
    if style in style_kws:
        if any(kw in text for kw in style_kws[style]):
            score += 2
            
    if re.search(r'(?<!\d)(42|78|92)(?!\d|号|°|#|%)', text):
        score -= 2
        
    if any(p in text for p in ["真正重要的并不是", "我个人认为", "数据资产和场景触点", "所以问题并不在这里"]):
        score -= 2
        
    risky = ["自杀", "尸体", "强奸", "杀人", "死者", "毒蘑菇", "灭口"]
    if sum(1 for w in risky if w in text) > 0:
        score -= 2
        
    return score


@torch.no_grad()
def sample(
    model,
    config,
    tokenizer,
    topic: str,
    style: str,
    intensity: float,
    length: str,
    source: str,
    steps: int,
    device: str,
    temperature: float = 0.9,
    top_k: int = 40,
    top_p: float = 0.92,
    repetition_penalty: float = 1.15,
    max_chars: int = 220,
    guidance_scale: float = 2.0, # v1.2: CFG guidance scale
    sampler: str = "midpoint",   # v1.3: sampler selection
):
    pad_id = tokenizer.token_to_id("[PAD]") or config.pad_token_id
    condition = build_condition(topic, style, intensity, length, source)
    condition_ids, condition_mask = encode_condition(
        tokenizer,
        condition,
        config.max_condition_length,
        pad_id,
        device,
    )
    
    # v1.2 CFG setup: Prepare unconditional inputs
    uncond_ids = torch.full_like(condition_ids, pad_id)
    uncond_mask = torch.zeros_like(condition_mask)
    
    cond_ids_b = torch.cat([condition_ids, uncond_ids], dim=0)
    cond_mask_b = torch.cat([condition_mask, uncond_mask], dim=0)

    # z: initial noise latent, shape (1, target_length, embedding_dim).
    z = torch.randn(1, config.target_length, config.embedding_dim, device=device)
    z_b = torch.cat([z, z], dim=0)

    dt = 1.0 / steps
    x_self_cond = None
    
    def get_velocity(z_in, t_val):
        nonlocal x_self_cond
        t_in = torch.full((2,), t_val, device=device).clamp(1e-4, 1.0 - 1e-4)
        x_sc_b = None
        if getattr(config, "use_self_cond", False) and x_self_cond is not None:
            x_sc_b = torch.cat([x_self_cond, x_self_cond], dim=0)
            
        output = model(
            condition_ids=cond_ids_b, z_t=z_in, t=t_in,
            condition_mask=cond_mask_b, x_self_cond=x_sc_b,
        )

        if getattr(config, "use_self_cond", False):
            x_self_cond = output.x_pred[0:1]  # update with conditional prediction

        if output.v_pred is not None:
            velocity = output.v_pred
        else:
            velocity = (output.x_pred - z_in) / (1.0 - t_in)[:, None, None]

        v_cond   = velocity[0:1]
        v_uncond = velocity[1:2]

        # v2.1 Defect 11: dynamic CFG scale — linear ramp from 1.0 → guidance_scale.
        # Karras et al. (2024): strong guidance early (low t) amplifies noise artefacts;
        # ramping from weak→strong as t increases yields cleaner outputs.
        s = 1.0 + (guidance_scale - 1.0) * t_val  # ∈ [1, guidance_scale]
        return v_uncond + s * (v_cond - v_uncond)

    for i in range(steps):
        t_value = i / max(steps, 1)

        v_cfg1 = get_velocity(z_b, t_value)

        if sampler == "euler":
            z = z + dt * v_cfg1
            z_b = torch.cat([z, z], dim=0)
        elif sampler == "midpoint":
            z_mid = z + 0.5 * dt * v_cfg1
            z_b_mid = torch.cat([z_mid, z_mid], dim=0)
            t_mid_value = (i + 0.5) / max(steps, 1)
            v_cfg2 = get_velocity(z_b_mid, t_mid_value)
            z = z + dt * v_cfg2
            z_b = torch.cat([z, z], dim=0)
        elif sampler == "rk4":
            # v2.1 Defect 10 fix: RK4 with self-conditioning state isolation.
            # The sub-step evaluations (k2, k3, k4) probe *hypothetical* intermediate
            # positions; they must NOT mutate the global x_self_cond state.
            # Only the k1 evaluation (at the real current z) produces a valid
            # self-cond estimate that should be carried forward.
            saved_sc  = x_self_cond          # snapshot before any sub-step

            t0 = t_value
            t1 = t_value + 0.5 * dt
            t2 = t_value + 0.5 * dt
            t3 = t_value + dt

            k1 = get_velocity(z_b, t0)        # updates x_self_cond (legitimately)
            sc_from_k1 = x_self_cond          # keep this update

            x_self_cond = saved_sc            # restore for k2 probe
            k2 = get_velocity(torch.cat([z + 0.5*dt*k1]*2, dim=0), t1)

            x_self_cond = saved_sc            # restore for k3 probe
            k3 = get_velocity(torch.cat([z + 0.5*dt*k2]*2, dim=0), t2)

            x_self_cond = saved_sc            # restore for k4 probe
            k4 = get_velocity(torch.cat([z +     dt*k3]*2, dim=0), t3)

            x_self_cond = sc_from_k1          # only k1's update is canonical
            z  = z + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)
            z_b = torch.cat([z, z], dim=0)
        else:
            raise ValueError(f"Unknown sampler: {sampler}")

    # Final decode: pass the evolved latent at t≈1 to get token logits.
    # We only need the conditional logits.
    t_final = torch.full((1,), 0.999, device=device)
    x_sc = x_self_cond if getattr(config, "use_self_cond", False) else None
    logits = model(condition_ids=condition_ids, z_t=z, t=t_final, condition_mask=condition_mask, x_self_cond=x_sc).logits
    # v2.1 Defect 12: Use parallel non-autoregressive decoding
    ids = decode_logits_parallel(logits, tokenizer, config, temperature, top_k, top_p, repetition_penalty)
    text = tokenizer.decode([token_id for token_id in ids if token_id != pad_id], skip_special_tokens=True)
    text = cleanup_chinese_text(text, max_chars=max_chars)
    text = cleanup_chinese_text(text, max_chars=max_chars)
    text = post_process_generation(text, style)
    bsi = compute_bsi(text, intensity)
    return text, bsi



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with BS-ELF.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/bs-elf-toy/model.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer/tokenizer.json"))
    parser.add_argument("--topic", type=str, default="雨后的窗边")
    parser.add_argument("--style", type=str, default="轻柔散文")
    parser.add_argument("--intensity", type=float, default=0.7)
    parser.add_argument("--length", type=str, default="medium")
    parser.add_argument("--source", type=str, default="generated_by_llm")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--condition-copy-logit-bias", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-best", type=int, default=5, help="Number of candidates to generate and rerank")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
        
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model, config = load_model(args.checkpoint, args.device)
    if args.condition_copy_logit_bias is not None:
        config.condition_copy_logit_bias = args.condition_copy_logit_bias
    
    preset = STYLE_PRESETS.get(args.style, STYLE_PRESETS["default"])
    temp = args.temperature if args.temperature is not None else preset["temperature"]
    top_k = args.top_k if args.top_k is not None else preset["top_k"]
    top_p = args.top_p if args.top_p is not None else preset["top_p"]
    rep_pen = args.repetition_penalty if args.repetition_penalty is not None else preset["repetition_penalty"]
    max_c = args.max_chars if args.max_chars is not None else preset["max_chars"]

    best_text = ""
    best_bsi = 0.0
    best_score = -999

    for _ in range(args.n_best):
        text, bsi = sample(
            model,
            config,
            tokenizer,
            args.topic,
            args.style,
            args.intensity,
            args.length,
            args.source,
            args.steps,
            args.device,
            temp,
            top_k,
            top_p,
            rep_pen,
            max_c,
            args.guidance_scale,
        )
        score = score_candidate(text, args.topic, args.style)
        if score > best_score:
            best_score = score
            best_text = text
            best_bsi = bsi

    print(best_text)
    print(json.dumps(best_bsi, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
