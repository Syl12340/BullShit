from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

from bsllm.data import read_jsonl


# ─────────────────────────────────────────────────────────────────────────────
# v2.1-OT: Mini-batch Optimal Transport noise matching  (Defect 9 — vectorised)
# Theory: Tong et al. (2023) "Improving and Generalizing Flow-Matching".
# When ε and x are paired by an OT-optimal permutation within the mini-batch,
# the learned velocity field approximates a straight line (OT-FM), enabling
# accurate integration with fewer steps at inference.
#
# v2.1 improvement (Defect 9 fix): replaced the Python for-loop with a single
# scipy.optimize.linear_sum_assignment call on the Euclidean cost matrix — all
# computed on CPU/NumPy in one shot, eliminating per-iteration CUDA syncs.
# Fallback to vectorised greedy if scipy is unavailable.
# ─────────────────────────────────────────────────────────────────────────────

def ot_match_noise(x: "torch.Tensor", e: "torch.Tensor") -> "torch.Tensor":
    """Return a permutation of e that is OT-paired (min-cost matching) with x.

    x: (batch, seq_len, dim) — clean embeddings
    e: (batch, seq_len, dim) — random Gaussian noise
    Returns e_perm: same shape as e, rows permuted for min total L2 cost.
    """
    import torch
    B = x.size(0)
    if B <= 1:
        return e

    x_flat = x.detach().reshape(B, -1)   # (B, D)
    e_flat = e.detach().reshape(B, -1)   # (B, D)

    try:
        # ── Exact OT via Hungarian algorithm (scipy) ──────────────────────
        # O(B³) but runs entirely on CPU in one NumPy call — no CUDA syncs.
        from scipy.optimize import linear_sum_assignment
        cost = torch.cdist(x_flat.float(), e_flat.float(), p=2).cpu().numpy()
        _, col_idx = linear_sum_assignment(cost)
        perm = torch.tensor(col_idx, device=e.device, dtype=torch.long)
    except ImportError:
        # ── Vectorised greedy fallback (no scipy) ─────────────────────────
        # Avoid per-iteration .item() by computing assignments in batch.
        x_norm = torch.nn.functional.normalize(x_flat.float(), dim=-1)
        e_norm = torch.nn.functional.normalize(e_flat.float(), dim=-1)
        sim    = torch.mm(x_norm, e_norm.t())            # (B, B)
        # Mask out already-used columns iteratively — fully on GPU.
        used   = torch.zeros(B, dtype=torch.bool, device=x.device)
        perm   = torch.zeros(B, dtype=torch.long, device=x.device)
        for i in range(B):
            sim[:, used] = -2.0
            j = sim[i].argmax()          # stays on GPU, no .item()
            perm[i] = j
            used[j] = True

    return e_flat[perm].reshape_as(e)


def require_torch():
    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise SystemExit("Missing dependency: torch. Install with `pip install -r requirements.txt`.") from exc
    return torch, F, DataLoader, Dataset


torch, F, DataLoader, Dataset = require_torch()

from bsllm.models.elf import BSELLFConfig, BSELLFModel


STYLE_TO_ID = {
    "弱智吧式荒诞推理":   0,
    "平台黑话式一本正经": 1,
    "商业黑话":           1,
    "知乎长答式伪逻辑":   2,
    "小红书方法论式废话": 3,
    "微博热评式短梗":     4,
    "抽象科普式胡说八道": 5,
    "清晰说明文":         6,
    "结构化分析":         6,
    "简明复盘":           6,
    "克制议论文":         6,
}
UNKNOWN_STYLE_ID = 7


class ELFTokensDataset(Dataset):
    def __init__(self, path: Path) -> None:
        self.rows = list(read_jsonl(path))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]

        style    = row.get("style", "")
        style_id = STYLE_TO_ID.get(style, UNKNOWN_STYLE_ID) if style else -100

        length    = row.get("length", "")
        length_id = -100
        if length == "short":  length_id = 0
        elif length == "medium": length_id = 1
        elif length == "long":   length_id = 2

        source    = row.get("source", "")
        source_id = -100
        if source:
            if "variant" in source: source_id = 1
            elif "logic" in source: source_id = 2
            elif "absurd" in source: source_id = 3
            else: source_id = 0

        return {
            "condition_ids":  torch.tensor(row["condition_ids"],  dtype=torch.long),
            "condition_mask": torch.tensor(row["condition_mask"], dtype=torch.long),
            "target_ids":     torch.tensor(row["target_ids"],     dtype=torch.long),
            "target_mask":    torch.tensor(row["target_mask"],    dtype=torch.float32),
            "style_id":       torch.tensor(style_id,  dtype=torch.long),
            "length_id":      torch.tensor(length_id, dtype=torch.long),
            "source_id":      torch.tensor(source_id, dtype=torch.long),
        }


def masked_ce_loss(logits, target_ids, target_mask):
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_ids.reshape(-1),
        reduction="none",
    )
    loss = loss.view_as(target_ids) * target_mask
    return loss.sum() / target_mask.sum().clamp_min(1.0)


# ─────────────────────────────────────────────────────────────────────────────
# v2.1: SNR-weighted velocity loss  (Defect 6 fix)
# Theory: Kingma & Gao (NeurIPS 2024) — weighting by w(t) = 1 / (t(1-t))
# concentrates learning effort at t≈0.5 where SNR changes most rapidly.
# ─────────────────────────────────────────────────────────────────────────────

def denoise_velocity_loss(output, z_t, t, x, e, target_mask, snr_weight: bool = True):
    """Velocity MSE loss with optional SNR-based per-sample weighting.

    v2.1 (Defect 6): computes per-sample loss then applies w(t)=1/(t(1-t))
    weighting normalised to unit mean, so the overall loss scale is preserved.
    """
    if output.v_pred is not None:
        v_pred = output.v_pred
    else:
        v_pred = (output.x_pred - z_t) / (1.0 - t)[:, None, None]

    v_true = x - e
    mask   = target_mask[:, :, None]  # (batch, seq, 1)

    # Per-sample MSE — shape (batch,)
    per_sample = (
        ((v_pred - v_true) ** 2 * mask).sum(dim=[1, 2])
        / (mask.sum(dim=[1, 2]) * v_pred.size(-1)).clamp_min(1.0)
    )

    if snr_weight:
        # w(t) = 1 / (t · (1-t)), clamp to avoid explosion near boundaries
        w = 1.0 / (t * (1.0 - t)).clamp_min(1e-3)   # (batch,)
        w = w / w.mean()                              # normalise → unit mean
        per_sample = per_sample * w

    return per_sample.mean()


# ─────────────────────────────────────────────────────────────────────────────
# v2.1: Logit-Normal timestep sampling  (Defect 5 fix)
# Theory: Esser et al. SD3 (ICML 2024, Sec 3.2) — logit-normal concentrates
# training at t≈0.5 (max SNR gradient) and is naturally light-tailed near 0/1.
# ─────────────────────────────────────────────────────────────────────────────

def sample_timesteps(
    batch_size: int,
    device,
    t_min: float,
    t_max: float,
    mode: str = "logit_normal",
):
    """Sample diffusion timesteps.

    mode="logit_normal" (default, v2.1):
        t = sigmoid(N(0,1)), rescaled to [t_min, t_max].
        Peak density at t≈0.5 — the high-SNR-gradient region.

    mode="uniform" (v1.x fallback):
        t ~ Uniform(t_min, t_max).
    """
    if mode == "logit_normal":
        u = torch.randn(batch_size, device=device)     # ~ N(0, 1)
        t = torch.sigmoid(u)                            # ~ logit-normal ∈ (0, 1)
        t = t * (t_max - t_min) + t_min                 # rescale
    else:
        t = torch.empty(batch_size, device=device).uniform_(t_min, t_max)
    return t


# ─────────────────────────────────────────────────────────────────────────────
# v2.1: EMA helper  (Defect 7)
# Theory: Karras et al. EDM (NeurIPS 2022) — EMA with β=0.9999 reduces FID
# by 10–30% across all diffusion model variants by smoothing weight oscillations.
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def update_ema(ema_model, model, decay: float = 0.9999) -> None:
    """In-place EMA update: ema_p ← decay * ema_p + (1-decay) * model_p."""
    for ema_p, model_p in zip(ema_model.parameters(), model.parameters()):
        ema_p.data.mul_(decay).add_(model_p.data, alpha=1.0 - decay)


def train_step(model, batch, config: BSELLFConfig, optimizer, device, args, is_training: bool = True):
    condition_ids  = batch["condition_ids"].to(device)
    condition_mask = batch["condition_mask"].to(device)
    target_ids     = batch["target_ids"].to(device)
    target_mask    = batch["target_mask"].to(device)

    # v1.2: Condition Dropout for CFG (10% probability)
    if is_training and random.random() < args.condition_dropout:
        condition_mask = torch.zeros_like(condition_mask)
        condition_ids  = torch.full_like(condition_ids, 0)

    if is_training:
        optimizer.zero_grad(set_to_none=True)

    x = model.clean_target_embeddings(target_ids)

    # v2.1 Defect 5: Logit-Normal timestep sampling
    t = sample_timesteps(
        target_ids.size(0), device, args.t_min, args.t_max,
        mode=getattr(args, "t_sample_mode", "logit_normal"),
    )

    e = torch.randn_like(x)

    # v2.1 Defect 9: Vectorised OT noise matching
    if getattr(args, "use_ot_matching", True):
        e = ot_match_noise(x, e)

    z_t = t[:, None, None] * x + (1.0 - t)[:, None, None] * e

    # v1.3: Self-conditioning pass (50% probability)
    x_self_cond = None
    if config.use_self_cond and (not is_training or random.random() < 0.5):
        with torch.no_grad():
            first_pass_out = model(
                condition_ids=condition_ids, z_t=z_t, t=t,
                condition_mask=condition_mask,
            )
            x_self_cond = first_pass_out.x_pred.detach()

    output = model(
        condition_ids=condition_ids,
        z_t=z_t, t=t,
        condition_mask=condition_mask,
        x_self_cond=x_self_cond,
        target_mask=target_mask,
    )

    branch_total        = max(config.denoise_ratio + config.decode_ratio, 1e-8)
    denoise_probability = config.denoise_ratio / branch_total

    # v2.1 Defect 6: SNR-weighted velocity loss
    denoise_loss = denoise_velocity_loss(
        output, z_t, t, x, e, target_mask,
        snr_weight=getattr(args, "use_snr_weight", True),
    )
    decode_loss  = masked_ce_loss(output.logits, target_ids, target_mask)

    aux_loss = torch.tensor(0.0, device=device)
    if config.use_aux_heads:
        style_id  = batch["style_id"].to(device)
        length_id = batch["length_id"].to(device)
        source_id = batch["source_id"].to(device)
        for logits_out, label in [
            (output.style_logits,  style_id),
            (output.length_logits, length_id),
            (output.source_logits, source_id),
        ]:
            if logits_out is not None:
                l = F.cross_entropy(logits_out, label, ignore_index=-100)
                if not torch.isnan(l):
                    aux_loss = aux_loss + l

    if args.loss_mode == "mixed":
        branch = "mixed"
        loss   = denoise_probability * denoise_loss + (1.0 - denoise_probability) * decode_loss
    elif random.random() < denoise_probability:
        branch = "denoise"
        loss   = denoise_loss
    else:
        branch = "decode"
        loss   = decode_loss

    if config.use_aux_heads:
        loss = loss + config.aux_loss_weight * aux_loss

    if is_training:
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    return {
        "loss":         loss.detach(),
        "denoise_loss": denoise_loss.detach(),
        "decode_loss":  decode_loss.detach(),
        "aux_loss":     aux_loss.detach(),
        "branch":       branch,
        "tokens":       int(target_mask.sum().item()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BS-ELF v2.1 model.")
    parser.add_argument("--data",       type=Path, default=Path("data/tokenized/elf_train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/bs-elf-toy"))
    parser.add_argument("--batch-size", type=int,  default=16)
    parser.add_argument("--epochs",     type=int,  default=3)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--device",     type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every",  type=int,  default=20)
    parser.add_argument("--seed",       type=int,  default=42)
    parser.add_argument("--loss-mode",  choices=["mixed", "branch"], default="mixed")
    parser.add_argument("--t-min",      type=float, default=0.02)
    parser.add_argument("--t-max",      type=float, default=0.95)
    parser.add_argument("--grad-clip",  type=float, default=1.0)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    # v2.1: Logit-Normal timestep sampling (Defect 5)
    parser.add_argument("--t-sample-mode", choices=["logit_normal", "uniform"],
                        default="logit_normal",
                        help="Timestep sampling distribution (logit_normal = SD3 style).")
    # v2.1: SNR-weighted loss (Defect 6)
    parser.add_argument("--no-snr-weight", dest="use_snr_weight", action="store_false",
                        help="Disable SNR-weighted velocity loss.")
    parser.set_defaults(use_snr_weight=True)
    # v2.1: EMA decay (Defect 7)
    parser.add_argument("--ema-decay",  type=float, default=0.9999,
                        help="EMA decay rate. Set to 0 to disable EMA.")
    # v2.1: LR warmup (Defect 8)
    parser.add_argument("--warmup-steps", type=int, default=200,
                        help="Linear LR warmup steps before cosine decay.")
    # v2.1: OT matching (Defect 9)
    parser.add_argument("--no-ot-matching", dest="use_ot_matching", action="store_false",
                        help="Disable mini-batch OT noise matching.")
    parser.set_defaults(use_ot_matching=True)
    # v2.1: Early stopping
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience (epochs). Set to 0 to disable.")
    parser.add_argument("--val-split", type=float, default=0.1,
                        help="Fraction of data to use for validation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.t_min < args.t_max < 1.0:
        raise SystemExit("--t-min and --t-max must satisfy 0 <= t_min < t_max < 1")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    meta_path = args.data.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    config = BSELLFConfig(
        vocab_size=8192,
        target_length=int(meta.get("target_length", 128)),
        max_condition_length=int(meta.get("condition_length", 64)),
        pad_token_id=int(meta.get("pad_token_id", 0)),
        denoise_ratio=0.65,
        decode_ratio=0.35,
        use_film=True,
        use_direct_velocity=True,
        use_self_cond=True,
        condition_copy_logit_bias=0.3,
        # ── v2.1 architecture upgrades ────────────────────────────────────
        use_adaLN_zero=True,       # DiTBlock per-sublayer (Defect 1)
        use_sinusoidal_t=True,     # sinusoidal timestep embedding (Defect 2)
        use_copy_mechanism=True,   # learnable copy pointer (Defect 3)
        copy_gate_bias=-3.0,
    )

    model = BSELLFModel(config).to(args.device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    full_dataset = ELFTokensDataset(args.data)
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    loader     = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False) if val_size > 0 else None

    # ── v2.1 Defect 7: EMA model ─────────────────────────────────────────────
    use_ema   = args.ema_decay > 0.0
    ema_model = copy.deepcopy(model) if use_ema else None
    if ema_model is not None:
        ema_model.eval()
        print(f"EMA enabled with decay={args.ema_decay}")

    # ── v2.1 Defect 8: Warmup + Cosine Decay LR scheduler ───────────────────
    total_steps   = args.epochs * len(loader)
    warmup_steps  = min(args.warmup_steps, total_steps)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / max(warmup_steps, 1)
        # Cosine decay from warmup_steps to total_steps
        progress = float(current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    from torch.optim.lr_scheduler import LambdaLR
    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    best_val_loss = float('inf')
    epochs_no_improve = 0

    step = 0
    for epoch in range(args.epochs):
        model.train()
        for batch in loader:
            step += 1
            start  = time.perf_counter()
            stats  = train_step(model, batch, config, optimizer, args.device, args)
            elapsed = max(time.perf_counter() - start, 1e-9)

            # v2.1: Step LR scheduler after each optimiser step
            scheduler.step()

            # v2.1: Update EMA after each step
            if use_ema:
                update_ema(ema_model, model, decay=args.ema_decay)

            tokens_sec = stats["tokens"] / elapsed
            gpu_mem_mb = (
                torch.cuda.max_memory_allocated() / (1024 ** 2)
                if args.device.startswith("cuda") else 0.0
            )
            current_lr = scheduler.get_last_lr()[0]

            if step % args.log_every == 0 or step == 1:
                aux_str = f"aux={stats['aux_loss'].item():.4f} " if config.use_aux_heads else ""
                print(
                    f"epoch={epoch+1} step={step} branch={stats['branch']} "
                    f"loss={stats['loss'].item():.4f} "
                    f"denoise={stats['denoise_loss'].item():.4f} "
                    f"decode={stats['decode_loss'].item():.4f} "
                    f"{aux_str}"
                    f"lr={current_lr:.2e} "
                    f"tok/s={tokens_sec:.0f} "
                    f"gpu={gpu_mem_mb:.0f}MB"
                )

        # ── v2.1 Validation & Early Stopping ─────────────────────────────────────
        if val_loader is not None:
            model.eval()
            if use_ema: ema_model.eval()
            
            # Use ema_model for validation if available, else model
            eval_model = ema_model if use_ema else model
            
            val_loss_sum = 0.0
            val_steps = 0
            with torch.no_grad():
                for val_batch in val_loader:
                    v_stats = train_step(eval_model, val_batch, config, optimizer, args.device, args, is_training=False)
                    val_loss_sum += v_stats["loss"].item()
                    val_steps += 1
            
            val_loss = val_loss_sum / max(val_steps, 1)
            print(f"--- Epoch {epoch+1} Validation Loss: {val_loss:.4f} ---")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                best_checkpoint = {
                    "model_state_dict": copy.deepcopy(model.state_dict()),
                    "config":           asdict(config),
                }
                if use_ema:
                    best_checkpoint["ema_state_dict"] = copy.deepcopy(ema_model.state_dict())
                torch.save(best_checkpoint, args.output_dir / "model.pt")
                print(f"[*] New best validation loss, saved checkpoint to {args.output_dir / 'model.pt'}")
            else:
                epochs_no_improve += 1
                print(f"[-] No improvement for {epochs_no_improve} epoch(s).")
                if args.patience > 0 and epochs_no_improve >= args.patience:
                    print(f"[!] Early stopping triggered after {epoch+1} epochs.")
                    break
            model.train()

    if val_loader is None:
        # Fallback if no validation set
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "config":           asdict(config),
        }
        if use_ema:
            checkpoint["ema_state_dict"] = ema_model.state_dict()
        torch.save(checkpoint, args.output_dir / "model.pt")
        print(f"Saved checkpoint → {args.output_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
