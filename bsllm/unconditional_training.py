"""Training and checkpoint lifecycle for unconditional character models."""

from collections import Counter, defaultdict
import copy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import NamedTuple

import torch
import torch.nn.functional as F

from bsllm.corpus import BOS, EOS, PAD, POOLS, UNK, CharacterVocabulary, write_json
from bsllm.data import write_jsonl
from bsllm.models.unconditional import VERSION, ModelConfig, make_model


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    micro_batch: int = 8
    accumulation: int = 8
    lr: float = .0001
    steps: int = 2000
    exposure_limit: float = 20
    hours: float = 4
    validate_every: int = 200
    validation_rows: int = 128
    log_every: int = 20
    denoise_fraction: float = .8
    # Kept separate because PAD means different things to the two objectives.
    # The claim that a PAD position has no predictable velocity is wrong: if the
    # position is known to be PAD then its clean vector is zero, so z_t is
    # (1-t)*noise and the target velocity is exactly -z_t/(1-t). The real
    # difficulty is that inference does not know which positions are PAD.
    # Decoding, by contrast, just has to emit the PAD symbol.
    flow_pad_weight: float = .1
    decode_pad_weight: float = .1
    ema_decay: float = 0
    bf16: bool = True

    def __post_init__(self):
        if (min(self.micro_batch, self.accumulation, self.steps, self.validate_every,
                self.validation_rows, self.log_every) < 1
                or any(not math.isfinite(v) or v <= 0
                       for v in (self.lr, self.exposure_limit, self.hours))
                or not 0 < self.denoise_fraction < 1
                or not 0 <= min(self.flow_pad_weight, self.decode_pad_weight) <= 1
                or not 0 <= self.ema_decay < 1):
            raise ValueError("Invalid training budget, batch size, or loss settings")


class Mixture:
    def __init__(self, examples, ratios, seed):
        self.rows = defaultdict(list)
        for pool, ids in examples:
            self.rows[pool].append(ids)
        self.pools = [pool for pool in POOLS if ratios[pool] > 0]
        if not self.pools or any(not self.rows[pool] for pool in self.pools):
            raise ValueError("Every pool with a positive ratio needs training data")
        self.weights = [ratios[pool] / (sum(len(ids) - 1 for ids in self.rows[pool])
                                       / len(self.rows[pool])) for pool in self.pools]
        self.rng = random.Random(seed)

    def draw(self, count):
        return [(pool, self.rng.choice(self.rows[pool])) for pool in
                self.rng.choices(self.pools, weights=self.weights, k=count)]


def batch_ids(examples, length, device):
    return torch.tensor([ids + [PAD] * (length - len(ids)) for ids in examples], device=device)


def ar_logits(model, ids):
    bos = torch.full_like(ids[:, :1], BOS)
    return model(torch.cat((bos, ids[:, :-1]), dim=1))


def ar_loss(logits, ids):
    return F.cross_entropy(logits.flatten(0, 1).float(), ids.flatten(),
                           ignore_index=PAD, reduction="sum")


def position_weights(ids, pad_weight):
    return torch.where(ids == PAD, pad_weight, 1.)


def recover_endpoint(parameterisation, z, time_weight, prediction):
    """Map a network prediction onto the clean endpoint x."""
    return prediction if parameterisation == "x" else z + (1 - time_weight) * prediction


def as_velocity(parameterisation, z, time_weight, prediction):
    """Map a network prediction onto dz/dt."""
    if parameterisation == "velocity":
        return prediction
    return (prediction - z) / (1 - time_weight).clamp_min(1e-2)


class FlowErrors(NamedTuple):
    """Per-position errors; ``recovered`` is the scale-free comparison arm."""

    native: torch.Tensor      # loss in the parameterisation's own units
    recovered: torch.Tensor   # ||x_hat - x||^2, comparable across parameterisations
    baseline: torch.Tensor    # ||z - x||^2, i.e. "subtract nothing"
    zero_velocity: torch.Tensor  # ||x - noise||^2, the native-space do-nothing score
    t: torch.Tensor


def flow_errors(model, ids, rng=None):
    x = model.target_vectors[ids]
    t = torch.rand(len(ids), device=ids.device, generator=rng)
    noise = torch.randn(x.shape, device=x.device, generator=rng)
    time_weight = t[:, None, None]
    z = time_weight * x + (1 - time_weight) * noise
    previous = None
    if model.config.self_condition:
        # A detached first prediction is used for half the examples.
        selected = torch.rand(len(ids), device=ids.device, generator=rng) < .5
        with torch.no_grad():
            # The first pass must be converted with the same rule as the
            # second: an x-target network already outputs the endpoint, so
            # z + (1 - t) * prediction is wrong for it.
            first = recover_endpoint(model.config.target, z, time_weight,
                                     model(z, t).float())
            previous = first * selected[:, None, None]
    prediction = model(z, t, previous=previous).float()
    goal = x if model.config.target == "x" else x - noise
    recovered = recover_endpoint(model.config.target, z, time_weight, prediction)
    return FlowErrors((prediction - goal).square().mean(-1),
                      (recovered - x).square().mean(-1),
                      (z - x).square().mean(-1),
                      (x - noise).square().mean(-1), t)


def decoder_logits(model, ids, rng=None, *, corrupt=True):
    x = model.target_vectors[ids]
    t = torch.ones(len(ids), device=ids.device)
    if corrupt:
        clean = torch.rand((len(ids), 1, 1), device=ids.device, generator=rng) < .5
        strength = .7 + .3 * torch.rand((*ids.shape, 1), device=ids.device, generator=rng)
        strength = torch.where(clean, 1., strength)
        noise = torch.randn(x.shape, device=x.device, generator=rng)
        x = strength * x + (1 - strength) * noise
    return model(x, t, decode=True)


def decoder_errors(model, ids, rng=None):
    logits = decoder_logits(model, ids, rng)
    return F.cross_entropy(logits.transpose(1, 2).float(), ids, reduction="none")


def learning_rate(config, step):
    warmup = max(1, round(config.steps * .05))
    if step <= warmup:
        return config.lr * step / warmup
    progress = (step - warmup) / max(config.steps - warmup, 1)
    return config.lr * (.1 + .9 * (1 + math.cos(math.pi * progress)) / 2)


def train_update(model, optimizer, sampled, config, rng, device, use_bf16, step):
    is_elf = model.config.kind == "elf"
    sequence_length = model.config.max_length
    pools = Counter()
    for pool, ids in sampled:
        pools[pool] += len(ids) - 1
    mode = [0] * len(sampled)
    if is_elf:
        flow_count = min(len(sampled) - 1, max(1, round(len(sampled) * config.denoise_fraction)))
        mode[flow_count:] = [1] * (len(sampled) - flow_count)
        rng.shuffle(mode)

    denominators = [0., 0.]
    pad_weights = (config.flow_pad_weight, config.decode_pad_weight)
    for branch, (_, ids) in zip(mode, sampled):
        denominators[branch] += len(ids)
        if is_elf:
            denominators[branch] += (sequence_length - len(ids)) * pad_weights[branch]
    mode_weights = (config.denoise_fraction, 1 - config.denoise_fraction) if is_elf else (1.,)
    metrics = torch.zeros(2, device=device)
    optimizer.zero_grad(set_to_none=True)
    optimizer.param_groups[0]["lr"] = learning_rate(config, step)
    for start in range(0, len(sampled), config.micro_batch):
        end = start + config.micro_batch
        micro = sampled[start:end]
        branches = mode[start:end]
        losses = []
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            for branch in range(len(mode_weights)):
                examples = [ids for flag, (_, ids) in zip(branches, micro) if flag == branch]
                if not examples:
                    continue
                length = sequence_length if is_elf else max(map(len, examples))
                ids = batch_ids(examples, length, device)
                if not is_elf:
                    numerator = ar_loss(ar_logits(model, ids), ids)
                else:
                    errors = flow_errors(model, ids)[0] if branch == 0 else decoder_errors(model, ids)
                    numerator = (errors * position_weights(ids, pad_weights[branch])).sum()
                part = numerator / denominators[branch]
                metrics[branch] += part.detach()
                losses.append(part * mode_weights[branch])
        sum(losses).backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    losses = metrics.tolist()
    return {"loss": sum(value * weight for value, weight in zip(losses, mode_weights)),
            "flow_mse" if is_elf else "nll": losses[0],
            **({"decode_ce": losses[1]} if is_elf else {}),
            "gradient_norm": grad_norm.item(), "lr": optimizer.param_groups[0]["lr"],
            "pools": dict(pools)}


@torch.inference_mode()
def validate(model, examples, config, device):
    model.eval()
    g = torch.Generator(device=device).manual_seed(config.seed + 10000)
    totals = Counter()
    buckets = (0., .1, .3, .7, .9, 1.)
    by_bucket = torch.zeros((len(buckets) - 1, 5), device=device, dtype=torch.float64)
    is_elf = model.config.kind == "elf"
    for start in range(0, len(examples), config.micro_batch):
        rows = [ids for _, ids in examples[start:start + config.micro_batch]]
        length = model.config.max_length if is_elf else max(map(len, rows))
        ids = batch_ids(rows, length, device)
        body = (ids != PAD) & (ids != UNK)
        eos = ids == EOS
        totals["tokens"] += (ids != PAD).sum().item()
        totals["body"] += body.sum().item()
        totals["eos"] += eos.sum().item()
        if not is_elf:
            logits = ar_logits(model, ids)
            correct = logits.argmax(-1) == ids
            totals["ar"] += ar_loss(logits, ids).item()
            totals["correct"] += (correct & body).sum().item()
            totals["correct_eos"] += (correct & eos).sum().item()
            continue
        flow_weights = position_weights(ids, config.flow_pad_weight)
        decode_weights = position_weights(ids, config.decode_pad_weight)
        errors = flow_errors(model, ids, g)
        decode = decoder_errors(model, ids, g)
        totals["flow"] += (errors.native * flow_weights).sum().item()
        totals["decode"] += (decode * decode_weights).sum().item()
        totals["recovered"] += (errors.recovered * flow_weights).sum().item()
        totals["baseline"] += (errors.baseline * flow_weights).sum().item()
        totals["flow_weights"] += flow_weights.sum().item()
        totals["decode_weights"] += decode_weights.sum().item()
        totals["pad"] += (ids == PAD).sum().item()
        for name, values in (("flow", errors.native), ("decode", decode),
                             ("recovered", errors.recovered), ("baseline", errors.baseline)):
            totals[f"{name}_body"] += (values * body).sum().item()
            totals[f"{name}_pad"] += (values * (ids == PAD)).sum().item()
        clean = decoder_logits(model, ids, corrupt=False).argmax(-1)
        totals["correct"] += ((clean == ids) & body).sum().item()
        totals["correct_eos"] += ((clean == ids) & eos).sum().item()
        for i, (lo, hi) in enumerate(zip(buckets, buckets[1:])):
            mask = body & ((errors.t >= lo) & (errors.t < hi))[:, None]
            by_bucket[i] += torch.stack((
                (errors.native * mask).sum(), (errors.zero_velocity * mask).sum(),
                (errors.recovered * mask).sum(), (errors.baseline * mask).sum(), mask.sum()))
    if not is_elf:
        nll = totals["ar"] / totals["tokens"]
        return {"nll": nll, "score": nll,
                "token_accuracy": totals["correct"] / totals["body"],
                "eos_accuracy": totals["correct_eos"] / totals["eos"]}
    flow_mse = totals["flow"] / totals["flow_weights"]
    decode_ce = totals["decode"] / totals["decode_weights"]
    recovered = totals["recovered"] / totals["flow_weights"]
    baseline = totals["baseline"] / totals["flow_weights"]
    result = {
        "target": model.config.target,
        "flow_mse": flow_mse, "decode_ce": decode_ce,
        # x-space recovery is the only figure comparable across parameterisations.
        "x_mse": recovered, "x_baseline": baseline,
        "score": config.denoise_fraction * recovered + (1 - config.denoise_fraction) * decode_ce,
        "clean_decode_accuracy": totals["correct"] / max(totals["body"], 1),
        "clean_decode_eos_accuracy": totals["correct_eos"] / totals["eos"],
        "flow_time_buckets": [
            {"start": lo, "end": hi, "flow_mse": flow / n if n else None,
             "zero_velocity_mse": zero / n if n else None,
             "x_mse": x_mse / n if n else None, "x_baseline": base / n if n else None,
             "tokens": int(n)}
            for lo, hi, (flow, zero, x_mse, base, n) in
            zip(buckets, buckets[1:], by_bucket.tolist())
        ],
    }
    for part in ("body", "pad"):
        for objective in ("flow", "decode", "recovered", "baseline"):
            result[f"{objective}_{part}"] = totals[f"{objective}_{part}"] / max(totals[part], 1)
    # >0 means the network beats "subtract nothing"; 0 means it learned no direction.
    result["x_gain_body"] = 1 - totals["recovered_body"] / max(totals["baseline_body"], 1e-9)
    return result


def write_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_generator(path, device, weights="raw"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("architecture_version") != VERSION:
        raise ValueError("Checkpoint is not compatible with the unconditional model")
    vocab = CharacterVocabulary(state["tokens"])
    config = ModelConfig(**state["model_config"])
    if config.vocab_size != len(vocab.tokens):
        raise ValueError("Checkpoint vocabulary size does not match the model")
    model = make_model(config)
    key = {"raw": "model", "ema": "ema"}[weights]
    if state.get(key) is None:
        raise ValueError(f"Checkpoint has no {weights} weights")
    model.load_state_dict(state[key], strict=True)
    return model.to(device).eval(), vocab, state["manifest_sha256"]


def log_event(directory, event):
    line = json.dumps(event, ensure_ascii=False, allow_nan=False)
    with (directory / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def train(corpus, directory, model_config, config, ratios, device, *, resume=False, stop_after=None,
          sample_every=500, sample_count=64):
    device = torch.device(device)
    effective_batch = config.micro_batch * config.accumulation
    if model_config.kind == "elf" and effective_batch < 2:
        raise ValueError("ELF requires at least two examples per optimizer step")
    if stop_after is not None and not 0 < stop_after <= config.steps:
        raise ValueError("stop-after must be within the optimizer step budget")
    if sample_every < 0 or sample_count < 1:
        raise ValueError("Sample interval must be nonnegative and sample count positive")
    train_rows = corpus.examples("train")
    val_rows = corpus.examples("validation")
    random.Random(config.seed + 1).shuffle(val_rows)
    val_rows = val_rows[:config.validation_rows]
    mixture = Mixture(train_rows, ratios, config.seed + 2)
    mode_rng = random.Random(config.seed + 3)
    unique = sum(len(ids) - 1 for _, ids in train_rows)
    torch.manual_seed(config.seed)
    model = make_model(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, betas=(.9, .95),
                                  weight_decay=.01)
    ema = copy.deepcopy(model).requires_grad_(False) if config.ema_decay else None
    bf16 = config.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    metadata = {
        "architecture_version": VERSION, "model_config": asdict(model_config),
        "train_config": asdict(config), "ratios": ratios, "device": str(device), "bf16": bf16,
        "manifest_sha256": corpus.manifest_hash, "tokens": corpus.vocab.tokens,
    }
    directory = Path(directory)
    last = directory / "last.pt"
    counts = Counter()
    step, elapsed, best_score = 0, 0., float("inf")
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if any(state.get(key) != value for key, value in metadata.items()):
            raise ValueError("Resume requires the same corpus, device, configuration and architecture")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        if ema is not None:
            ema.load_state_dict(state["ema"], strict=True)
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        mixture.rng.setstate(state["sampler_rng"])
        mode_rng.setstate(state["mode_rng"])
        step, elapsed, best_score = state["step"], state["elapsed"], state["best_score"]
        counts.update(state["exposure_by_pool"])
        if stop_after is not None and stop_after <= step:
            raise ValueError("stop-after must exceed the restored step")
    else:
        directory.mkdir(parents=True)
        write_json(directory / "config.json", {
            **{key: value for key, value in metadata.items() if key != "tokens"},
            "torch": str(torch.__version__), "parameters": sum(p.numel() for p in model.parameters()),
        })

    started = time.monotonic()
    last_saved = step if resume else -1
    def exposure():
        return sum(counts.values()) / unique

    def duration():
        return elapsed + time.monotonic() - started

    def budget_reason():
        if step >= config.steps:
            return "optimizer_step_limit"
        if exposure() >= config.exposure_limit:
            return "token_exposure_limit"
        if duration() >= config.hours * 3600:
            return "wall_time_limit"
        if stop_after is not None and step >= stop_after:
            return "requested_pause"
        return None

    def save(reason=None):
        nonlocal best_score, last_saved
        raw_metrics = validate(model, val_rows, config, device)
        ema_metrics = validate(ema, val_rows, config, device) if ema is not None else None
        score = raw_metrics["score"]
        improved = step > 0 and score < best_score
        if improved:
            best_score = score
        log_event(directory, {"event": "validation", "step": step, "raw": raw_metrics,
                              "ema": ema_metrics, "reason": reason, "exposures": exposure()})
        state = {**metadata, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "ema": ema.state_dict() if ema is not None else None, "step": step,
                 "elapsed": duration(), "best_score": best_score, "exposure_by_pool": dict(counts),
                 "sampler_rng": mixture.rng.getstate(), "mode_rng": mode_rng.getstate(),
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        write_checkpoint(last, state)
        if improved:
            # The best checkpoint is also fully resumable.
            write_checkpoint(directory / "best.pt", state)
        last_saved = step
        model.train()

    if not resume:
        save()
    model.train()
    while (reason := budget_reason()) is None:
        step += 1
        start = time.monotonic()
        sampled = mixture.draw(effective_batch)
        last_stats = train_update(model, optimizer, sampled, config, mode_rng, device, bf16, step)
        if ema is not None:
            with torch.no_grad():
                for average, current in zip(ema.parameters(), model.parameters()):
                    average.lerp_(current, 1 - config.ema_decay)
        counts.update(last_stats["pools"])
        reason = budget_reason()
        if step == 1 or step % config.log_every == 0 or reason:
            log_event(directory, {"event": "train", "step": step, **last_stats,
                                  "exposures": exposure(), "cumulative_pool_tokens": dict(counts),
                                  "body_tokens_per_second": sum(last_stats["pools"].values())
                                  / max(time.monotonic() - start, 1e-9),
                                  "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20
                                  if device.type == "cuda" else 0})
        if step % config.validate_every == 0 or reason:
            save(reason)
        if sample_every and step % sample_every == 0 and reason is None:
            from bsllm.unconditional_generation import generate

            model.eval()
            write_jsonl(directory / f"samples_{step:06d}.jsonl", (
                generate(model, corpus.vocab, config.seed + 20000 + i,
                         temperature=.8 if model_config.kind == "ar" else 0.)
                for i in range(sample_count) if budget_reason() is None
            ))
            model.train()
    if last_saved != step:
        save(reason)
    result = {
        "step": step, "reason": reason, "exposures": exposure(), "elapsed_seconds": duration(),
        "checkpoint": str(last), "pool_body_tokens": dict(counts),
        "observed_ratios": {pool: counts[pool] / max(sum(counts.values()), 1) for pool in POOLS},
        "pool_exposures": {pool: counts[pool] / tokens for pool, tokens in
                           corpus.manifest["splits"]["train"]["pool_body_tokens"].items()},
    }
    write_json(directory / "summary.json", result)
    return result
