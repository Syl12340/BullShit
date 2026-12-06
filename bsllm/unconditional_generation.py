"""Generate unfiltered samples and export automatic and human evaluations."""

from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import random
import time

import torch

from bsllm.corpus import (BOS, EOS, PAD, UNK, grams, invalid_text, normalize, quantile,
                          similarity, write_json)
from bsllm.generation_gate import Reference as GateReference
from bsllm.generation_gate import evaluate as gate_evaluate
from bsllm.metrics import distinct_n, repeated_ngram_rate
from bsllm.unconditional_training import as_velocity, recover_endpoint


def choose_token(logits, rng, *, temperature, top_p, forbidden):
    logits = logits.float().clone()
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite generation logits")
    logits[..., list(forbidden)] = -torch.inf
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = (logits - logits.amax(dim=-1, keepdim=True)) / temperature
    sorted_logits, indices = logits.sort(dim=-1, descending=True)
    probs = sorted_logits.softmax(dim=-1)
    remove = probs.cumsum(dim=-1) - probs >= top_p
    probs = probs.masked_fill(remove, 0)
    if not torch.isfinite(probs).all() or (probs.sum(dim=-1) <= 0).any():
        raise ValueError("Cannot sample from invalid token probabilities")
    flat = probs.reshape(-1, probs.size(-1))
    choice = torch.multinomial(flat, 1, generator=rng).reshape(*probs.shape[:-1], 1)
    return indices.gather(dim=-1, index=choice).squeeze(-1)


@torch.inference_mode()
def generate(model, vocab, seed, *, steps=32, sampler="euler", temperature=0., top_p=.9):
    if steps < 1 or sampler not in {"euler", "midpoint"}:
        raise ValueError("Use a positive step count and euler or midpoint sampling")
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Use temperature >= 0 and top-p in (0, 1]")
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    start = time.perf_counter()
    if model.config.kind == "elf":
        z = torch.randn((1, model.config.max_length, model.config.embedding_dim),
                        device=device, generator=rng)
        previous = None
        dt = 1 / steps
        for i in range(steps):
            t = torch.full((1,), i * dt, device=device)
            prediction = model(z, t, previous=previous)
            if model.config.self_condition:
                previous = recover_endpoint(model.config.target, z,
                                            (1 - t)[:, None, None], prediction)
            v = as_velocity(model.config.target, z, (1 - t)[:, None, None], prediction)
            if sampler == "midpoint":
                probe = z + .5 * dt * v
                later = t + .5 * dt
                v = as_velocity(model.config.target, probe, (1 - later)[:, None, None],
                                model(probe, later, previous=previous))
            z = z + dt * v
        logits = model(z, torch.ones(1, device=device), decode=True)
        ids = choose_token(logits, rng, temperature=temperature, top_p=top_p,
                           forbidden=(UNK, BOS))[0].tolist()
        nfe = steps * (2 if sampler == "midpoint" else 1) + 1
    else:
        prefix = torch.tensor([[BOS]], device=device)
        ids = []
        for _ in range(model.config.max_length):
            logits = model(prefix)[:, -1, :]
            token = choose_token(logits, rng, temperature=temperature, top_p=top_p,
                                 forbidden=(PAD, UNK, BOS))
            ids.append(token.item())
            if ids[-1] == EOS:
                break
            prefix = torch.cat((prefix, token[:, None]), dim=1)
        nfe = len(ids)

    eos_index = ids.index(EOS) if EOS in ids else None
    body = ids if eos_index is None else ids[:eos_index]
    # ``text`` renders specials as "[PAD]"/"[UNK]" so a reviewer can see where
    # they landed. Statistics must not use it: one illegal token costs five
    # visible characters and inflates every length-derived metric.
    body_text = normalize(vocab.decode_body([token for token in body if token >= 4]))
    return {"seed": seed, "text": vocab.decode_body(body), "body_text": body_text,
            "raw_ids": ids, "body_ids": body, "eos_index": eos_index,
            "body_characters": len(body_text),
            "invalid_special": any(token < 4 for token in body),
            "nfe": nfe, "latency_seconds": time.perf_counter() - start}


class TrainingMatches:
    def __init__(self, rows):
        self.exact = {normalize(row["text"]) for row in rows}
        self.rows = rows
        self.postings = defaultdict(list)
        self.gram_sets = []
        for i, row in enumerate(rows):
            keys = grams(row["text"])
            self.gram_sets.append(keys)
            for key in keys:
                self.postings[key].append(i)

    def nearest(self, text):
        keys = grams(text)
        hits = Counter(i for key in keys for i in self.postings[key])
        if not hits:
            return None, 0.
        nearest = max(hits, key=lambda i: (hits[i] / (len(keys) + len(self.gram_sets[i]) - hits[i]), -i))
        return self.rows[nearest], similarity(keys, self.gram_sets[nearest])


def summarize(samples):
    count = len(samples)
    lengths = sorted(sample["body_characters"] for sample in samples)
    long_samples = [sample for sample in samples if sample["body_characters"] > 20]
    total_seconds = sum(sample["latency_seconds"] for sample in samples)
    exact = sum(sample["training_exact_match"] for sample in samples)
    return {
        "samples": count,
        "invalid_character_rate": sum(sample["invalid_characters"] for sample in samples) / count,
        "invalid_special_rate": sum(sample["invalid_special"] for sample in samples) / count,
        "empty_rate": sum(not sample["body_text"] for sample in samples) / count,
        "no_eos_rate": sum(sample["eos_index"] is None for sample in samples) / count,
        "duplicate_rate": 1 - len({sample["body_text"] for sample in samples}) / count,
        "exact_training_match_rate": exact / count,
        "long_samples": len(long_samples),
        "long_exact_match_rate": sum(s["training_exact_match"] for s in long_samples)
        / len(long_samples) if long_samples else None,
        "long_near_match_rate": sum(s["training_similarity"] >= .85 for s in long_samples)
        / len(long_samples) if long_samples else None,
        "mean_distinct_2": sum(sample["distinct_2"] for sample in samples) / count,
        "mean_repeated_4gram": sum(sample["repeated_4gram"] for sample in samples) / count,
        "length_percentiles": {str(q): quantile(lengths, q) for q in (.1, .5, .9)},
        "mean_nfe": sum(sample["nfe"] for sample in samples) / count,
        "mean_latency_seconds": total_seconds / count,
        "characters_per_second": sum(lengths) / max(total_seconds, 1e-9),
    }


def evaluate(model, vocab, corpus, output, *, count, seed, sampling, checkpoint, weights,
             blind_key=42, reference_split="validation"):
    if count < 1:
        raise ValueError("Evaluation needs at least one sample")
    output = Path(output)
    if output.exists():
        raise ValueError(f"Evaluation output already exists: {output}")
    index = TrainingMatches(corpus.rows("train"))
    samples = []
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(count):
        sample = generate(model, vocab, seed + i, **sampling)
        body = sample["body_text"]
        neighbor, match = index.nearest(body) if len(body) > 20 else (None, 0.)
        sample.update({
            "invalid_characters": invalid_text(body),
            "training_exact_match": body in index.exact, "training_similarity": match,
            "training_neighbor": neighbor["text"] if neighbor else None,
            "distinct_2": distinct_n(body), "repeated_4gram": repeated_ngram_rate(body),
        })
        samples.append(sample)
    # Sort rather than preserve generation order so the score sheet is ready
    # for review. Checkpoint mappings are stored separately in report.json.
    order = list(range(count))
    random.Random(blind_key).shuffle(order)
    output.mkdir(parents=True)
    metrics = summarize(samples)
    metrics["peak_cuda_mib"] = (torch.cuda.max_memory_allocated(device) / 2**20
                                if device.type == "cuda" else 0)
    reference_rows = corpus.rows(reference_split)
    target_rows = [row for row in reference_rows if row.get("pool") == "target"] or reference_rows
    reference_lengths = [len(row["text"]) for row in target_rows]
    # Replay the same samples through the format/collapse gate so a report can
    # never be read as "good" without stating whether the output is even text.
    gate = gate_evaluate(samples, vocab.tokens, GateReference.from_rows(target_rows),
                         max_length=model.config.max_length)["gate"]
    with (output / "blind_review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "text", "fluency", "completeness", "reversal", "humor", "notes"])
        for row, i in enumerate(order, start=1):
            body = samples[i]["text"]
            if body.lstrip().startswith(("=", "+", "-", "@")):
                body = "'" + body
            writer.writerow([f"S{row:04d}", body, "", "", "", "", ""])
    write_json(output / "report.json", {
        "checkpoint": str(checkpoint), "weights": weights, "manifest_sha256": corpus.manifest_hash,
        "sampling": sampling, "metrics": metrics, "gate": gate, "samples": samples,
        "reference_split": reference_split,
        "target_reference_length_percentiles": {
            str(p): quantile(reference_lengths, p) for p in (.1, .5, .9)
        } if reference_lengths else None,
        "blind_review_seed_map": {f"S{row:04d}": samples[i]["seed"]
                                  for row, i in enumerate(order, start=1)},
    })
    return metrics
