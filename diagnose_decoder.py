"""Read-only diagnostic: learned decoder head versus nearest character vector.

Two measurements, neither of which retrains anything:

1. ``oracle``  -- feed known-correct target vectors (clean and perturbed) and
   ask how often the learned decoder recovers the right character, compared
   with a plain nearest-neighbour lookup in the same fixed character table.
2. ``endpoint`` -- integrate the ODE from noise exactly like ``generate`` does,
   then decode the same endpoint vector twice (learned head, nearest
   neighbour) and report agreement, lengths and distance to the table.

The nearest-neighbour arm answers "how much of the decoder is re-learning a
table that already exists"; the endpoint arm answers "does that gap survive
once the velocity field, not the decoder, owns the error".
"""

import argparse
import json
from pathlib import Path

import torch

from bsllm.corpus import EOS, PAD, UNK, Corpus, write_json
from bsllm.unconditional_training import load_generator

SPECIAL_IDS = (PAD, UNK, 2)  # PAD, UNK, BOS


def candidate_ids(model):
    """Character rows plus EOS: the nearest-neighbour arm may also stop text."""
    return torch.cat((
        torch.tensor([EOS], device=model.target_vectors.device),
        torch.arange(4, model.config.vocab_size, device=model.target_vectors.device),
    ))


def nearest(model, z):
    """Return (ids, distance) for the closest character vector per position."""
    table = model.target_vectors[candidate_ids(model)].float()
    flat = z.reshape(-1, z.size(-1)).float()
    distance = torch.cdist(flat, table)
    best = distance.argmin(-1)
    return candidate_ids(model)[best].reshape(z.shape[:-1]), distance.min(-1).values.reshape(z.shape[:-1])


def table_spacing(model):
    """Typical distance between a character vector and its closest neighbour.

    A nearest-neighbour decode only means something if the endpoint vector is
    closer to the table than this spacing.
    """
    table = model.target_vectors[candidate_ids(model)].float()
    distance = torch.cdist(table, table)
    distance.fill_diagonal_(float("inf"))
    return distance.min(-1).values.mean().item()


@torch.inference_mode()
def oracle(model, vocab, corpus, rows, noise_seeds, strengths):
    texts = [row["text"] for row in corpus.rows("validation")][:rows]
    encoded = [vocab.encode(text) for text in texts]
    width = max(map(len, encoded))
    ids = torch.tensor([row + [PAD] * (width - len(row)) for row in encoded],
                       device=model.target_vectors.device)
    clean = model.target_vectors[ids]
    body = ids >= 4
    report = {"texts": len(texts), "body_characters": int(body.sum()),
              "table_spacing": table_spacing(model)}
    for strength in strengths:
        for seed in [None, *noise_seeds]:
            if seed is None:
                x, label = clean, "clean"
            else:
                rng = torch.Generator(device=clean.device).manual_seed(seed)
                noise = torch.randn(clean.shape, generator=rng, device=clean.device)
                x = strength * clean + (1 - strength) * noise
                label = f"{strength:.2f}_seed{seed}"
            logits = model(x, torch.ones(len(ids), device=ids.device), decode=True)
            learned = logits.argmax(-1)
            direct, distance = nearest(model, x)
            report[label] = {
                "decoder_accuracy": ((learned == ids) & body).sum().item() / body.sum().item(),
                "nearest_accuracy": ((direct == ids) & body).sum().item() / body.sum().item(),
                "mean_nearest_distance": distance[body].mean().item(),
            }
    return report


@torch.inference_mode()
def endpoints(model, vocab, seeds, steps):
    device = next(model.parameters()).device
    samples = []
    for seed in seeds:
        rng = torch.Generator(device=device).manual_seed(seed)
        z = torch.randn((1, model.config.max_length, model.config.embedding_dim),
                        device=device, generator=rng)
        dt = 1 / steps
        for i in range(steps):
            z = z + dt * model(z, torch.full((1,), i * dt, device=device))
        learned = model(z, torch.ones(1, device=device), decode=True).argmax(-1)
        direct, distance = nearest(model, z)
        row = {"seed": seed, "endpoint_norm": z.norm(dim=-1).mean().item(),
               "mean_nearest_distance": distance.mean().item()}
        for name, ids in (("decoder", learned), ("nearest", direct)):
            values = ids[0].tolist()
            stop = values.index(EOS) if EOS in values else None
            body = values if stop is None else values[:stop]
            row[name] = {
                "text": vocab.decode_body(body),
                "characters": sum(token >= 4 for token in body),
                "body_tokens": sum(token >= 4 for token in body),
                "invalid_special": sum(token < 4 for token in body),
                "eos": stop is not None,
                "body_ids": body,
            }
        shared = min(len(row["decoder"]["body_ids"]), len(row["nearest"]["body_ids"]))
        row["prefix_agreement"] = (
            sum(a == b for a, b in zip(row["decoder"]["body_ids"][:shared],
                                       row["nearest"]["body_ids"][:shared])) / shared
            if shared else 0.0
        )
        samples.append(row)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", choices=("raw", "ema"), default="raw")
    parser.add_argument("--device")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--rows", type=int, default=32)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, _ = load_generator(args.checkpoint, device, args.weights)
    corpus = Corpus(args.corpus)
    if corpus.vocab.tokens != vocab.tokens:
        raise ValueError("Corpus tokenizer does not match the checkpoint")

    samples = endpoints(model, vocab, [20042 + i for i in range(args.seeds)], args.steps)
    summary = {}
    for name in ("decoder", "nearest"):
        summary[f"mean_characters_{name}"] = (
            sum(row[name]["characters"] for row in samples) / len(samples))
        summary[f"invalid_special_rate_{name}"] = (
            sum(row[name]["invalid_special"] > 0 for row in samples) / len(samples))
        summary[f"eos_rate_{name}"] = sum(row[name]["eos"] for row in samples) / len(samples)
    summary["mean_prefix_agreement"] = (
        sum(row["prefix_agreement"] for row in samples) / len(samples))
    summary["mean_endpoint_norm"] = sum(row["endpoint_norm"] for row in samples) / len(samples)
    summary["mean_nearest_distance"] = (
        sum(row["mean_nearest_distance"] for row in samples) / len(samples))
    summary["table_spacing"] = table_spacing(model)

    report = {
        "checkpoint": str(args.checkpoint), "weights": args.weights, "steps": args.steps,
        "oracle": oracle(model, vocab, corpus, args.rows, [11, 12, 13, 14], (.7, .5, .3)),
        "endpoint_summary": summary, "endpoint_samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "endpoint_samples"},
                     ensure_ascii=False, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
