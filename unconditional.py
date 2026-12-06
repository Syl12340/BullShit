"""Prepare, train, generate and evaluate unconditionally from the command line."""

import argparse
import json
import math
from pathlib import Path

from bsllm.corpus import POOLS, Corpus, prepare


def sampling_args(parser):
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--weights", choices=("raw", "ema"), default="raw")
    parser.add_argument("--seed", type=int, default=20042)
    parser.add_argument("--steps", type=int, default=32, help="ELF ODE steps")
    parser.add_argument("--sampler", choices=("euler", "midpoint"), default="euler")
    parser.add_argument("--temperature", type=float, default=0, help="Zero selects argmax")
    parser.add_argument("--top-p", type=float, default=.9)
    parser.add_argument("--count", type=int, default=1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare", help="Build a frozen character corpus")
    for pool in POOLS:
        data.add_argument(f"--{pool}", type=Path, action="append", default=[])
    data.add_argument("--output", type=Path, required=True)
    data.add_argument("--seed", type=int, default=42)
    data.add_argument("--max-length", type=int, default=128)
    data.add_argument("--similarity", type=float, default=.85)

    train = commands.add_parser("train", help="Train ELF or the AR baseline")
    train.add_argument("--model", required=True, choices=("elf", "ar"))
    train.add_argument("--corpus", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--ratios", nargs=3, type=float, metavar=("TARGET", "GENERAL", "ADJACENT"),
                       default=(.7, .2, .1))
    train.add_argument("--device")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--stop-after", type=int, help="Pause at this absolute optimizer step")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--micro-batch", type=int, default=8)
    train.add_argument("--accumulation", type=int, default=8)
    train.add_argument("--lr", type=float)
    train.add_argument("--steps", type=int, default=2000)
    train.add_argument("--exposures", type=float, default=20)
    train.add_argument("--hours", type=float, default=4)
    train.add_argument("--validate-every", type=int, default=200)
    train.add_argument("--validation-rows", type=int, default=128)
    train.add_argument("--log-every", type=int, default=20)
    train.add_argument("--sample-every", type=int, default=500, help="Use zero to disable")
    train.add_argument("--sample-count", type=int, default=64)
    train.add_argument("--denoise-fraction", type=float, default=.8)
    train.add_argument("--pad-weight", type=float, default=.1,
                       help="Set both pad weights at once")
    train.add_argument("--flow-pad-weight", type=float,
                       help="PAD weight for the flow-matching objective")
    train.add_argument("--decode-pad-weight", type=float,
                       help="PAD weight for the character cross-entropy objective")
    train.add_argument("--ema-decay", type=float, default=0)
    train.add_argument("--fp32", action="store_true")
    train.add_argument("--width", type=int, default=384)
    train.add_argument("--layers", type=int, default=4)
    train.add_argument("--heads", type=int, default=6)
    train.add_argument("--embedding-dim", type=int, default=256)
    train.add_argument("--dropout", type=float, default=.1)
    train.add_argument("--self-condition", action="store_true")
    train.add_argument("--target", choices=("velocity", "x"), default="velocity",
                       help="Regression target: dz/dt or the clean endpoint")

    sampling_args(commands.add_parser("generate", help="Generate samples as JSON lines"))
    evaluate = commands.add_parser("evaluate", help="Export evaluation and blind review sheet")
    sampling_args(evaluate)
    evaluate.set_defaults(count=200)
    evaluate.add_argument("--corpus", required=True, type=Path)
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--reference-split", choices=("validation", "test"), default="validation")
    gate = commands.add_parser("gate", help="Replay samples through the format/collapse gate")
    gate.add_argument("--input", type=Path, action="append", required=True,
                      help="Generation JSONL or report.json; repeatable")
    gate.add_argument("--corpus", required=True, type=Path)
    gate.add_argument("--split", choices=("validation", "test"), default="validation")
    gate.add_argument("--output", type=Path)
    return parser.parse_args()


def read_records(path):
    """Accept both ``generate`` JSONL and ``evaluate`` report.json."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    return payload["samples"] if isinstance(payload, dict) else payload


def run_gate(args):
    from bsllm.generation_gate import Reference, evaluate as gate_evaluate

    corpus = Corpus(args.corpus)
    rows = corpus.rows(args.split)
    reference = Reference.from_rows([row for row in rows if row.get("pool") == "target"] or rows)
    results = {}
    for path in args.input:
        report = gate_evaluate(read_records(path), corpus.vocab.tokens, reference,
                               max_length=corpus.max_length)
        results[f"{path.parent.name}/{path.name}"] = report
        verdict, stats = report["gate"], report["stats"]
        print(f'\n{path.parent.name}/{path.name}: {verdict["verdict"].upper()}'
              f' ({verdict["failure_kind"] or "no automatic failure"})')
        print(f'  eos_missing={stats["eos_missing_rate"]:.2f}  '
              f'invalid_special={stats["invalid_special_rate"]:.2f}  empty={stats["empty_rate"]:.2f}')
        print(f'  characters p10/p50/p90 = {stats["characters"]["0.1"]:.0f}/'
              f'{stats["characters"]["0.5"]:.1f}/{stats["characters"]["0.9"]:.0f}')
        print(f'  punctuation p10/p50/p90 = {stats["punctuation_share"]["0.1"]:.3f}/'
              f'{stats["punctuation_share"]["0.5"]:.3f}/{stats["punctuation_share"]["0.9"]:.3f}'
              f'   repeated_4gram={stats["repeated_4gram_median"]:.3f}'
              f'   distinct_2={stats["distinct_2_median"]:.3f}')
        if verdict["format_failures"] or verdict["collapse_signals"]:
            print("  signals:", ", ".join(verdict["format_failures"] + verdict["collapse_signals"]))
        if verdict.get("reference_warning"):
            print("  warning:", verdict["reference_warning"])
    print(f'\nreference ({args.split}): {json.dumps(reference.as_dict(), ensure_ascii=False)}')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"reference": reference.as_dict(), "reports": results}
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    return None


def main():
    args = parse_args()
    if args.command == "prepare":
        sources = {pool: getattr(args, pool) for pool in POOLS}
        return prepare(sources, args.output, args.max_length, args.seed, args.similarity)

    if args.command == "gate":
        run_gate(args)
        return None

    import torch

    from bsllm.unconditional_training import load_generator

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "train":
        from bsllm.models.unconditional import ModelConfig
        from bsllm.unconditional_training import TrainConfig, train

        if (any(not math.isfinite(ratio) or ratio < 0 for ratio in args.ratios)
                or sum(args.ratios) <= 0 or not math.isfinite(sum(args.ratios))):
            raise ValueError("Provide three finite nonnegative ratios with positive sum")
        total = sum(args.ratios)
        ratios = {pool: value / total for pool, value in zip(POOLS, args.ratios)}
        corpus = Corpus(args.corpus)
        model = ModelConfig(
            kind=args.model, vocab_size=len(corpus.vocab.tokens), max_length=corpus.max_length,
            width=args.width, layers=args.layers, heads=args.heads, embedding_dim=args.embedding_dim,
            dropout=args.dropout, self_condition=args.self_condition, embedding_seed=args.seed,
            target=args.target,
        )
        lr = args.lr if args.lr is not None else (.0001 if args.model == "elf" else .0003)
        config = TrainConfig(
            seed=args.seed, micro_batch=args.micro_batch, accumulation=args.accumulation,
            lr=lr, steps=args.steps, exposure_limit=args.exposures, hours=args.hours,
            validate_every=args.validate_every, validation_rows=args.validation_rows,
            log_every=args.log_every, denoise_fraction=args.denoise_fraction,
            flow_pad_weight=args.flow_pad_weight if args.flow_pad_weight is not None
            else args.pad_weight,
            decode_pad_weight=args.decode_pad_weight if args.decode_pad_weight is not None
            else args.pad_weight,
            ema_decay=args.ema_decay, bf16=not args.fp32,
        )
        return train(corpus, args.output, model, config, ratios, device,
                     resume=args.resume, stop_after=args.stop_after,
                     sample_every=args.sample_every, sample_count=args.sample_count)

    from bsllm.unconditional_generation import evaluate, generate

    if args.count < 1:
        raise ValueError("Count must be positive")
    model, vocab, manifest_hash = load_generator(args.checkpoint, device, args.weights)
    sampling = {"steps": args.steps, "sampler": args.sampler,
                "temperature": args.temperature, "top_p": args.top_p}
    if args.command == "generate":
        for i in range(args.count):
            result = generate(model, vocab, args.seed + i, **sampling)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return None
    corpus = Corpus(args.corpus)
    if corpus.manifest_hash != manifest_hash or corpus.vocab.tokens != vocab.tokens:
        raise ValueError("The evaluation corpus and tokenizer must match the checkpoint")
    return evaluate(model, vocab, corpus, args.output, count=args.count, seed=args.seed,
                    sampling=sampling, checkpoint=args.checkpoint, weights=args.weights,
                    reference_split=args.reference_split)


if __name__ == "__main__":
    try:
        result = main()
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
