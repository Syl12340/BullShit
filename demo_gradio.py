from __future__ import annotations

import argparse
from pathlib import Path


def make_demo(args):
    import gradio as gr
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.checkpoint:
        from bsllm.unconditional_generation import generate
        from bsllm.unconditional_training import load_generator

        model, vocab, _ = load_generator(args.checkpoint, device, args.weights)

        def generate_unconditional(seed, temperature, steps):
            result = generate(model, vocab, int(seed), temperature=temperature, steps=int(steps))
            return result["text"], {key: value for key, value in result.items() if key != "text"}

        with gr.Blocks(title="BS 无条件中文生成") as demo:
            gr.Markdown("# BS 无条件中文生成")
            seed = gr.Number(value=20042, precision=0, label="随机种子")
            temperature = gr.Slider(0, 1.5, value=.8 if model.config.kind == "ar" else 0,
                                    step=.05, label="温度（0 为 argmax）")
            steps = gr.Slider(1, 64, value=32, step=1, label="ELF 采样步数",
                              visible=model.config.kind == "elf")
            button = gr.Button("生成")
            output = gr.Textbox(label="生成文本", lines=5)
            stats = gr.JSON(label="采样记录")
            button.click(generate_unconditional, [seed, temperature, steps], [output, stats])
        return demo

    from tokenizers import Tokenizer
    from generate_elf import load_model, sample

    tokenizer = Tokenizer.from_file(str(args.legacy_tokenizer))
    model, config = load_model(args.legacy_checkpoint, device)

    def generate_legacy(topic, style, intensity, length, source, steps, temperature, top_k, top_p):
        return sample(model=model, config=config, tokenizer=tokenizer, topic=topic, style=style,
                      intensity=intensity, length=length, source=source, steps=int(steps),
                      device=device, temperature=temperature, top_k=int(top_k), top_p=top_p)

    with gr.Blocks(title="BS-ELF Toy Demo") as demo:
        gr.Markdown("# BS-ELF Toy Demo")
        with gr.Row():
            topic = gr.Textbox(label="Topic", value="雨后的窗边")
            style = gr.Textbox(label="Style", value="轻柔散文")
        with gr.Row():
            length = gr.Dropdown(["short", "medium", "long"], value="medium", label="Length")
            source = gr.Textbox(label="Source", value="absurd")
        intensity = gr.Slider(.2, 1., value=.7, step=.05, label="Intensity")
        steps = gr.Slider(4, 64, value=16, step=1, label="ODE steps")
        with gr.Row():
            temperature = gr.Slider(.2, 1.5, value=.9, step=.05, label="Temperature")
            top_k = gr.Slider(1, 100, value=40, step=1, label="Top-k")
            top_p = gr.Slider(.5, 1., value=.92, step=.01, label="Top-p")
        button = gr.Button("Generate")
        output = gr.Textbox(label="Generated Text", lines=8)
        metrics = gr.JSON(label="BSI Metrics")
        button.click(generate_legacy, [topic, style, intensity, length, source, steps,
                                      temperature, top_k, top_p], [output, metrics])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BS text generation demo")
    parser.add_argument("--checkpoint", type=Path, help="Unconditional ELF or AR checkpoint")
    parser.add_argument("--device")
    parser.add_argument("--weights", choices=("raw", "ema"), default="raw")
    parser.add_argument("--legacy-checkpoint", type=Path, default=Path("checkpoints/bs-elf-toy/model.pt"))
    parser.add_argument("--legacy-tokenizer", type=Path, default=Path("artifacts/tokenizer/tokenizer.json"))
    make_demo(parser.parse_args()).launch()
