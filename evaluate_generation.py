import json
import re
import os
import argparse
from pathlib import Path
from tqdm import tqdm

from bsllm.models.elf import BSELLFConfig, BSELLFModel
from bsllm.metrics import (
    length_bucket_match,
    topic_coverage,
    topic_hit_legacy,
    topic_hit_strict,
)
from tokenizers import Tokenizer
import torch

from generate_elf import load_model, sample, STYLE_PRESETS

TEST_PROMPTS = [
    # 弱智吧
    {"topic": "外星人与微波炉", "style": "弱智吧式荒诞推理", "intensity": 0.9, "length": "long", "source": "generated_by_llm"},
    {"topic": "太阳黑子", "style": "弱智吧式荒诞推理", "intensity": 0.8, "length": "medium", "source": "generated_by_llm"},
    {"topic": "企鹅的羽毛", "style": "弱智吧式荒诞推理", "intensity": 0.95, "length": "long", "source": "absurd"},
    {"topic": "数学定律", "style": "弱智吧式荒诞推理", "intensity": 0.85, "length": "medium", "source": "generated_by_llm"},
    
    # 商业黑话
    {"topic": "私域流量", "style": "商业黑话", "intensity": 0.85, "length": "medium", "source": "generated_by_llm"},
    {"topic": "下半场红海", "style": "商业黑话", "intensity": 0.9, "length": "long", "source": "generated_by_llm"},
    {"topic": "生态矩阵", "style": "商业黑话", "intensity": 0.8, "length": "medium", "source": "generated_by_llm"},
    {"topic": "降本增效", "style": "商业黑话", "intensity": 0.95, "length": "long", "source": "generated_by_llm"},
    
    # 小红书
    {"topic": "拒绝内耗", "style": "小红书方法论式废话", "intensity": 0.9, "length": "medium", "source": "generated_by_llm"},
    {"topic": "早起打卡", "style": "小红书方法论式废话", "intensity": 0.8, "length": "short", "source": "generated_by_llm"},
    {"topic": "松弛感", "style": "小红书方法论式废话", "intensity": 0.85, "length": "medium", "source": "generated_by_llm"},
    {"topic": "断舍离", "style": "小红书方法论式废话", "intensity": 0.95, "length": "medium", "source": "generated_by_llm"},
    
    # 知乎
    {"topic": "努力与选择", "style": "知乎长答式伪逻辑", "intensity": 0.85, "length": "long", "source": "generated_by_llm"},
    {"topic": "时间管理", "style": "知乎长答式伪逻辑", "intensity": 0.9, "length": "long", "source": "generated_by_llm"},
    {"topic": "认知偏差", "style": "知乎长答式伪逻辑", "intensity": 0.8, "length": "medium", "source": "generated_by_llm"},
    
    # 微博
    {"topic": "不想上班", "style": "微博热评式短梗", "intensity": 0.9, "length": "short", "source": "real"},
    {"topic": "拖延症", "style": "微博热评式短梗", "intensity": 0.85, "length": "short", "source": "real"},
    {"topic": "单身狗", "style": "微博热评式短梗", "intensity": 0.8, "length": "short", "source": "real"},
    
    # 说明文
    {"topic": "批判性思维", "style": "清晰说明文", "intensity": 0.3, "length": "medium", "source": "logic"},
    {"topic": "优先级排序", "style": "清晰说明文", "intensity": 0.4, "length": "long", "source": "logic"},
]

def check_length_match(text: str, expected_len: str) -> bool:
    """v2.2: 与 build_dataset.get_length_bucket 共用同一份档位定义（<60 / ≤120 / >120）。"""
    return length_bucket_match(len(text), expected_len)

def check_style_hit(text: str, style: str) -> bool:
    style_kws = {
        "商业黑话": ["闭环", "赋能", "抓手", "沉淀", "逻辑", "网络", "颗粒度"],
        "弱智吧式荒诞推理": ["因为", "所以", "个人认为", "影响", "导致", "混凝土", "挖掘机"],
        "知乎长答式伪逻辑": ["底层逻辑", "本质", "认知", "系统", "框架", "路径"],
        "小红书方法论式废话": ["普通人", "情绪", "松弛感", "集美", "价值", "收藏"],
    }
    if style in style_kws:
        return any(kw in text for kw in style_kws[style])
    return True # default to True for unspecified

def check_topic_hit(text: str, topic: str) -> bool:
    chars = [c for c in topic if c.strip()]
    hit = sum(1 for c in chars if c in text)
    return hit >= len(chars) // 2

def evaluate(checkpoint_path=None, tokenizer_path=None, output_prefix="generation_report", condition_copy_logit_bias=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if checkpoint_path is None:
        checkpoint_path = Path("checkpoints/bs-elf-toy/model.pt")
    if tokenizer_path is None:
        tokenizer_path = Path("artifacts/tokenizer/tokenizer.json")
    checkpoint_path = Path(checkpoint_path)
    tokenizer_path = Path(tokenizer_path)
    
    if not checkpoint_path.exists():
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        return
        
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model, config = load_model(checkpoint_path, device)
    if condition_copy_logit_bias is not None:
        config.condition_copy_logit_bias = condition_copy_logit_bias
    # v2.2: 长度档位按模型实际生成预算判定，避免 "long" 档位不可达
    target_length = int(getattr(config, "target_length", 128))

    results = []
    
    for prompt in tqdm(TEST_PROMPTS, desc="Generating evaluation samples"):
        preset = STYLE_PRESETS.get(prompt["style"], STYLE_PRESETS["default"])
        text, bsi = sample(
            model=model,
            config=config,
            tokenizer=tokenizer,
            topic=prompt["topic"],
            style=prompt["style"],
            intensity=prompt["intensity"],
            length=prompt["length"],
            source=prompt["source"],
            steps=16,
            device=device,
            temperature=preset["temperature"],
            top_k=preset["top_k"],
            top_p=preset["top_p"],
            repetition_penalty=preset["repetition_penalty"],
            max_chars=preset["max_chars"]
        )
        
        res = {
            "prompt": prompt,
            "generated_text": text,
            "bsi": bsi,
            "topic_hit": check_topic_hit(text, prompt["topic"]),
            "style_hit": check_style_hit(text, prompt["style"]),
            "length_match": check_length_match(text, prompt["length"]),
            # v2.2 新增：主题覆盖不再是"命中一半字符"就算过
            "topic_coverage": round(topic_coverage(text, prompt["topic"]), 4),
            "topic_hit_strict": topic_hit_strict(text, prompt["topic"]),
            "has_digit_fragment": bool(re.search(r'(?<!\d)(42|78|92)(?!\d|号|°|#|%)', text)),
            "has_risky": any(w in text for w in ["自杀", "尸体", "强奸", "杀人", "死者", "毒蘑菇", "灭口"]),
            "has_repeat_phrase": any(p in text for p in ["真正重要的并不是", "我个人认为", "数据资产和场景触点", "所以问题并不在这里"]),
            # v2.2 新增：区分"风格到位"与"词袋塌缩"
            "degenerate": (bsi.get("degeneracy", 0.0) >= 0.5) if isinstance(bsi, dict) else False,
        }
        results.append(res)
        
    # Calculate aggregate metrics
    N = len(results)

    def _mean_of(key: str) -> float:
        total = 0.0
        for r in results:
            val = r["bsi"]
            total += val.get(key, 0.0) if isinstance(val, dict) else 0.0
        return total / N

    metrics = {
        # --- 历史指标：口径保持不变，可与 outputs/ 下旧报告直接对比 ---
        "topic_hit_rate": sum(1 for r in results if r["topic_hit"]) / N,
        "style_keyword_hit_rate": sum(1 for r in results if r["style_hit"]) / N,
        "digit_fragment_rate": sum(1 for r in results if r["has_digit_fragment"]) / N,
        "repeat_phrase_rate": sum(1 for r in results if r["has_repeat_phrase"]) / N,
        "length_bucket_match": sum(1 for r in results if r["length_match"]) / N,
        "risky_keyword_rate": sum(1 for r in results if r["has_risky"]) / N,
        "bsi_mean": _mean_of("bsi"),
        # --- v2.2 修订指标：建议后续以这一组为准 ---
        "topic_hit_strict_rate": sum(1 for r in results if r["topic_hit_strict"]) / N,
        "topic_coverage_mean": sum(r["topic_coverage"] for r in results) / N,
        "degenerate_rate": sum(1 for r in results if r["degenerate"]) / N,
        "distinct2_mean": _mean_of("distinct_2"),
        "degeneracy_mean": _mean_of("degeneracy"),
        "bsi_v2_mean": _mean_of("bsi_v2"),
    }
    
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    
    json_out = out_dir / f"{output_prefix}.json"
    md_out   = out_dir / f"{output_prefix}.md"

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": str(checkpoint_path), "metrics": metrics, "samples": results}, f, ensure_ascii=False, indent=2)
        
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("# Generation Evaluation Report\n\n")
        f.write(f"**Checkpoint**: `{checkpoint_path}`\n\n")
        f.write(f"**Target Length Budget**: {target_length} latent tokens "
                f"(length buckets follow the dataset definition: "
                f"short < 60 / medium ≤ 120 / long > 120 chars)\n\n")
        f.write("## Aggregate Metrics\n")
        for k, v in metrics.items():
            f.write(f"- **{k}**: {v:.4f}\n")

        f.write("\n> v2.2 指标说明：`bsi_mean` / `topic_hit_rate` / `length_bucket_match` "
                "沿用旧口径以对齐历史报告；`bsi_v2_mean` 剔除了 intensity 泄漏并对退化施加惩罚，"
                "`topic_hit_strict_rate` 要求主题字符覆盖 ≥80%，"
                "`degenerate_rate` 为词袋塌缩样本占比。新实验建议以 v2.2 组为准。\n")

        f.write("\n## Sample Generations\n")
        for i, r in enumerate(results):
            p = r["prompt"]
            f.write(f"### Sample {i+1}: {p['style']} - {p['topic']}\n")
            f.write(f"- **Condition**: `[TOPIC] {p['topic']} [STYLE] {p['style']} [INTENSITY] {p['intensity']} [LEN] {p['length']} [SOURCE] {p['source']}`\n")
            f.write(f"- **Generated**: {r['generated_text']}\n")
            bsi_v2 = r["bsi"].get("bsi_v2", 0.0) if isinstance(r["bsi"], dict) else 0.0
            f.write(f"- **Checks**: Topic Hit: {r['topic_hit']}, Style Hit: {r['style_hit']}, "
                    f"Length Match: {r['length_match']}, "
                    f"Topic Cov: {r['topic_coverage']:.2f}, "
                    f"Strict Hit: {r['topic_hit_strict']}, "
                    f"BSI_v2: {bsi_v2:.3f}, Degenerate: {r['degenerate']}\n\n")

    print(f"Evaluation complete. Reports saved to {md_out}")
    print("Metrics:", json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate BS-ELF generation quality.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--output-prefix", type=str, default="generation_report")
    parser.add_argument("--condition-copy-logit-bias", type=float, default=None)
    args = parser.parse_args()
    evaluate(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        output_prefix=args.output_prefix,
        condition_copy_logit_bias=args.condition_copy_logit_bias,
    )
