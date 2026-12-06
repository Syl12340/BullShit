from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from bsllm.data import write_jsonl


EXCLUDED_RAW_FILES = {
    "low_info_zh.jsonl",
    "py313_smoke.jsonl",
    "smoke.jsonl",
    "text_generation_technique.md",
}

RISKY_KEYWORDS = ["自杀", "尸体", "强奸", "杀人", "死者", "毒蘑菇", "灭口", "精神病", "炸弹", "绑匪", "人质", "空难"]

TEMPLATES = [
    "真正重要的并不是单点能力",
    "数据资产和场景触点",
    "所以问题并不在这里",
    "我个人认为",
]

ABSURD_TOPICS = [
    "意大利面拌42号混凝土",
    "挖掘机扭矩与高能蛋白",
    "红灯和绿灯的等待关系",
    "生鱼片为什么是死鱼片",
    "潼关肉夹馍的时空叠层",
    "望远镜观察细胞结构",
    "炸鸡块和92号汽油",
    "光学透镜探测苏格拉底",
    "商业闭环的底层逻辑",
    "复杂系统的价值流动",
    "小红书式生活方法论",
    "微博热评式顿悟",
]

ABSURD_STYLES = [
    "弱智吧式荒诞推理",
    "平台黑话式一本正经",
    "知乎长答式伪逻辑",
    "微博热评式短梗",
    "小红书方法论式废话",
    "抽象科普式胡说八道",
]

LOGIC_TOPICS = [
    "学习计划",
    "产品迭代",
    "社区治理",
    "个人表达",
    "信息筛选",
    "长期主义",
    "团队协作",
    "写作训练",
    "模型评估",
    "用户反馈",
]

LOGIC_STYLES = [
    "清晰说明文",
    "克制议论文",
    "结构化分析",
    "简明复盘",
]

NOUNS = [
    "意大利面",
    "混凝土",
    "螺丝钉",
    "挖掘机",
    "高能蛋白",
    "望远镜",
    "细胞结构",
    "炸鸡块",
    "汽油",
    "肉夹馍",
    "商业模式",
    "价值网络",
    "底层逻辑",
    "流量入口",
    "用户心智",
    "情绪价值",
]

VERBS = [
    "影响",
    "重构",
    "折叠",
    "反向证明",
    "持续侵蚀",
    "完成闭环",
    "形成抓手",
    "释放势能",
    "打穿链路",
    "沉淀资产",
]

CONNECTORS = [
    "换句话说",
    "从另一个角度看",
    "这就意味着",
    "真正关键的是",
    "如果继续往下推",
    "所以问题并不在这里",
]


def clean_numeric_fragments(text: str) -> str:
    text = re.sub(r'(?<!\d)(42|78|92)(?!\d|号|°|#|%)', '', text)
    return text

def normalize_text(text: str) -> str:
    text = text.replace("\u200c", "").replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"@\S+", "", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，、]{3,}", "，，", text)
    text = re.sub(r"[。！？；：]{3,}", "。。", text)
    text = clean_numeric_fragments(text)
    return text.strip(" \t\r\n-_*`'\"“”‘’")


def dedupe_key(text: str) -> str:
    return re.sub(r"[，。！？；：、,.!?;:\s\"'“”‘’]+", "", text).lower()


def clean_markdown_line(line: str) -> str:
    line = line.strip()
    line = re.sub(r"^\s*[-*+]\s*", "", line)
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def text_is_risky(text: str) -> bool:
    return any(keyword in text for keyword in RISKY_KEYWORDS)


def guess_style(text: str, fallback: str = "弱智吧式荒诞推理") -> str:
    if any(word in text for word in ["闭环", "抓手", "沉淀", "赋能", "价值网络", "用户心智", "ROI", "商业"]):
        return "商业黑话"
    if any(word in text for word in ["底层逻辑", "本质", "系统性", "认知框架", "路径依赖", "真正的问题"]):
        return "知乎长答式伪逻辑"
    if any(word in text for word in ["普通人", "建议收藏", "松弛感", "情绪价值", "真的会谢", "答应我"]):
        return "小红书方法论式废话"
    if any(word in text for word in ["事实", "推测", "判断", "优先", "习惯", "时间管理", "区别", "明确目标"]):
        return "清晰说明文"
    if len(text) < 50:
        return "微博热评式短梗"
    return "弱智吧式荒诞推理"


def guess_topic(text: str, rng: random.Random) -> str:
    candidates = [topic for topic in ABSURD_TOPICS if topic[:2] in text or topic[-2:] in text]
    if candidates:
        return rng.choice(candidates)
    if any(word in text for word in ["商业", "用户", "价值", "增长", "ROI"]):
        return "商业闭环的底层逻辑"
    if any(word in text for word in ["红灯", "绿灯", "交通", "斑马线"]):
        return "红灯和绿灯的等待关系"
    if any(word in text for word in ["鱼", "生鱼片"]):
        return "生鱼片为什么是死鱼片"
    return rng.choice(ABSURD_TOPICS)


def record_weight(text: str) -> float:
    weight = 1.0
    if len(text) < 20:
        weight *= 0.35
    if len(text) > 300:
        weight *= 0.65
    if text_is_risky(text):
        weight *= 0.1
    for template in TEMPLATES:
        if template in text:
            weight *= 0.5
    return max(weight, 0.05)


def load_jsonl_records(path: Path, rng: random.Random) -> list[dict]:
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"skip bad jsonl line {path.name}:{line_no}: {exc}")
            continue
        text = normalize_text(str(obj.get("text", "")))
        if len(text) < 4:
            continue
        style = str(obj.get("style") or guess_style(text))
        topic = str(obj.get("topic") or guess_topic(text, rng))
        try:
            intensity = float(obj.get("intensity", 0.85))
        except (TypeError, ValueError):
            intensity = 0.85
        records.append(
            {
                "topic": topic,
                "style": style,
                "intensity": max(0.1, min(1.0, intensity)),
                "text": text,
                "source": f"raw_jsonl:{path.stem}",
                "weight": record_weight(text),
            }
        )
    return records


def load_markdown_records(path: Path, rng: random.Random) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    records = []
    for raw in re.split(r"\n\s*\n", text):
        lines = [clean_markdown_line(line) for line in raw.splitlines()]
        block = normalize_text("".join(line for line in lines if line))
        if len(block) < 4:
            continue
        style = guess_style(block)
        records.append(
            {
                "topic": guess_topic(block, rng),
                "style": style,
                "intensity": 0.95 if style != "微博热评式短梗" else 0.8,
                "text": block,
                "source": f"raw_md:{path.stem}",
                "weight": record_weight(block),
            }
        )
    return records


def load_raw_records(raw_dir: Path, rng: random.Random, style_corpus: Path | None = None) -> list[dict]:
    candidates = []
    if raw_dir.exists():
        candidates.extend(sorted(path for path in raw_dir.iterdir() if path.is_file()))
    if style_corpus is not None and style_corpus.exists() and style_corpus not in candidates:
        candidates.append(style_corpus)

    records = []
    seen = set()
    for path in candidates:
        if path.name in EXCLUDED_RAW_FILES or "smoke" in path.stem or path.stem.startswith("low_info"):
            continue
        if path.suffix == ".jsonl":
            loaded = load_jsonl_records(path, rng)
        elif path.suffix == ".md":
            loaded = load_markdown_records(path, rng)
        else:
            continue
        if style_corpus is not None and path.resolve() == style_corpus.resolve():
            for record in loaded:
                record["source"] = "local_real_style"
        for record in loaded:
            key = dedupe_key(record["text"])
            if key in seen:
                continue
            seen.add(key)
            records.append(record)
    return records


def load_style_corpus(path: Path) -> list[str]:
    rng = random.Random(0)
    return [record["text"] for record in load_markdown_records(path, rng)]


def short_title(text: str, rng: random.Random) -> str:
    return guess_topic(text, rng)


def mutate_style_text(seed_text: str, rng: random.Random) -> str:
    sentences = [x for x in re.split(r"(?<=[。！？])", seed_text) if x]
    if not sentences:
        sentences = [seed_text]
    picked = rng.sample(sentences, k=min(len(sentences), rng.randint(1, 3)))
    noun_a, noun_b = rng.sample(NOUNS, 2)
    verb = rng.choice(VERBS)
    connector = rng.choice(CONNECTORS)
    bridge = f"{connector}，{noun_a}并不是孤立存在的，它会在某个瞬间{verb}{noun_b}。"
    if rng.random() < 0.45:
        bridge += f"你看，这和{rng.choice(ABSURD_TOPICS)}其实是同一个问题。"
    return normalize_text("".join(picked + [bridge]))


def make_absurd_synthetic(index: int, rng: random.Random) -> dict:
    topic = rng.choice(ABSURD_TOPICS)
    style = rng.choice(ABSURD_STYLES)
    intensity = round(rng.uniform(0.55, 1.0), 2)
    noun_a, noun_b, noun_c = rng.sample(NOUNS, 3)
    verb_a, verb_b = rng.sample(VERBS, 2)
    connector = rng.choice(CONNECTORS)
    text = (
        f"我个人认为，{topic}这件事不能只看表面。"
        f"因为{noun_a}一旦开始{verb_a}{noun_b}，它就会在认知层面产生一种很难被解释的连锁反应。"
        f"{connector}，{noun_c}并不是答案，而是问题本身的入口。"
        f"所以你以为我在讨论{noun_a}，其实我是在讨论整个系统如何{verb_b}。"
    )
    if rng.random() < 0.35:
        text += f"这时候再回头看{rng.choice(ABSURD_TOPICS)}，一切就突然合理了。"
    return make_row(index, topic, style, intensity, normalize_text(text), "generated_absurd")


def make_logic_sample(index: int, rng: random.Random) -> dict:
    topic = rng.choice(LOGIC_TOPICS)
    style = rng.choice(LOGIC_STYLES)
    intensity = round(rng.uniform(0.2, 0.55), 2)
    focus = rng.choice(["目标", "约束", "反馈", "成本", "节奏", "边界"])
    text = (
        f"讨论{topic}时，首先要把{focus}说清楚。"
        f"如果目标不明确，后续判断就会被局部情绪牵着走。"
        f"一个更稳妥的做法，是先区分事实、推测和偏好，再决定下一步行动。"
        f"这样做不一定最快，但能减少反复修改带来的额外成本。"
    )
    return make_row(index, topic, style, intensity, normalize_text(text), "generated_logic")


def make_corpus_sample(index: int, record: dict) -> dict:
    source = record["source"]
    if source == "local_real_style":
        pass
    elif text_is_risky(record["text"]):
        source += ":downweighted_risky"
    elif len(record["text"]) < 20:
        source += ":downweighted_short"
    return make_row(
        index,
        record["topic"],
        record["style"],
        record["intensity"],
        record["text"],
        source,
    )


def make_variant_sample(index: int, record: dict, rng: random.Random) -> dict:
    text = mutate_style_text(record["text"], rng)
    intensity = max(0.55, min(1.0, float(record["intensity"]) + rng.uniform(-0.08, 0.08)))
    return make_row(index, record["topic"], record["style"], round(intensity, 2), text, "generated_style_variant")


def get_length_bucket(text: str) -> str:
    length = len(text)
    if length < 60:
        return "short"
    elif length <= 120:
        return "medium"
    else:
        return "long"

def map_source(source: str) -> str:
    if "raw" in source or "real" in source:
        return "real"
    elif "variant" in source:
        return "variant"
    elif "logic" in source:
        return "logic"
    else:
        return "absurd"

def make_row(index: int, topic: str, style: str, intensity: float, text: str, source: str) -> dict:
    length_bucket = get_length_bucket(text)
    source_bucket = map_source(source)
    condition = f"[TOPIC] {topic} [STYLE] {style} [INTENSITY] {intensity:.2f} [LEN] {length_bucket} [SOURCE] {source_bucket}"
    return {
        "id": f"elf-{index:05d}",
        "topic": topic,
        "style": style,
        "intensity": intensity,
        "condition": condition,
        "text": text,
        "source": source_bucket,
    }


def weighted_choice(records: list[dict], rng: random.Random) -> dict:
    return rng.choices(records, weights=[record["weight"] for record in records], k=1)[0]


def build_dataset(
    num_samples: int,
    seed: int,
    style_corpus: Path = Path("data/raw/real_bullshit_zh.md"),
    real_ratio: float = 0.18,
    variant_ratio: float = 0.57,
    logic_ratio: float = 0.20,
    raw_dir: Path = Path("data/raw"),
    absurd_ratio: float | None = None,
) -> list[dict]:
    rng = random.Random(seed)
    raw_records = load_raw_records(raw_dir, rng, style_corpus)
    direct_records = raw_records.copy()
    rng.shuffle(direct_records)
    direct_cursor = 0
    rows = []
    if absurd_ratio is None:
        absurd_ratio = max(0.0, 1.0 - real_ratio - variant_ratio - logic_ratio)

    weights = {
        "corpus": real_ratio if raw_records else 0.0,
        "variant": variant_ratio if raw_records else real_ratio + variant_ratio,
        "logic": logic_ratio,
        "absurd": absurd_ratio,
    }
    keys = list(weights)
    values = [weights[key] for key in keys]

    risky_budget = int(num_samples * 0.04)  # 4% max risky samples
    risky_count = 0
    
    for index in range(num_samples):
        choice = rng.choices(keys, weights=values, k=1)[0]
        if choice == "corpus" and direct_records:
            # Use each canonical raw item once before recycling, reducing exact memorization pressure.
            record = direct_records[direct_cursor % len(direct_records)]
            direct_cursor += 1
            if direct_cursor % len(direct_records) == 0:
                rng.shuffle(direct_records)
            candidate = make_corpus_sample(index, record)
        elif choice == "variant" and raw_records:
            candidate = make_variant_sample(index, weighted_choice(raw_records, rng), rng)
        elif choice == "logic":
            candidate = make_logic_sample(index, rng)
        else:
            candidate = make_absurd_synthetic(index, rng)
            
        if text_is_risky(candidate["text"]):
            if risky_count >= risky_budget:
                # Replace with safe synthetic
                candidate = make_absurd_synthetic(index, rng)
            else:
                risky_count += 1
                
        rows.append(candidate)
        
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build mixed Chinese ELF corpus from raw JSONL/MD style sources.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/low_info_zh.jsonl"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--style-corpus", type=Path, default=Path("data/raw/real_bullshit_zh.md"))
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--real-ratio", type=float, default=0.18)
    parser.add_argument("--variant-ratio", type=float, default=0.57)
    parser.add_argument("--logic-ratio", type=float, default=0.20)
    parser.add_argument("--absurd-ratio", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_dataset(
        args.num_samples,
        args.seed,
        args.style_corpus,
        args.real_ratio,
        args.variant_ratio,
        args.logic_ratio,
        args.raw_dir,
        args.absurd_ratio,
    )
    write_jsonl(args.output, rows)
    counts = {}
    for row in rows:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    print(f"wrote {len(rows)} samples to {args.output}")
    print(counts)


if __name__ == "__main__":
    main()
