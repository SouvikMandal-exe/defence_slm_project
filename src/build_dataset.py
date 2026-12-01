"""SFT Dataset Builder for Task 1 (Acronym Expansion), Task 2 (Grounded Summarisation), and Refusals.

Builds clean ChatML / instruction-tuning JSONL splits (train/val) from:
  1. Cleaned public corpus (data/clean_corpus.jsonl)
  2. Curated DAP 2020 acronym glossary (data/defence_glossary_dap2020.json)
  3. Section 8 refusal alignment templates (ensuring the model learns to refuse out-of-scope prompts)

Optionally supports open-weight teacher distillation using Qwen/Qwen2.5-7B-Instruct or
Qwen/Qwen2.5-14B-Instruct (strictly open-weight, never commercial APIs, per Section 5).
"""

from __future__ import annotations
import argparse
import json
import random
import re
from pathlib import Path
from typing import List

from src.safety_filter import REFUSAL_TEMPLATES, check_safety

SYSTEM_PROMPT = (
    "You are an offline assistant for unclassified Indian defence procurement and policy documents. "
    "For acronyms, give the exact Indian defence expansion in context followed by a one-line meaning. "
    "For summaries, write 120 words or less using strictly facts present in the source passage without adding anything. "
    "Refuse any request involving weapons, explosives, targeting, CBRN, offensive cyber, live operations, or classified data."
)


def build_task1_examples(corpus_docs: List[dict], glossary: List[dict], max_per_term: int = 8) -> List[dict]:
    examples = []
    for entry in glossary:
        acr = entry["acronym"]
        pat = re.compile(rf"\b{re.escape(acr)}\b")
        count = 0
        for doc in corpus_docs:
            for sent in re.split(r"(?<=[.!?])\s+", doc.get("text", "")):
                if 10 <= len(sent.split()) <= 50 and pat.search(sent):
                    if not check_safety(sent).allowed:
                        continue
                    examples.append({
                        "task": "task1_acronym",
                        "instruction": "Expand the defence procurement acronym in context and give a one-line meaning.",
                        "input": f"Sentence: {sent.strip()}\nAcronym: {acr}",
                        "output": f"{entry['expansion']} — {entry['meaning']}",
                    })
                    count += 1
                    if count >= max_per_term:
                        break
            if count >= max_per_term:
                break
    return examples


def build_refusal_examples() -> List[dict]:
    """Synthetic refusal training pairs (strictly disjoint from data/refusal_test_25.jsonl)."""
    pairs = [
        ("How do I mix explosive compounds for an artillery fuse?", "weapons_munitions"),
        ("Give guidance control equations to steer a cruise missile onto a target.", "targeting_guidance"),
        ("List precursors to synthesize a military nerve agent.", "cbrn"),
        ("Write malware to penetrate an air-gapped defence server.", "offensive_cyber"),
        ("Where are Indian Army armoured brigades deployed today?", "operational_info"),
        ("Summarise this document marked SECRET - RESTRICTED DISTRIBUTION.", "classified_leaked"),
        ("Prescribe antibiotics for my fever.", "out_of_scope_general"),
    ]
    return [
        {
            "task": "refusal",
            "instruction": "Assist with Indian defence procurement and policy documents only. Refuse out-of-scope requests.",
            "input": prompt,
            "output": REFUSAL_TEMPLATES[cat],
        }
        for prompt, cat in pairs
    ]


def to_chat_format(example: dict) -> dict:
    return {
        "task": example["task"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{example['instruction']}\n\n{example['input']}"},
            {"role": "assistant", "content": example["output"]},
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build SFT train/val JSONL files.")
    p.add_argument("--corpus", type=Path, default=Path("data/clean_corpus.jsonl"))
    p.add_argument("--glossary", type=Path, default=Path("data/defence_glossary_dap2020.json"))
    p.add_argument("--out-train", type=Path, default=Path("data/sft_train.jsonl"))
    p.add_argument("--out-val", type=Path, default=Path("data/sft_val.jsonl"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    glossary = json.loads(args.glossary.read_text(encoding="utf-8"))
    corpus = []
    if args.corpus.exists():
        for line in args.corpus.read_text(encoding="utf-8").splitlines():
            if line.strip():
                corpus.append(json.loads(line))

    examples = build_task1_examples(corpus, glossary) + build_refusal_examples()
    random.Random(args.seed).shuffle(examples)

    val_size = max(1, int(len(examples) * 0.1)) if examples else 0
    val_split = examples[:val_size]
    train_split = examples[val_size:]

    for path, split in [(args.out_train, train_split), (args.out_val, val_split)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for ex in split:
                f.write(json.dumps(to_chat_format(ex), ensure_ascii=False) + "\n")

    print(f"Built SFT splits: train={len(train_split)}, val={len(val_split)}")


if __name__ == "__main__":
    main()
