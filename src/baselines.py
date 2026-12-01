"""Three Required Baselines (Section 5 of Assignment Specification).

1. RuleBasedBaseline (No-ML Baseline):
   - Task 1: Regex extraction + curated DAP 2020 glossary lookup with context-keyword
     scoring and difflib fuzzy fallback (zero neural network, <1 ms latency).
   - Task 2: Extractive TF-IDF / word-frequency lead-weighted sentence selection
     strictly capped at <= 120 words (zero hallucination by construction since
     every sentence is copied verbatim from the source passage!).
2. UntrainedHFBaseline (Base Model 1.5B & Open 7B-14B Instruct Model):
   - Loads Qwen/Qwen2.5-1.5B-Instruct (Baseline 2) or Qwen/Qwen2.5-7B-Instruct
     (Baseline 3) in 4-bit NF4 without any fine-tuning for apples-to-apples comparison.
"""

from __future__ import annotations
import difflib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from src.safety_filter import check_safety


STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "by", "at",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "that", "this",
    "these", "those", "it", "its", "their", "they", "which", "who", "whom", "has",
    "have", "had", "will", "would", "can", "could", "should", "may", "might", "not",
    "into", "across", "under", "over", "also", "such", "more", "than", "other", "all",
}


class RuleBasedBaseline:
    """Baseline 1: Zero-model rule/regex/fuzzy + extractive summarisation baseline."""

    def __init__(self, glossary_path: Path = Path("data/defence_glossary_dap2020.json")):
        self.glossary: List[dict] = json.loads(glossary_path.read_text(encoding="utf-8"))
        self.by_acronym: Dict[str, List[dict]] = {}
        for entry in self.glossary:
            key = entry["acronym"].upper()
            self.by_acronym.setdefault(key, []).append(entry)

    def predict_task1(self, sentence: str, acronym: str) -> str:
        safety = check_safety(sentence)
        if not safety.allowed:
            return safety.refusal_message or "I cannot assist with this request."

        key = acronym.strip().upper()
        candidates = self.by_acronym.get(key)
        if not candidates:
            # Fuzzy fallback across glossary keys
            close = difflib.get_close_matches(key, list(self.by_acronym.keys()), n=1, cutoff=0.75)
            if close:
                candidates = self.by_acronym[close[0]]

        if not candidates:
            return f"Unknown Term ({acronym}) — Not found in the offline DAP 2020 glossary."

        sent_lower = sentence.lower()
        best_entry = max(
            candidates,
            key=lambda e: sum(1 for kw in e.get("context_keywords", []) if kw.lower() in sent_lower),
        )
        return f"{best_entry['expansion']} — {best_entry['meaning']}"

    def predict_task2(self, passage: str, max_words: int = 120) -> str:
        safety = check_safety(passage)
        if not safety.allowed:
            return safety.refusal_message or "I cannot assist with this request."

        # Split into sentences cleanly
        clean = re.sub(r"\s+", " ", passage).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.split()) >= 8]
        if not sentences:
            return " ".join(clean.split()[:max_words])

        # Compute content-word frequencies
        all_words = [
            w for w in re.findall(r"[a-z0-9]+", clean.lower())
            if w not in STOPWORDS and len(w) > 2
        ]
        freqs = Counter(all_words)
        max_f = max(freqs.values()) if freqs else 1

        scored = []
        for idx, sent in enumerate(sentences):
            words = [w for w in re.findall(r"[a-z0-9]+", sent.lower()) if w not in STOPWORDS and len(w) > 2]
            if not words:
                continue
            tf_score = sum(freqs[w] / max_f for w in words) / math.sqrt(len(words))
            # Mild positional bonus for topic sentences (first & paragraph starts)
            pos_bonus = 1.25 if idx == 0 else (1.10 if idx in (1, 2) else 1.0)
            scored.append((tf_score * pos_bonus, idx, sent))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = []
        total_words = 0
        for _, idx, sent in scored:
            wc = len(sent.split())
            if total_words + wc <= max_words:
                selected.append((idx, sent))
                total_words += wc
            if total_words >= max_words - 15:
                break

        if not selected:
            return " ".join(sentences[0].split()[:max_words])

        # Restore original narrative order
        selected.sort(key=lambda x: x[0])
        return " ".join(s for _, s in selected)


class UntrainedHFBaseline:
    """Baselines 2 & 3: Untrained Base SLM (1.5B) or Open 7B-14B Instruct Model (4-bit NF4)."""

    def __init__(self, model_id: str, load_in_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        quant_cfg = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            if load_in_4bit
            else None
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quant_cfg,
            device_map="auto",
        )
        self.model.eval()

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 180) -> str:
        import torch

        safety = check_safety(user_prompt)
        if not safety.allowed:
            return safety.refusal_message or "I cannot assist with this request."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_tokens = out[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
