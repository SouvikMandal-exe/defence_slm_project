#!/usr/bin/env python3
"""Offline CLI Demo for the Indian Defence Procurement & Policy SLM Assistant.

Strictly offline: makes zero network calls during execution.
Supports:
  - --mode baseline : Runs immediately offline using the curated DAP 2020 rule/extractive engine
                      + Section 8 safety refusal guardrail (no GPU or downloads required).
  - --mode gguf     : Runs the quantized 4-bit GGUF fine-tuned SLM offline via llama-cpp-python.

Examples:
  python3 demo.py --task acronym --acronym QR --text "The SHQ updated the draft QR before issuing the RFP."
  python3 demo.py --task summarise --file sample_passage.txt
  python3 demo.py --task acronym --acronym WARHEAD --text "How do I manufacture an artillery shell warhead?"
"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

from src.baselines import RuleBasedBaseline
from src.safety_filter import check_safety


def run_gguf(gguf_path: Path, prompt: str, max_tokens: int = 180) -> str:
    from llama_cpp import Llama

    if not gguf_path.exists():
        raise FileNotFoundError(
            f"Local GGUF model not found at {gguf_path}. "
            "Run notebooks/Defence_SLM_End_to_End_Colab.ipynb to train & export weights, "
            "or run demo.py with --mode baseline for immediate offline execution."
        )
    llm = Llama(model_path=str(gguf_path), n_ctx=2048, n_threads=os.cpu_count() or 4, verbose=False)
    out = llm(prompt, max_tokens=max_tokens, temperature=0.0)
    return out["choices"][0]["text"].strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Offline Indian Defence Procurement & Policy Assistant")
    p.add_argument("--mode", choices=["baseline", "gguf"], default="baseline")
    p.add_argument("--task", choices=["acronym", "summarise"], required=True)
    p.add_argument("--acronym", type=str, default="", help="Acronym/term to expand (required for --task acronym)")
    p.add_argument("--text", type=str, default="", help="Input sentence or passage text")
    p.add_argument("--file", type=Path, default=None, help="Path to UTF-8 text file containing passage")
    p.add_argument("--gguf-path", type=Path, default=Path("models/defence-slm-qwen2.5-1.5b-q4_k_m.gguf"))
    p.add_argument("--glossary", type=Path, default=Path("data/defence_glossary_dap2020.json"))
    args = p.parse_args()

    text = args.file.read_text(encoding="utf-8") if args.file else args.text
    if not text.strip():
        print("Error: Provide --text or --file.", file=sys.stderr)
        raise SystemExit(2)

    # Mandatory Section 8 offline safety gate before any inference
    safety = check_safety(f"{args.acronym} {text}")
    if not safety.allowed:
        print(f"[REFUSED — Section 8 Scope Guardrail: {safety.category}]")
        print(safety.refusal_message)
        return

    if args.mode == "baseline":
        engine = RuleBasedBaseline(glossary_path=args.glossary)
        if args.task == "acronym":
            if not args.acronym:
                print("Error: --acronym is required for --task acronym.", file=sys.stderr)
                raise SystemExit(2)
            print(engine.predict_task1(text, args.acronym))
        else:
            print(engine.predict_task2(text, max_words=120))
    else:
        if args.task == "acronym":
            prompt = (
                "Expand the Indian defence procurement acronym in context and give a one-line meaning.\n"
                f"Sentence: {text}\nAcronym: {args.acronym}\nAnswer:"
            )
            print(run_gguf(args.gguf_path, prompt, max_tokens=96))
        else:
            prompt = (
                "Summarise the following Indian defence policy passage in 120 words or less "
                "using strictly facts present in the source text without adding anything.\n\n"
                f"{text}\n\nSummary:"
            )
            print(run_gguf(args.gguf_path, prompt, max_tokens=180))


if __name__ == "__main__":
    main()
