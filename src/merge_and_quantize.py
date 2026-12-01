"""Merge LoRA Adapter into Base Weights and Prepare 4-bit GGUF Export for Offline Inference."""

from __future__ import annotations
import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Merge QLoRA adapter into base model.")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter-dir", type=Path, default=Path("checkpoints/defence-slm-qwen2.5-1.5b-qlora"))
    p.add_argument("--merged-dir", type=Path, default=Path("models/defence-slm-merged-fp16"))
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading base model in FP16: {args.base_model}")
    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16, device_map="cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    merged = PeftModel.from_pretrained(base, str(args.adapter_dir)).merge_and_unload()

    args.merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.merged_dir))
    tokenizer.save_pretrained(str(args.merged_dir))
    print(f"Merged model saved to: {args.merged_dir}")
    print(
        "Next step for 4-bit offline CPU/GPU GGUF export via llama.cpp:\n"
        f"  python convert_hf_to_gguf.py {args.merged_dir} --outfile models/defence-slm-f16.gguf\n"
        "  ./llama-quantize models/defence-slm-f16.gguf models/defence-slm-qwen2.5-1.5b-q4_k_m.gguf Q4_K_M"
    )


if __name__ == "__main__":
    main()
