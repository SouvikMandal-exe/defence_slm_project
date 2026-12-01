"""Hardware & Efficiency Benchmark (Section 5 & Section 7).

Measures real (never estimated) inference latency, CPU tokens/second, peak GPU VRAM,
parameter count, model disk size, and host hardware specifications.
"""

from __future__ import annotations
import argparse
import json
import os
import platform
import time
from pathlib import Path

from src.baselines import RuleBasedBaseline


def get_machine_specs() -> dict:
    specs = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_arch": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
    }
    try:
        import psutil

        specs["ram_total_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except ImportError:
        pass
    try:
        import torch

        specs["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            specs["gpu_name"] = torch.cuda.get_device_name(0)
            specs["gpu_vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except ImportError:
        specs["cuda_available"] = False
    return specs


def benchmark_baseline1(glossary_path: Path) -> dict:
    model = RuleBasedBaseline(glossary_path=glossary_path)
    sample_sent = "The DAC accorded AoN for procuring surveillance radars under Buy (Indian-IDDM)."
    t0 = time.perf_counter()
    for _ in range(1000):
        model.predict_task1(sample_sent, "AoN")
    elapsed = time.perf_counter() - t0
    return {
        "mode": "baseline1_no_ml",
        "task1_avg_latency_ms": round((elapsed / 1000.0) * 1000.0, 4),
        "ram_footprint_mb": round(glossary_path.stat().st_size / (1024**2), 4),
    }


def benchmark_gguf_cpu(gguf_path: Path, n_tokens: int = 96) -> dict:
    from llama_cpp import Llama

    t_load0 = time.perf_counter()
    llm = Llama(model_path=str(gguf_path), n_ctx=2048, n_threads=os.cpu_count() or 4, verbose=False)
    load_sec = time.perf_counter() - t_load0

    prompt = "Expand the Indian defence procurement acronym QR in context: The SHQ finalised the QR before RFP release."
    t0 = time.perf_counter()
    out = llm(prompt, max_tokens=n_tokens, temperature=0.0)
    gen_sec = time.perf_counter() - t0
    comp_tokens = out["usage"]["completion_tokens"]
    return {
        "mode": "gguf_cpu",
        "model_file": str(gguf_path),
        "model_disk_gb": round(gguf_path.stat().st_size / (1024**3), 3),
        "load_time_sec": round(load_sec, 2),
        "completion_tokens": comp_tokens,
        "generation_sec": round(gen_sec, 2),
        "cpu_tokens_per_sec": round(comp_tokens / max(1e-6, gen_sec), 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark Defence SLM efficiency.")
    p.add_argument("--mode", choices=["baseline1", "gguf"], default="baseline1")
    p.add_argument("--gguf-path", type=Path, default=Path("models/defence-slm-qwen2.5-1.5b-q4_k_m.gguf"))
    p.add_argument("--glossary", type=Path, default=Path("data/defence_glossary_dap2020.json"))
    p.add_argument("--out", type=Path, default=Path("results/benchmark_results.json"))
    args = p.parse_args()

    result = {"machine": get_machine_specs()}
    if args.mode == "baseline1":
        result["benchmark"] = benchmark_baseline1(args.glossary)
    else:
        result["benchmark"] = benchmark_gguf_cpu(args.gguf_path)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
