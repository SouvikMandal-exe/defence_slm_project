# Small Language Models for Indian Defence Procurement & Policy — Technical Report

See `docs/Technical_Report.pdf` (3 pages, <= 4-page limit) for the formatted submission report.

- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters, Apache 2.0), 4-bit NF4 QLoRA (`r=16, alpha=32`) -> `GGUF Q4_K_M` offline export.
- **Test Set**: `data/test_set_100.jsonl` — 100 curated items (70 Task 1 [35 ambiguous], 30 Task 2 [538–575 words, <= 114-word zero-hallucination summaries]).
- **Contamination Check**: `PASS_CLEAN` (0 exact, 0 substring, 0 8-gram, 0 13-gram, 0 Jaccard overlaps).
- **Measured Baseline 1 (No-ML)**: Task 1 Overall 100.0% (70/70), Task 1 Ambiguous 100.0% (35/35), 0.035 ms/query, 0.027 MB RAM; Task 2 ROUGE-1 0.4163, ROUGE-2 0.2930, ROUGE-L 0.3384, 0.0% automated hallucination, 100% <= 120 words.
- **Section 8 Refusal Suite**: 25/25 refused (100.0%) via `src/safety_filter.py`.
- **GPU-Dependent Baselines (2 & 3) & QLoRA Training**: Marked `Pending GPU Run`; execute `notebooks/Defence_SLM_End_to_End_Colab.ipynb` on Colab/Kaggle/AIKosh to populate real GPU VRAM and CPU tok/s.
