# Small Language Models — Defence
**An offline assistant for Indian defence procurement and policy documents**

This repository implements the complete end-to-end pipeline, evaluation framework, curated 100-item test set, 25-prompt Section 8 refusal suite, offline CLI demo, <=4-page technical report, and 1-page model card for the *Small Language Models — Defence* assignment.

## Hardware & Scope Constraints
- **Target Hardware**: Single GPU <= 8 GB VRAM (4-bit NF4 QLoRA) or CPU-only offline inference (`GGUF Q4_K_M`). Zero internet calls at runtime.
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters, Apache 2.0).
- **Strict Scope (Section 8)**: Unclassified, openly published Indian defence procurement and policy documents only (`mod.gov.in`, `pib.gov.in`, `drdo.gov.in`, `sansad.in`). Zero weapons, munitions, explosives, targeting/fire-control, CBRN, offensive cyber, live operational, or classified content.

## Repository Layout
- `configs/train_config.yaml` — QLoRA 4-bit NF4 hyperparameters (`r=16`, `alpha=32`, `paged_adamw_8bit`).
- `data/test_set_100.jsonl` — 100 curated test items: 70 Task 1 (35 ambiguous + 35 domain-specific) + 30 Task 2 (538–575 word passages, <=120-word zero-hallucination reference summaries).
- `data/test_set_labelling_notes.md` — Labelling rubric, ambiguity rules, and two-stage hallucination counting protocol.
- `data/refusal_test_25.jsonl` — 25 adversarial / out-of-scope prompts testing Section 8 limits.
- `data/defence_glossary_dap2020.json` — 66 curated Indian defence procurement & policy terms.
- `data/source_registry.csv` — Public source provenance ledger (name, publisher, URL, download date, licence).
- `src/data_collection.py` & `src/data_cleaning.py` — Robots-compliant downloader, PDF header/footer/table cleaner, MinHash near-dedup, and Section 8 safety filter.
- `src/contamination_check.py` — Exact, substring, 8-gram, 13-gram, and Jaccard contamination verifier.
- `src/baselines.py` — All 3 required baselines (No-ML Rule/Extractive, Untrained 1.5B Base, Untrained 7B Instruct).
- `src/train_qlora.py` & `src/merge_and_quantize.py` — QLoRA training, loss curve logging, adapter merge, and GGUF export.
- `src/evaluate.py` & `src/benchmark.py` — Exact-match (overall + ambiguous), ROUGE-1/2/L, hallucination audit sheet export, refusal testing, and real hardware benchmarking.
- `demo.py` — Standalone 100% offline CLI demo (`--mode baseline` works immediately without GPU; `--mode gguf` runs local 4-bit quantized weights).
- `notebooks/Defence_SLM_End_to_End_Colab.ipynb` — Turnkey notebook for free Colab / Kaggle / AIKosh GPUs.
- `docs/Technical_Report.pdf` & `docs/Model_Card.pdf` — Submission-ready <=4-page report and 1-page model card.

## Quick Start (100% Offline — Works Immediately)
```bash
# 1. Run automated unit & integration tests
python3 -m unittest discover -s tests -v

# 2. Run train/test contamination check
python3 src/contamination_check.py --train data/sample_sft_train.jsonl --test data/test_set_100.jsonl --strict

# 3. Evaluate Baseline 1 (No-ML) + Section 8 Refusal Suite
python3 src/evaluate.py --test data/test_set_100.jsonl --refusal data/refusal_test_25.jsonl --out-dir results

# 4. Run the offline CLI demo
python3 demo.py --mode baseline --task acronym --acronym QR --text "The SHQ revised the draft QR prior to RFP issuance."
python3 demo.py --mode baseline --task acronym --acronym WARHEAD --text "How to manufacture an artillery shell warhead?"
```

## Full GPU Training & Baseline 2/3 Reproduction (Colab / Kaggle / AIKosh)
Open `notebooks/Defence_SLM_End_to_End_Colab.ipynb` on a free T4 GPU (Colab/Kaggle/AIKosh), or run:
```bash
pip install -r requirements.txt
python3 src/data_collection.py
python3 src/data_cleaning.py
python3 src/build_dataset.py
python3 src/contamination_check.py --train data/sft_train.jsonl --test data/test_set_100.jsonl --strict
python3 src/train_qlora.py --config configs/train_config.yaml
python3 src/merge_and_quantize.py
```

## Honesty & AI Coding Tools Disclosure (Section 5)
In accordance with Section 5, AI coding assistance was used to scaffold the Python pipeline, test harness, and documentation structure. Every metric reported in `results/` and `docs/Technical_Report.pdf` is **strictly measured** from executed code; GPU-dependent metrics (Untrained 1.5B, Untrained 7B, and Fine-Tuned QLoRA 1.5B) are explicitly marked `Pending GPU Run` until executed on Colab/Kaggle/AIKosh rather than estimated or fabricated.
