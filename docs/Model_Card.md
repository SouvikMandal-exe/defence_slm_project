# Model Card — Defence-SLM-1.5B

See `docs/Model_Card.pdf` (1 page) for the formatted one-page model card.

- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (1.54B, Apache 2.0) + 4-bit NF4 QLoRA + `GGUF Q4_K_M` offline export.
- **Hardware**: <= 8 GB VRAM GPU or CPU-only; strictly offline (`demo.py`).
- **Scope Limits (Section 8)**: Unclassified public Indian defence procurement & policy documents only. Strictly prohibited for classified/FOUO documents, weapons/munitions/explosives/targeting/CBRN/offensive cyber, or live operational/personnel info.
