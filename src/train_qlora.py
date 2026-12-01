"""QLoRA 4-bit NF4 Supervised Fine-Tuning Script (<= 8 GB VRAM target).

Run on free Google Colab T4, Kaggle T4/P100, AIKosh GPU, or a local 8 GB GPU:
  python3 src/train_qlora.py --config configs/train_config.yaml

Logs training/validation loss curves and peak measured GPU VRAM to results/training_metrics.json
and saves a loss curve plot to results/loss_curve.png.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA SFT training for Defence SLM.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    model_id = cfg["model"]["base_model_id"]
    print(f"Loading base model in 4-bit NF4: {model_id}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg["model"]["load_in_4bit"],
        bnb_4bit_quant_type=cfg["model"]["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=cfg["model"]["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        bias=cfg["lora"]["bias"],
        task_type=cfg["lora"]["task_type"],
        target_modules=cfg["lora"]["target_modules"],
    )

    dataset = load_dataset(
        "json",
        data_files={
            "train": cfg["data"]["train_file"],
            "validation": cfg["data"]["val_file"],
        },
    )

    tcfg = cfg["training"]
    train_args = TrainingArguments(
        output_dir=tcfg["output_dir"],
        num_train_epochs=tcfg["num_train_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tcfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=float(tcfg["learning_rate"]),
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        warmup_ratio=tcfg["warmup_ratio"],
        weight_decay=tcfg["weight_decay"],
        logging_steps=tcfg["logging_steps"],
        eval_strategy=tcfg["eval_strategy"],
        eval_steps=tcfg["eval_steps"],
        save_strategy=tcfg["save_strategy"],
        save_steps=tcfg["save_steps"],
        save_total_limit=tcfg["save_total_limit"],
        gradient_checkpointing=tcfg["gradient_checkpointing"],
        optim=tcfg["optim"],
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        seed=tcfg["seed"],
        report_to="none",
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_cfg,
        args=train_args,
    )

    train_result = trainer.train()
    trainer.save_model(tcfg["output_dir"])
    tokenizer.save_pretrained(tcfg["output_dir"])

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )
    metrics = {
        "base_model": model_id,
        "train_loss": train_result.training_loss,
        "peak_gpu_vram_gb": peak_vram_gb,
        "log_history": trainer.state.log_history,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Training complete. Peak measured VRAM: {peak_vram_gb} GB")

    # Plot loss curve
    try:
        import matplotlib.pyplot as plt

        steps = [x["step"] for x in trainer.state.log_history if "loss" in x]
        losses = [x["loss"] for x in trainer.state.log_history if "loss" in x]
        if steps:
            plt.figure(figsize=(6.5, 3.8), dpi=200)
            plt.plot(steps, losses, marker="o", linewidth=2, color="#1e3a5f", label="Training Loss")
            plt.xlabel("Step")
            plt.ylabel("Cross-Entropy Loss")
            plt.title(f"QLoRA Training Loss ({model_id})")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig("results/loss_curve.png")
    except Exception as exc:
        print(f"Could not save loss curve plot: {exc}")


if __name__ == "__main__":
    main()
