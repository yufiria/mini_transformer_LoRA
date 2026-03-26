import argparse
import copy
import json
import os
import sys

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data import (
    CharTokenizer,
    PackedCausalDataset,
    build_text_corpus,
    load_alpaca_records,
    set_seed,
    split_token_ids,
)
from src.lora import apply_lora
from src.model import GPTConfig, MiniGPT, count_total_parameters, count_trainable_parameters
from src.train_utils import TrainLog, train_model


def logs_to_xy(logs: list[TrainLog], field: str):
    x = [log.step for log in logs]
    y = [getattr(log, field) for log in logs]
    return x, y


def save_loss_plot(full_logs: list[TrainLog], lora_logs: list[TrainLog], out_path: str):
    plt.figure(figsize=(8, 5))

    x_full, y_full = logs_to_xy(full_logs, "val_loss")
    x_lora, y_lora = logs_to_xy(lora_logs, "val_loss")

    plt.plot(x_full, y_full, marker="o", label="Full Fine-tuning (val)")
    plt.plot(x_lora, y_lora, marker="o", label="LoRA Fine-tuning (val)")

    plt.xlabel("Training step")
    plt.ylabel("Validation loss")
    plt.title("Loss Curve Comparison: Full FT vs LoRA")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def create_loaders(token_ids: list[int], block_size: int, batch_size: int):
    train_ids, val_ids = split_token_ids(token_ids, train_ratio=0.9)
    train_ds = PackedCausalDataset(train_ids, block_size=block_size)
    val_ds = PackedCausalDataset(val_ids, block_size=block_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=True)
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="Train mini GPT and compare Full FT vs LoRA")
    parser.add_argument("--dataset_path", type=str, default="data/alpaca_sample.json")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--eval_interval", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr_full", type=float, default=3e-4)
    parser.add_argument("--lr_lora", type=float, default=1e-3)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    args = parser.parse_args()
    set_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    records = load_alpaca_records(args.dataset_path)
    texts = build_text_corpus(records)
    tokenizer = CharTokenizer.from_texts(texts)

    full_text = "\n\n".join(texts)
    token_ids = tokenizer.encode(full_text)
    if len(token_ids) < args.block_size * 3:
        raise ValueError("Dataset is too small for the selected block size. Use a larger dataset or smaller block size.")

    train_loader, val_loader = create_loaders(
        token_ids=token_ids,
        block_size=args.block_size,
        batch_size=args.batch_size,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )

    base_model = MiniGPT(config)

    full_model = copy.deepcopy(base_model).to(device)
    full_logs = train_model(
        model=full_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        steps=args.steps,
        lr=args.lr_full,
        eval_interval=args.eval_interval,
    )

    lora_model = copy.deepcopy(base_model)
    apply_lora(
        lora_model,
        target_modules=("q_proj", "v_proj"),
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    lora_model = lora_model.to(device)

    lora_logs = train_model(
        model=lora_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        steps=args.steps,
        lr=args.lr_lora,
        eval_interval=args.eval_interval,
    )

    results = {
        "config": vars(args),
        "device": str(device),
        "vocab_size": tokenizer.vocab_size,
        "params": {
            "full_total": count_total_parameters(full_model),
            "full_trainable": count_trainable_parameters(full_model),
            "lora_total": count_total_parameters(lora_model),
            "lora_trainable": count_trainable_parameters(lora_model),
        },
        "full_logs": [log.__dict__ for log in full_logs],
        "lora_logs": [log.__dict__ for log in lora_logs],
    }

    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    plot_path = os.path.join(args.out_dir, "loss_curve_full_vs_lora.png")
    save_loss_plot(full_logs, lora_logs, plot_path)

    print("Finished.")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Plot saved to: {plot_path}")
    print(f"Full trainable params: {results['params']['full_trainable']:,}")
    print(f"LoRA trainable params: {results['params']['lora_trainable']:,}")


if __name__ == "__main__":
    main()
