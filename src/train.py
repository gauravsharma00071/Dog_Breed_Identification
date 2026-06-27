"""
Train a dog-breed classifier using transfer learning.

Usage
-----
python src/train.py --data_dir dataset --model_name efficientnet_b0 \
    --epochs 10 --batch_size 32 --lr 0.001 --output_dir outputs
"""

import argparse
import csv
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

# Allow sibling imports when running as a script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import BATCH_SIZE, EPOCHS, IMG_SIZE, LEARNING_RATE, OUTPUT_DIR, SEED
from dataset_utils import detect_and_prepare_data, get_dataloaders
from model_utils import build_model, get_device


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# One epoch helpers
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Dog breed classifier — training")
    p.add_argument("--data_dir",    required=True,           help="Root dataset directory")
    p.add_argument("--model_name",  default="efficientnet_b0",
                   choices=["efficientnet_b0", "mobilenet_v2", "resnet50"])
    p.add_argument("--epochs",      type=int,   default=EPOCHS)
    p.add_argument("--batch_size",  type=int,   default=BATCH_SIZE)
    p.add_argument("--lr",          type=float, default=LEARNING_RATE)
    p.add_argument("--output_dir",  default=OUTPUT_DIR)
    p.add_argument("--img_size",    type=int,   default=IMG_SIZE)
    p.add_argument("--seed",        type=int,   default=SEED)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = get_device()
    print(f"Device : {device}")
    print(f"Model  : {args.model_name}")

    # Transparently handle Kaggle CSV format or standard ImageFolder
    effective_data_dir = detect_and_prepare_data(args.data_dir)

    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        data_dir   = effective_data_dir,
        batch_size = args.batch_size,
        img_size   = args.img_size,
        seed       = args.seed,
    )
    num_classes = len(class_names)

    print(f"\nClasses : {num_classes}")
    print(f"Train   : {len(train_loader.dataset)} images")
    print(f"Val     : {len(val_loader.dataset)} images")
    if test_loader:
        print(f"Test    : {len(test_loader.dataset)} images")

    # Persist class names so inference and evaluation don't need the raw data
    class_names_path = os.path.join(args.output_dir, "class_names.json")
    with open(class_names_path, "w") as f:
        json.dump(class_names, f, indent=2)

    model     = build_model(args.model_name, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    best_val_acc    = 0.0
    checkpoint_path = os.path.join(args.output_dir, "best_model.pth")
    history         = []

    # Header
    print(f"\n{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>8}  {'Val Acc':>7}")
    print("-" * 56)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)

        history.append({
            "epoch":      epoch,
            "train_loss": round(train_loss, 4),
            "train_acc":  round(train_acc,  4),
            "val_loss":   round(val_loss,   4),
            "val_acc":    round(val_acc,    4),
        })

        improved = val_acc > best_val_acc
        marker   = " *" if improved else ""
        print(f"{epoch:>6}  {train_loss:>10.4f}  {train_acc:>9.4f}  "
              f"{val_loss:>8.4f}  {val_acc:>7.4f}{marker}")

        if improved:
            best_val_acc = val_acc
            torch.save(
                {"model_state_dict": model.state_dict(), "num_classes": num_classes},
                checkpoint_path,
            )

    # Save training history
    history_path = os.path.join(args.output_dir, "history.csv")
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    print(f"\n{'-' * 56}")
    print(f"Best val accuracy : {best_val_acc:.4f}  ({best_val_acc * 100:.2f}%)")
    print(f"Checkpoint        : {checkpoint_path}")
    print(f"Class names       : {class_names_path}")
    print(f"Training history  : {history_path}")

    # Final test evaluation using the best checkpoint
    if test_loader:
        saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(saved["model_state_dict"])
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(f"\nTest loss     : {test_loss:.4f}")
        print(f"Test accuracy : {test_acc:.4f}  ({test_acc * 100:.2f}%)")
    else:
        print("\nNo test split available — run evaluate.py after training.")


if __name__ == "__main__":
    main()
