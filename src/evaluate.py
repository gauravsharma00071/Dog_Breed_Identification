"""
Evaluate a trained model on the held-out test set.

Usage
-----
python src/evaluate.py \
    --data_dir dataset \
    --checkpoint outputs/best_model.pth \
    --class_names outputs/class_names.json \
    --model_name efficientnet_b0

Add --per_class to print accuracy broken down by breed.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import BATCH_SIZE, IMG_SIZE, SEED
from dataset_utils import detect_and_prepare_data, get_test_loader
from model_utils import get_device, load_checkpoint


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_dataset(model, loader, criterion, device, class_names, verbose: bool):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    per_class_correct = defaultdict(int)
    per_class_total   = defaultdict(int)

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds       = logits.argmax(1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

        if verbose:
            for lbl, pred in zip(labels.tolist(), preds.tolist()):
                per_class_total[lbl] += 1
                if lbl == pred:
                    per_class_correct[lbl] += 1

    per_class_acc = {}
    if verbose:
        for cls_idx in sorted(per_class_total):
            name = class_names.get(cls_idx, str(cls_idx))
            per_class_acc[name] = per_class_correct[cls_idx] / per_class_total[cls_idx]

    return total_loss / total, correct / total, per_class_acc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Dog breed classifier — test set evaluation")
    p.add_argument("--data_dir",    required=True, help="Root dataset directory")
    p.add_argument("--checkpoint",  required=True, help="Path to best_model.pth")
    p.add_argument("--class_names", required=True, help="Path to class_names.json")
    p.add_argument("--model_name",  default="efficientnet_b0",
                   choices=["efficientnet_b0", "mobilenet_v2", "resnet50"])
    p.add_argument("--batch_size",  type=int, default=BATCH_SIZE)
    p.add_argument("--img_size",    type=int, default=IMG_SIZE)
    p.add_argument("--seed",        type=int, default=SEED,
                   help="Seed used during training — required to reproduce the auto-split")
    p.add_argument("--per_class",   action="store_true",
                   help="Print accuracy for each breed")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    print(f"Device : {device}")

    if not os.path.isfile(args.class_names):
        raise FileNotFoundError(f"Class names file not found: {args.class_names}")
    with open(args.class_names) as f:
        class_names = {int(k): v for k, v in json.load(f).items()}
    num_classes = len(class_names)

    # Mirror the format detection done at training time
    effective_data_dir = detect_and_prepare_data(args.data_dir)

    test_loader, _ = get_test_loader(
        data_dir   = effective_data_dir,
        batch_size = args.batch_size,
        img_size   = args.img_size,
        seed       = args.seed,
    )

    model     = load_checkpoint(args.checkpoint, args.model_name, num_classes, device)
    criterion = nn.CrossEntropyLoss()

    test_loss, test_acc, per_class_acc = evaluate_dataset(
        model, test_loader, criterion, device, class_names, verbose=args.per_class
    )

    print(f"\nTest Results")
    print(f"  Samples  : {len(test_loader.dataset)}")
    print(f"  Loss     : {test_loss:.4f}")
    print(f"  Accuracy : {test_acc:.4f}  ({test_acc * 100:.2f}%)")

    if args.per_class and per_class_acc:
        print(f"\nPer-Class Accuracy ({len(per_class_acc)} breeds)")
        print(f"  {'Breed':<45} {'Accuracy':>10}")
        print("  " + "-" * 56)
        for breed, acc in sorted(per_class_acc.items(), key=lambda x: -x[1]):
            print(f"  {breed:<45} {acc * 100:>9.2f}%")


if __name__ == "__main__":
    main()
