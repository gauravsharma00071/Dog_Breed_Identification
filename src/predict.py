"""
Predict the breed of a single dog image.

Usage
-----
python src/predict.py \
    --image_path sample_dog.jpg \
    --checkpoint outputs/best_model.pth \
    --class_names outputs/class_names.json \
    --model_name efficientnet_b0 \
    --top_k 5
"""

import argparse
import json
import os
import sys
from typing import Dict, List

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD
from model_utils import get_device, load_checkpoint


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_class_names(path: str) -> Dict[int, str]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Class names file not found: {path}")
    with open(path) as f:
        raw = json.load(f)
    # JSON only stores string keys; convert back to int
    return {int(k): v for k, v in raw.items()}


def _inference_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Core prediction
# ---------------------------------------------------------------------------

def predict(
    image_path: str,
    model: torch.nn.Module,
    class_names: Dict[int, str],
    device: torch.device,
    img_size: int,
    top_k: int,
) -> List[Dict]:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Cannot open image '{image_path}': {exc}") from exc

    tensor = _inference_transform(img_size)(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0)

    top_k = min(top_k, len(class_names))
    top_probs, top_indices = torch.topk(probs, top_k)

    return [
        {
            "rank":       i + 1,
            "breed":      class_names[idx.item()],
            "confidence": prob.item(),
        }
        for i, (idx, prob) in enumerate(zip(top_indices, top_probs))
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Dog breed predictor — single image")
    p.add_argument("--image_path",  required=True, help="Path to the dog image")
    p.add_argument("--checkpoint",  required=True, help="Path to best_model.pth")
    p.add_argument("--class_names", required=True, help="Path to class_names.json")
    p.add_argument("--model_name",  default="efficientnet_b0",
                   choices=["efficientnet_b0", "mobilenet_v2", "resnet50"])
    p.add_argument("--top_k",       type=int, default=5)
    p.add_argument("--img_size",    type=int, default=IMG_SIZE)
    return p.parse_args()


def main():
    args = parse_args()
    device      = get_device()
    class_names = load_class_names(args.class_names)
    model       = load_checkpoint(args.checkpoint, args.model_name, len(class_names), device)

    results = predict(args.image_path, model, class_names, device, args.img_size, args.top_k)

    print(f"\nImage           : {args.image_path}")
    print(f"Predicted Breed : {results[0]['breed']}")
    print(f"Confidence      : {results[0]['confidence'] * 100:.2f}%")
    print(f"\nTop-{args.top_k} Predictions")
    print(f"  {'Rank':<5} {'Breed':<42} {'Confidence':>10}")
    print("  " + "-" * 59)
    for r in results:
        print(f"  {r['rank']:<5} {r['breed']:<42} {r['confidence'] * 100:>9.2f}%")


if __name__ == "__main__":
    main()
