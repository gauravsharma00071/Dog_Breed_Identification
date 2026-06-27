"""
Model construction, checkpoint loading, and device selection.
"""

import os

import torch
import torch.nn as nn
from torchvision import models

from config import SUPPORTED_MODELS


def build_model(model_name: str, num_classes: int) -> nn.Module:
    """Build a pretrained CNN with its classification head replaced."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Supported: {SUPPORTED_MODELS}")

    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    elif model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    return model


def load_checkpoint(
    checkpoint_path: str,
    model_name: str,
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    """Restore a saved checkpoint and return the model ready for inference."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_model(model_name, num_classes)

    # weights_only=True prevents arbitrary code execution from untrusted checkpoints
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = state.get("model_state_dict", state)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model


def get_device() -> torch.device:
    """Return the best available device: CUDA → Apple MPS → CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
