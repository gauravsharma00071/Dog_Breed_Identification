"""
Default configuration values.  Override any of these via CLI arguments.
"""

IMG_SIZE: int = 224
BATCH_SIZE: int = 32
LEARNING_RATE: float = 1e-3
EPOCHS: int = 10
SEED: int = 42

# ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

SUPPORTED_MODELS = ["efficientnet_b0", "mobilenet_v2", "resnet50"]

OUTPUT_DIR = "outputs"
