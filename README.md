# Dog Breed Identification

Identify the breed of a dog from a photograph using CNN-based transfer learning in PyTorch.

---

## Problem Statement

Given an image of a dog, predict its breed from a fixed set of classes.  This is a
supervised multi-class image classification problem.  The model must generalise to dog
photos taken under varied conditions — different backgrounds, lighting, and poses.

## Algorithm

Transfer learning with a pretrained Convolutional Neural Network (CNN).  The convolutional
backbone is initialised with ImageNet weights; only the final classification layer is
replaced and trained from scratch on the dog-breed dataset.

**Supported backbones**

| `--model_name`    | Params  | Notes                        |
|-------------------|---------|------------------------------|
| `efficientnet_b0` | ~5.3 M  | Default — best accuracy/size |
| `mobilenet_v2`    | ~3.4 M  | Fastest inference            |
| `resnet50`        | ~25.6 M | Highest capacity             |

## Why Transfer Learning?

Training a deep CNN from random weights requires millions of labelled images and days of
compute.  ImageNet-pretrained weights have already learned general visual features
(edges, textures, shapes) that transfer well to any photographic domain — including dogs.
Fine-tuning on a few thousand dog images is enough to achieve strong accuracy in minutes.

---

## Dataset Structure

The training pipeline accepts two formats automatically.

### Format A — Standard ImageFolder (recommended)

```
dataset/
├── train/
│   ├── golden_retriever/
│   │   ├── img001.jpg
│   │   └── ...
│   └── labrador_retriever/
│       └── ...
├── val/           ← optional; created automatically if absent
│   └── ...
└── test/          ← optional; created automatically if absent
    └── ...
```

If `val/` or `test/` are missing, the pipeline performs a **stratified in-memory split**
(70 % train / 15 % val / 15 % test) using `--seed` for reproducibility — no files are
moved or deleted.

### Format B — Kaggle CSV (auto-detected)

```
dataset/
├── train/          ← flat folder, one .jpg per image
│   ├── 000bec18….jpg
│   └── ...
├── test/           ← unlabelled (ignored during training)
└── labels.csv      ← columns: id, breed
```

When `labels.csv` is detected alongside a flat `train/` folder, images are automatically
copied into `dataset/_organized/train/<breed>/` before training begins.  This step runs
once; subsequent runs reuse the cached copy.

---

## Installation

```bash
pip install -r requirements.txt
```

PyTorch with CUDA (optional, for GPU training):

```bash
# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## Commands

### Train

```bash
python src/train.py \
    --data_dir dataset \
    --model_name efficientnet_b0 \
    --epochs 10 \
    --batch_size 32 \
    --lr 0.001 \
    --output_dir outputs
```

Switch backbone:

```bash
python src/train.py --data_dir dataset --model_name mobilenet_v2 --epochs 10
python src/train.py --data_dir dataset --model_name resnet50 --epochs 10
```

Full argument reference:

| Argument       | Default          | Description                        |
|----------------|------------------|------------------------------------|
| `--data_dir`   | *(required)*     | Root dataset directory             |
| `--model_name` | `efficientnet_b0`| CNN backbone                       |
| `--epochs`     | `10`             | Number of training epochs          |
| `--batch_size` | `32`             | Images per batch                   |
| `--lr`         | `0.001`          | Adam learning rate                 |
| `--output_dir` | `outputs`        | Where to save checkpoints & logs   |
| `--img_size`   | `224`            | Resize images to this resolution   |
| `--seed`       | `42`             | Random seed for reproducibility    |

### Evaluate

```bash
python src/evaluate.py \
    --data_dir dataset \
    --checkpoint outputs/best_model.pth \
    --class_names outputs/class_names.json \
    --model_name efficientnet_b0
```

Add `--per_class` to print accuracy for every breed:

```bash
python src/evaluate.py \
    --data_dir dataset \
    --checkpoint outputs/best_model.pth \
    --class_names outputs/class_names.json \
    --per_class
```

> **Note on auto-split**: if no `test/` folder exists, evaluate.py reproduces the same
> in-memory test split that was used during training.  Always pass the same `--seed`
> value (default `42`) that was used with train.py.

### Predict (single image)

```bash
python src/predict.py \
    --image_path sample_dog.jpg \
    --checkpoint outputs/best_model.pth \
    --class_names outputs/class_names.json \
    --model_name efficientnet_b0 \
    --top_k 5
```

---

## Outputs

After training, `outputs/` contains:

| File               | Description                                      |
|--------------------|--------------------------------------------------|
| `best_model.pth`   | Checkpoint saved at the epoch with highest val accuracy |
| `class_names.json` | `{index: breed_name}` mapping (120 classes)      |
| `history.csv`      | Per-epoch train/val loss and accuracy            |

---

## Example Terminal Output

### Training

```
Device : cuda
Model  : efficientnet_b0

Classes : 120
Train   : 7157 images
Val     : 1533 images
Test    : 1532 images

 Epoch  Train Loss  Train Acc  Val Loss  Val Acc
────────────────────────────────────────────────────────
     1      3.2841     0.2014    2.8103   0.3241 ✓
     2      2.5107     0.3892    2.2640   0.4508 ✓
    ...
    10      0.6213     0.8401    0.9872   0.7634 ✓

Best val accuracy : 0.7634  (76.34%)
Checkpoint        : outputs/best_model.pth

Test loss     : 0.9561
Test accuracy : 0.7712  (77.12%)
```

### Evaluation

```
Device : cuda

Test Results
  Samples  : 1532
  Loss     : 0.9561
  Accuracy : 0.7712  (77.12%)
```

### Prediction

```
Image           : sample_dog.jpg
Predicted Breed : golden_retriever
Confidence      : 94.73%

Top-5 Predictions
  Rank  Breed                                      Confidence
  ───────────────────────────────────────────────────────────
  1     golden_retriever                               94.73%
  2     labrador_retriever                              3.12%
  3     flat-coated_retriever                           1.05%
  4     chesapeake_bay_retriever                        0.68%
  5     curly-coated_retriever                          0.42%
```

---

## Common Issues & Fixes

| Problem | Fix |
|---------|-----|
| `FileNotFoundError: Dataset directory not found` | Check `--data_dir` path; use forward slashes or raw strings on Windows |
| `ValueError: Training set is empty` | Ensure images are `.jpg`/`.png`/`.jpeg`; verify the folder structure |
| `CUDA out of memory` | Reduce `--batch_size` (try 16 or 8) |
| Slow training on CPU | Add a GPU, or reduce `--img_size` to 128 and `--epochs` to 5 for a quick smoke-test |
| `FutureWarning` from `torch.load` | Upgrade to PyTorch ≥ 2.0; the code already passes `weights_only=True` |
| evaluate.py reports wrong accuracy | Make sure `--seed` matches the value used during `train.py` when using auto-split |
| Kaggle images not found during organize | Confirm `labels.csv` and `train/*.jpg` are under the same `--data_dir` |
| `num_workers` DataLoader warning on Windows | Already handled automatically (workers set to 0 on Windows) |




train.py — Entry to Exit

python src/train.py --data_dir . --epochs 10 ...
│
├── main()                          ← ENTRY POINT (train.py:95)
│   ├── parse_args()                   reads all --flags
│   ├── set_seed(42)                   reproducibility
│   │
│   ├── detect_and_prepare_data('.')   ← dataset_utils.py:170
│   │   ├── sees labels.csv + flat train/
│   │   ├── finds _organized/.done marker
│   │   └── returns '._organized'      (skips re-copying)
│   │
│   ├── get_dataloaders(...)           ← dataset_utils.py:202
│   │   ├── no val/ found → _split_from_source()
│   │   │   ├── ImageFolder('_organized/train')
│   │   │   ├── _stratified_split()    70/15/15 by class
│   │   │   └── wraps in SubsetWithTransform (train aug / val-test no aug)
│   │   └── returns train_loader, val_loader, test_loader, class_names
│   │
│   ├── saves class_names.json         outputs/class_names.json
│   │
│   ├── build_model('efficientnet_b0', 120)  ← model_utils.py:18
│   │   └── loads ImageNet weights, replaces classifier head → Linear(1280,120)
│   │
│   ├── [EPOCH LOOP]
│   │   ├── train_one_epoch()          forward + backward + optimizer step
│   │   ├── evaluate()   [val]         no_grad, loss + accuracy
│   │   └── if val_acc improved → saves outputs/best_model.pth
│   │
│   ├── saves outputs/history.csv
│   │
│   └── evaluate() [test]             loads best_model.pth, prints test accuracy
│
└── EXIT
evaluate.py — Entry to Exit

python src/evaluate.py --data_dir . --checkpoint outputs/best_model.pth ...
│
├── main()                          ← ENTRY POINT (evaluate.py:70)
│   ├── loads class_names.json         {0: 'affenpinscher', 1: 'afghan_hound', ...}
│   │
│   ├── detect_and_prepare_data('.')   same as train — returns '_organized'
│   │
│   ├── get_test_loader(...)           ← dataset_utils.py:237
│   │   ├── no test/ folder found
│   │   └── _split_from_source() with same seed → reproduces same 15% test split
│   │
│   ├── load_checkpoint(...)           ← model_utils.py:33
│   │   ├── build_model() with 120 classes
│   │   └── loads state_dict from best_model.pth
│   │
│   └── evaluate_dataset()
│       ├── model.eval() + no_grad
│       ├── accumulates loss, correct, total
│       └── prints loss + accuracy (+ per-class if --per_class)
│
└── EXIT
predict.py — Entry to Exit

python src/predict.py --image_path dog.jpg --checkpoint outputs/best_model.pth ...
│
├── main()                          ← ENTRY POINT (predict.py:100)
│   ├── load_class_names(json)         {0: 'breed', ...}
│   │
│   ├── load_checkpoint(...)           ← model_utils.py:33
│   │   └── builds model + loads weights
│   │
│   └── predict()                      ← predict.py:58
│       ├── PIL.Image.open(path).convert('RGB')
│       ├── Resize(224) → ToTensor → Normalize (ImageNet stats)
│       ├── model(tensor) → logits
│       ├── softmax → probabilities
│       └── torch.topk(probs, 5) → top-5 breeds + confidence scores
│       prints ranked results
│
└── EXIT
Key Files Each Script Touches
Script	Reads	Writes
train.py	_organized/train/	best_model.pth, class_names.json, history.csv
evaluate.py	_organized/train/ + best_model.pth + class_names.json	nothing
predict.py	single image + best_model.pth + class_names.json	nothing
Debugging Breakpoints to Set
What to check	File : Line
Dataset paths resolved correctly	dataset_utils.py:170 detect_and_prepare_data
Split sizes (train/val/test counts)	dataset_utils.py:108 _split_from_source
Model head shape	model_utils.py:18 build_model
Per-batch loss during training	train.py:52 train_one_epoch
Checkpoint save trigger	train.py:136 if improved
Image preprocessing	predict.py:58 predict

1. Activate your virtual environment


venv\Scripts\activate
2. Install dependencies


pip install -r requirements.txt
3. Train the model


python src/train.py --data_dir . --epochs 10 --batch_size 32 --output_dir outputs
This will auto-use the _organized/ folder we already created (120 breeds, 10,222 images), split it 70/15/15, train for 10 epochs, and print test accuracy at the end.

4. Evaluate on the test set


python src/evaluate.py --data_dir . --checkpoint outputs/best_model.pth --class_names outputs/class_names.json
5. Predict a single image


python src/predict.py --image_path train\000bec180eb18c7604dcecc8fe0dba07.jpg --checkpoint outputs/best_model.pth --class_names outputs/class_names.json
Tips for your setup:

You're on CPU, so each epoch will take a few minutes. To do a quick smoke-test first: --epochs 2 --batch_size 16
After training finishes, outputs/ will contain best_model.pth, class_names.json, and history.csv
Add --per_class to the evaluate command to see accuracy per breed

