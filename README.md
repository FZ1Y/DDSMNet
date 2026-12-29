# DDSMNet

PyTorch code and trained weights for **DDSMNet: Difference-driven deformable semantic modulation network for building change detection**.

Please refer to the manuscript by Chuan Xu, Zeyu Fang, Zhiwei Ye, Yifan Wang, Mingqiang Guo, Dejun Xu and Liye Mei for the full method. A publication link and formal citation can be added after publication.

## Method and code

DDSMNet uses a shared [RMT](https://github.com/qhfan/RMT) encoder and three decoder modules:

| Paper name | Code | Role |
| --- | --- | --- |
| Bi-Temporal Difference Fusion Module (BDFM) | `models/neck/ddsmnet_decoder.py`: `BDFM` | Fuse absolute differences and paired features |
| Intra-level Deformable Enhancement Module (IDEM) | `IDEM` | Sample multiscale context within each level |
| Affine-guided Semantic Modulation Module (ASMM) | `ASMM` in `FPNNeck` | Refine lower-level changes with higher-level semantics |

The original training code used the internal names `MDFM`, `MSDA` and `GB`. Those names remain in layer attributes so the published weights load without remapping. The model entry point is `main_model.py` (`DDSMNet` or `ChangeDetection`). A compatibility import in `models/neck/FPN_simple_mdfm_gb.py` supports the original full-model checkpoint names.

## Setup

Python 3.10+ and PyTorch with CUDA are recommended for training. Install a PyTorch build appropriate for your hardware, then run:

```bash
pip install -r requirements.txt
git lfs pull
```

The three `.pth` files in `weights/` are Git LFS files. Each is a `state_dict` exported from the corresponding best validation checkpoint, without an optimizer or training dataset.

| Dataset | Weight | Original validation checkpoint |
| --- | --- | --- |
| LEVIR-CD | `weights/ddsmnet_run19.pth` | run 19, epoch 230 |
| WHU-CD | `weights/ddsmnet_run23.pth` | run 23, epoch 250 |
| SYSU-CD | `weights/ddsmnet_run24.pth` | run 24, epoch 69 |

## Data

Download the public LEVIR-CD, WHU-CD or SYSU-CD dataset from its official source and prepare paired RGB images and binary masks as follows. Matching files in `A`, `B` and `label` must share a basename; masks may be PNG even when the image is TIFF. Positive mask pixels denote change.

```text
DATASET_ROOT/
  train/{A,B,label}/
  val/{A,B,label}/
  test/{A,B,label}/
```

Images and masks are resized to 256 × 256 in the supplied scripts. RGB values are divided by 255. The images and datasets are not included in this repository.

## Usage

```bash
# Evaluate a trained checkpoint
python evaluate.py --data /path/to/LEVIR-CD --weights weights/ddsmnet_run19.pth

# Predict one before/after pair
python predict.py --before before.png --after after.png --weights weights/ddsmnet_run19.pth --output change.png

# Train a new model (paper settings: batch 32, 300 epochs, AdamW, LR 5e-4)
python train.py --data /path/to/LEVIR-CD --output runs/levir

# Fine tune an existing model
python train.py --data /path/to/LEVIR-CD --weights weights/ddsmnet_run19.pth --output runs/levir_finetune
```

`evaluate.py` reports precision, recall, F1, mean IoU, overall accuracy and Kappa from the full split. `train.py` saves the best validation checkpoint to `best.pth`. Training uses BCE (two-class cross entropy) plus Dice loss and an auxiliary loss on three decoder levels.

## Acknowledgment

The encoder source in `models/backbone/RMT/classfication_release/RMT.py` comes from the [RMT project](https://github.com/qhfan/RMT). Please cite RMT when using this encoder.
