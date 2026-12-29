# DDSMNet

* The PyTorch implementation for the manuscript **"Difference-Driven Deformable Semantic Modulation Network for Building Change Detection"** by Chuan Xu, Zeyu Fang, Zhiwei Ye, Yifan Wang, Mingqiang Guo, Dejun Xu, and Liye Mei.
* DDSMNet uses a shared RMT encoder and three decoder modules: Bi-Temporal Difference Fusion Module (BDFM), Intra-level Deformable Enhancement Module (IDEM), and Affine-guided Semantic Modulation Module (ASMM).

# Requirements

* Python 3.10 or later
* PyTorch with CUDA is recommended for training
* Install the remaining packages with `pip install -r requirements.txt`
* Install [Git LFS](https://git-lfs.com/) and run `git lfs pull` after cloning to download the trained weights

# Datasets Preparation

Download the datasets from their source pages:

* [LEVIR-CD](https://github.com/justchenhao/LEVIR)
* [WHU-CD](https://gpcv.whu.edu.cn/data/building_dataset.html) (see the building change detection dataset on the page)
* [SYSU-CD](https://github.com/liumency/SYSU-CD)

Prepare each dataset with the same train, validation, and test partitions used in the manuscript. The scripts expect this directory structure:

```text
dataset-path/
├── train/
│   ├── A/
│   ├── B/
│   └── label/
├── val/
│   ├── A/
│   ├── B/
│   └── label/
└── test/
    ├── A/
    ├── B/
    └── label/
```

`A` contains images from the earlier date, `B` contains images from the later date, and `label` contains binary change masks. Corresponding files must share the same basename. The scripts resize images and masks to 256 × 256 pixels.

# Trained Weights

* LEVIR-CD: [DDSMNet_LEVIR-CD.pth](weights/DDSMNet_LEVIR-CD.pth)
* WHU-CD: [DDSMNet_WHU-CD.pth](weights/DDSMNet_WHU-CD.pth)
* SYSU-CD: [DDSMNet_SYSU-CD.pth](weights/DDSMNet_SYSU-CD.pth)

The weights are stored with Git LFS. They are PyTorch `state_dict` files and can be loaded by the scripts below.

# Train

* `python train.py --data dataset-path --output runs/ddsmnet`
* To fine tune: `python train.py --data dataset-path --weights weights/DDSMNet_LEVIR-CD.pth --output runs/ddsmnet_finetune`

# Test

* `python evaluate.py --data dataset-path --weights weights/DDSMNet_LEVIR-CD.pth`

# Prediction

* `python predict.py --before before.png --after after.png --weights weights/DDSMNet_LEVIR-CD.pth --output change.png`

# Citation

This manuscript is prepared for the *Journal of Applied Remote Sensing* (JARS). Publication details will be added when available. If you use this work, please cite it as:

```bibtex
@article{xu2026ddsmnet,
  title={Difference-Driven Deformable Semantic Modulation Network for Building Change Detection},
  author={Xu, Chuan and Fang, Zeyu and Ye, Zhiwei and Wang, Yifan and Guo, Mingqiang and Xu, Dejun and Mei, Liye},
  journal={Journal of Applied Remote Sensing},
  year={2026},
  note={Manuscript; publication details pending}
}
```

# Acknowledgment

The encoder implementation is based on [RMT: Retentive Networks Meet Vision Transformers](https://github.com/qhfan/RMT).
