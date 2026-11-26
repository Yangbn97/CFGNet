# CFGNet

Official PyTorch implementation of **“Prediction as Spatial Evidence: Gated Detail Propagation for Infrared Small Target Segmentation.”**

**Accepted by IEEE Transactions on Geoscience and Remote Sensing (TGRS).**

CFGNet is a coarse-to-fine gated network for infrared small target segmentation. It uses the preceding segmentation prediction as spatial evidence to control the propagation of high-resolution features, combining:

- **Prediction-Guided Gating (PGG)** for progressively selecting spatial details;
- a **Contrast-Context Gating Module (CCGM)** for distinguishing target contrast from background clutter; and
- **Resolution-Specific Supervision (RSS)** for assigning supervision targets to predictions at different decoding resolutions.

The model is evaluated on IRSTD-1k, NUDT-SIRST, NUAA-SIRST, and SIRST-UAVB.

<p align="center">
  <img src="imgs/overview.png" width="95%" alt="Overview of CFGNet">
</p>

## Highlights

- Coarse predictions guide the propagation of fine spatial features.
- Local contrast and contextual information jointly suppress clutter responses.
- Scale-specific supervision preserves small-target occupancy at coarse resolutions.
- An InfMAE encoder is fully fine-tuned with the progressive decoding network.

## Repository Structure

```text
CFGNet/
├── data_loader/
│   ├── dataset.py                 # Data loading and preprocessing
│   └── dataset_nuaa_sirst.py      # NUAA-SIRST cropping and preprocessing
├── imgs/                          # README assets
├── models/
│   ├── cfgnet.py                 # CFGNet and RSS objectives
│   ├── blocks.py                 # PGG, CCGM, and refinement blocks
│   ├── infmae.py                 # InfMAE architecture
│   └── infmae_backbone.py        # Feature extraction and pretrained weight loading
├── util/                          # Metrics, visualization, and utilities
├── train.py                       # Training and validation
├── infer.py                       # Evaluation and visualization
└── requirements.txt
```

## Environment

The experiments use Python 3.8, PyTorch 2.0.0, torchvision 0.15.1, and CUDA 11.8 on an NVIDIA RTX 4090 GPU.

Create an environment and install the dependencies:

```bash
conda create -n cfgnet python=3.8 -y
conda activate cfgnet
pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Run the following commands from the repository root.

## Required Pretrained Models

Download the Inf30 pretrained weights from the [official InfMAE repository](https://github.com/liufangcen/InfMAE) and place them under `checkpoints/`:

```text
checkpoints/
└── InfMAE_Inf30.pth               # InfMAE initialization weights
```

Use `--pretrain_path` if the file is stored elsewhere. Training initializes the encoder from these weights and fine-tunes it jointly with the decoder.

Evaluation requires a trained CFGNet checkpoint containing the complete model. InfMAE initialization weights and trained CFGNet checkpoints are not bundled with this repository.

## Data Preparation

### Datasets

The paper reports experiments on:

- **IRSTD-1k**;
- **NUDT-SIRST**;
- **NUAA-SIRST**; and
- **SIRST-UAVB**.

Use the official training and validation splits for each dataset.

### Directory Layout

The examples use the following dataset organization:

```text
datasets/<DatasetName>/
├── images/                        # Infrared images
├── masks/                         # Binary ground-truth masks
└── img_idx/
    ├── trainval.txt               # Training split
    └── test.txt                   # Validation split
```

Each split-list line contains either a sample identifier, with or without its extension, or an image path followed by a mask path. Adjust `--train_list` and `--val_list` to the official split filenames. Image and mask directories can be specified through the corresponding command-line options.

## Training

To train on SIRST-UAVB with the default paths:

```bash
python train.py
```

To select a dataset explicitly:

```bash
DATASET=IRSTD-1k

python train.py \
  --root datasets/${DATASET} \
  --train_list datasets/${DATASET}/img_idx/trainval.txt \
  --val_list datasets/${DATASET}/img_idx/test.txt \
  --pretrain_path checkpoints/InfMAE_Inf30.pth \
  --save_dir outputs/${DATASET}
```

Set `DATASET` to `IRSTD-1k`, `NUDT-SIRST`, `NUAA-SIRST`, or `SIRST-UAVB`, and use the corresponding split files.

## Evaluation

Set `--resume` to the trained CFGNet checkpoint to evaluate. The example below assumes that it is stored at `checkpoints/CFGNet_SIRST-UAVB.pth`:

```bash
python infer.py \
  --root datasets/SIRST-UAVB \
  --val_list datasets/SIRST-UAVB/img_idx/test.txt \
  --resume checkpoints/CFGNet_SIRST-UAVB.pth \
  --compute_metrics \
  --save_dir outputs/SIRST-UAVB_eval
```

Add `--vis_mode all` to the command above to save per-image visualizations.

## Main Results

The following results are reported in the paper. IoU, F1, nIoU, and Pd are percentages; Fa is scaled by `10^6`.

| Dataset | IoU | F1 | nIoU | Pd | Fa (×10⁶) |
|---|---:|---:|---:|---:|---:|
| IRSTD-1k | 72.13 | 83.81 | 68.76 | 94.28 | 5.52 |
| NUDT-SIRST | 91.47 | 95.55 | 92.12 | 97.88 | 11.74 |
| NUAA-SIRST | 77.60 | 87.39 | 79.64 | 97.34 | 19.54 |
| SIRST-UAVB | 88.54 | 93.92 | 89.46 | 94.52 | 0.34 |

## Citation

If you find this work useful, please cite:

```bibtex
@article{yang2026cfgnet,
  title   = {Prediction as Spatial Evidence: Gated Detail Propagation for Infrared Small Target Segmentation},
  author  = {Yang, Bingnan and Wei, Shiqing and Zhang, Zhili and Zhang, Zhan and Zhang, Mi and Gong, Jianya},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {Accepted for publication}
}
```

## Acknowledgments

We thank the authors of [InfMAE](https://github.com/liufangcen/InfMAE) for providing the encoder implementation and pretrained weights. Third-party sources and licensing terms are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contact

For questions about the code or paper, please open a GitHub issue or contact:

- **Bingnan Yang** — `bingnan.yang@upc.edu.cn`
- **Zhili Zhang** — `zhangzhili@nudt.edu.cn`

