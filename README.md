# Brain tumor segmentation on BraTS 2023: 2D U-Net, 3D U-Net and nnU-Net

This repository has the code for my work on glioma segmentation in
multi-parametric MRI. It uses the BraTS 2023 adult glioma dataset (1,251
patients, four MRI sequences: T1n, T1c, T2w and FLAIR) and segments the three
standard tumor regions: whole tumor (WT), tumor core (TC) and enhancing tumor (ET).

I trained three networks that see an increasing amount of context:

- a **2D U-Net**, which segments one axial slice at a time,
- a **3D U-Net**, which works on 128 × 128 × 128 patches and sees the neighboring slices,
- **nnU-Net** (v2, `3d_fullres`), which configures its own 3D network and training.

Besides the usual Dice score, I looked at things that matter when a model is
used on real patients: how often it fails on a patient, what happens when an
MRI sequence is missing, and whether the tumor volume it predicts agrees with
the reference volume.

## Results

Each network was evaluated on 188 held-out test patients.

| Network | Parameters | Dice WT | Dice TC | Dice ET | TC failures* | TC volume CCC | Time / patient |
|---|---|---|---|---|---|---|---|
| 2D U-Net | 7.8 M | 0.912 | 0.861 | 0.836 | 8.0 % | 0.885 | 0.5 s |
| 3D U-Net | 15.0 M | 0.935 | 0.895 | 0.871 | 4.8 % | 0.858 | 1.3 s |
| nnU-Net | 31.2 M | 0.936 | 0.909 | 0.871 | 2.7 % | 0.974 | 1.4 s |

\* patients with a tumor-core Dice below 0.5. CCC = Lin's concordance correlation
coefficient between predicted and reference volume. Time measured on one NVIDIA RTX 5090.

What I found:

- Going from slices to volumes (2D → 3D U-Net) gives most of the gain in Dice.
- The 2D U-Net sometimes labels the whole tumor core as edema; the 3D networks
  rarely do, so the number of failed patients drops.
- A higher Dice does not always mean a better volume: the 3D U-Net has a lower
  tumor-core CCC than the 2D U-Net because of a few large under-segmentations.
  nnU-Net gives the closest volumes.
- All three networks depend on T1c for the tumor core and on FLAIR for the
  whole tumor (see `results/tables/missing_sequence.csv`).

![Example predictions](results/figures/fig_accuracy.png)

All tables are in [`results/tables`](results/tables) and the figures, including
the training curves, in [`results/figures`](results/figures).

## Repository structure

```
unet2d/      2D U-Net: model, data loading, training, evaluation, single-case prediction
unet3d/      3D U-Net: same structure, sliding-window inference
nnunet/      data conversion and the commands used for nnU-Net
analysis/    per-patient metrics, statistics, result tables and figures
results/     final tables (CSV) and figures
```

## Setup

```bash
conda create -n brats python=3.11
conda activate brats
pip install -r requirements.txt
```

Install the PyTorch build that matches your GPU from [pytorch.org](https://pytorch.org).

The data is not included. Download the BraTS 2023 adult glioma training data
(ASNR-MICCAI-BraTS2023-GLI) from [Synapse](https://www.synapse.org/brats2023)
and point the code to it:

```bash
export BRATS_ROOT=/path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData
```

(On Windows use `set BRATS_ROOT=...`, or edit `DATA_ROOT` in the `config.py` files.)

## How to run

**2D U-Net**

```bash
cd unet2d
python train.py
python evaluate.py --checkpoint outputs/checkpoints/best_model.pth --split test
```

**3D U-Net**

```bash
cd unet3d
python train.py            # resumes automatically from the latest checkpoint
python evaluate.py
```

**nnU-Net**: see [`nnunet/README.md`](nnunet/README.md).

**Tables and figures**: see [`analysis/README.md`](analysis/README.md).

## Training details

| | 2D U-Net | 3D U-Net | nnU-Net |
|---|---|---|---|
| Input | axial slice, 4 × 240 × 240 | patch, 4 × 128³ | patch, 4 × 128³ |
| Normalization / activation | BatchNorm, ReLU | InstanceNorm, LeakyReLU | InstanceNorm, LeakyReLU |
| Loss | Dice + cross-entropy | Dice + cross-entropy | Dice + cross-entropy (deep supervision) |
| Optimizer | Adam, lr 1e-4 | AdamW, lr 1e-4 | SGD, poly schedule |
| Batch size | 8 | 2 | 2 |
| Data split | 70 / 15 / 15 % | 70 / 15 / 15 % | 5-fold cross-validation |

Notes:

- The 2D U-Net is trained on axial slices 15–139; at test time the other
  slices are set to background.
- For the 2D U-Net, the training loss of epochs 5–62 was not logged (the
  notebook output was lost), so that part of its loss curve is missing. The
  validation Dice of those epochs comes from the saved checkpoints.
- Model weights are not included because of their size.

## Acknowledgements

This work was done at the Department of Instrumentation and Control
Engineering, COEP Technological University, Pune, under the supervision of
Dr. Uttam M. Chaskar.

Data: BraTS 2023 adult glioma challenge (Menze et al., IEEE TMI 2015; Bakas et
al., Sci. Data 2017; Baid et al., arXiv:2107.02314). Methods: U-Net
(Ronneberger et al., 2015), 3D U-Net (Çiçek et al., 2016), nnU-Net (Isensee et
al., Nature Methods 2021).

## Contact

Ganesh Jagdale · jagdalegt25.instru@coeptech.ac.in
