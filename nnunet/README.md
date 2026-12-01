# nnU-Net

nnU-Net v2 was used as provided, in its `3d_fullres` configuration with
5-fold cross-validation and 250 epochs per fold (`nnUNetTrainer_250epochs`,
one of the trainers that come with nnU-Net). Nothing in the network or the
training was changed.

## Steps

Set the three folders nnU-Net expects (Windows: `set` instead of `export`):

```bash
export BRATS_ROOT=/path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

1. Convert the data (copies the files, the original data is not changed):

   ```bash
   python prepare_dataset.py
   ```

2. Plan and preprocess:

   ```bash
   nnUNetv2_plan_and_preprocess -d 1 -c 3d_fullres --verify_dataset_integrity
   ```

3. Train the five folds (`--npz` keeps the validation predictions, `--c` resumes
   an interrupted fold):

   ```bash
   nnUNetv2_train 1 3d_fullres 0 -tr nnUNetTrainer_250epochs --npz
   nnUNetv2_train 1 3d_fullres 1 -tr nnUNetTrainer_250epochs --npz
   nnUNetv2_train 1 3d_fullres 2 -tr nnUNetTrainer_250epochs --npz
   nnUNetv2_train 1 3d_fullres 3 -tr nnUNetTrainer_250epochs --npz
   nnUNetv2_train 1 3d_fullres 4 -tr nnUNetTrainer_250epochs --npz
   ```

The evaluation uses the out-of-fold predictions in each `fold_k/validation`
folder, so every patient is predicted by a model that did not see it during
training. `../analysis/step1c_collect_nnunet_masks.py` collects them for the
188 test patients.

`plot_training_curve.py` draws the loss and pseudo-Dice curves from a fold's
training log.
