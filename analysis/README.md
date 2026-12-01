# Analysis

These scripts turn the predictions of the three networks into the tables and
figures in `../results`. Paths are set in `paths_config.py` (through the
`BRATS_ROOT`, `nnUNet_raw` and `nnUNet_results` environment variables);
everything is written to `analysis/outputs/`.

| Step | Script | What it does |
|---|---|---|
| 1a | `step1a_export_2d_masks.py` | 2D U-Net predictions for the test patients (`--drop t1c` etc. for the missing-sequence test) |
| 1b | `step1b_export_3d_masks.py` | same for the 3D U-Net |
| 1c | `step1c_collect_nnunet_masks.py` | collects the nnU-Net out-of-fold predictions |
| 2 | `step2_nnunet_inference.py` | nnU-Net with a missing sequence (`--drop`), and inference time (`--timing 20`) |
| 3 | `step3_compute_metrics.py` | per-patient Dice and tumor volumes against the full reference |
| 4 | `step4_tables.py` | the four result tables (accuracy, reliability, missing sequences, volume agreement) |
| 5 | `step5_example_figures.py` | example figures for failures and volume errors |
| – | `qualitative_grid_*.py`, then `compose_qualitative_figure.py` | the accuracy figure |

`test_cases/` lists the 188 held-out test patients of each network. The 2D U-Net
and nnU-Net were tested on the same patients; the 3D U-Net has its own split
(saved in `unet3d/results/`).

The figures in `../results/figures` were made with

```bash
python step5_example_figures.py --fig failures --failure-pids BraTS-GLI-01509-000 BraTS-GLI-00530-000
python step5_example_figures.py --fig volume --volume-picks BraTS-GLI-01058-000:WT BraTS-GLI-00742-000:TC
```

Statistics: paired Wilcoxon signed-rank test for the 2D U-Net vs nnU-Net (same
patients), Mann-Whitney U test for pairs with the 3D U-Net, Holm correction
within each group of nine tests, and 2,000 bootstrap resamples for the CCC
confidence intervals.
