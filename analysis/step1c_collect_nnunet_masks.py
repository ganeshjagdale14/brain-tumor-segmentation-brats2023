"""
step1c_collect_nnunet_masks.py  -  gather the nnU-Net out-of-fold masks.

No inference: copies the out-of-fold predictions of the 5-fold cross-validation
for the 188 test patients, renamed to BraTS patient IDs. Also writes which fold predicted each
patient (needed by step2 for the missing-sequence test).

Usage:  python step1c_collect_nnunet_masks.py
Output: outputs/masks/nnunet/<patient_id>.nii.gz
        outputs/metrics/nnunet_case_fold.csv
"""
import glob
import json
import os
import shutil

import pandas as pd

import paths_config as P
import common as C


def main():
    case_to_pid = json.load(open(P.NN_CASE_MAP))
    pid_to_case = {v: k for k, v in case_to_pid.items()}
    wanted = set(C.read_case_list(P.CASES_NN))

    out_dir = os.path.join(P.MASK_DIR, "nnunet")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for fold, fdir in P.NN_FOLD_DIRS.items():
        vdir = os.path.join(fdir, "validation")
        for f in sorted(glob.glob(os.path.join(vdir, "*.nii.gz"))):
            case_id = os.path.basename(f).replace(".nii.gz", "")
            pid = case_to_pid.get(case_id)
            if pid in wanted:
                shutil.copy2(f, os.path.join(out_dir, f"{pid}.nii.gz"))
                rows.append({"patient_id": pid, "case_id": case_id, "fold": fold})

    df = pd.DataFrame(rows)
    dup = df["patient_id"].duplicated().sum()
    missing = sorted(wanted - set(df["patient_id"]))
    df.to_csv(os.path.join(P.METRIC_DIR, "nnunet_case_fold.csv"), index=False)
    print(f"Collected {df['patient_id'].nunique()} / {len(wanted)} patients "
          f"({dup} duplicates) -> {out_dir}")
    print(df.groupby("fold").size().rename("patients per fold").to_string())
    if missing:
        print(f"WARNING missing {len(missing)}: {missing[:5]}")
    assert set(pid_to_case) >= wanted, "Some test patients are not in case_id_mapping.json"


if __name__ == "__main__":
    main()
