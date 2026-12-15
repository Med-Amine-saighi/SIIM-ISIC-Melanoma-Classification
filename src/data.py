"""Build the training table from the 2020 and 2019 images.

Adding the ISIC 2019 data, mapping the 2020 diagnoses onto the 2019 classes and the fold
assignment follow the 1st-place solution by Qishen Ha, Bo Liu and Fuxu Liu
(https://github.com/haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution, MIT License).
The data are Chris Deotte's 256x256 JPEG datasets; their `tfrecord` column groups the 2020
images by patient, so every patient's images land in a single fold.
"""

from pathlib import Path

import pandas as pd

DIR_2020 = "jpeg-melanoma-256x256"
DIR_2019 = "jpeg-isic2019-256x256"

# The 9 target classes, in index order. The model predicts all 9; the melanoma score is the
# softmax probability of the melanoma class.
CLASSES = ["AK", "BCC", "BKL", "DF", "SCC", "VASC", "melanoma", "nevus", "unknown"]
MEL_IDX = CLASSES.index("melanoma")

# Deotte's 15 tfrecords of the 2020 data, grouped into 5 folds.
TFRECORD_TO_FOLD = {
    2: 0, 4: 0, 5: 0,
    1: 1, 10: 1, 13: 1,
    0: 2, 9: 2, 12: 2,
    3: 3, 8: 3, 11: 3,
    6: 4, 7: 4, 14: 4,
}

DIAGNOSIS_2020 = {
    "seborrheic keratosis": "BKL",
    "lichenoid keratosis": "BKL",
    "solar lentigo": "BKL",
    "lentigo NOS": "BKL",
    "cafe-au-lait macule": "unknown",
    "atypical melanocytic proliferation": "unknown",
}
DIAGNOSIS_2019 = {"NV": "nevus", "MEL": "melanoma"}


def _read(data_dir: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(data_dir / name / "train.csv")
    image_dir = data_dir / name / "train"
    df["path_jpeg"] = [str(image_dir / f"{image}.jpg") for image in df["image_name"]]
    return df


def load_train_df(data_dir) -> pd.DataFrame:
    """Return one row per training image with its path, fold (0-4) and target class index.

    `data_dir` holds the two datasets as `jpeg-melanoma-256x256/` and `jpeg-isic2019-256x256/`.
    """
    data_dir = Path(data_dir)

    df_2020 = _read(data_dir, DIR_2020)
    df_2020 = df_2020[df_2020["tfrecord"] != -1].reset_index(drop=True)  # duplicate images
    df_2020["diagnosis"] = df_2020["diagnosis"].replace(DIAGNOSIS_2020)
    df_2020["fold"] = df_2020["tfrecord"].map(TFRECORD_TO_FOLD)

    df_2019 = _read(data_dir, DIR_2019)
    df_2019["diagnosis"] = df_2019["diagnosis"].replace(DIAGNOSIS_2019)
    df_2019["fold"] = df_2019["tfrecord"] % 5

    df = pd.concat([df_2020, df_2019]).reset_index(drop=True)
    df["target"] = df["diagnosis"].map({name: i for i, name in enumerate(CLASSES)})
    unknown = sorted(df.loc[df["target"].isna(), "diagnosis"].unique())
    if unknown:
        raise ValueError(f"Diagnoses with no class: {unknown}")
    df["target"] = df["target"].astype(int)
    return df
