# SIIM-ISIC Melanoma Classification

Melanoma detection in dermoscopic images with EfficientNet-B0 (PyTorch), trained on ISIC 2019 + 2020
data: 5-fold out-of-fold ROC AUC 0.955. A post-competition learning project in which I rebuilt the
winning team's recipe in my own pipeline.

## Problem

The [SIIM-ISIC Melanoma Classification](https://www.kaggle.com/c/siim-isic-melanoma-classification)
competition (Kaggle, 2020) asks for the probability that a skin-lesion image shows melanoma, scored
with ROC AUC. The data are very imbalanced: 584 of the 33,126 images in the 2020 training set (1.76%)
are melanoma. I worked on it in August 2022, after the competition had closed, so there is no
leaderboard rank.

## Approach

- **More positives:** the 2020 images are combined with the ISIC 2019 images (25,331 images, 4,522
  of them melanoma), all at 256×256. Duplicate 2020 images are dropped.
- **9-class target:** the 2020 diagnoses are mapped onto the 2019 scheme, giving 9 classes (AK, BCC,
  BKL, DF, SCC, VASC, melanoma, nevus, unknown). The model learns all 9; the melanoma score is the
  softmax probability of the melanoma class.
- **Leak-free validation:** 5 folds. The 2020 images keep Chris Deotte's patient-isolated, stratified
  folds (all images of a patient in one fold); the 2019 images are assigned by `tfrecord % 5`.
- **Model:** EfficientNet-B0 (timm, ImageNet weights) with a 9-way linear head and cross-entropy loss.
- **Training:** 15 epochs per fold, batch 128, Adam (lr 1e-4, weight decay 1e-4), cosine annealing
  (T_max 10), flips, rotations and shift-scale-rotate. Each fold keeps its best-AUC epoch. Runs were
  tracked with Weights & Biases.
- **Interpretability:** class activation maps (CAM) from the fold-0 model.

![Class activation maps](figures/cam_fold0.png)

*CAM of the fold-0 model on five validation images, all of class 8 ("unknown") and all predicted
correctly.*

## Results

| Melanoma vs rest, ROC AUC | |
|---|---|
| Out-of-fold, all 5 folds | **0.955** |
| Per fold (0 to 4) | 0.956, 0.950, 0.957, 0.955, 0.961 |

Measured on the combined 2019 + 2020 validation folds, at each fold's best epoch. The 2019 images
are easier and much richer in melanoma, so this score is **not comparable to the competition
leaderboard**. The full training log (about 6.8 hours on one Tesla P100) is in
[`results/train_log_2022-08-16.txt`](results/train_log_2022-08-16.txt).

## Credits

- **1st-place solution** by Qishen Ha, Bo Liu and Fuxu Liu
  ([paper](https://arxiv.org/abs/2010.05351),
  [code](https://github.com/haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution), MIT
  License). Adding the 2019 data, the mapping to 9 diagnosis classes, the 2019 fold assignment and
  the metadata preprocessing all come from their code, which the notebook reuses closely.
- **Chris Deotte**: the preprocessed 256×256 datasets
  ([2020](https://www.kaggle.com/datasets/cdeotte/jpeg-melanoma-256x256),
  [2019](https://www.kaggle.com/datasets/cdeotte/jpeg-isic2019-256x256)) and their patient-isolated
  folds.
- **Y. Nakama**: the training-loop skeleton, from his
  [PyTorch starter notebook](https://www.kaggle.com/code/yasufuminakama/herbarium-2020-pytorch-resnet18-train).

My work: assembling these pieces into one pipeline, training and evaluating it on 5 folds, the CAM
visualisation, and the `src/` package.

## How to run

[`notebooks/melanoma-efficientnet-b0-train.ipynb`](notebooks/melanoma-efficientnet-b0-train.ipynb)
is the Kaggle run behind the result above; it uses Kaggle input paths and runs on Kaggle with the two
datasets attached. `src/` is a script version of the same pipeline:

```bash
pip install -r requirements.txt
# Download the data (needs a Kaggle API token)
kaggle datasets download -d cdeotte/jpeg-melanoma-256x256 -p input/jpeg-melanoma-256x256 --unzip
kaggle datasets download -d cdeotte/jpeg-isic2019-256x256 -p input/jpeg-isic2019-256x256 --unzip
# Train the 5 folds (a GPU is strongly recommended); add --debug for a quick check on 300 images
python src/train.py --data-dir input
```

On Kaggle, attach both datasets and pass `--data-dir /kaggle/input`. Checkpoints, out-of-fold
predictions and the log are written to `outputs/`.
