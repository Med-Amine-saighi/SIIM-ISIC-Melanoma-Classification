"""Train the image-only melanoma classifier on 5 folds and report the out-of-fold ROC AUC.

Examples:
    python src/train.py --data-dir input
    python src/train.py --data-dir /kaggle/input --folds 0 --debug
"""

import argparse
import logging
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from config import Config
from data import CLASSES, MEL_IDX, load_train_df
from dataset import MelanomaDataset, get_transforms
from engine import train_one_epoch, validate
from model import MelanomaClassifier
from utils import set_seed

log = logging.getLogger("train")


def melanoma_auc(targets, probs) -> float:
    """ROC AUC of melanoma vs rest, from the 9-class probabilities."""
    return roc_auc_score(targets == MEL_IDX, probs[:, MEL_IDX])


def make_loader(df, cfg: Config, train: bool) -> DataLoader:
    dataset = MelanomaDataset(df, get_transforms(cfg.image_size, train))
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=train, num_workers=cfg.num_workers)


def train_fold(df: pd.DataFrame, fold: int, cfg: Config, output_dir: Path, device, pretrained: bool) -> pd.DataFrame:
    """Train on the other folds, keep the epoch with the best validation AUC, return its predictions."""
    train_df, valid_df = df[df["fold"] != fold], df[df["fold"] == fold]
    if cfg.debug:
        train_df = train_df.sample(min(cfg.debug_samples, len(train_df)), random_state=cfg.seed)
        valid_df = valid_df.sample(min(cfg.debug_samples, len(valid_df)), random_state=cfg.seed)
    train_loader = make_loader(train_df, cfg, train=True)
    valid_loader = make_loader(valid_df, cfg, train=False)
    valid_targets = valid_df["target"].to_numpy()

    model = MelanomaClassifier(cfg.model_name, len(CLASSES), pretrained=pretrained).to(device)
    optimizer = Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.t_max, eta_min=cfg.eta_min)
    criterion = nn.CrossEntropyLoss()

    best_auc, best_probs = -1.0, None
    for epoch in range(cfg.epochs):
        start = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, epoch, cfg.max_grad_norm, cfg.print_freq
        )
        valid_loss, probs = validate(model, valid_loader, criterion, device)
        scheduler.step()
        auc = melanoma_auc(valid_targets, probs)
        log.info(
            f"Epoch {epoch + 1} - avg_train_loss: {train_loss:.4f}  avg_val_loss: {valid_loss:.4f}  "
            f"time: {time.time() - start:.0f}s"
        )
        log.info(f"Epoch {epoch + 1} - AUC: {auc:.4f}")
        if auc > best_auc:
            best_auc, best_probs = auc, probs
            log.info(f"Epoch {epoch + 1} - Save Best auc: {auc:.4f} Model")
            torch.save({"model": model.state_dict()}, output_dir / f"{cfg.model_name}_fold{fold}_best_AUC.pth")

    oof = valid_df[["image_name"]].copy()
    oof[CLASSES] = best_probs
    oof["target"] = valid_targets
    return oof


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("input"),
                        help="folder holding jpeg-melanoma-256x256/ and jpeg-isic2019-256x256/ (default: input)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="where checkpoints, oof.csv and train.log go (default: outputs)")
    parser.add_argument("--folds", type=int, nargs="+", help="folds to train (default: all 5)")
    parser.add_argument("--epochs", type=int, help=f"epochs per fold (default: {Config.epochs})")
    parser.add_argument("--debug", action="store_true",
                        help=f"train and validate on {Config.debug_samples} images per fold")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="start from random weights instead of ImageNet (offline checks)")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(debug=args.debug)
    if args.epochs is not None:
        cfg = replace(cfg, epochs=args.epochs)
    folds = args.folds if args.folds is not None else list(range(cfg.n_folds))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.output_dir / "train.log")],
    )
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_train_df(args.data_dir)
    oofs = []
    for fold in folds:
        log.info(f"========== fold: {fold} training ==========")
        oof = train_fold(df, fold, cfg, args.output_dir, device, pretrained=not args.no_pretrained)
        log.info(f"========== fold: {fold} result ==========")
        log.info(f"AUC: {melanoma_auc(oof['target'].to_numpy(), oof[CLASSES].to_numpy()):.4f}")
        oofs.append(oof)

    oof = pd.concat(oofs)
    log.info("========== CV ==========")
    log.info(f"Out-of-fold AUC: {melanoma_auc(oof['target'].to_numpy(), oof[CLASSES].to_numpy()):.4f}")
    oof.to_csv(args.output_dir / "oof.csv", index=False)


if __name__ == "__main__":
    main()
