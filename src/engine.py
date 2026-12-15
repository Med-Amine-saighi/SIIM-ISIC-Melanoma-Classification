"""One training epoch and one validation pass.

The loop structure follows Y. Nakama's PyTorch starter notebook
(https://www.kaggle.com/code/yasufuminakama/herbarium-2020-pytorch-resnet18-train).
"""

import logging
import time

import numpy as np
import torch

from utils import AverageMeter, time_since

log = logging.getLogger(__name__)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, epoch, max_grad_norm, print_freq):
    model.train()
    losses = AverageMeter()
    start = time.time()
    for step, (images, targets) in enumerate(loader):
        images, targets = images.to(device), targets.to(device)
        loss = criterion(model(images), targets)
        losses.update(loss.item(), targets.size(0))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
        if step % print_freq == 0 or step == len(loader) - 1:
            log.info(
                f"Epoch: [{epoch + 1}][{step}/{len(loader)}] "
                f"Elapsed {time_since(start, (step + 1) / len(loader))} "
                f"Loss: {losses.val:.4f}({losses.avg:.4f}) "
                f"Grad: {grad_norm:.4f} "
                f"LR: {scheduler.get_last_lr()[0]:.6f}"
            )
    return losses.avg


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Return the mean validation loss and the softmax probabilities, in loader order."""
    model.eval()
    losses = AverageMeter()
    probs = []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        losses.update(criterion(logits, targets).item(), targets.size(0))
        probs.append(logits.softmax(1).cpu().numpy())
    return losses.avg, np.concatenate(probs)
