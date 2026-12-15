"""Seeding, timing and running averages."""

import math
import os
import random
import time

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)


class AverageMeter:
    """Running average of a value weighted by batch size."""

    def __init__(self):
        self.val = self.sum = self.count = self.avg = 0.0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def _minutes(seconds: float) -> str:
    m = math.floor(seconds / 60)
    return f"{m}m {int(seconds - m * 60)}s"


def time_since(start: float, fraction_done: float) -> str:
    """Elapsed time and estimated remaining time, e.g. '1m 5s (remain 3m 2s)'."""
    elapsed = time.time() - start
    remaining = elapsed / fraction_done - elapsed
    return f"{_minutes(elapsed)} (remain {_minutes(remaining)})"
