"""Training settings: the values of the logged Kaggle run (August 2022)."""

from dataclasses import dataclass


@dataclass
class Config:
    model_name: str = "efficientnet_b0"
    image_size: int = 256
    n_folds: int = 5
    epochs: int = 15
    batch_size: int = 128
    lr: float = 1e-4
    weight_decay: float = 1e-4
    # CosineAnnealingLR as in the logged run. With T_max=10 over 15 epochs the learning
    # rate reaches eta_min at epoch 10 and then rises again for the last 5 epochs.
    t_max: int = 10
    eta_min: float = 5e-5
    max_grad_norm: float = 1000.0
    seed: int = 42
    num_workers: int = 4
    print_freq: int = 100
    debug: bool = False
    debug_samples: int = 300  # train and validation images per fold in debug mode
