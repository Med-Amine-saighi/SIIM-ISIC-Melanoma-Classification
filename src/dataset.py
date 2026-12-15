"""Image dataset and augmentations."""

import albumentations as A
import cv2
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MelanomaDataset(Dataset):
    """Returns `(image, target)`: a normalised 3xHxW float tensor and the class index."""

    def __init__(self, df, transform):
        self.paths = df["path_jpeg"].to_numpy()
        self.targets = df["target"].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = cv2.imread(self.paths[index])
        if image is None:
            raise FileNotFoundError(self.paths[index])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = self.transform(image=image)["image"]
        return image, torch.tensor(self.targets[index], dtype=torch.long)


def get_transforms(size: int, train: bool) -> A.Compose:
    steps = [A.Resize(size, size), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    if train:
        steps += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=180, p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=45, p=0.5),
        ]
    return A.Compose(steps + [ToTensorV2()])
