"""Image-only classifier: a timm backbone with a new linear head over the 9 classes."""

import timm
from torch import nn


class MelanomaClassifier(nn.Module):
    def __init__(self, model_name: str = "efficientnet_b0", num_classes: int = 9, pretrained: bool = True):
        super().__init__()
        # The attribute is called `base_model` so that the 2022 checkpoints load unchanged.
        self.base_model = timm.create_model(model_name, pretrained=pretrained)
        in_features = self.base_model.classifier.in_features
        self.base_model.classifier = nn.Linear(in_features, num_classes)

    def forward(self, images):
        return self.base_model(images)
