import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import (
    resnet18,
    ResNet18_Weights
)


class FeatureExtractor(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        self.layer2_output = None
        self.layer3_output = None

        self.model.layer2.register_forward_hook(
            self._hook_layer2
        )

        self.model.layer3.register_forward_hook(
            self._hook_layer3
        )

        for param in self.model.parameters():
            param.requires_grad = False

        self.model.eval()

    def _hook_layer2(
        self,
        module,
        input,
        output
    ):
        self.layer2_output = output

    def _hook_layer3(
        self,
        module,
        input,
        output
    ):
        self.layer3_output = output

    def forward(
        self,
        x
    ):

        with torch.no_grad():

            _ = self.model(x)

        layer2 = self.layer2_output
        layer3 = self.layer3_output

        layer3 = F.interpolate(
            layer3,
            size=layer2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        features = torch.cat(
            [
                layer2,
                layer3
            ],
            dim=1
        )

        return features

    def extract_patch_embeddings(
        self,
        x
    ):

        feature_map = self.forward(x)

        B, C, H, W = feature_map.shape

        patches = feature_map.permute(
            0,
            2,
            3,
            1
        ).reshape(
            -1,
            C
        )

        return patches.cpu().numpy()