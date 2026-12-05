"""CPU-friendly U-Net wrapper for multi-band Sentinel-2 forest segmentation."""

import segmentation_models_pytorch as smp
import torch.nn as nn


def build_unet(
    encoder_name: str = "mobilenet_v2",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 5,
    classes: int = 1,
) -> nn.Module:
    """Create a U-Net segmentation model.

    We use MobileNetV2 as the default encoder because it has ~2.5M parameters,
    making both training and sliding-window inference fast on CPU while still
    benefiting from ImageNet-pretrained feature extractors (adapted to 5 channels).
    """
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
