"""
Dual-Stream ResNet-50 + FPN Backbone for CausalFusion-DA
========================================================

File 05 of the CausalFusion-DA implementation.

This module implements the paper's modality-specific feature extractor:

    RGB image    -> ResNet-50 C2..C5 -> FPN -> P2..P5
    Thermal image-> ResNet-50 C2..C5 -> FPN -> P2..P5

The two streams have identical topology but DO NOT share parameters.  This
matches the paper's design goal: preserve modality-specific statistics while
projecting both sensing pathways into a common channel dimension for PSIR,
CEGF and the detector.

Input
-----
A float tensor in [0, 1] with shape [N, 3, H, W].

Output
------
A dictionary with keys:
    "P2", "P3", "P4", "P5"
Each tensor has shape [N, feature_dim, H_l, W_l].

Notes
-----
- Thermal inputs are expected to have already been converted to 3 channels by
  the paired dataset loader.
- FrozenBatchNorm2d is used by default because paired RGB-T UDA commonly uses
  small detector batch sizes.
- Image normalization is intentionally NOT done in this file.  It belongs to
  the detector-level transform so RGB and thermal preprocessing can remain
  explicit and reproducible.
- The module never downloads weights during import.  Pretrained ImageNet
  weights are requested only when the constructor is called with
  ``pretrained=True``.

Python: >= 3.10
PyTorch / torchvision: recent stable releases
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

try:
    from torchvision.models import ResNet50_Weights, resnet50
    from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork
    from torchvision.ops.misc import FrozenBatchNorm2d
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "CausalFusion_DA_backbone.py requires torchvision with "
        "ResNet-50 and FeaturePyramidNetwork support."
    ) from exc


FPN_LEVELS: Tuple[str, ...] = ("P2", "P3", "P4", "P5")
RESNET_STAGE_CHANNELS: Tuple[int, ...] = (256, 512, 1024, 2048)


@dataclass
class BackboneConfig:
    """Configuration for one modality-specific ResNet-50 + FPN stream."""

    out_channels: int = 256
    pretrained: bool = True
    trainable_layers: int = 5
    frozen_batch_norm: bool = True

    def validate(self) -> None:
        if self.out_channels <= 0:
            raise ValueError("out_channels must be positive.")
        if not 0 <= self.trainable_layers <= 5:
            raise ValueError(
                "trainable_layers must be in [0, 5], where 5 means all "
                "ResNet stages are trainable."
            )


def _validate_input(x: Tensor, name: str) -> None:
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if x.ndim != 4:
        raise ValueError(
            f"{name} must have shape [N,3,H,W], got {tuple(x.shape)}."
        )
    if x.shape[1] != 3:
        raise ValueError(
            f"{name} must have 3 channels, got {x.shape[1]}."
        )
    if x.shape[0] < 1:
        raise ValueError(f"{name} batch size must be >= 1.")
    if x.shape[-2] < 32 or x.shape[-1] < 32:
        raise ValueError(
            f"{name} spatial size is too small for ResNet/FPN: "
            f"{tuple(x.shape[-2:])}. Use at least 32x32."
        )
    if not x.is_floating_point():
        raise TypeError(
            f"{name} must be floating point. Convert images to [0,1] floats."
        )
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"{name} contains NaN or Inf values.")


def _freeze_resnet_stages(
    backbone: nn.Module,
    trainable_layers: int,
) -> None:
    """Freeze early ResNet stages following torchvision's 0..5 convention.

    Trainable order from deepest to shallowest:
        layer4, layer3, layer2, layer1, stem
    """
    layers_to_train = []

    if trainable_layers >= 1:
        layers_to_train.append("layer4")
    if trainable_layers >= 2:
        layers_to_train.append("layer3")
    if trainable_layers >= 3:
        layers_to_train.append("layer2")
    if trainable_layers >= 4:
        layers_to_train.append("layer1")
    if trainable_layers >= 5:
        layers_to_train.extend(["conv1", "bn1"])

    for name, parameter in backbone.named_parameters():
        if not any(name.startswith(prefix) for prefix in layers_to_train):
            parameter.requires_grad_(False)


class ResNet50FeatureBody(nn.Module):
    """Expose C2--C5 feature maps from a ResNet-50 encoder."""

    def __init__(
        self,
        *,
        pretrained: bool,
        trainable_layers: int,
        frozen_batch_norm: bool,
    ) -> None:
        super().__init__()

        norm_layer = FrozenBatchNorm2d if frozen_batch_norm else nn.BatchNorm2d
        weights = ResNet50_Weights.DEFAULT if pretrained else None

        self.backbone = resnet50(
            weights=weights,
            norm_layer=norm_layer,
        )
        _freeze_resnet_stages(
            self.backbone,
            trainable_layers=trainable_layers,
        )

    def forward(self, x: Tensor) -> "OrderedDict[str, Tensor]":
        b = self.backbone

        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)

        c2 = b.layer1(x)
        c3 = b.layer2(c2)
        c4 = b.layer3(c3)
        c5 = b.layer4(c4)

        return OrderedDict(
            (
                ("C2", c2),
                ("C3", c3),
                ("C4", c4),
                ("C5", c5),
            )
        )


class ResNet50FPNStream(nn.Module):
    """One non-shared sensing stream with ResNet-50 C2..C5 + FPN P2..P5."""

    def __init__(
        self,
        config: Optional[BackboneConfig] = None,
    ) -> None:
        super().__init__()

        self.config = config or BackboneConfig()
        self.config.validate()

        self.body = ResNet50FeatureBody(
            pretrained=self.config.pretrained,
            trainable_layers=self.config.trainable_layers,
            frozen_batch_norm=self.config.frozen_batch_norm,
        )

        self.fpn = FeaturePyramidNetwork(
            in_channels_list=list(RESNET_STAGE_CHANNELS),
            out_channels=self.config.out_channels,
        )

        self.out_channels = self.config.out_channels

    def forward(self, x: Tensor) -> "OrderedDict[str, Tensor]":
        _validate_input(x, "x")

        c_features = self.body(x)
        fpn_in = OrderedDict(
            (
                ("0", c_features["C2"]),
                ("1", c_features["C3"]),
                ("2", c_features["C4"]),
                ("3", c_features["C5"]),
            )
        )
        pyramid = self.fpn(fpn_in)

        expected = ("0", "1", "2", "3")
        if tuple(pyramid.keys()) != expected:
            raise RuntimeError(
                "Unexpected FPN output keys. "
                f"Expected {expected}, got {tuple(pyramid.keys())}."
            )

        return OrderedDict(
            (
                ("P2", pyramid["0"]),
                ("P3", pyramid["1"]),
                ("P4", pyramid["2"]),
                ("P5", pyramid["3"]),
            )
        )


class DualStreamBackbone(nn.Module):
    """Independent RGB and thermal ResNet-50/FPN encoders.

    No parameters are shared between the two streams.  The returned feature
    dictionaries have identical keys and channel dimensions.
    """

    def __init__(
        self,
        *,
        out_channels: int = 256,
        pretrained: bool = True,
        trainable_layers: int = 5,
        frozen_batch_norm: bool = True,
    ) -> None:
        super().__init__()

        cfg_rgb = BackboneConfig(
            out_channels=out_channels,
            pretrained=pretrained,
            trainable_layers=trainable_layers,
            frozen_batch_norm=frozen_batch_norm,
        )
        cfg_t = BackboneConfig(
            out_channels=out_channels,
            pretrained=pretrained,
            trainable_layers=trainable_layers,
            frozen_batch_norm=frozen_batch_norm,
        )

        self.rgb_stream = ResNet50FPNStream(cfg_rgb)
        self.thermal_stream = ResNet50FPNStream(cfg_t)

        self.out_channels = out_channels
        self.fpn_levels = FPN_LEVELS

        self._assert_no_parameter_sharing()

    def _assert_no_parameter_sharing(self) -> None:
        """Fail fast if any trainable tensor is accidentally shared."""
        rgb_param_ids = {
            id(p)
            for p in self.rgb_stream.parameters()
        }
        t_param_ids = {
            id(p)
            for p in self.thermal_stream.parameters()
        }
        overlap = rgb_param_ids & t_param_ids

        if overlap:
            raise RuntimeError(
                "RGB and thermal streams unexpectedly share parameters."
            )

    def forward(
        self,
        rgb: Tensor,
        thermal: Tensor,
    ) -> Tuple["OrderedDict[str, Tensor]", "OrderedDict[str, Tensor]"]:
        _validate_input(rgb, "rgb")
        _validate_input(thermal, "thermal")

        if rgb.shape[0] != thermal.shape[0]:
            raise ValueError(
                f"RGB/T batch size mismatch: "
                f"{rgb.shape[0]} vs {thermal.shape[0]}."
            )
        if rgb.shape[-2:] != thermal.shape[-2:]:
            raise ValueError(
                "RGB/T images must be spatially aligned before the backbone. "
                f"Got {tuple(rgb.shape[-2:])} and "
                f"{tuple(thermal.shape[-2:])}."
            )

        rgb_features = self.rgb_stream(rgb)
        thermal_features = self.thermal_stream(thermal)

        if tuple(rgb_features.keys()) != FPN_LEVELS:
            raise RuntimeError(
                f"RGB FPN keys differ from expected {FPN_LEVELS}."
            )
        if tuple(thermal_features.keys()) != FPN_LEVELS:
            raise RuntimeError(
                f"Thermal FPN keys differ from expected {FPN_LEVELS}."
            )

        for level in FPN_LEVELS:
            fr = rgb_features[level]
            ft = thermal_features[level]

            if fr.shape != ft.shape:
                raise RuntimeError(
                    f"RGB/T feature-shape mismatch at {level}: "
                    f"{tuple(fr.shape)} vs {tuple(ft.shape)}."
                )
            if fr.shape[1] != self.out_channels:
                raise RuntimeError(
                    f"Unexpected channel count at {level}: "
                    f"{fr.shape[1]} vs configured {self.out_channels}."
                )

        return rgb_features, thermal_features


def count_parameters(
    module: nn.Module,
    *,
    trainable_only: bool = False,
) -> int:
    """Count model parameters for the efficiency table."""
    if trainable_only:
        return sum(
            p.numel()
            for p in module.parameters()
            if p.requires_grad
        )
    return sum(p.numel() for p in module.parameters())


def feature_shapes(
    features: Mapping[str, Tensor],
) -> Dict[str, Tuple[int, ...]]:
    """Return JSON/log-friendly feature shapes."""
    return {
        name: tuple(tensor.shape)
        for name, tensor in features.items()
    }


def stack_aligned_images(
    images: Sequence[Tensor],
    *,
    name: str,
) -> Tensor:
    """Stack images only when their shapes already match.

    Detector-level resizing/padding will be implemented later.  This helper is
    intentionally strict so the backbone never performs hidden geometry
    changes that could break RGB/T correspondence.
    """
    if len(images) == 0:
        raise ValueError(f"{name}: cannot stack an empty image list.")

    first_shape = tuple(images[0].shape)
    for index, image in enumerate(images):
        if image.ndim != 3:
            raise ValueError(
                f"{name}[{index}] must have shape [C,H,W], "
                f"got {tuple(image.shape)}."
            )
        if tuple(image.shape) != first_shape:
            raise ValueError(
                f"{name}: image shapes differ. "
                "Resize/pad pairs at detector level before stacking."
            )

    return torch.stack(list(images), dim=0)


__all__ = [
    "FPN_LEVELS",
    "RESNET_STAGE_CHANNELS",
    "BackboneConfig",
    "ResNet50FeatureBody",
    "ResNet50FPNStream",
    "DualStreamBackbone",
    "count_parameters",
    "feature_shapes",
    "stack_aligned_images",
]
