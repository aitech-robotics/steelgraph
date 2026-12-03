"""Archived RGB inference architectures, with unchanged checkpoint keys."""

from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny, resnet18


def block(
    input_channels: int, output_channels: int, kernel: int = 3
) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(
            input_channels,
            output_channels,
            kernel,
            padding=kernel // 2,
            bias=False,
        ),
        nn.GroupNorm(4, output_channels),
        nn.GELU(),
    )


class CentrelineUNet(nn.Module):
    """Two-head U-Net decoder with full- and half-resolution RGB skips."""

    def __init__(self) -> None:
        super().__init__()
        self.full = block(3, 16)
        self.half_rgb = nn.AvgPool2d(2)
        self.half_skip = block(16, 24)
        self.deep = block(768, 192, kernel=1)
        widths = (
            (192, 384, 128),
            (128, 192, 96),
            (96, 96, 64),
            (64, 24, 40),
            (40, 16, 24),
        )
        self.fusion = nn.ModuleList(block(a + b, c) for a, b, c in widths)
        self.line = nn.Conv2d(24, 1, 1)
        self.vertex = nn.Conv2d(24, 1, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        full = self.full(image)
        half = self.half_skip(self.half_rgb(full))
        stages = self.encode(image)
        feature = self.deep(stages[-1])
        skips = (*reversed(stages[:-1]), half, full)
        for mix, skip in zip(self.fusion, skips, strict=True):
            up = F.interpolate(
                feature,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            feature = mix(torch.cat((skip, up), dim=1))
        return torch.cat((self.line(feature), self.vertex(feature)), dim=1)


class ConvNeXtUNet(CentrelineUNet):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = convnext_tiny(
            weights=None,
            stochastic_depth_prob=0.1,
        ).features

    def encode(self, image: torch.Tensor) -> list[torch.Tensor]:
        stages = []
        feature = image
        for index, layer in enumerate(self.encoder):
            feature = layer(feature)
            if index % 2:
                stages.append(feature)
        return stages


class ResNetUNet(CentrelineUNet):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.adapters = nn.ModuleList(
            nn.Conv2d(a, b, 1)
            for a, b in zip(
                (64, 128, 256, 512),
                (96, 192, 384, 768),
                strict=True,
            )
        )

    def encode(self, image: torch.Tensor) -> list[torch.Tensor]:
        net = self.encoder
        feature = net.maxpool(net.relu(net.bn1(net.conv1(image))))
        stages = []
        layers = (net.layer1, net.layer2, net.layer3, net.layer4)
        for layer, adapter in zip(layers, self.adapters, strict=True):
            feature = layer(feature)
            stages.append(adapter(feature))
        return stages


def create_model(name: str) -> CentrelineUNet:
    architectures = {"convnext": ConvNeXtUNet, "resnet18": ResNetUNet}
    if name not in architectures:
        raise ValueError(f"Unknown SteelGraph model: {name}")
    return architectures[name]()


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    selected = torch.device(device)
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("Select cpu, cuda, cuda:N, or auto")
    if selected.type == "cuda":
        index = 0 if selected.index is None else selected.index
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"Requested CUDA device {index} is unavailable")
        return torch.device("cuda", index)
    return torch.device("cpu")


def load_model(
    name: str,
    weights: Path,
    device: str = "cpu",
) -> CentrelineUNet:
    """Load inference tensors from safetensors without executing pickle."""
    selected = resolve_device(device)
    model = create_model(name)
    try:
        tensors = load_file(str(weights), device="cpu")
    except SafetensorError as error:
        raise ValueError(f"Invalid safetensors file: {weights.name}") from error
    model.load_state_dict(tensors, strict=True)
    return model.to(
        selected,
        dtype=torch.float32,
        memory_format=torch.channels_last,
    ).eval()
