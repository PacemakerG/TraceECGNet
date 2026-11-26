"""ECG architecture reference: https://github.com/helme/ecg_ptbxl_benchmarking.

Phase 0 uses a shared GAP/linear CAM head, a constant-width XResNet-D with
kernel-5 temporal convolutions, and an InceptionTime stride-2 stem followed
by equal-time averaging into 32 bins.
"""

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class FrozenClassifierAdapter(nn.Module, ABC):
    @abstractmethod
    def forward_standardized(self, x: Tensor) -> dict[str, Tensor]:
        """Return logits, probabilities, pooled features and temporal CAMs."""

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_standardized(x)["logits"]

    def freeze(self) -> "FrozenClassifierAdapter":
        return self.eval().requires_grad_(False)


class _CAMClassifier(FrozenClassifierAdapter):
    def __init__(self, channels: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(channels, num_classes)

    @abstractmethod
    def _temporal_features(self, x: Tensor) -> Tensor:
        """Return feature maps with shape [B, channels, 32]."""

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self._temporal_features(x).mean(dim=-1))

    def forward_standardized(self, x: Tensor) -> dict[str, Tensor]:
        features = self._temporal_features(x)
        global_feat = features.mean(dim=-1)
        logits = self.classifier(global_feat)
        # The raw CAM mean plus the classifier bias recovers the logits.
        cam = (self.classifier.weight @ features).relu()
        cam = cam - cam.amin(dim=-1, keepdim=True)
        span = cam.amax(dim=-1, keepdim=True)
        return {
            "logits": logits,
            "probs": logits.sigmoid(),
            "global_feat": global_feat,
            "class_temporal_map": cam / torch.where(span > 0, span, 1.0),
        }


def _conv_bn(in_channels: int, out_channels: int, kernel: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm1d(out_channels),
    )


class _Bottleneck(nn.Module):
    def __init__(self, in_channels: int, stride: int):
        super().__init__()
        self.conv = nn.Sequential(
            _conv_bn(in_channels, 64, 1),
            nn.ReLU(inplace=True),
            _conv_bn(64, 64, 5, stride),
            nn.ReLU(inplace=True),
            _conv_bn(64, 256, 1),
        )
        self.shortcut = nn.Sequential()
        if stride > 1:
            self.shortcut.append(nn.AvgPool1d(stride, stride, ceil_mode=True))
        if in_channels != 256 or stride > 1:
            self.shortcut.append(_conv_bn(in_channels, 256, 1))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(self.conv(x) + self.shortcut(x))


class XResNet1d101Adapter(_CAMClassifier):
    def __init__(self, num_classes: int = 5):
        super().__init__(256, num_classes)
        self.stem = nn.Sequential(
            _conv_bn(12, 32, 5, stride=2),
            nn.ReLU(inplace=True),
            _conv_bn(32, 32, 5),
            nn.ReLU(inplace=True),
            _conv_bn(32, 64, 5),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        stages = []
        for stage, depth in enumerate((3, 4, 23, 3)):
            first = _Bottleneck(64, stride=1) if stage == 0 else _Bottleneck(256, stride=2)
            stages.append(nn.Sequential(
                first,
                *(_Bottleneck(256, stride=1) for _ in range(depth - 1)),
            ))
        self.stages = nn.Sequential(*stages)

    def _temporal_features(self, x: Tensor) -> Tensor:
        return self.stages(self.stem(x))


class _InceptionModule(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_channels, 32, 1, bias=False)
        self.branches = nn.ModuleList(
            nn.Conv1d(32, 32, kernel, padding=kernel // 2, bias=False)
            for kernel in (9, 19, 39)
        )
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1),
            nn.Conv1d(in_channels, 32, 1, bias=False),
        )
        self.norm = nn.BatchNorm1d(128)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        reduced = self.bottleneck(x)
        branches = [branch(reduced) for branch in self.branches]
        branches.append(self.pool_branch(x))
        return self.relu(self.norm(torch.cat(branches, dim=1)))


class _InceptionGroup(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.blocks = nn.Sequential(
            _InceptionModule(in_channels), _InceptionModule(128), _InceptionModule(128)
        )
        self.shortcut = _conv_bn(in_channels, 128, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(self.blocks(x) + self.shortcut(x))


class Inception1DAdapter(_CAMClassifier):
    def __init__(self, num_classes: int = 5):
        super().__init__(128, num_classes)
        self.stem = nn.Sequential(_conv_bn(12, 32, 5, stride=2), nn.ReLU(inplace=True))
        self.groups = nn.Sequential(_InceptionGroup(32), _InceptionGroup(128))

        # Use integer edges on a common grid for exact fractional overlaps.
        source_left = torch.arange(500)[:, None] * 32
        bin_left = torch.arange(32)[None, :] * 500
        overlap_left = torch.maximum(source_left, bin_left)
        overlap_right = torch.minimum(source_left + 32, bin_left + 500)
        overlap = overlap_right - overlap_left
        self.register_buffer("bin_weights", overlap.clamp_min(0).float() / 500, persistent=False)

    def _temporal_features(self, x: Tensor) -> Tensor:
        features = self.groups(self.stem(x))
        return features @ self.bin_weights.to(dtype=features.dtype)


XResNet1d101 = XResNet1d101Adapter
Inception1D = Inception1DAdapter


def build_backbone(name: str, num_classes: int = 5) -> FrozenClassifierAdapter:
    backbones = {"xresnet1d101": XResNet1d101Adapter, "inception1d": Inception1DAdapter}
    try:
        backbone = backbones[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown backbone {name!r}") from None
    return backbone(num_classes)


def temporal_map_to_seconds(temporal_map, threshold: float = 0.5) -> tuple[float, float]:
    """Return bin edges in seconds for the first peak's component at or above cutoff."""
    bins = torch.as_tensor(temporal_map).detach()
    if bins.ndim != 1 or bins.numel() == 0:
        raise ValueError("Expected a nonempty 1D temporal map")
    if not 0 <= threshold <= 1:
        raise ValueError("Expected a threshold between 0 and 1")

    values = bins.tolist()
    peak = max(values)
    if peak == 0:
        return 0.0, 10.0

    left = right = values.index(peak)
    cutoff = threshold * peak
    while left > 0 and values[left - 1] >= cutoff:
        left -= 1
    while right + 1 < len(values) and values[right + 1] >= cutoff:
        right += 1
    return left * 10.0 / len(values), (right + 1) * 10.0 / len(values)
