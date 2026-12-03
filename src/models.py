import torch
from torch import nn


class VictimCNN(nn.Module):
    """Small CIFAR-10 CNN that fits comfortably in a 6 GB GPU."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 32), self._block(32, 64), self._block(64, 128)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, num_classes),
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class SubstituteCNN(nn.Module):
    """Different, smaller architecture used by the black-box attacker."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(96 * 4 * 4, 128), nn.ReLU(inplace=True), nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = (nn.Identity() if stride == 1 and in_channels == out_channels else
                     nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                                   nn.BatchNorm2d(out_channels)))
        self.activation = nn.SiLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(inputs) + self.skip(inputs))


class ImprovedSubstituteCNN(nn.Module):
    """Small residual CIFAR model (~1.6M parameters) for a 6 GB GPU."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.SiLU(inplace=True),
        )
        self.features = nn.Sequential(
            ResidualBlock(48, 48), ResidualBlock(48, 48),
            ResidualBlock(48, 96, stride=2), ResidualBlock(96, 96),
            ResidualBlock(96, 192, stride=2), ResidualBlock(192, 192),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.15), nn.Linear(192, num_classes))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.stem(inputs)))


class WideResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels else
                         nn.Sequential(nn.Conv2d(in_channels, out_channels, 1,
                                                stride=stride, bias=False),
                                       nn.BatchNorm2d(out_channels)))
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(inputs)
        output = self.activation(self.bn1(self.conv1(inputs)))
        output = self.dropout(output)
        output = self.bn2(self.conv2(output))
        return self.activation(output + residual)


class ProVictimCNN(nn.Module):
    """Wide residual CIFAR network designed for high accuracy within 6 GB VRAM."""

    def __init__(self, num_classes: int = 10, blocks_per_stage: int = 4,
                 width: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        widths = (16, 16 * width, 32 * width, 64 * width)
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True),
        )
        stages = []
        in_channels = widths[0]
        for stage_index, out_channels in enumerate(widths[1:]):
            for block_index in range(blocks_per_stage):
                stride = 2 if stage_index > 0 and block_index == 0 else 1
                stages.append(WideResidualBlock(in_channels, out_channels, stride, dropout))
                in_channels = out_channels
        self.features = nn.Sequential(*stages)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(widths[-1], num_classes))
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight); nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01); nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.stem(inputs)))


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1), nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1), nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs * self.layers(inputs)


class InvertedResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 expansion: int = 2) -> None:
        super().__init__()
        hidden = in_channels * expansion
        self.residual = stride == 1 and in_channels == out_channels
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden), nn.SiLU(inplace=True), SqueezeExcitation(hidden),
            nn.Conv2d(hidden, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.layers(inputs)
        if self.residual:
            output = output + inputs
        return self.activation(output)


class EfficientVictimCNN(nn.Module):
    """Compute-efficient high-capacity CIFAR model for laptop GPUs."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.2) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.features = nn.Sequential(
            InvertedResidualBlock(32, 48, expansion=2),
            InvertedResidualBlock(48, 48, expansion=2),
            InvertedResidualBlock(48, 80, stride=2, expansion=3),
            InvertedResidualBlock(80, 80, expansion=3),
            InvertedResidualBlock(80, 128, stride=2, expansion=3),
            InvertedResidualBlock(128, 128, expansion=3),
            InvertedResidualBlock(128, 192, stride=2, expansion=3),
            InvertedResidualBlock(192, 192, expansion=3),
        )
        self.head = nn.Sequential(
            nn.Conv2d(192, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.stem(inputs)))


class StrongVictimCNN(nn.Module):
    """Wide VGG-style CIFAR classifier optimized for laptop CUDA throughput."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._stage(3, 64, pool=True),
            self._stage(64, 128, pool=True),
            self._stage(128, 256, pool=True),
            self._stage(256, 384, pool=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(384, 256),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    @staticmethod
    def _stage(in_channels: int, out_channels: int, pool: bool) -> nn.Sequential:
        layers = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        return nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(inputs))


MODEL_REGISTRY = {
    "victim": VictimCNN,
    "substitute": SubstituteCNN,
    "improved_substitute": ImprovedSubstituteCNN,
    "pro_victim": ProVictimCNN,
    "efficient_victim": EfficientVictimCNN,
    "strong_victim": StrongVictimCNN,
}
