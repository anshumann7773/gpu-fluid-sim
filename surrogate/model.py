"""The surrogate: a small U-Net that maps an obstacle to its average flow."""
import torch
from torch import nn
from torch.nn import functional as F


class Conv(nn.Module):
    """3x3 convolution, normalisation, activation.

    The simulation wraps around vertically, so the padding does the same.
    """

    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=(0, 1))
        self.norm = nn.GroupNorm(8, outputs)

    def forward(self, x):
        x = F.pad(x, (0, 0, 1, 1), mode="circular")
        return F.gelu(self.norm(self.conv(x)))


class UNet(nn.Module):
    """Shrinks the image step by step to see the whole wake, then grows it back.

    The skip connections carry fine details (the obstacle's edge) past the
    low-resolution middle.
    """

    def __init__(self, inputs=4, outputs=3, widths=(16, 32, 64, 96, 128)):
        super().__init__()
        self.stem = Conv(inputs, widths[0])
        self.down = nn.ModuleList(
            nn.Sequential(Conv(a, b), Conv(b, b)) for a, b in zip(widths, widths[1:]))
        self.up = nn.ModuleList(
            nn.Sequential(Conv(a + b, a), Conv(a, a)) for a, b in zip(widths, widths[1:]))
        self.head = nn.Conv2d(widths[0], outputs, 1)

    def forward(self, x):
        solid = x[:, :1]
        x = self.stem(x)
        skips = []
        for block in self.down:
            skips.append(x)
            x = block(F.avg_pool2d(x, 2))
        for block in reversed(self.up):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, skips.pop()], dim=1))
        # Inside the obstacle the fluid stands still: ux - 1 = -1, the rest is 0.
        inside = torch.tensor([-1.0, 0.0, 0.0], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        return self.head(x) * (1 - solid) + inside * solid
