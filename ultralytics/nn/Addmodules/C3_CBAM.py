import torch
import torch.nn as nn


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class DepthwiseSeparableConvBN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1):
        super(DepthwiseSeparableConvBN, self).__init__()

        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size,
                      stride, padding, dilation, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True)
        )

        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = DepthwiseSeparableConvBN(c_, c2, k[1], 1, 1, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class Channel(nn.Module):
    def __init__(self, c1, c2):
        super(Channel, self).__init__()
        self.cv1 = DepthwiseSeparableConvBN(c1, c2, 3, 1, 1)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
        self.cv2 = nn.Conv2d(c2, c1, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        branch1 = self.act(self.bn(self.cv1(x)))
        out = self.sigmoid(self.cv2(branch1))
        return out


class Spatial(nn.Module):
    def __init__(self, c1, c2):
        super(Spatial, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.cv1 = Conv(c1, c2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        branch1 = self.gap(x)
        out = self.sigmoid(self.cv1(branch1))
        return out


class C3_CBAM(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))
        self.spatial = Spatial(c_, c_)
        self.channel = Channel(c_, c_)

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        # return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))
        branch1 = self.cv1(x)
        branch_1 = self.m(branch1)
        branch2 = self.cv2(x)
        branch_1 = self.channel(branch1) * branch_1
        branch_2 = self.spatial(branch2) * branch2
        out = torch.cat((branch_1, branch_2), 1)
        out = self.cv3(out)
        return out