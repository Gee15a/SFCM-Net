import torch
import torch.nn as nn

__all__ = ['CAA_Rep']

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


class CAA(nn.Module):
    def __init__(self, ch) -> None:
        super().__init__()

        self.avg_pool = nn.AvgPool2d(7, 1, 3)
        self.conv1 = Conv(ch, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, groups=ch, dilation=1, bias=False)
        self.conv3 = Conv(ch, ch)
        self.act = nn.Sigmoid()

    def forward(self, x):
        attn_factor = self.act(self.conv3(self.conv2(self.conv1(self.avg_pool(x)))))
        return attn_factor


class CAA_Rep(nn.Module):
    def __init__(self, c1, c2, e=0.5):
        super().__init__()
        c_ = int(c2*e)
        self.conv1 = Conv(c1, c_, act=False)
        self.conv2 = Conv(c_, c_, k=3, s=1, p=1, act=False)
        self.act = nn.SiLU()
        self.conv3 = Conv(c_, c_)
        self.caa = CAA(c_)
        self.conv4 = Conv(c_, c2)

    def forward(self, x):
        x = self.conv1(x)
        out_1 = self.act(self.conv2(x)+self.conv3(x))
        out_2 = self.caa(x)*out_1
        out = out_1 + out_2
        out = self.conv4(out)
        return out
