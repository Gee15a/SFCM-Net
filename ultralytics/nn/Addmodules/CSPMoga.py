import torch
import torch.nn as nn

__all__ = ['CSPMoga']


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



class MogaBlock(nn.Module):
    def __init__(self, c1, c2):
        super(MogaBlock, self).__init__()
        c_ = int(0.25*c2)
        self.DW_conv0 = nn.Conv2d(
            in_channels=c_,
            out_channels=c_,
            kernel_size=5,
            padding=(1 + 4 * 2) // 2,
            groups=c_,
            stride=1, dilation=2,
        )
        self.DW_conv1 = nn.Conv2d(
            in_channels=int(0.5*c_),
            out_channels=int(0.5*c_),
            kernel_size=5,
            padding=(1 + 4 * 3) // 2,
            groups=int(0.5*c_),
            stride=1, dilation=3,
        )
        self.DW_conv2 = nn.Conv2d(
            in_channels=int(0.5*c_),
            out_channels=int(0.5*c_),
            kernel_size=7,
            padding=(1 + 6 * 3) // 2,
            groups=int(0.5*c_),
            stride=1, dilation=3,
        )
        # a channel convolution
        self.PW_conv = nn.Conv2d(  # point-wise convolution
            in_channels=c_,
            out_channels=c_,
            kernel_size=1)
        self.conv1 = Conv(c1,c_,1)
        self.conv2 = Conv(c_,c2,1)
        self.conv3 = Conv(c1,c_)
        self.act = nn.SiLU()

    def forward(self, x):
        x_0 = self.conv3(x)
        x_0 = self.DW_conv0(x_0)
        part1,part2 = torch.split(x_0,x_0.size()[1]//2,1)
        part1 = self.DW_conv1(part1)
        part2 = self.DW_conv2(part2)
        part = torch.cat([part1, part2], dim=1)
        out = self.act(self.PW_conv(part))
        branch2 = self.conv1(x)
        out = branch2 * out
        out = self.conv2(out)
        return out


class CSPMoga(nn.Module):
    def __init__(self, c1, c2, e=0.5):
        super(CSPMoga, self).__init__()
        c_ = int(e*c2)
        self.conv1 = Conv(c1, c_)
        self.conv2 = Conv(c1, c_)
        self.conv3 = Conv(2*c_, c2)
        self.moga = MogaBlock(c_, c_)

    def forward(self, x):
        branch1 = self.conv1(x)
        branch2 = self.conv2(x)
        shoutcut1 = self.moga(branch1)
        shoutcut1 = shoutcut1+branch1
        branch = torch.cat([shoutcut1, branch2], dim=1)
        out = self.conv3(branch)
        return out
