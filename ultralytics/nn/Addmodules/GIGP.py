import torch
import torch.nn as nn

__all__ = ["GIGP"]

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


class SELayer(nn.Module):
    def __init__(self, ch, reduction_ratio=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(ch // reduction_ratio, ch, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=False):
        super(DepthwiseSeparableConv, self).__init__()

        # 深度卷积 (Depthwise Convolution)
        # 每个输入通道对应一个卷积核
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,  # 关键参数，分组数等于输入通道数
            bias=bias
        )

        # 逐点卷积 (Pointwise Convolution)
        # 1x1卷积，用于通道融合
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=bias
        )

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class GLU(nn.Module):
    def __init__(self,inc,outc):
        super().__init__()
        self.conv1 = nn.Conv2d(inc, inc, 1)
        self.conv2 = nn.Conv2d(inc, inc, 1)
        self.conv3 = DepthwiseSeparableConv(inc, inc, 3, 1, 1)
        self.conv4 = nn.Conv2d(2*inc, outc, 1)
        self.act = nn.GELU()

    def forward(self,x):
        branch1 = self.conv1(x)
        branch2 = self.act(self.conv3(self.conv2(x)))
        branch = self.conv4(torch.cat((branch1,branch2),1))
        out = branch+x
        return out



class GIGP (nn.Module):
    def __init__(self,inc, outc, e=0.5):
        super().__init__()
        c_ = int(inc*e)
        self.cc = c_//2
        self.conv1 = Conv(inc, c_)
        self.conv2 = Conv(c_//2,c_//2,1)
        self.conv3 = Conv(c_//2,c_//2,1)
        self.glu = GLU(c_//2, c_//2)
        self.conv4 = Conv(c_, outc, 1)

    def forward(self,x):
        branch = self.conv1(x)
        branch1, branch2 = torch.split(branch,self.cc,1)
        branch1 = self.conv2(branch1)
        branch2 = self.conv3(branch2)
        tt = self.glu(branch2)
        tt = self.glu(tt)
        branch2 = branch2 + tt
        out = torch.cat((branch1,branch2),1)
        out = self.conv4(out)
        return out