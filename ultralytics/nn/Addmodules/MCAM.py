import torch
import torch.nn as nn


__all__=['MCAM']

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    # Pad to 'same' shape outputs
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    # Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class MCAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        c1, c2 = c
        self.conv = Conv(2*c2, c2//2, 1)  # 使用整数除法
        self.dw5x5 = Conv(c2//2, c2//2, 5, 1, None, c2//2)  # 深度可分离卷积groups应为输入通道数
        self.dw7x7 = Conv(c2//2, c2//2, 7, 1, None, c2//2)
        self.dw9x9 = Conv(c2//2, c2//2, 9, 1, None, c2//2)
        self.dw11x11 = Conv(c2//2, c2//2, 11, 1, None, c2//2)
        self.conv1 = Conv(c2//2, 2*c2, 1)

    def forward(self,x):
        x1,x2 = x
        x = torch.cat([x1,x2],1)
        residual = x
        x = self.conv(x)
        branch1 = self.dw5x5(x)
        branch2 = self.dw7x7(x)
        branch3 = self.dw9x9(x)
        branch4 = self.dw11x11(x)
        branch = branch1+branch2+branch3+branch4+x
        out = self.conv1(branch)+residual
        return out

