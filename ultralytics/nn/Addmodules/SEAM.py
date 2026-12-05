import torch
import torch.nn as nn

__all__ = ['SEAM']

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


class CBAMLayer(nn.Module):
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super().__init__()

        # channel attention 压缩H,W为1
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # shared MLP
        self.mlp = nn.Sequential(
            # Conv2d比Linear方便操作
            # nn.Linear(channel, channel // reduction, bias=False)
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            # inplace=True直接替换，节省内存
            nn.ReLU(inplace=True),
            # nn.Linear(channel // reduction, channel,bias=False)
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )

        # spatial attention
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x

        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x = spatial_out * x
        return x


class SEAM(nn.Module):
    def __init__(self,dim):
        super().__init__()
        dim1, dim2 = dim
        self.dw3x3 = Conv(dim2, dim2, 3, 1, None, dim2)
        self.dw5x5 = Conv(dim2, dim2, 5, 1, None, dim2)  # 深度可分离卷积groups应为输入通道数
        self.dw7x7 = Conv(dim2, dim2, 7, 1, None, dim2)
        self.dw9x9 = Conv(dim2, dim2, 9, 1, None, dim2)

        self.dwconv = Conv(dim2,dim2,3,1,None, dim2)
        self.sigmoid = nn.Sigmoid()
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.cbam = CBAMLayer(dim2)

    def forward(self,x):
        x1,x2 = x
        x2 = self.up(x2)
        # print(f"x2.shape:{x2.shape}")

        residual = x1
        branch1 = self.dw3x3(x1)
        branch2 = self.dw5x5(x1)
        branch3 = self.dw7x7(x1)
        branch4 = self.dw9x9(x1)
        branch = branch1 + branch2 + branch3 + branch4
        out1 = self.sigmoid(self.dwconv(branch))
        # print(f"out1.shape:{out1.shape}")
        out1 = out1 * x2
        out2 = self.cbam(branch)*branch
        out = out1 + out2 + residual
        return out