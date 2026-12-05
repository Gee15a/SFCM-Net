import torch
import torch.nn as nn

__all__ = ['Star']

class PWConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,  # 1×1卷积
            stride=1,
            padding=0,
            bias=True
        )

    def forward(self, x):
        return self.conv(x)


class DWConv(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,  # 保持尺寸不变
            groups=channels,  # 关键：groups=C_in实现逐通道卷积
            bias=True
        )

    def forward(self, x):
        return self.conv(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.dwconv = DWConv(in_channels, kernel_size)
        self.pwconv = PWConv(in_channels, out_channels)
        self.act = nn.ReLU()  # 新增激活函数

    def forward(self, x):
        x = self.dwconv(x)
        x = self.pwconv(x)
        return self.act(x)  # 应用激活函数


class Star(nn.Module):
    def __init__(self, in_channel, out_channel, mlp_ratio=3):
        super().__init__()
        c_ = out_channel * mlp_ratio
        self.cv1 = nn.Conv2d(in_channel, c_, 1)
        self.cv2 = DepthwiseSeparableConv(c_, c_)

        # 修改为 Sequential
        self.mcr = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(c_, c_, 1),
            nn.ReLU()
        )
        self.acr = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_, c_, 1),
            nn.ReLU()
        )

        self.cv3 = nn.Conv2d(c_, out_channel, 1)
        self.cv4 = DepthwiseSeparableConv(out_channel, out_channel)
        self.shortcut = nn.Conv2d(in_channel, out_channel, 1) if in_channel != out_channel else nn.Identity()
        self.act = nn.ReLU()  # 新增激活函数

    def forward(self, x):
        shortcut = self.shortcut(x)  # 通道对齐

        x = self.cv1(x)
        branch1 = self.cv2(x)

        # 全局特征 + 广播
        branch2 = (self.mcr(x) + self.acr(x)).expand_as(branch1)

        branch = branch1 * branch2  # 形状匹配 [B, C_, H, W]
        branch = self.cv3(branch)
        branch = self.cv4(branch)

        out = shortcut + branch
        return self.act(out)  # 应用激活函数