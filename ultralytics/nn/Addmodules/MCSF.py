import torch
import torch.nn as nn

__all__ = ['MCSFUp', 'MCSFDown']

class MCSFDown(nn.Module):
    def __init__(self, inc, ratio=16):
        super(MCSFDown, self).__init__()
        inchannel = inc[0]
        # 全局平均池化(Fsq操作)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        # 使用1x1卷积替代全连接层(Fex操作)
        self.fc = nn.Sequential(
            nn.Conv2d(inchannel, inchannel // ratio, kernel_size=1, bias=False),  # 从 c -> c/r
            nn.ReLU(),
            nn.Conv2d(inchannel // ratio, inchannel, kernel_size=1, bias=False),  # 从 c/r -> c
            nn.Sigmoid()
        )

        self.down = nn.MaxPool2d(2, 2)

    def forward(self, x):
        """
        假设 x 是一个包含两个张量的元组/列表: [feature_to_process, feature_for_attention]
        """
        # Fsq操作：经池化后输出b*c*1*1的矩阵
        y = self.gap(x[1])  # 输出形状: [b, c, 1, 1]
        # Fex操作：经卷积层输出 [b, c, 1, 1] 矩阵
        y = self.fc(y)  # 保持形状: [b, c, 1, 1]
        # Fscale操作：将得到的权重乘以原来的特征图x[0]
        weighted_feature = x[1] * y  # 广播机制自动扩展
        # 下采样并相加
        downsampled = self.down(x[0])
        out = downsampled + weighted_feature

        return out


class MCSFUp(nn.Module):
    def __init__(self, inc, ratio=16, scale_factor=2):
        super(MCSFUp, self).__init__()
        inchannel = inc[0]
        # 全局平均池化(Fsq操作)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        # 使用1x1卷积替代全连接层(Fex操作)
        self.fc = nn.Sequential(
            nn.Conv2d(inchannel, inchannel // ratio, kernel_size=1, bias=False),  # 从 c -> c/r
            nn.ReLU(),
            nn.Conv2d(inchannel // ratio, inchannel, kernel_size=1, bias=False),  # 从 c/r -> c
            nn.Sigmoid()
        )

        # 上采样
        self.up = nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=True)

    def forward(self, x):
        """
        假设 x 是一个包含两个张量的元组/列表: [feature_to_process, feature_for_attention]
        """
        # Fsq操作：经池化后输出b*c*1*1的矩阵
        y = self.gap(x[1])  # 输出形状: [b, c, 1, 1]
        # Fex操作：经卷积层输出 [b, c, 1, 1] 矩阵
        y = self.fc(y)  # 保持形状: [b, c, 1, 1]
        # Fscale操作：将得到的权重乘以原来的特征图x[0]
        weighted_feature = x[1] * y  # 广播机制自动扩展
        # 上采样并相加
        upsampled = self.up(x[0])
        out = upsampled + weighted_feature

        return out