import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['Down']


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


class AdaptiveWaveletDownsample(nn.Module):
    """
    轻量级小波下采样卷积模块（创新版）
    目标：替换 AttentionDownsample 中的一个 downsample branch
    """

    def __init__(self, inc):
        super().__init__()
        assert inc % 2 == 0

        # 可学习的小波低通与高通核（初始化为 Haar）
        base_lp = torch.tensor([[0.5, 0.5],
                                [0.5, 0.5]], dtype=torch.float32)
        base_hp = torch.tensor([[0.5, -0.5],
                                [-0.5, 0.5]], dtype=torch.float32)

        self.lp_filter = nn.Parameter(base_lp.unsqueeze(0).unsqueeze(0).repeat(inc, 1, 1, 1))
        self.hp_filter = nn.Parameter(base_hp.unsqueeze(0).unsqueeze(0).repeat(inc, 1, 1, 1))

        # 高频压缩（减少通道成本）
        self.hf_compress = nn.Conv2d(inc * 3, inc // 2, 1)

        # 低频增强卷积
        self.lf_enhance = nn.Conv2d(inc, inc // 2, 3, padding=1)

        # 自适应融合门
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(inc, inc // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # -----------------------------
        # ① 小波变换（一次 DWT）
        # -----------------------------
        LL = F.conv2d(x, self.lp_filter, stride=2, groups=C)  # 下采样 ×2
        LH = F.conv2d(x, self.hp_filter, stride=2, groups=C)
        HL = F.conv2d(x, self.hp_filter.transpose(-1, -2), stride=2, groups=C)
        HH = F.conv2d(x, -self.hp_filter, stride=2, groups=C)

        # 高频融合（纹理特征）
        HF = torch.cat([LH, HL, HH], dim=1)  # [B, 3C, H/2, W/2]
        HF = self.hf_compress(HF)  # → [B, C/2, H/2, W/2]

        # 低频增强（结构特征）
        LF = self.lf_enhance(LL)  # → [B, C/2, H/2, W/2]

        # -----------------------------
        # ② 自适应频域融合
        # -----------------------------
        gate = self.gate(x)  # [B, C/2, 1, 1]
        out = LF * gate + HF * (1 - gate)

        return out


class Down(nn.Module):
    def __init__(self, inc, wave='haar'):
        super().__init__()
        self.wave = wave
        self.globalpool = nn.AdaptiveAvgPool2d((1, 1))
        self.freq_gate = nn.Sequential(
            nn.Conv2d(inc, inc, 1),
            nn.Hardsigmoid()
        )

        self.down_branch1 = AdaptiveWaveletDownsample(inc)
        self.down_branch2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Conv(inc, inc // 2, k=1)
        )
        self.conv = Conv(inc, inc, k=1)

    def fft_feature(self, x):
        fft = torch.fft.fft2(x)
        amp = torch.abs(fft)
        phase = torch.angle(fft)
        amp_norm = amp / (amp.mean(dim=(-2, -1), keepdim=True) + 1e-6)
        return amp_norm * torch.cos(phase)

    def forward(self, x):
        freq_feat = self.fft_feature(x)
        gate = self.freq_gate(self.globalpool(freq_feat))
        x_down = torch.cat([self.down_branch1(x), self.down_branch2(x)], dim=1) * gate
        return self.conv(x_down)