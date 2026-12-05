import torch
import torch.nn as nn

class Adaptive_global_filter(nn.Module):
    def __init__(self, ratio=10, dim=32, H=512, W=512):
        super().__init__()
        self.ratio = ratio
        self.filter = nn.Parameter(torch.randn(dim, H, W, 2, dtype=torch.float32), requires_grad=True)

        # 提前计算 mask_low 和 mask_high
        crow, ccol = H // 2, W // 2
        mask_low = torch.zeros(H, W)
        mask_low[crow - ratio:crow + ratio, ccol - ratio:ccol + ratio] = 1
        mask_high = 1 - mask_low  # 高通是低通的反

        self.register_buffer('mask_low', mask_low)
        self.register_buffer('mask_high', mask_high)

    def forward(self, x):
        x_fre = torch.fft.fftshift(torch.fft.fft2(x, dim=(-2, -1), norm='ortho'))
        weight = torch.view_as_complex(self.filter)

        x_fre_low = torch.mul(x_fre, self.mask_low)
        x_fre_high = torch.mul(x_fre, self.mask_high)

        x_fre_low = torch.mul(x_fre_low, weight)
        x_fre_new = x_fre_low + x_fre_high
        x_out = torch.fft.ifft2(torch.fft.ifftshift(x_fre_new, dim=(-2, -1))).real
        return x_out

class SpatialAttention(nn.Module):  # Spatial Attention Module
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(out)
        out = self.sigmoid(out)
        result = x * out
        return result

class FSA(nn.Module):
    def __init__(self, input_channel=64, size=512, ratio=10):
        super(FSA, self).__init__()
        self.agf = Adaptive_global_filter(ratio=ratio, dim=input_channel, H=size, W=size)
        self.sa = SpatialAttention()

    def forward(self, x):
        f_out = self.agf(x)
        sa_out = self.sa(x)
        result = f_out + sa_out
        return result
