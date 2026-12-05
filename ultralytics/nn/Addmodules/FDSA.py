import torch
import torch.nn as nn

__all__=['FDSA']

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


class ADown(nn.Module):
    def __init__(self, c1, c2):  # ch_in, ch_out, shortcut, kernels, groups, expand
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x):
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        x1,x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = torch.nn.functional.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class FDSA(nn.Module):
    def __init__(self, inc, kernel_sizes=(5, 7, 9, 11), e=0.5) -> None:
        super().__init__()
        hidc = int(inc[1] * e)
        c2 = inc[1]

        self.conv1 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            Conv(inc[0], hidc, 1)
        )
        self.conv2 = Conv(inc[1], hidc, 1) if e != 1 else nn.Identity()
        self.conv3 = ADown(inc[2], hidc)

        self.dw_conv = nn.ModuleList(
            nn.Conv2d(hidc * 3, hidc * 3, kernel_size=k, padding=autopad(k), groups=hidc * 3) for k in kernel_sizes)
        self.pw_conv = Conv(hidc * 3, c2)
        self.pw_conv1 = Conv(3*hidc, c2)
        self.tanh = nn.Hardtanh()

    def forward(self, x):
        x1, x2, x3 = x
        x1 = self.conv1(x1)
        x2 = self.conv2(x2)
        x3 = self.conv3(x3)

        b, c, h, w = x2.size()
        x1_flat = x1.view(b, c, -1).permute(0, 2, 1)  # b, hw, c
        x2_flat = x2.view(b, c, -1)                   # b, c, hw
        x3_flat = x3.view(b, c, -1).permute(0, 2, 1)  # b, hw, c
        x1_matrix = torch.matmul(x1_flat, x2_flat)    # b, hw, hw
        x2_matrix = torch.matmul(x3_flat, x2_flat)    # b, hw, hw
        x_matrix = x1_matrix + x2_matrix

        x_gap = x_matrix.max(dim=1, keepdim=True)[0]   # b, 1, hw
        x_matrix = x_matrix - x_gap
        x_sig1 = self.tanh(x_matrix)

        x = torch.cat([x1, x2, x3], dim=1)
        residual = self.pw_conv1(x)
        feature = torch.sum(torch.stack([x] + [layer(x) for layer in self.dw_conv], dim=0), dim=0)
        feature = self.pw_conv(feature)

        x_out_flat = feature.view(b, -1, h * w)
        x_refine = torch.matmul(x_out_flat, x_sig1)
        x_refine = x_refine.view(b, -1, h, w)

        x = feature + x_refine + residual

        return x