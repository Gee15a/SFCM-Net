import torch
import torch.nn as nn
from einops import rearrange

__all__ = ['CAB_FFM']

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
        """Apply convolution and activation without batch normalization."""
        return self.act(self.conv(x))


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=8, bias=True):
        super(CrossAttentionBlock, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        dim1, dim2 = dim
        if dim1 != dim2:
            self.conv1x1 = Conv(dim1, dim2)
        else:
            self.conv1x1 = nn.Identity()

        self.q = nn.Conv2d(dim2, dim2, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim2, dim2, kernel_size=3, stride=1, padding=1, groups=dim2, bias=bias)
        self.kv = nn.Conv2d(dim2, dim2*2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim2*2, dim2*2, kernel_size=3, stride=1, padding=1, groups=dim2*2, bias=bias)
        self.project_out = nn.Conv2d(dim2, dim2, kernel_size=1, bias=bias)

    def forward(self, inputs):
        x, y = inputs
        b, c, h, w = y.shape

        x = self.conv1x1(x)

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = nn.functional.softmax(attn,dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


class FFM(nn.Module):
    def __init__(self, dim, dim1) -> None:
        super().__init__()

        self.conv =Conv(2*dim, dim1, 1)

        self.dwconv1 = nn.Conv2d(dim, dim, 1, 1, groups=1)
        self.dwconv2 = nn.Conv2d(dim, dim, 1, 1, groups=1)
        self.alpha = nn.Parameter(torch.zeros(dim, 1, 1))
        self.beta = nn.Parameter(torch.ones(dim, 1, 1))

    def forward(self, x):
        # res = x.clone()
        fft_size = x.size()[2:]
        x1 = self.dwconv1(x)
        x2 = self.dwconv2(x)

        x2_fft = torch.fft.fft2(x2, norm='backward')

        out = x1 * x2_fft

        out = torch.fft.ifft2(out, dim=(-2,-1), norm='backward')
        out = torch.abs(out)

        return self.conv(torch.cat([out * self.alpha,x * self.beta],1))


class CAB_FFM(nn.Module):
    def __init__(self, dim, num_heads=8, bias=True):
        super(CAB_FFM, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        dim1, dim2 = dim
        if dim1 != dim2:
            self.conv1x1 = Conv(dim1, dim2)
        else:
            self.conv1x1 = nn.Identity()

        self.q = FFM(dim2,dim2)
        self.q_dwconv = nn.Conv2d(dim2, dim2, kernel_size=3, stride=1, padding=1, groups=dim2, bias=bias)
        self.kv = FFM(dim2,dim2*2)
        self.kv_dwconv = nn.Conv2d(dim2*2, dim2*2, kernel_size=3, stride=1, padding=1, groups=dim2*2, bias=bias)
        self.project_out = nn.Conv2d(dim2, dim2, kernel_size=1, bias=bias)

    def forward(self, inputs):
        x, y = inputs
        b, c, h, w = y.shape

        x = self.conv1x1(x)

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = nn.functional.softmax(attn,dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out
