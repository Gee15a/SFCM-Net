import torch
import torch.nn as nn
import torch.nn.functional as F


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


class MeanShift(nn.Conv2d):
	def __init__(
		self, rgb_range,
		rgb_mean=(0.4488, 0.4371, 0.4040), rgb_std=(1.0, 1.0, 1.0), sign=-1):
		super(MeanShift, self).__init__(3, 3, kernel_size=1)
		std = torch.Tensor(rgb_std)
		self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
		self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean) / std
		for p in self.parameters():
			p.requires_grad = False

class ShiftConv2d0(nn.Module):
	def __init__(self, inp_channels, out_channels):
		super(ShiftConv2d0, self).__init__()
		self.inp_channels = inp_channels
		self.out_channels = out_channels
		self.n_div = 5
		g = inp_channels // self.n_div

		conv3x3 = nn.Conv2d(inp_channels, out_channels, 3, 1, 1)
		mask = nn.Parameter(torch.zeros((self.out_channels, self.inp_channels, 3, 3)), requires_grad=False)
		mask[:, 0*g:1*g, 1, 2] = 1.0
		mask[:, 1*g:2*g, 1, 0] = 1.0
		mask[:, 2*g:3*g, 2, 1] = 1.0
		mask[:, 3*g:4*g, 0, 1] = 1.0
		mask[:, 4*g:, 1, 1] = 1.0
		self.w = conv3x3.weight
		self.b = conv3x3.bias
		self.m = mask

	def forward(self, x):
		y = F.conv2d(input=x, weight=self.w * self.m, bias=self.b, stride=1, padding=1)
		return y


class ShiftConv2d1(nn.Module):
	def __init__(self, inp_channels, out_channels):
		super(ShiftConv2d1, self).__init__()
		self.inp_channels = inp_channels
		self.out_channels = out_channels

		self.weight = nn.Parameter(torch.zeros(inp_channels, 1, 3, 3), requires_grad=False)
		self.n_div = 5
		g = inp_channels // self.n_div
		self.weight[0*g:1*g, 0, 1, 2] = 1.0 ## left
		self.weight[1*g:2*g, 0, 1, 0] = 1.0 ## right
		self.weight[2*g:3*g, 0, 2, 1] = 1.0 ## up
		self.weight[3*g:4*g, 0, 0, 1] = 1.0 ## down
		self.weight[4*g:, 0, 1, 1] = 1.0 ## identity

		self.conv1x1 = nn.Conv2d(inp_channels, out_channels, 1)

	def forward(self, x):
		y = F.conv2d(input=x, weight=self.weight, bias=None, stride=1, padding=1, groups=self.inp_channels)
		y = self.conv1x1(y)
		return y


class ShiftConv2d(nn.Module):
	def __init__(self, inp_channels, out_channels, conv_type='fast-training-speed'):
		super(ShiftConv2d, self).__init__()
		self.inp_channels = inp_channels
		self.out_channels = out_channels
		self.conv_type = conv_type
		if conv_type == 'low-training-memory':
			self.shift_conv = ShiftConv2d0(inp_channels, out_channels)
		elif conv_type == 'fast-training-speed':
			self.shift_conv = ShiftConv2d1(inp_channels, out_channels)
		else:
			raise ValueError('invalid type of shift-conv2d')

	def forward(self, x):
		y = self.shift_conv(x)
		return y

class LFE(nn.Module):
	def __init__(self, inp_channels, out_channels, exp_ratio=4, act_type='relu'):
		super(LFE, self).__init__()
		self.exp_ratio = exp_ratio
		self.act_type  = act_type

		self.conv0 = ShiftConv2d(inp_channels, out_channels*exp_ratio)
		self.conv1 = ShiftConv2d(out_channels*exp_ratio, out_channels)

		if self.act_type == 'linear':
			self.act = None
		elif self.act_type == 'relu':
			self.act = nn.ReLU(inplace=True)
		elif self.act_type == 'gelu':
			self.act = nn.GELU()
		else:
			raise ValueError('unsupport type of activation')

	def forward(self, x):
		y = self.conv0(x)
		y = self.act(y)
		y = self.conv1(y)
		return y

class LFEC3(nn.Module):
	def __init__(self, c1, c2, n=3, e=1.0):
		"""Initialize CSP Bottleneck with a single convolution using input channels, output channels, and number."""
		super().__init__()
		c_ = int(c2 * e)  # hidden channels
		self.cv1 = Conv(c1, c_, 1, 1)
		self.cv2 = Conv(c1, c_, 1, 1)
		self.m = nn.Sequential(*[LFE(c_, c_) for _ in range(n)])
		self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

	def forward(self, x):
		"""Forward pass of RT-DETR neck layer."""
		return self.cv3(self.m(self.cv1(x)) + self.cv2(x))