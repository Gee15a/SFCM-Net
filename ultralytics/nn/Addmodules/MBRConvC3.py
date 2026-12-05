import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["MBRConvC3"]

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


class MBRConv3(nn.Module):
	def __init__(self, in_channels, out_channels, rep_scale=4):
		super(MBRConv3, self).__init__()

		self.in_channels = in_channels
		self.out_channels = out_channels
		self.rep_scale = rep_scale

		self.conv = nn.Conv2d(in_channels, out_channels * rep_scale, 3, 1, 1)
		self.conv_bn = nn.Sequential(
			nn.BatchNorm2d(out_channels * rep_scale)
		)
		self.conv1 = nn.Conv2d(in_channels, out_channels * rep_scale, 1)
		self.conv1_bn = nn.Sequential(
			nn.BatchNorm2d(out_channels * rep_scale)
		)
		self.conv_crossh = nn.Conv2d(in_channels, out_channels * rep_scale, (3, 1), 1, (1, 0))
		self.conv_crossh_bn = nn.Sequential(
			nn.BatchNorm2d(out_channels * rep_scale)
		)
		self.conv_crossv = nn.Conv2d(in_channels, out_channels * rep_scale, (1, 3), 1, (0, 1))
		self.conv_crossv_bn = nn.Sequential(
			nn.BatchNorm2d(out_channels * rep_scale)
		)
		self.conv_out = nn.Conv2d(out_channels * rep_scale * 8, out_channels, 1)

		self.act = nn.SiLU()

	def forward(self, inp):
		if hasattr(self, 'conv_rep'):
			return self.act(self.conv_rep(inp))
		else:
			return self.act(self.forward_(inp))

	def forward_(self, inp):
		x0 = self.conv(inp)
		x1 = self.conv1(inp)
		x2 = self.conv_crossh(inp)
		x3 = self.conv_crossv(inp)
		x = torch.cat(
			[x0, x1, x2, x3,
			 self.conv_bn(x0),
			 self.conv1_bn(x1),
			 self.conv_crossh_bn(x2),
			 self.conv_crossv_bn(x3)],
			1
		)
		out = self.conv_out(x)
		return out

	def slim(self):
		conv_weight = self.conv.weight
		conv_bias = self.conv.bias

		conv1_weight = self.conv1.weight
		conv1_bias = self.conv1.bias
		conv1_weight = F.pad(conv1_weight, (1, 1, 1, 1))

		conv_crossh_weight = self.conv_crossh.weight
		conv_crossh_bias = self.conv_crossh.bias
		conv_crossh_weight = F.pad(conv_crossh_weight, (1, 1, 0, 0))

		conv_crossv_weight = self.conv_crossv.weight
		conv_crossv_bias = self.conv_crossv.bias
		conv_crossv_weight = F.pad(conv_crossv_weight, (0, 0, 1, 1))

		# conv_bn
		bn = self.conv_bn[0]
		k = 1 / torch.sqrt(bn.running_var + bn.eps)
		conv_bn_weight = self.conv.weight * k.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
		conv_bn_weight = conv_bn_weight * bn.weight.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
		conv_bn_bias = self.conv.bias * k + (-bn.running_mean * k)
		conv_bn_bias = conv_bn_bias * bn.weight + bn.bias

		# conv1_bn
		bn = self.conv1_bn[0]
		k = 1 / torch.sqrt(bn.running_var + bn.eps)
		conv1_bn_weight = self.conv1.weight * k.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
		conv1_bn_weight = conv1_bn_weight * bn.weight.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
		conv1_bn_weight = F.pad(conv1_bn_weight, (1, 1, 1, 1))
		conv1_bn_bias = self.conv1.bias * k + (-bn.running_mean * k)
		conv1_bn_bias = conv1_bn_bias * bn.weight + bn.bias

		# conv_crossh_bn
		bn = self.conv_crossh_bn[0]
		k = 1 / torch.sqrt(bn.running_var + bn.eps)
		conv_crossh_bn_weight = self.conv_crossh.weight * k.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
		conv_crossh_bn_weight = conv_crossh_bn_weight * bn.weight.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
		conv_crossh_bn_weight = F.pad(conv_crossh_bn_weight, (1, 1, 0, 0))
		conv_crossh_bn_bias = self.conv_crossh.bias * k + (-bn.running_mean * k)
		conv_crossh_bn_bias = conv_crossh_bn_bias * bn.weight + bn.bias

		# conv_crossv_bn
		bn = self.conv_crossv_bn[0]
		k = 1 / torch.sqrt(bn.running_var + bn.eps)
		conv_crossv_bn_weight = self.conv_crossv.weight * k.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
		conv_crossv_bn_weight = conv_crossv_bn_weight * bn.weight.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
		conv_crossv_bn_weight = F.pad(conv_crossv_bn_weight, (0, 0, 1, 1))
		conv_crossv_bn_bias = self.conv_crossv.bias * k + (-bn.running_mean * k)
		conv_crossv_bn_bias = conv_crossv_bn_bias * bn.weight + bn.bias

		weight = torch.cat([
			conv_weight,
			conv1_weight,
			conv_crossh_weight,
			conv_crossv_weight,
			conv_bn_weight,
			conv1_bn_weight,
			conv_crossh_bn_weight,
			conv_crossv_bn_weight
		], dim=0)

		bias = torch.cat([
			conv_bias,
			conv1_bias,
			conv_crossh_bias,
			conv_crossv_bias,
			conv_bn_bias,
			conv1_bn_bias,
			conv_crossh_bn_bias,
			conv_crossv_bn_bias
		], dim=0)

		weight_compress = self.conv_out.weight.squeeze()
		weight = torch.matmul(weight_compress, weight.view(weight.size(0), -1))
		weight = weight.view(self.conv_out.out_channels, self.in_channels, 3, 3)

		bias = torch.matmul(weight_compress, bias.unsqueeze(-1)).squeeze(-1)
		if self.conv_out.bias is not None:
			bias += self.conv_out.bias

		return weight, bias

	def switch_to_deploy(self):
		weight, bias = self.slim()

		self.conv_rep = nn.Conv2d(self.in_channels, self.out_channels, 3, 1, 1).to(weight.device).to(weight.dtype)
		self.conv_rep.weight = torch.nn.Parameter(weight)
		self.conv.bias = torch.nn.Parameter(bias)

		del self.conv
		del self.conv_bn
		del self.conv1
		del self.conv1_bn
		del self.conv_crossh
		del self.conv_crossh_bn
		del self.conv_crossv
		del self.conv_crossv_bn
		del self.conv_out


class MBRConvC3(nn.Module):
	"""Rep C3."""

	def __init__(self, c1, c2, n=3, e=1.0):
		"""Initialize CSP Bottleneck with a single convolution using input channels, output channels, and number."""
		super().__init__()
		c_ = int(c2 * e)  # hidden channels
		self.cv1 = Conv(c1, c_, 1, 1)
		self.cv2 = Conv(c1, c_, 1, 1)
		self.m = nn.Sequential(*[MBRConv3(c_, c_) for _ in range(n)])
		self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

	def forward(self, x):
		"""Forward pass of RT-DETR neck layer."""
		return self.cv3(self.m(self.cv1(x)) + self.cv2(x))