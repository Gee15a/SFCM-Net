import torch
import torch.nn as nn

__all__ = ['SdfmMFM']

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


class SdfmMFM(nn.Module):
	def __init__(self, channels, r=4):
		super(SdfmMFM, self).__init__()
		if isinstance(channels, (list, tuple)):  # 如果 dim 是列表，取第一个值
			print("true")
			channels = channels[0]
		inter_channels = int(channels[0] // r)
		self.local_att = nn.Sequential(
			Conv(channels[0], inter_channels, 1),
			Conv(inter_channels, channels[0], 1, act=False),
		)

		self.global_att = nn.Sequential(
			nn.AdaptiveAvgPool2d(1),
			Conv(channels[0], inter_channels, 1),
			Conv(inter_channels, channels[0], 1),
		)
		self.sigmoid = nn.Sigmoid()
		self.conv = Conv(2*channels[0], 2*channels[0], 1)

	def forward(self, x):
		x1, x2 = x

		print(f"x1.size{x1.shape}")
		branch = x1 + x2

		print(f"branch.size{branch.shape}")
		branch1 = self.local_att(branch)
		branch2 = self.global_att(branch)
		w = self.sigmoid(branch1 * branch2)
		out = x1 * w + x2 * (1 - w)
		out = torch.cat([x2, out], dim=1)


		print(f"out.size{out.shape}")
		out = self.conv(out)
		return out





