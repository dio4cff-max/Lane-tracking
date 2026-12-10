"""Small walkway segmentation network (walkway / yellow line / other) for a Pi 5 CPU.

Input: RGB 160 x 90 (the 320 x 180 processing image halved), values 0..1. Output: logits for 3 classes
at 80 x 45, upsampled (bilinear) to whatever grid the caller needs.

Built only from layers the plain-Rust inference (hdm_core::seg_cnn) implements: 3x3 conv (stem),
depthwise 3x3 (stride 1/2, dilation 1/2/4), pointwise 1x1, batch norm (folded into the conv at export),
ReLU, residual add, squeeze-excitation (global mean -> 1x1 -> sigmoid -> scale), bilinear upsampling
(align_corners=False) and channel concatenation.
"""
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IN_W, IN_H = 160, 90
CLASSES = 3


class CBR(nn.Module):
    """conv + BN + optional ReLU."""

    def __init__(self, cin, cout, k=1, s=1, d=1, groups=1, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, padding=d * (k // 2), dilation=d, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = relu

    def forward(self, x):
        x = self.bn(self.conv(x))
        return F.relu(x) if self.relu else x


class DW(nn.Module):
    """depthwise 3x3 + pointwise 1x1 (both conv-BN-ReLU), residual when shapes match."""

    def __init__(self, cin, cout, s=1, d=1):
        super().__init__()
        self.dw = CBR(cin, cin, 3, s, d, groups=cin)
        self.pw = CBR(cin, cout, 1)
        self.res = s == 1 and cin == cout

    def forward(self, x):
        y = self.pw(self.dw(x))
        return x + y if self.res else y


class SegNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = CBR(3, 16, 3, 2)            # 45 x 80
        self.b1 = DW(16, 32, 2)                 # 23 x 40
        self.b2 = DW(32, 32)
        self.b3 = DW(32, 64, 2)                 # 12 x 20
        self.b4 = DW(64, 64, d=2)
        self.b5 = DW(64, 64, d=4)
        self.se = nn.Conv2d(64, 64, 1)          # global context (overall light level of the scene)
        self.d1 = DW(96, 32)                    # after concat with b2 (23 x 40)
        self.d2 = DW(48, 16)                    # after concat with stem (45 x 80)
        self.head = nn.Conv2d(16, CLASSES, 1)

    def forward(self, x):
        s1 = self.stem(x)
        s2 = self.b2(self.b1(s1))
        y = self.b5(self.b4(self.b3(s2)))
        y = y * torch.sigmoid(self.se(y.mean((2, 3), keepdim=True)))
        y = F.interpolate(y, size=s2.shape[2:], mode="bilinear", align_corners=False)
        y = self.d1(torch.cat([y, s2], 1))
        y = F.interpolate(y, size=s1.shape[2:], mode="bilinear", align_corners=False)
        y = self.d2(torch.cat([y, s1], 1))
        return self.head(y)


def flops(net=None):
    net = net or SegNet()
    tot = 0

    def hook(m, i, o):
        nonlocal tot
        if isinstance(m, nn.Conv2d):
            tot += 2 * o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, nn.Conv2d)]
    net.eval()
    with torch.no_grad():
        net(torch.zeros(1, 3, IN_H, IN_W))
    for h in hs:
        h.remove()
    return tot


# ---------------------------------------------------------------------------------------------
# Export for the Rust inference: BN folded into conv weights. Format (little endian):
#   b"SEG1", u32 layer count, then per layer: u32 cout, u32 cin_per_group, u32 k, u32 groups,
#   f32 weights [cout][cin_per_group][k][k], f32 bias [cout]. Layers in the fixed order of LAYERS.
LAYERS = ["stem", "b1.dw", "b1.pw", "b2.dw", "b2.pw", "b3.dw", "b3.pw", "b4.dw", "b4.pw", "b5.dw", "b5.pw",
          "se", "d1.dw", "d1.pw", "d2.dw", "d2.pw", "head"]


def _fold(m):
    if isinstance(m, CBR):
        w = m.conv.weight.detach().double()
        bn = m.bn
        g = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
        return (w * g[:, None, None, None]).float(), (bn.bias.detach().double() - bn.running_mean.double() * g).float(), m.conv.groups
    return m.weight.detach(), m.bias.detach(), m.groups


def export(net, path):
    net.eval()
    mods = dict(net.named_modules())
    with open(path, "wb") as f:
        f.write(b"SEG1" + struct.pack("<I", len(LAYERS)))
        for name in LAYERS:
            w, b, groups = _fold(mods[name])
            cout, cin_g, k, _ = w.shape
            f.write(struct.pack("<4I", cout, cin_g, k, groups))
            f.write(w.numpy().astype("<f4").tobytes())
            f.write(b.numpy().astype("<f4").tobytes())


def to_input(small_bgr):
    """320 x 180 BGR uint8 -> (1, 3, 90, 160) RGB float, 2 x 2 mean (what the Rust side does)."""
    x = small_bgr[..., ::-1].astype(np.float32) / 255.0
    x = 0.25 * (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2])
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]


if __name__ == "__main__":
    n = SegNet()
    print(f"parameters {sum(p.numel() for p in n.parameters()):,}, MFLOPs per frame {flops(n) / 1e6:.1f}")
