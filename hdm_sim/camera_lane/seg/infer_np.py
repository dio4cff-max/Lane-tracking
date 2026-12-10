"""Walkway CNN inference in numpy only (no PyTorch at run time), from seg_model.bin.

Same arithmetic as the Rust version (hdm_core::seg_cnn), so it is also the reference for that port.
    net = NpSeg("seg_model.bin"); cls = net.classes(small_bgr_320x180)   # 0 other, 1 walkway, 2 yellow
"""
import struct
import numpy as np

# (name, stride, dilation, relu) in file order; see model.LAYERS
SPEC = [("stem", 2, 1, True), ("b1.dw", 2, 1, True), ("b1.pw", 1, 1, True), ("b2.dw", 1, 1, True), ("b2.pw", 1, 1, True),
        ("b3.dw", 2, 1, True), ("b3.pw", 1, 1, True), ("b4.dw", 1, 2, True), ("b4.pw", 1, 1, True),
        ("b5.dw", 1, 4, True), ("b5.pw", 1, 1, True), ("se", 1, 1, False), ("d1.dw", 1, 1, True), ("d1.pw", 1, 1, True),
        ("d2.dw", 1, 1, True), ("d2.pw", 1, 1, True), ("head", 1, 1, False)]


def load(path):
    b = open(path, "rb").read()
    assert b[:4] == b"SEG1", "not a SEG1 model file"
    n = struct.unpack_from("<I", b, 4)[0]
    off, L = 8, {}
    for i in range(n):
        cout, cin_g, k, groups = struct.unpack_from("<4I", b, off); off += 16
        w = np.frombuffer(b, "<f4", cout * cin_g * k * k, off).reshape(cout, cin_g, k, k); off += 4 * w.size
        bias = np.frombuffer(b, "<f4", cout, off); off += 4 * cout
        name, s, d, relu = SPEC[i]
        L[name] = dict(w=w, b=bias, k=k, groups=groups, s=s, d=d, relu=relu)
    return L


def conv(x, l):
    """x (C, H, W) -> (Cout, Ho, Wo); full (groups 1) or depthwise (groups = C) or 1x1."""
    w, b, k, s, d, g = l["w"], l["b"], l["k"], l["s"], l["d"], l["groups"]
    C, H, W = x.shape
    if k == 1:
        y = np.tensordot(w[:, :, 0, 0], x, axes=([1], [0])) + b[:, None, None]
    else:
        p = d * (k // 2)
        xp = np.pad(x, ((0, 0), (p, p), (p, p)))
        Ho, Wo = (H + 2 * p - d * (k - 1) - 1) // s + 1, (W + 2 * p - d * (k - 1) - 1) // s + 1
        taps = [xp[:, i * d:i * d + s * (Ho - 1) + 1:s, j * d:j * d + s * (Wo - 1) + 1:s] for i in range(k) for j in range(k)]
        T = np.stack(taps, 1)                                    # (C, k*k, Ho, Wo)
        if g == 1:
            y = np.tensordot(w.reshape(w.shape[0], -1), T.reshape(C * k * k, Ho, Wo), axes=([1], [0]))
        else:
            y = (T * w.reshape(C, k * k)[:, :, None, None]).sum(1)
        y = y + b[:, None, None]
    return np.maximum(y, 0) if l["relu"] else y


def upsample(x, Ho, Wo):
    """Bilinear, align_corners=False (as torch.nn.functional.interpolate)."""
    C, H, W = x.shape

    def idx(n_out, n_in):
        src = np.maximum((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0)
        i0 = np.minimum(np.floor(src).astype(int), n_in - 1)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (src - i0).astype(np.float32)
    y0, y1, fy = idx(Ho, H)
    x0, x1, fx = idx(Wo, W)
    top = x[:, y0][:, :, x0] * (1 - fx) + x[:, y0][:, :, x1] * fx
    bot = x[:, y1][:, :, x0] * (1 - fx) + x[:, y1][:, :, x1] * fx
    return top * (1 - fy[:, None]) + bot * fy[:, None]


class NpSeg:
    def __init__(self, path):
        self.L = load(path)

    def logits(self, small_bgr):
        L = self.L
        x = small_bgr[..., ::-1].astype(np.float32) / 255.0
        x = 0.25 * (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2])
        x = np.ascontiguousarray(x.transpose(2, 0, 1))
        s1 = conv(x, L["stem"])
        y = conv(conv(s1, L["b1.dw"]), L["b1.pw"])
        s2 = y + conv(conv(y, L["b2.dw"]), L["b2.pw"])
        y = conv(conv(s2, L["b3.dw"]), L["b3.pw"])
        y = y + conv(conv(y, L["b4.dw"]), L["b4.pw"])
        y = y + conv(conv(y, L["b5.dw"]), L["b5.pw"])
        m = y.mean((1, 2))
        se = L["se"]["w"][:, :, 0, 0] @ m + L["se"]["b"]
        y = y * (1 / (1 + np.exp(-se)))[:, None, None]
        y = upsample(y, *s2.shape[1:])
        y = conv(conv(np.concatenate([y, s2]), L["d1.dw"]), L["d1.pw"])
        y = upsample(y, *s1.shape[1:])
        y = conv(conv(np.concatenate([y, s1]), L["d2.dw"]), L["d2.pw"])
        return conv(y, L["head"])

    def classes(self, small_bgr):
        lo = upsample(self.logits(small_bgr), small_bgr.shape[0], small_bgr.shape[1])
        return lo.argmax(0).astype(np.uint8)
