"""The dyadic certified head (OCH1): a head format the certificate proves exactly.

A row of the head is written w[j] = m[j] * 2**e[j] and b[j] = mb[j] * 2**e[j],
with m int16, mb int32 and e int32. Multiplying by a power of two is exact in
float64, so reading the head back dequantises exactly to the values the float
path computes - the certificate then proves the head itself, not a proxy.

certified_topk_dyadic is certified_topk on the shifted problem: token j's
score scaled by 2**(e[j] - min(e)). The scaling is positive and per token, so
the argmax and the first-index tie rule are unchanged while every comparison
stays an exact integer one.

File layout (little-endian): b"OCH1" | uint32 V | uint32 H | int32 e[V] |
int32 mb[V] | int16 m[V*H], row-major.

numpy is optional: it is used for speed when installed, and every function
has a pure-Python path with the same values.
"""
import math
import struct
from array import array
from pathlib import Path

try:
    import numpy as _np
except ImportError:
    _np = None

from .core import certified_topk, index

MAGIC = b"OCH1"
LIM = 2 ** 63 - 1


def _rows(W):
    """W as a list of float rows, from a numpy array or any nested sequence."""
    return [[float(x) for x in row] for row in W]


def write_head(path, W, b=None):
    """Write W (V x H floats) and b (V) as OCH1; returns (m, e, mb)."""
    rows = _rows(W)
    V = len(rows)
    H = len(rows[0]) if V else 0
    if any(len(r) != H for r in rows):
        raise ValueError('ragged head')
    b = [0.0] * V if b is None else [float(x) for x in b]
    m, e, mb = [], [], []
    for j, row in enumerate(rows):
        mx = max(map(abs, row), default=0.0)
        ej = (math.floor(math.log2(mx)) - 14) if mx > 0 else 0  # |m| <= 2**15-1
        scale = math.ldexp(1.0, -ej)                            # 2**-ej, exact
        m.append([max(-32768, min(32767, round(x * scale))) for x in row])
        mbj = round(b[j] * scale)
        if not -2 ** 31 <= mbj < 2 ** 31:
            raise ValueError('bias does not fit int32 at the row exponent')
        e.append(ej)
        mb.append(mbj)
    with open(path, 'wb') as f:
        f.write(MAGIC + struct.pack('<II', V, H))
        f.write(array('i', e).tobytes())
        f.write(array('i', mb).tobytes())
        f.write(array('h', [x for row in m for x in row]).tobytes())
    if _np is not None:
        return (_np.array(m, _np.int16), _np.array(e, _np.int32), _np.array(mb, _np.int32))
    return m, e, mb


def read_head(path):
    """Read an OCH1 file; returns (m VxH, e V, mb V) - numpy arrays when numpy is installed."""
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError('not an OCH1 file')
    V, H = struct.unpack_from('<II', data, 4)
    off = 12
    if len(data) != off + 4 * V + 4 * V + 2 * V * H:
        raise ValueError('truncated OCH1 file')
    e = array('i')
    e.frombytes(data[off:off + 4 * V])  # shortcut: native endianness; every supported host is little-endian
    off += 4 * V
    mb = array('i')
    mb.frombytes(data[off:off + 4 * V])
    off += 4 * V
    m = array('h')
    m.frombytes(data[off:off + 2 * V * H])
    if _np is not None:
        return (_np.frombuffer(m, '<i2').reshape(V, H).copy(),
                _np.frombuffer(e, '<i4').copy(), _np.frombuffer(mb, '<i4').copy())
    return [list(m[j * H:(j + 1) * H]) for j in range(V)], list(e), list(mb)


def dequant_head(m, e):
    """m * 2**e - exact (a power-of-two multiply never rounds)."""
    if _np is not None and isinstance(m, _np.ndarray):
        return _np.ldexp(m.astype(_np.float64), _np.asarray(e, _np.int64)[:, None])
    return [[float(x) * math.ldexp(1.0, int(ej)) for x in row] for row, ej in zip(m, e)]


def certified_topk_dyadic(gates, experts, radius, offsets, k, exps, boxes):
    """certified_topk for a head whose token j has exponent 2**exps[j].

    offsets, boxes and the values returned by experts are in the unscaled
    domain; every per-token quantity is shifted by 2**(exps[j] - min(exps))
    inside. Complete boxes (one per expert) are required, and every shifted
    value must fit int64 (a ValueError otherwise - never a silent wrap).
    The support and the count are exactly certified_topk's on the scaled
    problem, which decides the same top-k as the true one.
    """
    exps = [index(e) for e in exps]
    offsets = list(offsets)
    fs = tuple(experts)
    if len(exps) != len(offsets):
        raise ValueError('one exponent per token')
    if boxes is None or len(boxes) != len(fs):
        raise ValueError('complete boxes required')
    mn = min(exps)
    sh = [e - mn for e in exps]

    def shift(vals, s):
        if abs(vals) > (LIM >> s):
            raise ValueError('shifted value exceeds int64')
        return vals << s

    def scale(x):
        if _np is not None and isinstance(x, _np.ndarray):
            a = x.astype(_np.int64)
            shn = _np.array(sh, dtype=_np.int64)
            if bool((_np.abs(a) > _np.right_shift(_np.int64(LIM), shn)).any()):
                raise ValueError('shifted value exceeds int64')
            return _np.left_shift(a, shn)
        out = [shift(int(v), s) for v, s in zip(x, sh)]
        if len(out) != len(sh):
            raise ValueError('width')
        return out

    bx = [(scale(lo), scale(hi)) for lo, hi in boxes]

    def wrap(f):
        def call():
            return scale(f())
        return call

    return certified_topk(gates, [wrap(f) for f in fs], radius, scale(offsets), k, boxes=bx)
