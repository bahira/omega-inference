"""Driver for the C certificate (#1): dump, compile, verify, time.

Writes the head's certificate inputs (HeadProver's own quantization) to a
binary file, builds cert_kernel.c with and without -mavx2, checks that the C
output is identical to HeadProver.certify() field by field, and times the
dense float head, HeadProver and the two C builds on the same data.

Usage: python benchmarks/cert_c.py [--model MODEL] [--json out.json]
"""
import argparse
import json
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from real_model_rounded_bounds import MODEL, HeadProver, head  # noqa: E402


def dump(path, h, W, b, S, Sx):
    """The layout cert_kernel.c reads: V H S Sx h_abs | o | row_abs | hq | wq.

    hq and wq are int32: the driver checks that they fit and that the int64
    accumulation cannot overflow (H * max|wq| * max|hq| < 2^63)."""
    wq = np.rint(W * S).astype(np.int64)
    hq = np.rint(h * Sx).astype(np.int64)
    o = np.rint(b * S * Sx).astype(np.int64)
    row_abs = np.abs(W).sum(axis=1)
    h_abs = float(np.abs(h).sum())
    V, H = W.shape
    wmax, hmax = int(np.abs(wq).max()), int(np.abs(hq).max())
    assert wmax < 2 ** 31 and hmax < 2 ** 31, "operands do not fit int32"
    assert H * wmax * hmax < 2 ** 63, "int64 accumulation could overflow"
    with open(path, "wb") as f:
        f.write(struct.pack("<qqqqd", V, H, S, Sx, h_abs))
        f.write(o.astype("<i8").tobytes())
        f.write(row_abs.astype("<f8").tobytes())
        f.write(hq.astype("<i4").tobytes())
        f.write(wq.astype("<i4").tobytes())
    return wq @ hq


def build(src, out, avx2):
    cmd = ["gcc", "-O3", "-o", out, str(src)] + (["-mavx2"] if avx2 else [])
    subprocess.run(cmd, check=True)
    return out


def run(exe, data, repeats=1, z_out=None):
    cmd = [exe, data, str(repeats), str(z_out) if z_out else "-"]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def median_ms(fn, repeat=5):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--json")
    a = ap.parse_args()
    h, W, b, logits = head(a.model)
    V, H = W.shape
    print(f"model {a.model} | V {V} | H {H} | float argmax {int(np.argmax(logits))}")

    tmp = Path(tempfile.mkdtemp(prefix="cert_c_"))
    data = tmp / "cert.bin"
    exe_avx = build(HERE / "cert_kernel.c", tmp / "cert_avx2.exe", True)
    exe_plain = build(HERE / "cert_kernel.c", tmp / "cert_plain.exe", False)

    dense_ms = median_ms(lambda: W @ h + b)
    print(f"dense float head: {dense_ms:.2f} ms")

    rows = []
    for S, Sx in [(2 ** 13, 2 ** 9), (2 ** 14, 2 ** 10)]:
        prover = HeadProver(h, W, b, S, Sx)
        py = prover.certify()
        z_ref = dump(data, h, W, b, S, Sx)
        py_ms = median_ms(prover.certify)
        c_avx = run(exe_avx, data, repeats=3, z_out=tmp / "z.bin")
        z_c = np.fromfile(tmp / "z.bin", dtype=np.int64)
        z_exact = bool((z_c == z_ref).all())
        c_plain = run(exe_plain, data, repeats=3)
        avx_ms = c_avx["ms"]  # timed inside the kernel, file read excluded
        plain_ms = c_plain["ms"]
        same = z_exact and all(py[k] == c_avx[k] == c_plain[k]
                               for k in ("proven", "winner", "tightest_gap", "tightest_rival",
                                         "rivals_above_lo_a", "max_E"))
        print(f"S*Sx=2^{S.bit_length() - 1 + Sx.bit_length() - 1}: proven {py['proven']} "
              f"winner {py['winner']} gap {py['tightest_gap']} | identical {same} | "
              f"HeadProver {py_ms:.0f} ms | C avx2 {avx_ms:.0f} ms | C plain {plain_ms:.0f} ms | "
              f"dense {dense_ms:.1f} ms")
        rows.append({"scale": S * Sx, "S": S, "Sx": Sx, "proven": bool(py["proven"]),
                     "winner": py["winner"], "tightest_gap": py["tightest_gap"],
                     "identical": bool(same), "z_exact": z_exact, "headprover_ms": round(py_ms, 1),
                     "c_avx2_ms": round(avx_ms, 1), "c_plain_ms": round(plain_ms, 1),
                     "dense_ms": round(dense_ms, 2)})

    if a.json:
        Path(a.json).write_text(json.dumps({"model": a.model, "rows": rows}, indent=2),
                                encoding="utf-8")


if __name__ == "__main__":
    main()
