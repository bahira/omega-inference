"""XL vs Python on certified_topk's bookkeeping pass, on the real Qwen head.

Builds the exact per-shard integer boxes of the Qwen2.5-0.5B head (the M19
construction), dumps them, compiles benchmarks/xl/topk_pass.xl, runs the XL
kernel, then runs the same pass in Python (core._topk_pass on the same boxes)
and asserts that (v, i, excluded) are identical before reporting the times.

Usage:
  python benchmarks/xl/run_topk_bench.py --xeno-lang C:\\path\\to\\xeno-lang [--json out.json]
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omega_inference.core import _topk_pass  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"
HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8
KS = (1, 10, 100)


def median_ms(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(1000 * (time.perf_counter() - t0))
    return sorted(ts)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeno-lang", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    xeno = Path(a.xeno_lang)

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
    model.eval()
    head = model.get_output_embeddings()
    W = head.weight.detach().float().numpy()
    b = head.bias.detach().float().numpy() if head.bias is not None else np.zeros(W.shape[0])
    wq = np.rint(W * WS).astype(np.int64)
    bq = np.rint(b * WS).astype(np.int64)
    V, H = wq.shape
    Hs = H // K
    ids = tok(PROMPT, return_tensors="pt").input_ids
    with torch.no_grad():
        h = model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy()
    hq = np.rint(h * HS).astype(np.int64)

    lo = np.empty((K, V), np.int64)
    hi = np.empty((K, V), np.int64)
    ras = []
    for k in range(K):
        sl = slice(k * Hs, (k + 1) * Hs)
        zk = hq[sl] @ np.ascontiguousarray(wq[:, sl].T)
        ra = np.abs(wq[:, sl]).sum(axis=1)
        ras.append(ra)
        lo[k] = zk - D * ra
        hi[k] = zk + D * ra
    z = bq + hq @ wq.T
    dense = int(np.argmax(z))
    print(f"model {MODEL} | V {V} | H {H} | K {K} shards of {Hs} | prompt {PROMPT!r} | dense argmax {dense}")

    work = Path(tempfile.mkdtemp(prefix="xl_topk_"))
    lo.tofile(work / "lo.bin")
    hi.tofile(work / "hi.bin")
    bq.tofile(work / "bq.bin")
    assert np.abs(wq).max() < 2**31
    wq.astype(np.int32).tofile(work / "w.bin")
    hq.tofile(work / "hq.bin")
    np.stack(ras).tofile(work / "ra.bin")
    zz = np.empty((K, V), np.int64)
    for k in range(K):
        sl = slice(k * Hs, (k + 1) * Hs)
        zz[k] = hq[sl] @ np.ascontiguousarray(wq[:, sl].T)
    zz.tofile(work / "zz.bin")
    subprocess.run([sys.executable, str(xeno / "xlc.py"), str(HERE / "topk_pass.xl"),
                    "-o", str(work / "topk_pass.c"), "--manifest", str(work / "topk_pass.json")],
                   check=True, cwd=work)
    exe = work / ("xl_topk.exe" if sys.platform == "win32" else "xl_topk")
    subprocess.run(["gcc", "-std=c11", "-O3", "-mavx2", "-mfma", "-ffast-math", "-fopenmp-simd",
                    "-I", str(xeno / "runtime"), str(work / "topk_pass.c"),
                    str(HERE / "topk_driver.c"), "-lm", "-o", str(exe)],
                   check=True, cwd=work)
    out = subprocess.run([str(exe), str(work)], check=True, capture_output=True, text=True).stdout
    lines = [json.loads(ln) for ln in out.splitlines() if ln.startswith("{")]
    xl = {r["k"]: r for r in lines if r["kind"] == "pass"}
    xl_loop = next(r for r in lines if r["kind"] == "loop")
    xl_head = next(r for r in lines if r["kind"] == "head")

    # The same pass in Python: g = 1 and no shard done, exactly certified_topk's split.
    plo = [lo[i].tolist() for i in range(K)]
    phi = [hi[i].tolist() for i in range(K)]
    bql = bq.tolist()
    rows = []
    for kk in KS:
        def run():
            low = [bql[t] + sum(plo[i][t] for i in range(K)) for t in range(V)]
            up = [bql[t] + sum(phi[i][t] for i in range(K)) for t in range(V)]
            return _topk_pass(low, up, kk)
        v, i, excluded = run()
        x = xl[kk]
        assert (v, i, len(excluded)) == (x["v"], x["i"], x["excluded"]), ((v, i, len(excluded)), x)
        py_ms = median_ms(run)
        rows.append({"k": kk, "xl_ms": x["median_ms"], "python_ms": round(py_ms, 1),
                     "speedup": round(py_ms / x["median_ms"], 1), "excluded": x["excluded"],
                     "v": v, "i": i})
        print(f"| {kk} | {x['median_ms']:.4f} ms | {py_ms:.1f} ms | {py_ms / x['median_ms']:.0f}x | "
              f"{x['excluded']} | {v} | {i} |")

    print(f"\nexcluded counts and k-th best lower bounds identical in XL and Python (asserted)")

    # The full certified_topk loop, same boxes, same shard scores, no centers.
    from omega_inference.core import certified_topk
    experts = [lambda k=k: zz[k] for k in range(K)]
    bx = [(lo[k], hi[k]) for k in range(K)]
    t0 = time.perf_counter()
    support, count = certified_topk([1] * K, experts, 0, bq, 10, boxes=bx)
    py_loop_s = time.perf_counter() - t0
    assert set(support) == set(xl_loop["support"]) and count == xl_loop["count"], (support, count, xl_loop)
    xl_s = xl_loop["median_ms"] / 1000
    print(f"\nfull certified_topk loop (k=10, boxes given): "
          f"XL {xl_loop['median_ms']:.1f} ms ({1 / xl_s:.1f} tok/s) vs "
          f"Python {py_loop_s:.1f} s ({1 / py_loop_s:.3f} tok/s) = {py_loop_s / xl_s:.0f}x, "
          f"support {len(support)} tokens and {count} evaluations identical (asserted)")

    # The whole head in XL: the int32 matvec, the boxes and the loop, one call.
    t0 = time.perf_counter()
    support_h, count_h = certified_topk([1] * K, experts, 0, bq, 10, boxes=bx)
    py_head_s = time.perf_counter() - t0
    assert set(support_h) == set(xl_head["support"]) and count_h == xl_head["count"], (support_h, count_h, xl_head)
    xh_s = xl_head["median_ms"] / 1000
    print(f"whole head (matvec + boxes + loop, k=10): XL {xl_head['median_ms']:.1f} ms vs "
          f"Python+numpy {py_head_s * 1000:.0f} ms = {py_head_s / xh_s:.1f}x, "
          f"support and evaluations identical (asserted)")
    if a.json:
        Path(a.json).write_text(json.dumps({"model": MODEL, "prompt": PROMPT, "V": int(V), "H": int(H),
                                           "K": K, "rows": rows,
                                           "loop": {"k": 10, "xl_ms": xl_loop["median_ms"],
                                                    "python_s": round(py_loop_s, 2),
                                                    "count": count,
                                                    "status": xl_loop["status"],
                                                    "alive": xl_loop["alive"]},
                                           "head": {"k": 10, "xl_ms": xl_head["median_ms"],
                                                    "python_ms": round(1000 * py_head_s, 1),
                                                    "count": count_h}}, indent=2))
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
