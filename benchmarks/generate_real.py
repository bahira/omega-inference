"""Generate real tokens on Qwen2.5-0.5B, greedy, with three head decisions.

One generation loop: at each step the forward runs once and the three head
decisions are timed on the same hidden state, so the comparison does not depend
on the machine's load between methods:
  float     - the model's own float head (what it does today);
  dense_int - the integer argmax of wq @ hq + bq (numpy int64);
  certified - certified_topk(k=1) on the whole head as one expert: the exact
              float64 GEMM scores the head, the box is that score +- D*|W|_row
              (M34), and the single expert returns the cached score; the support
              of size 1 is the same decision with a machine-checkable certificate.
The sequence is driven by dense_int; the certified token must equal it every step
(asserted), and the float head's token is reported next to it.

Metrics per method: mean head ms, and tokens/s = 1/(mean forward + mean head).
For the certified head, the experts evaluated per token are reported too.

Usage: python benchmarks/generate_real.py [--tokens 8] [--json out.json]
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference.core import certified_topk  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"
HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--xeno-lang", help="xeno-lang checkout: also run the certified head through the XL loop kernel")
    ap.add_argument("--json")
    a = ap.parse_args()

    kernels = None
    if a.xeno_lang:
        import tempfile
        sys.path.insert(0, str(Path(__file__).resolve().parent / "xl"))
        from topk_ctypes import TopkKernels, build
        kernels = TopkKernels(build(a.xeno_lang, Path(tempfile.mkdtemp(prefix="xl_dll_"))))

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
    Wt = np.ascontiguousarray(wq.T)
    ra = [np.abs(wq[:, k * Hs:(k + 1) * Hs]).sum(axis=1) for k in range(K)]
    ra_g = np.abs(wq).sum(axis=1)
    W64 = wq.astype(np.float64)
    wmax = int(np.abs(wq).max())  # once: np.abs(wq) allocates a 1 GiB temporary
    seq = tok(PROMPT, return_tensors="pt").input_ids
    print(f"model {MODEL} | V {V} | H {H} | prompt {PROMPT!r} | greedy, {a.tokens} tokens")

    fwd_ms, heads = [], {"float": [], "dense_int": [], "certified": []}
    if kernels:
        heads["certified_xl"] = []
        heads["certified_head_xl"] = []
    evals = []
    text = []
    float_text = []
    g_arr = np.ones(K, np.int64)
    low = np.empty(V, np.int64)
    up = np.empty(V, np.int64)
    out = np.zeros(V, np.uint8)
    w32 = wq.astype(np.int32)
    ra_arr = np.stack(ra)
    lo_buf = np.empty((K, V), np.int64)
    hi_buf = np.empty((K, V), np.int64)
    zz_buf = np.empty((K, V), np.int64)

    def shard_boxes(hq):
        lo = np.empty((K, V), np.int64)
        hi = np.empty((K, V), np.int64)
        zz = np.empty((K, V), np.int64)
        for k in range(K):
            sl = slice(k * Hs, (k + 1) * Hs)
            zk = hq[sl] @ Wt[sl]
            zz[k] = zk
            lo[k] = zk - D * ra[k]
            hi[k] = zk + D * ra[k]
        return lo, hi, zz
    past = None
    for step in range(a.tokens):
        t0 = time.perf_counter()
        with torch.no_grad():
            mo = model.model(seq if step == 0 else seq[:, -1:], past_key_values=past, use_cache=True)
            h = mo.last_hidden_state[0, -1].numpy()
            past = mo.past_key_values
        fwd_ms.append(1000 * (time.perf_counter() - t0))
        hq = np.rint(h * HS).astype(np.int64)

        t0 = time.perf_counter()
        tf = int(torch.argmax(head(torch.from_numpy(h))).item())
        heads["float"].append(1000 * (time.perf_counter() - t0))

        t0 = time.perf_counter()
        td = int(np.argmax(bq + wq @ hq))
        heads["dense_int"].append(1000 * (time.perf_counter() - t0))

        t0 = time.perf_counter()
        fast = int(np.abs(hq).max()) * wmax * H < 2 ** 53
        z0 = (W64 @ hq.astype(np.float64)).astype(np.int64) if fast else hq @ Wt
        sup, cnt = certified_topk([1], [lambda: z0], 0, bq, 1,
                                  boxes=[(z0 - D * ra_g, z0 + D * ra_g)])
        heads["certified"].append(1000 * (time.perf_counter() - t0))
        evals.append(cnt)
        assert sup[0] == td, (sup, td)

        if kernels:
            t0 = time.perf_counter()
            lo, hi, zz = shard_boxes(hq)
            p = bq.copy()
            r = kernels.run_loop(lo, hi, zz, bq, g_arr, p, low, up, out, 1)
            heads["certified_xl"].append(1000 * (time.perf_counter() - t0))
            assert int(np.flatnonzero(out)[0]) == td, (out.nonzero(), td)

        if kernels:
            t0 = time.perf_counter()
            p = bq.copy()
            r = kernels.run_head(w32, hq, bq, g_arr, ra_arr, D, p, low, up, lo_buf, hi_buf, zz_buf, out, 1)
            heads["certified_head_xl"].append(1000 * (time.perf_counter() - t0))
            assert int(np.flatnonzero(out)[0]) == td, (out.nonzero(), td)

        text.append(td)
        float_text.append(tf)
        seq = torch.cat([seq, torch.tensor([[td]])], dim=1)

    fwd = statistics.mean(fwd_ms)
    res = {"forward_ms": round(fwd, 1), "tokens": a.tokens,
           "text_dense": tok.decode(text), "evals": evals}
    print(f"forward: {fwd:.0f} ms/token (the same for every method)")
    for name, ts in heads.items():
        m = statistics.mean(ts)
        res[name] = {"mean_head_ms": round(m, 1), "tokens_per_s": round(1000 / (fwd + m), 3)}
        print(f"{name:9s} head {m:8.1f} ms/token -> {1000 / (fwd + m):.3f} tok/s")
    res["text_float"] = tok.decode(float_text)
    print(f"text (integer dense, certified identical every step): {res['text_dense']!r}")
    print(f"text (float head): {res['text_float']!r} - "
          f"{'same' if res['text_float'] == res['text_dense'] else 'differs: the quantised head is not the float head'}")
    print(f"certified: {sum(evals)} expert evaluations (K=1) for {a.tokens} tokens")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
