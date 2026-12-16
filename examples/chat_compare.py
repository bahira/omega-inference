"""Talk to a real model, with and without the omega certified head, on CPU.

Loads a small instruction model (Qwen2.5-0.5B-Instruct by default) and answers
each prompt twice, greedily, from the same weights:
  standard - the model's own float head (what it does today);
  omega    - certified_topk(k=1) on the whole head as one expert: the exact
             decision under an integer box, asserted every step to contain the
             quantized head's argmax, with the shards it had to evaluate
             counted (usually none). The matvec runs as one cached float64
             GEMM, exact while sum|w_i h_i| stays below 2^53 (checked);
  omega_xl - the same certified decision through the XL whole-head kernel
             (only with --xeno-lang; needs a xeno-lang checkout);
  dyadic   - the head written as OCH1 (w = m * 2**e) and certified on that
             exact format (only with --dyadic): the certificate proves the
             15-bit dyadic head itself, not a quantized proxy of the float one.

The two texts can differ: the certificate is exact for the *quantized* head,
not the float one - the tool prints where they first diverge, so the
difference is visible instead of hidden.

Usage:
  python examples/chat_compare.py --prompt "Explain what a certificate is, briefly."
  python examples/chat_compare.py --interactive
  python examples/chat_compare.py --prompt "..." --xeno-lang C:/Users/Yuri/Documents/xeno-lang
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omega_inference import certified_topk, certified_topk_dyadic, read_head  # noqa: E402

HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_PROMPTS = [
    "Explain in one sentence what an exact decision certificate is.",
    "Write a haiku about integer arithmetic.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tokens", type=int, default=24, help="max new tokens per answer")
    ap.add_argument("--prompt", action="append", help="repeatable; --interactive reads from stdin")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--xeno-lang", help="xeno-lang checkout: also answer through the XL kernel")
    ap.add_argument("--dyadic", action="store_true", help="also answer on the OCH1 dyadic head")
    ap.add_argument("--json")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, dtype=torch.float32)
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
    ra_g = np.abs(wq).sum(axis=1)  # one expert: the whole head's row L1 norms
    # the exact float64 GEMM: every partial sum is an integer below 2^53 as long
    # as sum|w_i h_i| <= max|w| * max|h| * H fits, which is checked per token.
    # The int64 weights and the BLAS-ready copy are built once, not per call.
    Wmax = int(np.abs(wq).max())
    W64 = wq.astype(np.float64)
    Wt64 = np.ascontiguousarray(W64.T)

    def exact_int(a64, b, hq):
        """a64 @ b in float64, rounded - exact when the guard holds, int64 otherwise."""
        if int(np.abs(hq).max()) * Wmax * a64.shape[1] < 2 ** 53:
            return (a64 @ b.astype(np.float64)).astype(np.int64)
        return None

    g_arr = np.ones(K, np.int64)
    w32 = wq.astype(np.int32)
    ra_arr = np.stack(ra)
    lo_buf = np.empty((K, V), np.int64)
    hi_buf = np.empty((K, V), np.int64)
    zz_buf = np.empty((K, V), np.int64)
    low = np.empty(V, np.int64)
    up = np.empty(V, np.int64)
    out = np.zeros(V, np.uint8)

    kernels = None
    if a.xeno_lang:
        import tempfile
        sys.path.insert(0, str(ROOT / "benchmarks" / "xl"))
        from topk_ctypes import TopkKernels, build
        kernels = TopkKernels(build(Path(a.xeno_lang), Path(tempfile.mkdtemp(prefix="xl_dll_"))))

    print(f"model {a.model} | head V {V} x H {H} | CPU, greedy, "
          f"at most {a.tokens} new tokens", flush=True)

    def shard_boxes(hq):
        lo = np.empty((K, V), np.int64)
        hi = np.empty((K, V), np.int64)
        zz = np.empty((K, V), np.int64)
        hq64 = hq.astype(np.float64)
        fast = int(np.abs(hq).max()) * Wmax * Hs < 2 ** 53
        for k in range(K):
            sl = slice(k * Hs, (k + 1) * Hs)
            zk = ((hq64[sl] @ Wt64[sl]).astype(np.int64) if fast
                  else hq[sl] @ Wt[sl])
            zz[k] = zk
            lo[k] = zk - D * ra[k]
            hi[k] = zk + D * ra[k]
        return lo, hi, zz

    def dense_argmax(hq):
        z = exact_int(W64, hq, hq)
        return int(np.argmax(bq + (z if z is not None else wq @ hq)))

    def standard(h):
        return int(torch.argmax(head(torch.from_numpy(h))).item()), 0, None

    def omega(h):
        # a dense head is one expert: the per-shard boxes sum to the whole-head
        # box, so the certificate is identical while the weight stream is read
        # by one BLAS GEMM instead of K small ones (2.5x on the loaded machine).
        hq = np.rint(h * HS).astype(np.int64)
        z = exact_int(W64, hq, hq)
        if z is None:
            z = wq @ hq
        lo = z - D * ra_g
        hi = z + D * ra_g
        sup, cnt = certified_topk([1], [lambda: z], 0, bq, 1, boxes=[(lo, hi)])
        return sup[0], cnt, hq

    def omega_xl(h):
        hq = np.rint(h * HS).astype(np.int64)
        _, _, zz = shard_boxes(hq)
        p = bq.copy()
        kernels.run_head(w32, hq, bq, g_arr, ra_arr, D, p, low, up, lo_buf, hi_buf,
                         zz_buf, out, 1)
        return int(np.flatnonzero(out)[0]), 0, hq

    dyadic_head = None
    if a.dyadic:
        # OCH1 = m * 2**e per row, written here with numpy (write_head walks
        # 136M Python floats one by one) and read back through the library.
        import struct
        import tempfile
        mx = np.abs(wq).max(axis=1)
        e = np.where(mx > 0, np.frexp(mx)[1] - 15, 0).astype(np.int32)  # floor(log2 mx) - 14
        sc = np.ldexp(1.0, -e.astype(np.int64))
        m = np.clip(np.rint(wq * sc[:, None]), -32768, 32767).astype(np.int16)
        mb = np.rint(bq * sc).astype(np.int32)
        path = Path(tempfile.mkdtemp(prefix="och1_")) / "head.och1"
        with open(path, "wb") as f:
            f.write(b"OCH1" + struct.pack("<II", V, H))
            f.write(e.tobytes() + mb.tobytes() + m.reshape(-1).tobytes())
        m, e, mb = read_head(path)
        ra_m = np.abs(m.astype(np.int64)).sum(axis=1)
        m64 = m.astype(np.float64)
        sh = e.astype(np.int64) - int(e.min())

    def omega_dyadic(h):
        hq = np.rint(h * HS).astype(np.int64)
        # exact in float64: |m| <= 2^15, |hq| <= 2^10, H = 896 -> below 2^53
        z = (m64 @ hq.astype(np.float64)).astype(np.int64)
        sup, cnt = certified_topk_dyadic([1], [lambda: z], 0, mb, 1, e,
                                         boxes=[(z - D * ra_m, z + D * ra_m)])

        def reference():
            # the dyadic head's own argmax, exactly: (mb + z) * 2**e, shifted
            # to the min exponent; the max keeps the first index on a tie
            v = [(int(o) + int(zz)) << int(s) for o, zz, s in zip(mb, z, sh)]
            return max(range(V), key=lambda j: (v[j], -j))
        return sup[0], cnt, reference

    methods = [("standard", standard), ("omega", omega)]
    if a.dyadic:
        methods.append(("dyadic", omega_dyadic))
    if kernels:
        methods.append(("omega_xl", omega_xl))

    def answer(user):
        msgs = [{"role": "user", "content": user}]
        text = (tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                if getattr(tok, "chat_template", None) else user)
        seq = tok(text, return_tensors="pt").input_ids
        print(f"\n=== prompt: {user}")
        res = {}
        for name, decide in methods:
            past, ids, hms, fms, evals = None, [], [], [], 0
            s = seq
            for step in range(a.tokens):
                t0 = time.perf_counter()
                with torch.no_grad():
                    mo = model.model(s if step == 0 else s[:, -1:], past_key_values=past,
                                     use_cache=True)
                    h = mo.last_hidden_state[0, -1].numpy()
                    past = mo.past_key_values
                fms.append(1000 * (time.perf_counter() - t0))
                t0 = time.perf_counter()
                tid, cnt, check = decide(h)
                hms.append(1000 * (time.perf_counter() - t0))
                evals += cnt
                if check is not None:
                    # verified outside the timed region: the reference is not part
                    # of the certified head's cost
                    ref = check() if callable(check) else dense_argmax(check)
                    assert tid == ref, (tid, ref)
                ids.append(tid)
                s = torch.cat([s, torch.tensor([[tid]])], dim=1)
                if tok.eos_token_id is not None and tid == tok.eos_token_id:
                    break
            f, hd = statistics.mean(fms), statistics.mean(hms)
            res[name] = {"text": tok.decode(ids, skip_special_tokens=True).strip(), "ids": ids, "evals": evals,
                         "forward_ms": round(f, 1), "head_ms": round(hd, 1),
                         "tokens_per_s": round(1000 / (f + hd), 3)}
        base = res["standard"]["ids"]
        for name, r in res.items():
            same = sum(1 for x, y in zip(base, r["ids"]) if x == y)
            r["same_prefix"] = same
            print(f"\n[{name}] {r['tokens_per_s']:6.2f} tok/s  (forward {r['forward_ms']:.0f} ms, "
                  f"head {r['head_ms']:.0f} ms/token, {r['evals']} shard evaluations)")
            print(f"  {r['text']!r}")
            if name != "standard":
                print(f"  same tokens as standard: {same}/{len(r['ids'])}"
                      + ("" if same == len(base) == len(r['ids'])
                         else f" (first divergence at {same})"))
        return res

    res = {}
    for p in a.prompt or ([] if a.interactive else DEFAULT_PROMPTS):
        res[p] = answer(p)
    if a.interactive:
        print("\nInteractive: type a prompt, empty line to quit.")
        while True:
            try:
                p = input("> ").strip()
            except EOFError:
                break
            if not p:
                break
            res[p] = answer(p)
    if a.json:
        Path(a.json).write_text(__import__("json").dumps(res, indent=2), encoding="utf-8")
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
