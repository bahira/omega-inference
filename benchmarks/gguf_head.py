"""Run the certified head on a real quantized head read straight from a GGUF file.

A minimal GGUF v3 reader (header + tensor info + Q8_0 / F16 / F32 dequantization)
extracts `output.weight`, the model's head, from a llama.cpp quantized file, then
builds the same integer head as every other benchmark (wq = round(W*WS), bq) and
runs certified_topk(k=1) on a real hidden state of the matching transformers model.

Two checks make it trustworthy:
  - the dequantized head is compared to the transformers lm_head of the same
    model (Q8 quantization error, relative);
  - the certified support must contain the dense integer argmax (asserted).

Usage: python benchmarks/gguf_head.py [--gguf path] [--hf Qwen/Qwen2.5-0.5B-Instruct]
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference.core import certified_topk  # noqa: E402

HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8
GGUF_DEFAULT = next(iter(sorted((Path.home() / ".cache/huggingface/hub").glob(
    "models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots/*/*q4_k_m.gguf"))), None)

_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_gguf(path, want):
    """Return {name: float32 array} for the tensors named in `want`."""
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    version = struct.unpack("<I", f.read(4))[0]
    assert version == 3, version
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]
    alignment = 32

    def read_str():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n)

    def skip_value(t):
        if t == 8:
            read_str()
        elif t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                skip_value(et)
        else:
            f.read(_SZ[t])

    for _ in range(n_kv):
        key = read_str()
        t = struct.unpack("<I", f.read(4))[0]
        if key == b"general.alignment":
            alignment = struct.unpack("<I", f.read(4))[0]
        else:
            skip_value(t)

    infos = {}
    for _ in range(n_tensors):
        name = read_str().decode()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
        tt = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        infos[name] = (list(dims), tt, off)

    data_start = (f.tell() + alignment - 1) // alignment * alignment
    out = {}
    for name in want:
        dims, tt, off = infos[name]
        f.seek(data_start + off)
        n_elem = int(np.prod(dims))
        # shortcut: only the quant types the head uses are decoded, add ggml's
        # other types (Q4_K, Q6_K...) when the head stops being Q8_0.
        if tt == 8:  # Q8_0: 32 values per block, fp16 scale then 32 int8
            raw = np.frombuffer(f.read(n_elem // 32 * 34), np.uint8).reshape(-1, 34)
            d = raw[:, :2].copy().view("<f2").astype(np.float32).reshape(-1)
            q = raw[:, 2:].copy().view(np.int8).astype(np.float32)
            data = (d[:, None] * q).reshape(-1)
        elif tt == 1:  # F16
            data = np.frombuffer(f.read(n_elem * 2), "<f2").astype(np.float32)
        elif tt == 0:  # F32
            data = np.frombuffer(f.read(n_elem * 4), "<f4").astype(np.float32)
        else:
            raise NotImplementedError(f"ggml type {tt} for {name}")
        out[name] = data.reshape(dims[::-1])  # ggml ne0 is the fastest -> last axis
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(GGUF_DEFAULT) if GGUF_DEFAULT else None)
    ap.add_argument("--hf", default="Qwen/Qwen2.5-0.5B-Instruct")
    a = ap.parse_args()
    if not a.gguf:
        ap.error("no GGUF found in the cache: pass --gguf path")

    t = read_gguf(a.gguf, ["output.weight"])["output.weight"]
    Wq, bq0 = t, None
    print(f"gguf {Path(a.gguf).name} | output.weight {Wq.shape} dequantized")

    tok = AutoTokenizer.from_pretrained(a.hf, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.hf, local_files_only=True, dtype=torch.float32)
    model.eval()
    head = model.get_output_embeddings()
    Wref = head.weight.detach().float().numpy()
    assert Wref.shape == Wq.shape, (Wref.shape, Wq.shape)
    rel = float(np.linalg.norm(Wq - Wref) / np.linalg.norm(Wref))
    print(f"vs transformers lm_head: relative L2 error {rel:.4f} (Q8 quantization)")

    wq = np.rint(Wq * WS).astype(np.int64)
    b = head.bias.detach().float().numpy() if head.bias is not None else np.zeros(wq.shape[0])
    bq = np.rint(b * WS).astype(np.int64)
    V, H = wq.shape
    Hs = H // K
    Wt = np.ascontiguousarray(wq.T)
    ra = [np.abs(wq[:, k * Hs:(k + 1) * Hs]).sum(axis=1) for k in range(K)]

    seq = tok("The capital of France is", return_tensors="pt").input_ids
    with torch.no_grad():
        h = model.model(seq, use_cache=False).last_hidden_state[0, -1].numpy()
    hq = np.rint(h * HS).astype(np.int64)

    td = int(np.argmax(bq + wq @ hq))
    tf = int(torch.argmax(head(torch.from_numpy(h))).item())
    lo = np.empty((K, V), np.int64)
    hi = np.empty((K, V), np.int64)
    for k in range(K):
        sl = slice(k * Hs, (k + 1) * Hs)
        zk = hq[sl] @ Wt[sl]
        lo[k] = zk - D * ra[k]
        hi[k] = zk + D * ra[k]
    experts = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs] for k in range(K)]
    sup, cnt = certified_topk([1] * K, experts, 0, bq, 1, boxes=[(lo[k], hi[k]) for k in range(K)])
    assert sup[0] == td, (sup, td)
    print(f"hidden state from {a.hf} | dense int winner {td} | float winner {tf} "
          f"| certified support {sup} in {cnt} shard evaluations")
    print("certified head on a real GGUF-quantized head: exact (support contains the dense argmax)")


if __name__ == "__main__":
    main()
