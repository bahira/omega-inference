"""Check the XL kernels against omega-inference, bit for bit.

Reads the cases dumped by driver.c in the current directory:
  xl_case_<d>_<C>.txt      - the margin table and winner of each shape
  xl_acquire_<d>_<C>.txt   - inputs and the (reads, winner) of each acquire strategy

Usage: python benchmarks/xl/check_against_python.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from omega_inference import AffineModel, acquire, envelope_sample  # noqa: E402

STRATEGIES = ("fixed", "impact", "greedy")
M64 = (1 << 64) - 1


class SplitMix64:
    """The same RNG as sm_next in margin_table.xl (u64 wraparound)."""

    def __init__(self, seed):
        self.s = seed & M64

    def __call__(self, bound):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        z ^= z >> 31
        return z % bound


def parse(path):
    lines = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip()]
    d = int(lines[0][1])
    C = int(lines[1][1])
    assert lines[2] == ["W"]
    W = [[int(v) for v in lines[3 + a]] for a in range(C)]
    pos = 3 + C
    assert lines[pos] == ["b"]
    b = [int(v) for v in lines[pos + 1]]
    pos += 2
    values = {}
    for key in ("lo", "hi", "obs", "known"):
        assert lines[pos] == [key]
        values[key] = [int(v) for v in lines[pos + 1]]
        pos += 2
    rest = lines[pos:]
    return d, C, W, b, values, rest


def check_table(path):
    d, C, W, b, values, rest = parse(path)
    assert rest[0][0] == "winner"
    winner = int(rest[0][1])
    assert rest[1] == ["T"]
    T_xl = [[int(v) for v in rest[2 + a]] for a in range(C)]
    model = AffineModel(W, b, values["lo"], values["hi"])
    obs = {i: x for i, (x, k) in enumerate(zip(values["obs"], values["known"])) if k}
    assert len(W) == C and len(W[0]) == d
    assert model._table(obs) == T_xl, "margin table differs"
    cert = model.certify(obs)
    winner_py = -1 if cert is None else cert.winner
    assert winner_py == winner, f"winner differs: python {winner_py} vs xl {winner}"
    print(f"OK {path}: d={d} C={C} winner={winner} table identical ({C}x{C})")


def check_acquire(path):
    d, C, W, b, values, rest = parse(path)
    model = AffineModel(W, b, values["lo"], values["hi"])
    for line in rest:
        assert line[0] == "strategy", line
        s, reads_xl, winner_xl = int(line[1]), int(line[3]), int(line[5])
        cert, reads = acquire(model, values["obs"].__getitem__, strategy=STRATEGIES[s])
        assert model.verify(cert)
        assert reads == reads_xl, f"strategy {s}: reads differ: python {reads} vs xl {reads_xl}"
        assert cert.winner == winner_xl, f"strategy {s}: winner differs: python {cert.winner} vs xl {winner_xl}"
        print(f"OK {path}: d={d} C={C} {STRATEGIES[s]}: reads={reads} winner={cert.winner} identical")


def check_sampler(path):
    lines = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip()]
    head = [ln for ln in lines if ln[0] != "draw"]
    draws = [ln for ln in lines if ln[0] == "draw"]
    lo = [int(x[0]) for x in head]
    hi = [int(x[1]) for x in head]
    w = [int(x[2]) for x in head]
    for line in draws:
        seed, j_xl, reads_xl = int(line[1]), int(line[3]), int(line[5])
        j, reads = envelope_sample(lo, hi, w.__getitem__, rng=SplitMix64(seed), cap=64)
        assert j == j_xl, f"seed {seed}: draw differs: python {j} vs xl {j_xl}"
        assert reads == reads_xl, f"seed {seed}: reads differ: python {reads} vs xl {reads_xl}"
    print(f"OK {path}: {len(draws)} draws identical (index and weight reads)")


def check_i128(path):
    """The 128-bit XL table against exact Python integers."""
    d, C, W, b, values, rest = parse(path)
    assert rest[0][0] == "winner"
    winner = int(rest[0][1])
    assert rest[1] == ["T"]
    T_xl = []
    for a in range(C):
        row = rest[2 + a]
        assert len(row) == 2 * C
        T_xl.append([int(row[2 * j]) * 2 ** 64 + int(row[2 * j + 1]) for j in range(C)])
    model = AffineModel(W, b, values["lo"], values["hi"])
    obs = {i: x for i, (x, k) in enumerate(zip(values["obs"], values["known"])) if k}
    T_py = model._table(obs)
    assert T_py == T_xl, "128-bit margin table differs"
    cert = model.certify(obs)
    winner_py = -1 if cert is None else cert.winner
    assert winner_py == winner, f"winner differs: python {winner_py} vs xl {winner}"
    assert max(abs(v) for row in T_py for v in row) > 2 ** 63, "the i64 table would not overflow: weak case"
    print(f"OK {path}: d={d} C={C} winner={winner} 128-bit table identical (max |T| = {max(abs(v) for row in T_py for v in row):.3e})")


def main():
    cases = sorted(Path(".").glob("xl_case_*.txt"))
    assert cases, "no xl_case_*.txt: run the XL driver first"
    for p in cases:
        check_table(p)
    for p in sorted(Path(".").glob("xl_acquire_*.txt")):
        check_acquire(p)
    for p in sorted(Path(".").glob("xl_sampler.txt")):
        check_sampler(p)
    for p in sorted(Path(".").glob("xl_i128.txt")):
        check_i128(p)


if __name__ == "__main__":
    main()
