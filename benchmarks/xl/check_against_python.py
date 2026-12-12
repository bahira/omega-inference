"""Check the XL kernels against omega-inference, bit for bit.

Reads the cases dumped by driver.c in the current directory:
  xl_case_<d>_<C>.txt      - the margin table and winner of each shape
  xl_acquire_<d>_<C>.txt   - inputs and the (reads, winner) of each acquire strategy

Usage: python benchmarks/xl/check_against_python.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from omega_inference import AffineModel, acquire  # noqa: E402

STRATEGIES = ("fixed", "impact", "greedy")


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


def main():
    cases = sorted(Path(".").glob("xl_case_*.txt"))
    assert cases, "no xl_case_*.txt: run the XL driver first"
    for p in cases:
        check_table(p)
    for p in sorted(Path(".").glob("xl_acquire_*.txt")):
        check_acquire(p)


if __name__ == "__main__":
    main()
