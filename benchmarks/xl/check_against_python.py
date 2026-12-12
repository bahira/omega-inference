"""Check the XL margin-table kernel against omega-inference, bit for bit.

Reads the case dumped by driver.c (default xl_case_d64.txt) and asserts that
AffineModel._table and AffineModel.certify reproduce the XL kernel's table and
winner exactly.

Usage: python benchmarks/xl/check_against_python.py [case file]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from omega_inference import AffineModel  # noqa: E402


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
    assert lines[pos][0] == "winner"
    winner = int(lines[pos][1])
    assert lines[pos + 1] == ["T"]
    T = [[int(v) for v in lines[pos + 2 + a]] for a in range(C)]
    return d, C, W, b, values, winner, T


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "xl_case_d64.txt"
    d, C, W, b, values, winner, T_xl = parse(path)
    model = AffineModel(W, b, values["lo"], values["hi"])
    obs = {i: x for i, (x, k) in enumerate(zip(values["obs"], values["known"])) if k}
    T_py = model._table(obs)
    cert = model.certify(obs)
    winner_py = -1 if cert is None else cert.winner
    assert len(W) == C and len(W[0]) == d
    assert T_py == T_xl, "margin table differs"
    assert winner_py == winner, f"winner differs: python {winner_py} vs xl {winner}"
    print(f"OK {path}: d={d} C={C} winner={winner} table identical ({C}x{C})")


if __name__ == "__main__":
    main()
