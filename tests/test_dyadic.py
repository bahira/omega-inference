import random
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

try:
    import numpy as np
except ImportError:  # numpy is optional: the dyadic head works on plain lists
    np = None

from omega_inference import (certified_topk, certified_topk_dyadic, dequant_head,
                             read_head, write_head)


class Tests(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy is optional")
    def test_roundtrip(self):
        r = random.Random(1)
        V, H = 7, 5
        W = np.array([[r.uniform(-1, 1) * 2.0 ** r.randint(-8, 8) for _ in range(H)]
                      for _ in range(V)])
        b = np.array([r.uniform(-1, 1) for _ in range(V)])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "head.och1"
            write_head(path, W, b)
            m, e, mb = read_head(path)
            self.assertEqual(m.shape, (V, H))
            self.assertEqual(len(e), V)
        D = dequant_head(m, e)
        # the stored values ARE the float64 values: m * 2**e is exact
        self.assertTrue(np.array_equal(D, np.ldexp(m.astype(np.float64), e[:, None])))
        self.assertTrue(np.array_equal(np.ldexp(mb.astype(np.float64), e), mb * 2.0 ** e))
        # and a 15-bit-mantissa approximation of the original head
        self.assertLess(np.linalg.norm(D - W) / np.linalg.norm(W), 1e-3)

    def test_exact_against_fractions(self):
        r = random.Random(2)
        for _ in range(30):
            V, H, K = 12, 6, 3
            Hs = H // K
            m = [[r.randint(-300, 300) for _ in range(H)] for _ in range(V)]
            e = [r.randint(-4, 4) for _ in range(V)]
            mb = [r.randint(-50, 50) for _ in range(V)]
            hq = [r.randint(-5, 5) for _ in range(H)]
            z = [[sum(m[j][k * Hs + t] * hq[k * Hs + t] for t in range(Hs)) for k in range(K)]
                 for j in range(V)]
            slack = 2
            boxes = [([z[j][k] - slack for j in range(V)], [z[j][k] + slack for j in range(V)])
                     for k in range(K)]
            experts = [lambda k=k: [z[j][k] for j in range(V)] for k in range(K)]
            exact = [Fraction(mb[j] + sum(z[j])) * Fraction(2) ** e[j] for j in range(V)]
            want = max(range(V), key=lambda j: (exact[j], -j))
            top2 = sorted(range(V), key=lambda j: (-exact[j], j))[:2]
            sup, cnt = certified_topk_dyadic([1] * K, experts, 0, mb, 1, e, boxes)
            self.assertEqual(sup[0], want)
            self.assertLessEqual(cnt, K)
            sup2, _ = certified_topk_dyadic([1] * K, experts, 0, mb, 2, e, boxes)
            self.assertTrue(set(top2) <= set(sup2))

    def test_equal_exponents_is_certified_topk(self):
        r = random.Random(3)
        V, H, K = 10, 4, 2
        m = [[r.randint(-9, 9) for _ in range(H)] for _ in range(V)]
        hq = [r.randint(-3, 3) for _ in range(H)]
        mb = [r.randint(-5, 5) for _ in range(V)]
        z = [[sum(m[j][k * (H // K) + t] * hq[k * (H // K) + t] for t in range(H // K))
              for k in range(K)] for j in range(V)]
        boxes = [([z[j][k] - 1 for j in range(V)], [z[j][k] + 1 for j in range(V)])
                 for k in range(K)]
        experts = [lambda k=k: [z[j][k] for j in range(V)] for k in range(K)]
        e0 = [0] * V
        a = certified_topk([1] * K, experts, 0, mb, 1, boxes=boxes)
        b = certified_topk_dyadic([1] * K, experts, 0, mb, 1, e0, boxes)
        self.assertEqual(a, b)

    def test_tie_across_exponents_keeps_the_first_index(self):
        # token 0: 2 * 2**0 = 2, token 1: 1 * 2**1 = 2 - equal, so index 0 wins
        boxes = [([2, 1], [2, 1])]
        sup, _ = certified_topk_dyadic([1], [lambda: [2, 1]], 0, [0, 0], 1, [0, 1], boxes)
        self.assertEqual(sup, (0,))

    def test_shifted_overflow_raises(self):
        with self.assertRaises(ValueError):
            certified_topk_dyadic([1], [lambda: [0, 0]], 0, [0, 2 ** 62], 1, [0, 62],
                                  [([0, 0], [0, 0])])

    def test_imports_without_numpy(self):
        # the package must import and the dyadic head must work when the
        # optional numpy is absent (None in sys.modules makes `import numpy` fail)
        import os
        import subprocess
        import sys
        src = str(Path(__file__).resolve().parent.parent / "src")
        code = (
            "import sys; sys.modules['numpy'] = None\n"
            "import omega_inference as o\n"
            "assert o.__version__\n"
            "sup, cnt = o.certified_topk_dyadic([1], [lambda: [3, 1]], 0, [0, 0], 1, [2, 0], [([3, 1], [3, 1])])\n"
            "assert sup == (0,), sup\n"
            "print('ok')\n"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH=src))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ok", r.stdout)


if __name__ == "__main__":
    unittest.main()
