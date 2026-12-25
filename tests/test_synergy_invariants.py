"""Synergy invariant tests: zero false pruning across clustered, adversarial, and uniform clouds."""
from __future__ import annotations

import random
import unittest

from omega_inference.superpage import build_superpages, certified_superpage_topk


class TestSynergyInvariants(unittest.TestCase):
    def test_zero_false_prune_all_distributions(self):
        for seed in range(5):
            rng = random.Random(100 + seed)
            n = 256
            for mode in ("clustered", "adversarial", "uniform"):
                if mode == "clustered":
                    peak = rng.randrange(8)
                    exact = [(8.0 if i // 32 == peak else -3.0) + rng.uniform(-0.1, 0.1) for i in range(n)]
                    lo = [x - 0.2 for x in exact]
                    hi = [x + 0.2 for x in exact]
                elif mode == "adversarial":
                    # Ties and near-ties across page boundaries
                    exact = [float((i % 7) - 3) for i in range(n)]
                    lo = [x - 0.5 for x in exact]
                    hi = [x + 0.5 for x in exact]
                else:
                    exact = [rng.uniform(-1.0, 1.0) for _ in range(n)]
                    lo = [x - 0.6 for x in exact]
                    hi = [x + 0.6 for x in exact]

                pages = build_superpages(lo, hi, page_size=32)
                for k in (1, 4, 8):
                    oracle = tuple(sorted(range(n), key=lambda i: (-exact[i], i))[:k])
                    got, evals, pruned = certified_superpage_topk(pages, lambda idx: exact[idx], k=k)
                    self.assertEqual(got, oracle, f"seed={seed} mode={mode} k={k}")
                    self.assertGreaterEqual(evals, k)
                    self.assertGreaterEqual(pruned, 0)
                    if mode == "clustered" and k == 1:
                        self.assertGreater(pruned, 0)


if __name__ == "__main__":
    unittest.main()
