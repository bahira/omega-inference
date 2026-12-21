import unittest

from omega_inference import SuperPage, build_superpages, certified_superpage_topk


class TestSuperPageRouter(unittest.TestCase):
    def test_clustered_needles_exact_and_pruned(self):
        # 1024 items in 32 pages; page 17 holds the planted high-score needles.
        n = 1024
        scores = [0] * n
        lo = [-5] * n
        hi = [5] * n
        for idx, val in ((544, 120), (545, 95), (546, 88), (12, 40)):
            scores[idx] = val
            lo[idx] = val - 2
            hi[idx] = val + 2
        pages = build_superpages(lo, hi, page_size=32)
        topk, evals, pruned = certified_superpage_topk(pages, scores.__getitem__, k=3)
        self.assertEqual(topk, (544, 545, 546))
        self.assertEqual(pruned, 31)
        self.assertEqual(evals, 32)

    def test_ties_match_lowest_index_rule(self):
        scores = [10, 10, 10, 5, 10, 2]
        lo = [s - 1 for s in scores]
        hi = [s + 1 for s in scores]
        pages = build_superpages(lo, hi, page_size=2)
        topk, _, _ = certified_superpage_topk(pages, scores.__getitem__, k=3)
        self.assertEqual(topk, (0, 1, 2))

    def test_uniform_loose_bounds_fallback_exact(self):
        scores = [(i * 37) % 101 for i in range(128)]
        lo = [0] * 128
        hi = [100] * 128
        pages = build_superpages(lo, hi, page_size=16)
        topk, evals, pruned = certified_superpage_topk(pages, scores.__getitem__, k=5)
        expected = tuple(sorted(range(128), key=lambda i: (-scores[i], i))[:5])
        self.assertEqual(topk, expected)
        self.assertEqual(pruned, 0)
        self.assertEqual(evals, 128)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            build_superpages([1, 2], [1], page_size=2)
        with self.assertRaises(ValueError):
            build_superpages([5], [2], page_size=1)
        pages = [SuperPage(0, 2, 0, 10)]
        with self.assertRaises(ValueError):
            certified_superpage_topk(pages, [1, 2].__getitem__, k=5)


if __name__ == "__main__":
    unittest.main()
