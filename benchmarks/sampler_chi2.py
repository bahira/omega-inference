"""Chi-square verification of the exact envelope sampler's law.

`envelope_sample` promises the exact integer-weight law under an ideal uniform
integer RNG, including the dense fallback when `cap` is exceeded. The unit test
checks per-bin tolerances; this checks the whole distribution with a chi-square
statistic against the expected law, for several caps (so the fallback path is
exercised), and reports it against the df=5 critical values.

Usage: python benchmarks/sampler_chi2.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omega_inference import EnvelopeSampler  # noqa: E402

W = [1, 3, 6, 2, 5, 4]
H = [2 * w for w in W]  # envelope strictly above the weights: acceptance ~ 0.5
N = 200_000
# df = 5: 0.05 and 0.001 critical values of the chi-square distribution
CRIT = {0.05: 11.070, 0.001: 20.515}
total = sum(W)


def run(cap, seed):
    rng = random.Random(seed)
    counts = [0] * len(W)
    s = EnvelopeSampler([0] * len(W), H, W.__getitem__, cap=cap)
    for _ in range(N):
        j, _ = s.draw(rng.randrange)
        counts[j] += 1
    exp = [N * w / total for w in W]
    chi2 = sum((c - e) ** 2 / e for c, e in zip(counts, exp))
    return counts, chi2


print(f"weights {W}, envelope {H}, {N} draws per run, df {len(W) - 1}")
for cap in (64, 2, 0):
    stats = []
    for seed in range(5):
        counts, chi2 = run(cap, seed)
        stats.append(chi2)
        print(f"cap {cap:2d} seed {seed}: counts {counts} chi2 {chi2:6.2f}")
    worst = max(stats)
    print(f"cap {cap:2d}: max chi2 over 5 runs {worst:.2f} | "
          f"below 0.05 crit {CRIT[0.05]}: {worst < CRIT[0.05]} | below 0.001 crit {CRIT[0.001]}: {worst < CRIT[0.001]}")
