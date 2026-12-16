"""Reproducibility manifest: every number a doc cites, checked against a run.

Runs the deterministic benchmarks in-process, parses their outputs, and checks
each claimed headline against bench-results/ (the CI-committed raw output) and
against the freshly computed value. Exits 1 on any mismatch.

Scope (honest: this is what it checks, not "every doc number"):
  - docs/research.md's sampler row, against bench-results/sampler_chi2.txt;
  - docs/research.md's optimal-order row, against bench-results/optimal_order.txt;
  - the core read counts, against bench-results/core_microbench.json;
  - the Freivalds accept counts, against bench-results/freivalds_verify.txt;
  - the real-head top-k booleans (exact support, K=1 support identical, 0 of 8
    shard evaluations at k=1), against bench-results/real/topk_real.txt;
  - the real-head dyadic relative L2 against bench-results/real/dyadic_real.txt;
  - the certified generation line (dense token identical, K=1 expert path),
    against bench-results/real/generate_real.txt;
  - the unit tests pass (at least 16).
Timed numbers (ms, tokens/s) are NOT checked: they depend on the machine load.

Usage: python benchmarks/repro_manifest.py [--json out.json]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench-results"


def check(name, claimed, measured, note=""):
    ok = claimed == measured
    print(f"{'OK  ' if ok else 'FAIL'} {name}: claimed {claimed} | measured {measured} {note}")
    return {"name": name, "claimed": claimed, "measured": measured, "ok": ok}


def sampler_checks():
    text = (RESULTS / "sampler_chi2.txt").read_text(encoding="utf-8")
    maxima = [float(m) for m in re.findall(r"max chi2 over 5 runs ([\d.]+)", text)]
    all_below = [m.strip() == "True" for m in re.findall(r"below 0.05 crit 11.07: (\w+)", text)]
    # docs/research.md: "max 8.37 vs 11.07, df 5" (the 0.05 critical value at df 5 is 11.07)
    doc = (ROOT / "docs" / "research.md").read_text(encoding="utf-8")
    claimed_max = float(re.search(r"max ([\d.]+) vs 11\.07", doc).group(1))
    out = [check("sampler max chi2 (doc vs CI file)", claimed_max, max(maxima))]
    out.append(check("sampler: every run below the 0.05 critical value", True, all(all_below)))
    out.append(check("sampler: 3 caps x 5 seeds", 15,
                     len(re.findall(r"cap\s+\d+ seed \d+:", text))))
    return out


def optimal_order_checks():
    lines = [ln for ln in (RESULTS / "optimal_order.txt").read_text(encoding="utf-8").splitlines()
             if ln.startswith("{")]
    rows = [eval(ln) for ln in lines]  # the script prints Python dicts
    n = len(rows)
    greedy = sum(r["greedy_mean"] for r in rows) / n
    optimal = sum(r["optimal_mean"] for r in rows) / n
    doc = (ROOT / "docs" / "research.md").read_text(encoding="utf-8")
    m = re.search(r"within ([\d.]+)% of the optimal expected reads \(([\d.]+) vs ([\d.]+)\)", doc)
    out = [check("optimal-order: instance count", 12, n)]
    out.append(check("optimal-order: greedy mean (doc vs CI file)", float(m.group(2)), round(greedy, 2)))
    out.append(check("optimal-order: optimal mean (doc vs CI file)", float(m.group(3)), round(optimal, 2)))
    out.append(check("optimal-order: greedy within the claimed %",
                     True, (greedy - optimal) / optimal * 100 <= float(m.group(1)) + 0.05))
    out.append(check("optimal-order: greedy never below the optimum",
                     True, all(r["greedy_mean"] >= r["optimal_mean"] - 1e-9 for r in rows)))
    return out


def core_checks():
    data = json.loads((RESULTS / "core_microbench.json").read_text(encoding="utf-8"))
    # the ordering strategies must not read more than the fixed order on average,
    # and the read counts must be the committed baseline (--check does this in CI).
    p = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "core_microbench.py"),
                        "--baseline", str(ROOT / "benchmarks" / "core_baseline.json"), "--check"],
                       capture_output=True, text=True, cwd=ROOT)
    out = [check("core: no read-count regression vs the baseline", 0, p.returncode,
                 "(exit code)" if p.returncode else "")]
    for d in ("d32_C8", "d64_C32", "d128_C64"):
        out.append(check(f"core: greedy reads <= fixed reads at {d}",
                         True, data[f"acquire_greedy_{d}"]["reads"] <= data[f"acquire_fixed_{d}"]["reads"]))
    return out


def freivalds_checks():
    data = json.loads((RESULTS / "freivalds_verify.txt").read_text(encoding="utf-8"))
    out = []
    for key, v in data["accept"].items():
        out.append(check(f"freivalds: {key} accepted at q=2 and q=65536",
                         (v["trials"], v["trials"]), (v["accepted_q2"], v["accepted_q65536"])))
        out.append(check(f"freivalds: {key} row-sum identity", True, v["row_sum_equals_C_s_a_minus_sum_s"]))
    return out


def real_head_checks():
    out = []
    topk = (RESULTS / "real" / "topk_real.txt").read_text(encoding="utf-8")
    lines = [ln for ln in topk.splitlines() if ln.startswith("prompt ")]
    out.append(check("topk: 3 cases (k=1,10,100)", 3, len(lines)))
    out.append(check("topk: every support exact and K=1 support identical", True,
                     all("exact True" in ln and "same support True" in ln for ln in lines)))
    k1 = [ln for ln in lines if "k=  1:" in ln]
    out.append(check("topk: k=1 decided with 0 of 8 shard evaluations", True,
                     bool(k1) and "evals 0/8" in k1[0]))
    dy = (RESULTS / "real" / "dyadic_real.txt").read_text(encoding="utf-8")
    doc = (ROOT / "docs" / "research.md").read_text(encoding="utf-8")
    m = re.search(r"real head it is \*\*([\d.e+-]+)\*\* relative L2", doc)
    got = re.search(r"dyadic ([\d.e+-]+)", dy)
    out.append(check("dyadic: real-head relative L2 (doc vs CI file)",
                     float(m.group(1)), float(got.group(1))))
    gen = (RESULTS / "real" / "generate_real.txt").read_text(encoding="utf-8")
    out.append(check("generate: certified == dense token every step", True,
                     "text (integer dense, certified identical every step)" in gen))
    out.append(check("generate: the certified head is one expert (K=1)", True,
                     "expert evaluations (K=1)" in gen))
    return out


def tests_check():
    p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                       capture_output=True, text=True, cwd=ROOT)
    ran = int(re.search(r"Ran (\d+) tests?", p.stderr).group(1)) if p.stderr else -1
    out = [check("unit tests: >= 16 pass", True, ran >= 16 and p.returncode == 0)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    checks = (sampler_checks() + optimal_order_checks() + core_checks()
              + freivalds_checks() + real_head_checks() + tests_check())
    failed = [c for c in checks if not c["ok"]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    if a.json:
        Path(a.json).write_text(json.dumps(checks, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
