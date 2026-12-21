"""S3 OMEGA-XPV4-ROUTER: pure-Python (zero NumPy dependency) super-page
branch-and-bound router for certified exact top-k selection.

Each SuperPage covers a contiguous slice of items and records exact interval
envelopes [lo, hi] (integer or float) for every score bound. During
certified_superpage_topk(), pages are visited in descending upper-bound order;
any page whose upper bound is strictly below the current k-th exact lower bound
is provably unable to enter the top-k and is skipped without evaluating its
items.

Guarantee: identical top-k indices (lowest-index tie-break) vs full brute force
whenever the provided per-page upper bounds are truthful.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple, Union

Number = Union[int, float]


@dataclass(frozen=True)
class SuperPage:
    start: int
    end: int
    lower_bound: Number
    upper_bound: Number


def build_superpages(
    lower_bounds: Sequence[Number],
    upper_bounds: Sequence[Number],
    page_size: int = 32,
) -> List[SuperPage]:
    """Group per-item truthful [lo, hi] intervals into super-pages."""
    n = len(lower_bounds)
    if n == 0 or n != len(upper_bounds):
        raise ValueError("lower_bounds and upper_bounds must be non-empty and equal length")
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    pages: List[SuperPage] = []
    for start in range(0, n, page_size):
        end = min(n, start + page_size)
        lo_p = min(lower_bounds[start:end])
        hi_p = max(upper_bounds[start:end])
        if lo_p > hi_p:
            raise ValueError(f"Invalid interval in super-page [{start}:{end}]: {lo_p} > {hi_p}")
        pages.append(SuperPage(start=start, end=end, lower_bound=lo_p, upper_bound=hi_p))
    return pages


def certified_superpage_topk(
    pages: Sequence[SuperPage],
    eval_fn: Callable[[int], Number],
    k: int = 1,
) -> Tuple[Tuple[int, ...], int, int]:
    """Return (topk_indices, evals_used, pages_pruned) with exact tie-breaking.

    Ordering: higher score first; ties broken by lowest item index.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not pages:
        raise ValueError("pages must be non-empty")

    total_items = sum(p.end - p.start for p in pages)
    if k > total_items:
        raise ValueError(f"k={k} exceeds item count {total_items}")

    # Visit most-promising super-pages first to raise the k-th threshold rapidly.
    ordered = sorted(pages, key=lambda p: (-p.upper_bound, p.start))
    # Keep top-k as sorted list of (-score, index) so ascending sort gives best first.
    top: List[Tuple[Number, int]] = []
    evals_used = 0
    pages_pruned = 0

    for page in ordered:
        if len(top) == k:
            kth_score, kth_idx = -top[-1][0], top[-1][1]
            # Strict prune: even with the page's best possible score, if it cannot beat
            # kth_score (or tie with a smaller index), skip the entire super-page.
            if page.upper_bound < kth_score or (
                page.upper_bound == kth_score and page.start > kth_idx
            ):
                pages_pruned += 1
                continue
        for idx in range(page.start, page.end):
            score = eval_fn(idx)
            evals_used += 1
            cand = (-score, idx)
            if len(top) < k:
                top.append(cand)
                top.sort()
            elif cand < top[-1]:
                top[-1] = cand
                top.sort()

    return tuple(idx for _, idx in top), evals_used, pages_pruned
