"""Score thresholds from p-values.

A port of MOODS' ``threshold_from_p_with_precision``: the score matrix is
rounded to an integer grid (``precision`` steps per score unit), the exact
null distribution of the rounded score is computed by dynamic programming,
and the smallest grid score whose upper tail probability is <= ``p`` is
returned. With the default precision this reproduces MOODS / motifmatchr
thresholds exactly.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numba
import numpy as np

from .motifs import Motif, check_background

DEFAULT_PRECISION = 2000.0
_MAX_DP_STATES = 50_000_000  # ~800 MB cap across two float64 buffers


def _resolve_jobs(n_jobs: int | None) -> int:
    """Resolve thread count, respecting CPU affinity (LSF/cgroup quotas)."""
    if n_jobs is None or n_jobs <= 0:
        if hasattr(os, "sched_getaffinity"):
            try:
                n = len(os.sched_getaffinity(0))
                if n > 0:
                    return n
            except OSError:
                pass
        return os.cpu_count() or 1
    return int(n_jobs)


def _check_precision(precision: float) -> float:
    prec = float(precision)
    if not np.isfinite(prec) or prec <= 0.0:
        raise ValueError(f"precision must be finite and positive, got {precision}")
    return prec


def _validate_pwm(pwm: Any, bg: np.ndarray | None = None) -> np.ndarray:
    """Validate and return a contiguous ``(length, 4)`` float64 log-odds matrix."""
    if isinstance(pwm, Motif):
        pwm = pwm.log_odds(bg)
    arr = np.asarray(pwm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError(f"pwm must be a (4, length) matrix, got shape {arr.shape}")
    if arr.shape[1] == 0:
        raise ValueError("pwm must have at least 1 column")
    if not np.isfinite(arr).all():
        raise ValueError("pwm contains NaN or infinite values")
    return np.ascontiguousarray(arr.T)


def _check_dp_bounds(mat: np.ndarray, precision: float) -> None:
    """Reject score ranges that would overflow int64 or allocate excessive DP buffers."""
    scaled_sum = float(np.sum(np.max(np.abs(mat), axis=1) * precision))
    if not np.isfinite(scaled_sum) or scaled_sum > 1e15:
        raise ValueError(
            f"pwm score range * precision ({scaled_sum:.3g}) is too large for integer DP"
        )
    cmax = mat.max(axis=1)
    cmin = mat.min(axis=1)
    est_span = float(np.sum(np.ceil((cmax - cmin) * precision) + 1.0))
    if est_span > _MAX_DP_STATES:
        raise ValueError(
            f"DP table would require ~{int(est_span):,} states (limit {_MAX_DP_STATES:,}); "
            "lower precision or check score scale"
        )


@numba.njit(nogil=True, cache=True)
def _min_delta(pssm):
    best = np.inf
    for i in range(pssm.shape[0]):
        mx = -np.inf
        second = -np.inf
        for j in range(pssm.shape[1]):
            v = pssm[i, j]
            if v > mx:
                second = mx
                mx = v
            elif v < mx and v > second:
                second = v
        best = min(best, mx - second)
    return best


@numba.njit(nogil=True, cache=True)
def _null_distribution(pssm, bg, precision):
    """Exact null distribution of the grid-rounded score of ``pssm`` (``(length, 4)``).

    Returns ``(table, offset)``: ``table[r]`` is the probability that the
    rounded score (in grid units) equals ``r + offset``.
    """
    n = pssm.shape[0]
    a = pssm.shape[1]
    mat = np.empty((n, a), dtype=np.int64)
    colmin = np.empty(n, dtype=np.int64)
    colmax = np.empty(n, dtype=np.int64)
    offset = 0
    r_max = 0
    for i in range(n):
        mn = 0
        mx = 0
        for j in range(a):
            if pssm[i, j] > 0.0:
                v = np.int64(precision * pssm[i, j] + 0.5)
            else:
                v = np.int64(precision * pssm[i, j] - 0.5)
            mat[i, j] = v
            if j == 0:
                mn = v
                mx = v
            else:
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
        colmin[i] = mn
        colmax[i] = mx
        offset += mn
        r_max += mx - mn

    table0 = np.zeros(r_max + 1)
    table1 = np.zeros(r_max + 1)
    c0 = colmin[0]
    for j in range(a):
        table0[mat[0, j] - c0] += bg[j]
    reach = colmax[0] - c0
    for i in range(1, n):
        ci = colmin[i]
        for j in range(a):
            bgj = bg[j]
            if bgj == 0.0:
                continue
            s = mat[i, j] - ci
            for r in range(reach + 1):
                table1[r + s] += bgj * table0[r]
        for r in range(reach + 1):
            table0[r] = 0.0
        tmp = table0
        table0 = table1
        table1 = tmp
        reach += colmax[i] - ci
    return table0, offset


@numba.njit(nogil=True, cache=True)
def _threshold_from_tail_kernel(pssm, tail, offset, p, precision):
    """Derive MOODS score threshold directly from a precomputed upper-tail array."""
    n = pssm.shape[0]
    r_max = tail.shape[0] - 1
    if tail[r_max] > p:
        best = 0.0
        for i in range(n):
            best += pssm[i].max()
        delta = _min_delta(pssm)
        if np.isinf(delta):
            # Completely uniform motif: every word has identical score ``best``.
            return best - 1.0
        return best - delta / 2.0
    for r in range(r_max - 1, -1, -1):
        if tail[r] > p:
            return (r + offset + 1) / precision
    worst = 0.0
    for i in range(n):
        worst += pssm[i].min()
    return worst - 1.0


@numba.njit(nogil=True, cache=True)
def _threshold_kernel(pssm, bg, p, precision):
    """``pssm`` is ``(length, 4)``; returns the score threshold."""
    n = pssm.shape[0]
    table0, offset = _null_distribution(pssm, bg, precision)
    r_max = table0.shape[0] - 1
    total = table0[r_max]
    if total > p:
        best = 0.0
        for i in range(n):
            best += pssm[i].max()
        delta = _min_delta(pssm)
        if np.isinf(delta):
            return best - 1.0
        return best - delta / 2.0
    for r in range(r_max - 1, -1, -1):
        total += table0[r]
        if total > p:
            return (r + offset + 1) / precision
    worst = 0.0
    for i in range(n):
        worst += pssm[i].min()
    return worst - 1.0


@numba.njit(nogil=True, cache=True)
def _upper_tail(pssm, bg, precision):
    """``(tail, offset)`` with ``tail[r] = P(grid score >= r + offset)``.

    Summed from the top in the same order as ``_threshold_kernel``, so a
    score reaches the ``p`` threshold exactly when its tail is ``<= p``.
    """
    table0, offset = _null_distribution(pssm, bg, precision)
    tail = np.empty_like(table0)
    total = 0.0
    for r in range(table0.shape[0] - 1, -1, -1):
        total += table0[r]
        tail[r] = total
    return tail, offset


@numba.njit(nogil=True, cache=True)
def _lookup_pvalues_flat(motif, score, tail_flat, tail_off, tail_len, score_off, precision):
    """Linear-pass p-value lookup across all motifs without sorting rows."""
    n = score.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        s = score[i]
        if np.isnan(s):
            out[i] = np.nan
            continue
        k = motif[i]
        lim = tail_len[k] - 1
        if s == -np.inf:
            out[i] = tail_flat[tail_off[k]]
            continue
        if s == np.inf:
            out[i] = tail_flat[tail_off[k] + lim]
            continue
        sp = s * precision
        if not np.isfinite(sp):
            out[i] = tail_flat[tail_off[k]] if s < 0.0 else tail_flat[tail_off[k] + lim]
            continue
        tol = 1e-9
        scaled = 1e-14 * abs(sp)
        if scaled > tol:
            tol = scaled
        if tol > 1e-6:
            tol = 1e-6
        idx_f = np.floor(sp + tol) - float(score_off[k])
        if idx_f <= 0.0:
            idx = 0
        elif idx_f >= float(lim):
            idx = lim
        else:
            idx = np.int64(idx_f)
        out[i] = tail_flat[tail_off[k] + idx]
    return out


def pvalues_from_scores(
    pwm: Any,
    scores: Any,
    background: Any = None,
    precision: float = DEFAULT_PRECISION,
) -> np.ndarray:
    """Upper-tail p-values of log-odds scores under the background model.

    Uses the same rounded-score null distribution as
    [`threshold_from_p`][moodspy.threshold_from_p], so for any cutoff ``p``
    a score is ``>= threshold_from_p(pwm, p)`` exactly when its p-value is
    ``<= p``. (The one exception is MOODS' rule for a cutoff below the
    probability of the single best word: the best word is then still a hit.)

    Parameters
    ----------
    pwm
        ``(4, length)`` log-odds score matrix (rows A, C, G, T) or [`Motif`][moodspy.Motif].
    scores
        Scores of sites of the motif's length; NaN stays NaN.
    background
        Nucleotide frequencies the p-value refers to (default uniform).
    precision
        Grid steps per score unit used for the dynamic programme.
    """
    bg = np.full(4, 0.25) if background is None else check_background(background)
    prec = _check_precision(precision)
    mat = _validate_pwm(pwm, bg)
    _check_dp_bounds(mat, prec)
    tail, offset = _upper_tail(mat, bg, prec)
    return _lookup_tail(tail, offset, np.asarray(scores, dtype=np.float64), prec)


def _lookup_tail(tail: np.ndarray, offset: int, scores: np.ndarray, precision: float) -> np.ndarray:
    out = np.full(scores.shape, np.nan)
    lim = tail.shape[0] - 1
    neg_inf = scores == -np.inf
    pos_inf = scores == np.inf
    if neg_inf.any():
        out[neg_inf] = tail[0]
    if pos_inf.any():
        out[pos_inf] = tail[lim]
    ok = np.isfinite(scores)
    if ok.any():
        # Thresholds are grid points K / precision, and for integer K
        # score * precision >= K  <=>  floor(score * precision) >= K. The small
        # slack absorbs summation-order rounding (~1e-14) of scores on a grid point.
        with np.errstate(over="ignore"):
            sp = scores[ok] * precision
        sp_fin = np.isfinite(sp)
        idx = np.empty(sp.shape, dtype=np.int64)
        if (~sp_fin).any():
            idx[~sp_fin] = np.where(scores[ok][~sp_fin] < 0, 0, lim)
        if sp_fin.any():
            spf = sp[sp_fin]
            tol = np.minimum(1e-6, np.maximum(1e-9, 1e-14 * np.abs(spf)))
            idx_f = np.floor(spf + tol) - float(offset)
            idx[sp_fin] = np.clip(idx_f, 0.0, float(lim)).astype(np.int64)
        out[ok] = tail[idx]
    return out


def threshold_from_p(
    pwm: Any,
    p: float,
    background: Any = None,
    precision: float = DEFAULT_PRECISION,
) -> float:
    """Score threshold of a log-odds matrix for a p-value cutoff.

    Parameters
    ----------
    pwm
        ``(4, length)`` log-odds score matrix (rows A, C, G, T) or [`Motif`][moodspy.Motif].
    p
        Upper-tail probability under the background model, in (0, 1].
        ``p=1`` disables the threshold (it is set 1 below the matrix's lowest
        possible score, as in MOODS), so every placement is a hit.
    background
        Nucleotide frequencies the p-value refers to (default uniform).
    precision
        Grid steps per score unit used for the dynamic programme.
    """
    bg = np.full(4, 0.25) if background is None else check_background(background)
    prec = _check_precision(precision)
    mat = _validate_pwm(pwm, bg)
    _check_p(p)
    if p < 1.0:
        _check_dp_bounds(mat, prec)
    return float(_threshold(mat, bg, float(p), prec))


def thresholds_from_p(
    pwms: Sequence[Any],
    p: float,
    background: Any = None,
    precision: float = DEFAULT_PRECISION,
    n_jobs: int | None = 1,
) -> np.ndarray:
    """Vectorised [`threshold_from_p`][moodspy.threshold_from_p] over many matrices (multithreaded)."""
    bg = np.full(4, 0.25) if background is None else check_background(background)
    prec = _check_precision(precision)
    _check_p(p)
    mats = [_validate_pwm(m, bg) for m in pwms]
    if p < 1.0:
        for m in mats:
            _check_dp_bounds(m, prec)
    jobs = _resolve_jobs(n_jobs)

    def one(m):
        return _threshold(m, bg, float(p), prec)

    if jobs == 1 or len(mats) < 2:
        return np.array([one(m) for m in mats], dtype=np.float64)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return np.array(list(pool.map(one, mats)), dtype=np.float64)


def _upper_tails_and_thresholds(
    mats: Sequence[np.ndarray],
    p: float,
    bg: np.ndarray,
    precision: float,
    n_jobs: int,
) -> tuple[list[tuple[np.ndarray, int]], np.ndarray]:
    """Compute both upper-tail arrays and thresholds in a single DP pass per matrix."""
    _check_p(p)
    for m in mats:
        _check_dp_bounds(m, precision)

    def one(m):
        tail, off = _upper_tail(m, bg, precision)
        if p >= 1.0:
            thr = float(m.min(axis=1).sum()) - 1.0
        else:
            thr = float(_threshold_from_tail_kernel(m, tail, off, float(p), precision))
        return (tail, int(off)), thr

    if n_jobs == 1 or len(mats) < 2:
        pairs = [one(m) for m in mats]
    else:
        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            pairs = list(pool.map(one, mats))
    tails = [x[0] for x in pairs]
    thrs = np.array([x[1] for x in pairs], dtype=np.float64)
    return tails, thrs


def _threshold(mat: np.ndarray, bg: np.ndarray, p: float, precision: float) -> float:
    if p >= 1.0:
        # No cutoff. The DP would compare a total mass of ~1 against p and could
        # drop the worst word to rounding error, so handle it exactly.
        return float(mat.min(axis=1).sum()) - 1.0
    return _threshold_kernel(mat, bg, p, precision)


def _check_p(p: float) -> None:
    if (
        isinstance(p, (bool, np.bool_, complex, np.complexfloating))
        or not isinstance(p, (int, float, np.number))
        or not np.isfinite(p)
        or not (0.0 < float(p) <= 1.0)
    ):
        raise ValueError(f"p-value cutoff must be in (0, 1], got {p}")
