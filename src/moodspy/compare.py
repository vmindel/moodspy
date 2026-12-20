"""Motif comparison, merging, clustering and alignment.

A port of universalmotif's ``compare_motifs``, ``compare_motifs_lite``,
``merge_motifs``, ``merge_similar``, ``motif_tree`` and the alignment step
of ``view_motifs``. The numba kernels follow ``compare_motifs.cpp`` and
``compare_motifs_lite.cpp`` line by line where it changes results,
including padding rules, IC filters and score aggregation.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

import numba
import numpy as np
import pandas as pd

from .manipulate import UM_PSEUDOCOUNT, _ic_columns, motif_nsites, ppm
from .motifs import Motif, as_motif_list, motif_labels

Method = Literal["PCC", "EUCL", "SW", "KL", "WEUCL", "ALLR", "BHAT", "HELL", "WPCC", "SEUCL", "MAN", "ALLR_LL"]
ScoreStrat = Literal["sum", "a.mean", "g.mean", "median", "wa.mean", "wg.mean", "fzt"]

_METHODS = {"EUCL": 1, "KL": 2, "HELL": 3, "SEUCL": 5, "MAN": 6, "PCC": 7, "SW": 8,
            "ALLR": 9, "BHAT": 10, "ALLR_LL": 11, "WEUCL": 12, "WPCC": 13}
_SIMILARITIES = {"PCC", "WPCC", "SW", "ALLR", "BHAT", "ALLR_LL"}
#: Comparison metrics where higher values indicate greater similarity.
SIMILARITY_METHODS: frozenset[str] = frozenset(_SIMILARITIES)
#: Comparison metrics where lower values indicate greater similarity (distances).
DISTANCE_METHODS: frozenset[str] = frozenset(_METHODS) - SIMILARITY_METHODS
_STRATS = {"sum": 1, "a.mean": 2, "g.mean": 3, "median": 4, "wa.mean": 5, "wg.mean": 6, "fzt": 7}
# Metrics that get +0.01 on every matrix entry to avoid log(0) (universalmotif's klfix).
_PSEUDO_METHODS = {"KL", "ALLR", "ALLR_LL"}
_DBL_MAX = np.finfo(np.float64).max


# ====================================================================== column metrics
@numba.njit(nogil=True, cache=True, error_model="numpy")
def _col_score_fast(method, a, b, aux1, aux2, aux2_1, aux2_2, x1, x2, bkg1, bkg2, n1, n2):
    r = a.shape[1]
    s = 0.0
    if method == 1 or method == 5 or method == 12:  # EUCL, SEUCL, WEUCL
        for j in range(r):
            d = a[x1, j] - b[x2, j]
            s += d * d * ((bkg1[j] + bkg2[j]) if method == 12 else 1.0)
        return s if method == 5 else np.sqrt(s)
    if method == 2:  # KL (symmetrised)
        same = True
        for j in range(r):
            if a[x1, j] != b[x2, j]:
                same = False
                break
        if same:
            return 0.0
        cross = 0.0
        for j in range(r):
            cross += a[x1, j] * aux2[x2, j] + b[x2, j] * aux1[x1, j]
        out = 0.5 * (aux2_1[x1] + aux2_2[x2] - cross)
        return 0.0 if out < 0.0 else out
    if method == 3:  # HELL
        for j in range(r):
            d = aux1[x1, j] - aux2[x2, j]
            s += d * d
        return np.sqrt(s) * 0.7071067811865475
    if method == 6:  # MAN
        for j in range(r):
            s += abs(a[x1, j] - b[x2, j])
        return s
    if method == 10:  # BHAT
        same = True
        for j in range(r):
            if a[x1, j] != b[x2, j]:
                same = False
                break
        if same:
            for j in range(r):
                s += a[x1, j]
            return s
        for j in range(r):
            s += aux1[x1, j] * aux2[x2, j]
        return s
    if method == 8:  # SW
        for j in range(r):
            d = a[x1, j] - b[x2, j]
            s += d * d
        return 2.0 - s
    if method == 7:  # PCC
        if aux2_1[x1] == 0.0 or aux2_2[x2] == 0.0:
            return 1.0
        for j in range(r):
            s += aux1[x1, j] * aux2[x2, j]
        return s
    if method == 13:  # WPCC (universalmotif unnormalised weights)
        m1 = 0.0
        m2 = 0.0
        for j in range(r):
            w = bkg1[j] + bkg2[j]
            m1 += w * a[x1, j]
            m2 += w * b[x2, j]
        v1 = 0.0
        v2 = 0.0
        cov = 0.0
        for j in range(r):
            w = bkg1[j] + bkg2[j]
            d1 = a[x1, j] - m1
            d2 = b[x2, j] - m2
            v1 += w * d1 * d1
            v2 += w * d2 * d2
            cov += w * d1 * d2
        if v1 <= 0.0 or v2 <= 0.0:
            return 1.0
        bot = np.sqrt(v1 * v2)
        return 1.0 if bot == 0.0 else cov / bot
    # ALLR (9), ALLR_LL (11)
    left = 0.0
    right = 0.0
    for j in range(r):
        left += b[x2, j] * aux1[x1, j]
        right += a[x1, j] * aux2[x2, j]
    s = (left * n2 + right * n1) / (n1 + n2)
    if method == 11 and s < -2.0:
        s = -2.0
    return s


@numba.njit(nogil=True, cache=True, error_model="numpy")
def _combine(vals, w, n, strat):
    """universalmotif's calc_final_score() over the ``n`` aligned (non-gap) columns."""
    if n <= 0:
        return np.nan
    if strat == 1:
        return vals[:n].sum()
    if strat == 2:
        return vals[:n].sum() / n
    if strat == 3:  # g.mean: non-positive scores add nothing but still count in n
        s = 0.0
        for i in range(n):
            if vals[i] > 0:
                s += np.log(vals[i])
        return 0.0 if s == 0.0 else np.exp(s / n)
    if strat == 4:
        if n == 1:
            return vals[0]
        v = np.sort(vals[:n])
        return (v[n // 2 - 1] + v[n // 2]) / 2.0 if n % 2 == 0 else v[n // 2]
    if strat == 5 or strat == 6:
        tot = w[:n].sum()
        out = 0.0
        if strat == 5:
            for i in range(n):
                out += vals[i] * w[i] / tot
            return out
        chk = 0.0
        for i in range(n):
            x = np.log(vals[i]) if vals[i] > 0 else vals[i]
            chk += x
            out += x * w[i] / tot
        return 0.0 if chk == 0.0 else np.exp(out)
    # fzt
    s = 0.0
    for i in range(n):
        s += np.tanh(vals[i])
    return np.arctanh(s / n)


# ====================================================================== pairwise alignment
@numba.njit(nogil=True, cache=True)
def _equalize(m1, m2, ic1, ic2, overlap):
    """Pad the shorter motif with gap columns (-1) so overhangs down to ``overlap`` are tried."""
    n1 = m1.shape[0]
    n2 = m2.shape[0]
    if overlap < 1:
        o1 = int(overlap * n1)
        o2 = int(overlap * n2)
    else:
        o1 = int(overlap)
        o2 = int(overlap)
    add1 = 0 if o1 > n2 else n2 - o1
    add2 = 0 if o2 > n1 else n1 - o2
    if add1 == 0 or add2 == 0:
        return m1, m2, ic1, ic2
    r = m1.shape[1]
    if n2 > n1:
        p = np.full((2 * add1 + n1, r), -1.0)
        pic = np.zeros(2 * add1 + n1)
        p[add1 : add1 + n1] = m1
        pic[add1 : add1 + n1] = ic1
        return p, m2, pic, ic2
    p = np.full((2 * add2 + n2, r), -1.0)
    pic = np.zeros(2 * add2 + n2)
    p[add2 : add2 + n2] = m2
    pic[add2 : add2 + n2] = ic2
    return m1, p, ic1, pic


@numba.njit(nogil=True, cache=True, error_model="numpy")
def _best_offset_aux(m1, m2, ic1, ic2, aux1, aux2, aux2_1, aux2_2, method, strat,
                     overlap, minic, norm, posic, bkg1, bkg2, n1, n2, similarity,
                     vals, wts):
    """Best score over all offsets of ``m2`` against ``m1`` without padding allocations.

    Returns ``(score, index)`` where ``index`` enumerates offsets identically to
    ``_equalize`` (the shorter padded motif slides along the longer).
    ``score`` is +-DBL_MAX when every offset failed the IC or overlap filters.
    """
    len1 = m1.shape[0]
    len2 = m2.shape[0]
    tlen = len1 if len1 > len2 else len2
    if overlap < 1.0:
        o1 = int(overlap * len1)
        o2 = int(overlap * len2)
    else:
        o1 = int(overlap)
        o2 = int(overlap)
    add1 = 0 if o1 > len2 else len2 - o1
    add2 = 0 if o2 > len1 else len1 - o2
    if add1 == 0 or add2 == 0:
        pad1 = 0
        pad2 = 0
    elif len2 > len1:
        pad1 = add1
        pad2 = 0
    else:
        pad1 = 0
        pad2 = add2
    len_a = len1 + 2 * pad1
    len_b = len2 + 2 * pad2
    minw = len_a if len_a < len_b else len_b
    fori = 1 + len_a - minw
    forj = 1 + len_b - minw
    dmax = 1.7976931348623157e308
    best = 0.0
    best_i = -1
    counter = 0
    for i in range(fori):
        lo1 = 0 if pad1 - i < 0 else pad1 - i
        hi1 = minw if len1 + pad1 - i > minw else len1 + pad1 - i
        ov1 = hi1 - lo1
        if ov1 < 0:
            ov1 = 0
        s1 = 0.0
        if posic > 0.0:
            c1 = 0
            for k in range(lo1, hi1):
                t1 = ic1[k + i - pad1]
                if t1 >= posic:
                    s1 += t1
                    c1 += 1
        else:
            c1 = minw - ov1
            for k in range(lo1, hi1):
                t1 = ic1[k + i - pad1]
                if t1 >= 0.0:
                    s1 += t1
                    c1 += 1
        for j in range(forj):
            lo2 = 0 if pad2 - j < 0 else pad2 - j
            hi2 = minw if len2 + pad2 - j > minw else len2 + pad2 - j
            ov2 = hi2 - lo2
            if ov2 < 0:
                ov2 = 0
            s2 = 0.0
            if posic > 0.0:
                c2 = 0
                for k in range(lo2, hi2):
                    t2 = ic2[k + j - pad2]
                    if t2 >= posic:
                        s2 += t2
                        c2 += 1
            else:
                c2 = minw - ov2
                for k in range(lo2, hi2):
                    t2 = ic2[k + j - pad2]
                    if t2 >= 0.0:
                        s2 += t2
                        c2 += 1
            if c1 == 0 or c2 == 0 or s1 / c1 < minic or s2 / c2 < minic:
                ans = -dmax if similarity else dmax
            else:
                k0 = lo1 if lo1 > lo2 else lo2
                k1 = hi1 if hi1 < hi2 else hi2
                n = 0
                for k in range(k0, k1):
                    x1 = k + i - pad1
                    x2 = k + j - pad2
                    t1 = ic1[x1]
                    t2 = ic2[x2]
                    if posic > 0.0 and (t1 < posic or t2 < posic):
                        continue
                    vals[n] = _col_score_fast(method, m1, m2, aux1, aux2, aux2_1, aux2_2,
                                              x1, x2, bkg1, bkg2, n1, n2)
                    wts[n] = t1 + t2
                    n += 1
                if n == 0:
                    ans = -dmax if similarity else dmax
                else:
                    alignlen = n if norm else tlen
                    ans = _combine(vals, wts, n, strat)
                    if not similarity:
                        ans *= tlen / alignlen
                    else:
                        ans *= alignlen / tlen
            if best_i < 0 or (similarity and best < ans) or (not similarity and ans < best):
                best = ans
                best_i = counter
            counter += 1
    return best, best_i


def _build_aux_single(mat: np.ndarray, bkg: np.ndarray, method: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute per-column arrays for fast ``_col_score_fast`` evaluation."""
    if method == 9 or method == 11:  # ALLR, ALLR_LL
        return np.ascontiguousarray(np.log(mat / bkg[None, :])), np.empty(0, dtype=np.float64)
    if method == 2:  # KL
        lm = np.log(mat)
        return np.ascontiguousarray(lm), np.ascontiguousarray((mat * lm).sum(axis=1))
    if method == 3 or method == 10:  # HELL, BHAT
        return np.ascontiguousarray(np.sqrt(mat)), np.empty(0, dtype=np.float64)
    if method == 7:  # PCC
        r = mat.shape[1]
        u = np.zeros_like(mat)
        flags = np.zeros(mat.shape[0], dtype=np.float64)
        sa = mat.sum(axis=1)
        saa = (mat * mat).sum(axis=1)
        var_r = np.maximum(0.0, r * saa - sa * sa)
        const = np.all(mat == mat[:, :1], axis=1) | (var_r <= 0.0)
        c = mat - (sa / r)[:, None]
        ns = (c * c).sum(axis=1)
        ok = (~const) & (ns > 0.0)
        if ok.any():
            u[ok] = c[ok] / np.sqrt(ns[ok])[:, None]
            flags[ok] = 1.0
        return np.ascontiguousarray(u), np.ascontiguousarray(flags)
    return np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=np.float64)


def _best_offset(m1, m2, ic1, ic2, method, strat, overlap, minic, norm, posic,
                 bkg1, bkg2, n1, n2, similarity):
    """Best score over all offsets of ``m2`` against ``m1`` (no reverse complement)."""
    aux1, aux2_1 = _build_aux_single(m1, bkg1, method)
    aux2, aux2_2 = _build_aux_single(m2, bkg2, method)
    max_w = max(m1.shape[0], m2.shape[0])
    vals = np.empty(max_w)
    wts = np.empty(max_w)
    return _best_offset_aux(m1, m2, ic1, ic2, aux1, aux2, aux2_1, aux2_2,
                            method, strat, overlap, minic, norm, posic,
                            bkg1, bkg2, n1, n2, similarity, vals, wts)


@numba.njit(nogil=True, cache=True, error_model="numpy")
def _compare_batch(flat, flat_rc, offs, ics, ics_rc, aux, aux_rc, aux2, aux2_rc,
                   bkgs, nsites, idx1, idx2, method, strat, overlap, rc, minic,
                   norm, posic, similarity, out_score, out_rc, out_off):
    has_aux = aux.shape[0] > 0
    has_aux2 = aux2.shape[0] > 0
    max_w = 1
    for p in range(idx1.shape[0]):
        w1 = offs[idx1[p] + 1] - offs[idx1[p]]
        w2 = offs[idx2[p] + 1] - offs[idx2[p]]
        if w1 > max_w:
            max_w = w1
        if w2 > max_w:
            max_w = w2
    vals = np.empty(max_w)
    wts = np.empty(max_w)
    for p in range(idx1.shape[0]):
        i = idx1[p]
        j = idx2[p]
        s1, e1 = offs[i], offs[i + 1]
        s2, e2 = offs[j], offs[j + 1]
        m1 = flat[s1:e1]
        m2 = flat[s2:e2]
        ic1 = ics[s1:e1]
        ic2 = ics[s2:e2]
        a1 = aux[s1:e1] if has_aux else aux
        a2 = aux[s2:e2] if has_aux else aux
        b1 = aux2[s1:e1] if has_aux2 else aux2
        b2 = aux2[s2:e2] if has_aux2 else aux2
        s, o = _best_offset_aux(m1, m2, ic1, ic2, a1, a2, b1, b2, method, strat, overlap,
                                minic, norm, posic, bkgs[i], bkgs[j], nsites[i], nsites[j],
                                similarity, vals, wts)
        out_score[p] = s
        out_off[p] = o
        out_rc[p] = False
        if rc:
            m2r = flat_rc[s2:e2]
            ic2r = ics_rc[s2:e2]
            a2r = aux_rc[s2:e2] if has_aux else aux_rc
            b2r = aux2_rc[s2:e2] if has_aux2 else aux2_rc
            sr, orc = _best_offset_aux(m1, m2r, ic1, ic2r, a1, a2r, b1, b2r, method, strat,
                                       overlap, minic, norm, posic, bkgs[i], bkgs[j],
                                       nsites[i], nsites[j], similarity, vals, wts)
            if (similarity and sr > s) or (not similarity and sr < s):
                out_score[p] = sr
                out_off[p] = orc
                out_rc[p] = True


# ====================================================================== preparation
@dataclass
class _Prepared:
    motifs: list[Motif]
    labels: list[str]
    raw: list[np.ndarray]  # (L, 4) matrices before the +0.01 fix
    flat: np.ndarray       # (sum L, 4) matrices used for scoring
    flat_rc: np.ndarray    # (sum L, 4) reverse-complement matrices per motif
    offs: np.ndarray
    ics: np.ndarray
    ics_rc: np.ndarray
    aux: np.ndarray        # (sum L, 4) or (0, 4) precomputed column transforms
    aux_rc: np.ndarray
    aux2: np.ndarray       # (sum L,) or (0,) precomputed column scalars
    aux2_rc: np.ndarray
    bkgs: np.ndarray
    nsites: np.ndarray


def _position_ic(mat: np.ndarray, bkg: np.ndarray, use_type: str, relative: bool,
                 clamp_zero: bool = True) -> np.ndarray:
    """universalmotif's internal_posIC() on (L, 4) rows."""
    if use_type == "ICM":
        return mat.sum(axis=1)
    if relative:
        with np.errstate(divide="ignore", invalid="ignore"):
            h = mat * np.log2(mat / bkg)
        h[~np.isfinite(h)] = 0.0
        return np.maximum(h, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = np.where(mat > 0, -mat * np.log2(mat), 0.0).sum(axis=1)
    ic = np.log2(mat.shape[1]) - ent
    return np.maximum(ic, 0.0) if clamp_zero else ic


def _prepare(motifs: Any, method: str, use_type: str, relative_entropy: bool,
             pseudocount: float) -> _Prepared:
    if method not in _METHODS:
        raise ValueError(f"method must be one of {sorted(_METHODS)}, got {method!r}")
    if use_type not in ("PPM", "ICM"):
        raise ValueError("use_type must be 'PPM' or 'ICM'")
    if use_type == "ICM" and method in ("ALLR", "ALLR_LL"):
        raise ValueError("use_type='ICM' is not allowed with ALLR / ALLR_LL")
    mots = as_motif_list(motifs)
    method_code = _METHODS[method]
    pseudo = method in _PSEUDO_METHODS
    raw, mats, ics, bkgs, aux_list, aux2_list = [], [], [], [], [], []
    for m in mots:
        p = ppm(m, pseudocount)
        bkg = m.background.copy()
        if use_type == "ICM":
            p = _ic_columns(p, bkg, relative_entropy)
        mat = np.ascontiguousarray(p.T)
        raw.append(mat)
        if pseudo:
            mat = mat + 0.01
            if (bkg == 0).any():
                bkg = bkg + 0.0025
        mats.append(mat)
        bkgs.append(bkg)
        # Keep raw 2 - H for +0.01 pseudo methods (ALLR/KL/ALLR_LL) to match
        # universalmotif's internal_posIC() on shifted columns (e.g. [0.26]*4).
        ics.append(_position_ic(mat, bkg, use_type, relative_entropy, clamp_zero=not pseudo))
        a1, a2 = _build_aux_single(mat, bkg, method_code)
        aux_list.append(a1)
        aux2_list.append(a2)
    offs = np.zeros(len(mats) + 1, dtype=np.int64)
    np.cumsum([x.shape[0] for x in mats], out=offs[1:])
    if aux_list[0].shape[0] > 0:
        aux = np.ascontiguousarray(np.concatenate(aux_list))
        if method_code in (9, 11):
            # ALLR/ALLR_LL divide by the motif's unreversed background; do not reverse bkg on RC
            aux_rc = np.ascontiguousarray(
                np.concatenate([np.log(m[::-1, ::-1] / b[None, :]) for m, b in zip(mats, bkgs)])
            )
        else:
            aux_rc = np.ascontiguousarray(np.concatenate([x[::-1, ::-1] for x in aux_list]))
    else:
        aux = np.empty((0, 4), dtype=np.float64)
        aux_rc = aux
    if aux2_list[0].shape[0] > 0:
        aux2 = np.ascontiguousarray(np.concatenate(aux2_list))
        aux2_rc = np.ascontiguousarray(np.concatenate([x[::-1] for x in aux2_list]))
    else:
        aux2 = np.empty(0, dtype=np.float64)
        aux2_rc = aux2
    return _Prepared(
        motifs=mots, labels=motif_labels(mots), raw=raw,
        flat=np.ascontiguousarray(np.concatenate(mats)),
        flat_rc=np.ascontiguousarray(np.concatenate([x[::-1, ::-1] for x in mats])),
        offs=offs,
        ics=np.ascontiguousarray(np.concatenate(ics)),
        ics_rc=np.ascontiguousarray(np.concatenate([x[::-1] for x in ics])),
        aux=aux, aux_rc=aux_rc, aux2=aux2, aux2_rc=aux2_rc,
        bkgs=np.array(bkgs),
        nsites=np.array([motif_nsites(m) for m in mots]),
    )


def _check_strat(method: str, score_strat: str) -> None:
    if score_strat not in _STRATS:
        raise ValueError(f"score_strat must be one of {list(_STRATS)}")
    if score_strat in ("g.mean", "wg.mean") and method in ("ALLR", "ALLR_LL", "PCC"):
        raise ValueError("g.mean / wg.mean are not allowed for methods that can be negative "
                         "(ALLR, ALLR_LL, PCC)")


def _resolve_jobs(n_jobs: int | None) -> int:
    if n_jobs is None or n_jobs <= 0:
        try:
            return len(os.sched_getaffinity(0)) or (os.cpu_count() or 1)
        except (AttributeError, OSError):
            return os.cpu_count() or 1
    return int(n_jobs)


def _run_pairs(q: _Prepared, t: _Prepared | None, idx1, idx2, method, score_strat, min_overlap,
               try_rc, min_mean_ic, normalise_scores, min_position_ic, n_jobs):
    """Score pairs (q[idx1], t[idx2]); returns score, used-RC flag and offset index."""
    if not np.isfinite(min_mean_ic) or not np.isfinite(min_position_ic) or min_mean_ic < 0 or min_position_ic < 0:
        raise ValueError("min_mean_ic and min_position_ic must be finite and >= 0")
    if not np.isfinite(min_overlap) or min_overlap < 0:
        raise ValueError("min_overlap must be finite and >= 0")
    if t is not None:
        # put both sets into one flat array so the kernel sees a single motif list
        nq = len(q.raw)
        flat = np.ascontiguousarray(np.concatenate([q.flat, t.flat]))
        flat_rc = np.ascontiguousarray(np.concatenate([q.flat_rc, t.flat_rc]))
        offs = np.concatenate([q.offs, t.offs[1:] + q.offs[-1]])
        ics = np.ascontiguousarray(np.concatenate([q.ics, t.ics]))
        ics_rc = np.ascontiguousarray(np.concatenate([q.ics_rc, t.ics_rc]))
        if q.aux.shape[0] > 0:
            aux = np.ascontiguousarray(np.concatenate([q.aux, t.aux]))
            aux_rc = np.ascontiguousarray(np.concatenate([q.aux_rc, t.aux_rc]))
        else:
            aux = q.aux
            aux_rc = q.aux_rc
        if q.aux2.shape[0] > 0:
            aux2 = np.ascontiguousarray(np.concatenate([q.aux2, t.aux2]))
            aux2_rc = np.ascontiguousarray(np.concatenate([q.aux2_rc, t.aux2_rc]))
        else:
            aux2 = q.aux2
            aux2_rc = q.aux2_rc
        bkgs = np.concatenate([q.bkgs, t.bkgs])
        nsites = np.concatenate([q.nsites, t.nsites])
        idx2 = idx2 + nq
    else:
        flat, flat_rc, offs = q.flat, q.flat_rc, q.offs
        ics, ics_rc = q.ics, q.ics_rc
        aux, aux_rc, aux2, aux2_rc = q.aux, q.aux_rc, q.aux2, q.aux2_rc
        bkgs, nsites = q.bkgs, q.nsites
    n = len(idx1)
    score = np.empty(n)
    rc = np.zeros(n, dtype=np.bool_)
    off = np.zeros(n, dtype=np.int64)
    overlap = float(min_overlap)
    args = (flat, flat_rc, offs, ics, ics_rc, aux, aux_rc, aux2, aux2_rc, bkgs, nsites)
    kw = (_METHODS[method], _STRATS[score_strat], overlap, bool(try_rc), float(min_mean_ic),
          bool(normalise_scores), float(min_position_ic), method in _SIMILARITIES)
    threads = min(_resolve_jobs(n_jobs), max(1, n // 256))
    bounds = np.linspace(0, n, threads + 1).astype(np.int64)

    def work(c):
        a, b = bounds[c], bounds[c + 1]
        _compare_batch(*args, idx1[a:b], idx2[a:b], *kw, score[a:b], rc[a:b], off[a:b])

    if threads == 1:
        work(0)
    else:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(work, range(threads)))
    return score, rc, off


# ====================================================================== compare_motifs
def compare_motifs(
    motifs: Any,
    targets: Any = None,
    *,
    method: Method = "PCC",
    use_type: Literal["PPM", "ICM"] = "PPM",
    try_rc: bool = True,
    min_overlap: float = 6,
    min_mean_ic: float = 0.25,
    min_position_ic: float = 0.0,
    relative_entropy: bool = False,
    normalise_scores: bool = False,
    score_strat: ScoreStrat = "a.mean",
    pseudocount: float = UM_PSEUDOCOUNT,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Similarity or distance between motifs, scored at their best alignment.

    A port of universalmotif's ``compare_motifs``. Every offset between two
    motifs that overlaps by at least ``min_overlap`` columns is scored
    column by column, the column scores are combined with ``score_strat``,
    and the best alignment (optionally including the reverse complement of
    the second motif) is reported.

    Parameters
    ----------
    motifs
        Motifs in any form [`match_motifs`][moodspy.match_motifs] accepts.
    targets
        If given, compare every motif in ``motifs`` with every motif in
        ``targets`` (rectangular result). Otherwise all against all.
    method
        Similarities (higher = more alike): ``PCC`` (Pearson correlation),
        ``WPCC`` (background-weighted PCC), ``SW`` (Sandelin-Wasserman),
        ``ALLR`` / ``ALLR_LL`` (average log-likelihood ratio), ``BHAT``
        (Bhattacharyya). Distances (lower = more alike): ``EUCL``,
        ``WEUCL``, ``SEUCL``, ``MAN``, ``HELL``, ``KL``.
    use_type
        Compare probability (``"PPM"``) or information content (``"ICM"``)
        matrices.
    try_rc
        Also align the reverse complement and keep the better score.
    min_overlap
        Minimum number of overlapping columns. A value below 1 is a
        fraction of each motif's length. Values above the motif lengths
        forbid overhangs.
    min_mean_ic
        An alignment is skipped when the mean information content of either
        motif's window (gap columns count as 0) is below this. Pairs with
        no passing alignment are NaN.
    min_position_ic
        Columns below this information content are left out of the score.
    relative_entropy
        Use background-relative information content for the IC filters.
    normalise_scores
        Multiply similarities (divide distances) by the fraction of the
        longer motif that is aligned.
    score_strat
        How column scores combine: ``"sum"``, ``"a.mean"``, ``"g.mean"``,
        ``"median"``, ``"wa.mean"``, ``"wg.mean"`` (weighted by the summed
        IC of the aligned columns) or ``"fzt"`` (Fisher z-transform).
    pseudocount
        Pseudocount for count matrices (universalmotif's default is 1).
        Probability matrices are used as they are. ``KL`` and ``ALLR``
        additionally add 0.01 to every entry, as universalmotif does.
    n_jobs
        Threads (default: all cores).

    Returns
    -------
    pandas.DataFrame
        Motifs x motifs (or motifs x targets), labelled with ``Motif.label``.

    Notes
    -----
    Scores reproduce universalmotif 1.20 on the same matrices; see the
    parity tests. P-values (universalmotif's ``db.scores``) are not ported;
    use [`compare_motifs_lite`][moodspy.compare_motifs_lite] for
    Tomtom-style p- and q-values.
    """
    _check_strat(method, score_strat)
    q = _prepare(motifs, method, use_type, relative_entropy, pseudocount)
    common = (method, score_strat, min_overlap, try_rc, min_mean_ic, normalise_scores,
              min_position_ic, n_jobs)
    if targets is None:
        n = len(q.raw)
        idx1, idx2 = np.triu_indices(n)
        score, _, _ = _run_pairs(q, None, idx1.astype(np.int64), idx2.astype(np.int64), *common)
        mat = np.empty((n, n))
        mat[idx1, idx2] = score
        mat[idx2, idx1] = score
        cols = q.labels
    else:
        t = _prepare(targets, method, use_type, relative_entropy, pseudocount)
        nq, nt = len(q.raw), len(t.raw)
        idx1 = np.repeat(np.arange(nq, dtype=np.int64), nt)
        idx2 = np.tile(np.arange(nt, dtype=np.int64), nq)
        score, _, _ = _run_pairs(q, t, idx1, idx2, *common)
        mat = score.reshape(nq, nt)
        cols = t.labels
    mat[np.abs(mat) == _DBL_MAX] = np.nan
    if np.isnan(mat).any():
        import warnings

        warnings.warn("some comparisons failed due to low motif IC (NaN in the result); "
                      "lower min_mean_ic or drop low-IC motifs (see average_ic)", stacklevel=2)
    return pd.DataFrame(mat, index=pd.Index(q.labels, name="motif"), columns=pd.Index(cols))


# ====================================================================== merging
def _place(shorter: np.ndarray, length: int, at: int) -> np.ndarray:
    out = np.full((length, shorter.shape[1]), -1.0)
    out[at : at + shorter.shape[0]] = shorter
    return out


def _frame_pair(m1, m2, offset, min_overlap):
    """Put two (L, 4) matrices into one frame, gap columns = -1, trimmed at the edges."""
    a, b, _, _ = _equalize(m1, m2, np.zeros(len(m1)), np.zeros(len(m2)),
                           1.0 if min_overlap < 0 else float(min_overlap))
    if len(a) > len(b):
        b = _place(b, len(a), offset)
    elif len(b) > len(a):
        a = _place(a, len(b), offset)
    empty = (a[:, 0] < 0) & (b[:, 0] < 0)
    keep = np.flatnonzero(~empty)
    if len(keep):
        a, b = a[keep[0] : keep[-1] + 1], b[keep[0] : keep[-1] + 1]
    return a, b


def merge_motifs(
    motifs: Any,
    *,
    method: Method = "ALLR",
    min_overlap: float = 6,
    min_mean_ic: float = 0.25,
    try_rc: bool = True,
    relative_entropy: bool = False,
    normalise_scores: bool = False,
    min_position_ic: float = 0.0,
    score_strat: ScoreStrat = "sum",
    name: str | None = None,
    pseudocount: float = UM_PSEUDOCOUNT,
) -> Motif:
    """Merge motifs into one by aligning and averaging their probability columns.

    A port of universalmotif's ``merge_motifs``. Motifs are added one at a
    time in the order given: each is aligned to the running merge (best
    offset and strand under ``method``) and averaged in with weight 1
    against the ``k`` motifs already merged. Columns covered by only one
    side are copied. The alignment parameters are those of
    [`compare_motifs`][moodspy.compare_motifs].

    Order matters. [`merge_similar`][moodspy.merge_similar] sorts each
    cluster by decreasing information content first, which usually gives the
    best alignments.

    Returns
    -------
    Motif
        A probability motif named ``"a/b/c"`` (or ``name``), with ``nsites``
        the largest of the inputs and the averaged background.
    """
    _check_strat(method, score_strat)
    if not np.isfinite(min_mean_ic) or not np.isfinite(min_position_ic) or min_mean_ic < 0 or min_position_ic < 0:
        raise ValueError("min_mean_ic and min_position_ic must be finite and >= 0")
    if not np.isfinite(min_overlap) or min_overlap < 0:
        raise ValueError("min_overlap must be finite and >= 0")
    mots = as_motif_list(motifs)
    if len(mots) == 1:
        return mots[0].copy()
    prep = _prepare(mots, method, "PPM", relative_entropy, pseudocount)
    pseudo = method in _PSEUDO_METHODS
    sim = method in _SIMILARITIES
    kw = dict(method=_METHODS[method], strat=_STRATS[score_strat],
              overlap=float(min_overlap), minic=float(min_mean_ic),
              norm=bool(normalise_scores), posic=float(min_position_ic), similarity=sim)

    def fixed(mat):
        return mat + 0.01 if pseudo else mat

    def bkgfix(bkg):
        return bkg + 0.0025 if pseudo and (bkg == 0).any() else bkg

    merged = prep.raw[0]
    merged_bkg = mots[0].background.copy()
    nsites_merged = prep.nsites[0]
    for i in range(1, len(mots)):
        weight = i
        m2 = prep.raw[i]
        mp1, mp2 = fixed(merged), fixed(m2)
        b1, b2 = bkgfix(merged_bkg), bkgfix(mots[i].background.copy())
        ic1 = _position_ic(mp1, b1, "PPM", relative_entropy, clamp_zero=not pseudo)
        ic2 = _position_ic(mp2, b2, "PPM", relative_entropy, clamp_zero=not pseudo)
        n1 = prep.nsites[0] if i == 1 else nsites_merged
        s, off = _best_offset(mp1, mp2, ic1, ic2, kw["method"], kw["strat"], kw["overlap"],
                              kw["minic"], kw["norm"], kw["posic"], b1, b2, n1, prep.nsites[i], sim)
        if try_rc:
            sr, offr = _best_offset(mp1, mp2[::-1, ::-1].copy(), ic1, ic2[::-1].copy(),
                                    kw["method"], kw["strat"], kw["overlap"], kw["minic"],
                                    kw["norm"], kw["posic"], b1, b2, n1, prep.nsites[i], sim)
            if (sim and sr > s) or (not sim and sr < s):
                off, m2 = offr, m2[::-1, ::-1].copy()
        a, b = _frame_pair(merged, m2, off, min_overlap)
        out = []
        for ca, cb in zip(a, b):
            if ca[0] < 0 and cb[0] >= 0:
                out.append(cb)
            elif cb[0] < 0 and ca[0] >= 0:
                out.append(ca)
            elif ca[0] >= 0 and cb[0] >= 0:
                out.append((ca * weight + cb) / (weight + 1))
        merged = np.array(out)
        merged_bkg = (merged_bkg * weight + mots[i].background) / (weight + 1)
        nsites_merged = prep.nsites[0] + prep.nsites[1] if i == 1 else nsites_merged + prep.nsites[i]
    names = list(dict.fromkeys(m.name or m.label for m in mots))
    return Motif.from_probabilities(
        merged.T, name=name if name is not None else "/".join(names),
        nsites=float(max(prep.nsites)), background=merged_bkg,
        meta={"merged_background": merged_bkg},
    )


def _to_distance_matrix(comp: np.ndarray, method: str,
                        threshold: float | None = None) -> np.ndarray | tuple[np.ndarray, float]:
    """Convert a pairwise comparison matrix (and optional similarity threshold) to distances."""
    if not np.isfinite(comp).all():
        raise ValueError("non-finite value in the comparison matrix: lower min_mean_ic / "
                         "min_position_ic or drop the low-IC motifs")
    is_sim = method in _SIMILARITIES
    if threshold is None:
        if is_sim:
            diag = np.diag(comp)
            d = 0.5 * (diag[:, None] + diag[None, :]) - comp
        else:
            d = comp.copy()
        d = np.maximum(0.5 * (d + d.T), 0.0)
        np.fill_diagonal(d, 0.0)
        return d
    if is_sim:
        ref = float(np.max(comp))
        d = ref - comp
        t = ref - float(threshold)
    else:
        d = comp.copy()
        t = float(threshold)
    d = np.maximum(0.5 * (d + d.T), 0.0)
    np.fill_diagonal(d, 0.0)
    return d, t


def merge_similar(
    motifs: Any,
    threshold: float = 0.95,
    *,
    method: Method = "PCC",
    min_overlap: float = 6,
    min_mean_ic: float = 0.0,
    try_rc: bool = True,
    relative_entropy: bool = False,
    normalise_scores: bool = False,
    min_position_ic: float = 0.0,
    score_strat_compare: ScoreStrat = "a.mean",
    score_strat_merge: ScoreStrat = "sum",
    return_clusters: bool = False,
    pseudocount: float = UM_PSEUDOCOUNT,
    n_jobs: int | None = None,
) -> list[Motif] | list[list[Motif]]:
    """Cluster motifs and merge each cluster into one motif.

    A port of universalmotif's ``merge_similar``: all-vs-all
    [`compare_motifs`][moodspy.compare_motifs], complete-linkage
    hierarchical clustering, a cut at ``threshold`` and
    [`merge_motifs`][moodspy.merge_motifs] within each cluster (motifs
    sorted by decreasing information content). For similarity metrics
    ``threshold`` is a similarity (e.g. 0.95 PCC); for distances it is a
    distance. Clusters are numbered by first appearance, as R's ``cutree``
    does.

    Returns
    -------
    list
        Merged motifs, or the clusters themselves with ``return_clusters=True``.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    if score_strat_compare == "sum":
        raise ValueError("score_strat_compare cannot be 'sum'")
    if method in ("ALLR", "ALLR_LL"):
        raise ValueError("ALLR / ALLR_LL scores cannot be turned into distances")
    mots = as_motif_list(motifs)
    if len(mots) == 1:
        return [[mots[0]]] if return_clusters else [mots[0].copy()]
    comp = compare_motifs(mots, method=method, min_overlap=min_overlap, min_mean_ic=min_mean_ic,
                          try_rc=try_rc, relative_entropy=relative_entropy,
                          normalise_scores=normalise_scores, min_position_ic=min_position_ic,
                          score_strat=score_strat_compare, pseudocount=pseudocount,
                          n_jobs=n_jobs).to_numpy()
    d, t = _to_distance_matrix(comp, method, threshold)
    dist = squareform(d, checks=False)
    groups = fcluster(linkage(dist, "complete"), t=t, criterion="distance")
    _, first = np.unique(groups, return_index=True)
    order = groups[np.sort(first)]
    clusters = [[mots[i] for i in np.flatnonzero(groups == g)] for g in order]
    if return_clusters:
        return clusters
    from .manipulate import motif_ic

    out = []
    for cl in clusters:
        ics = np.array([motif_ic(m, pseudocount).sum() for m in cl])
        cl = [cl[i] for i in np.argsort(-ics, kind="stable")]
        out.append(merge_motifs(cl, method=method, min_overlap=min_overlap, min_mean_ic=min_mean_ic,
                                try_rc=try_rc, relative_entropy=relative_entropy,
                                normalise_scores=normalise_scores, min_position_ic=min_position_ic,
                                score_strat=score_strat_merge, pseudocount=pseudocount))
    return out


# ====================================================================== alignment
@dataclass
class MotifAlignment:
    """Motifs placed on a shared column frame (output of [`align_motifs`][moodspy.align_motifs]).

    Attributes
    ----------
    motifs
        The motifs, reverse-complemented where that aligned better, in
        alignment order (anchor first).
    table
        One row per motif: ``offset`` (first frame column of the motif),
        ``strand`` (``"-"`` if reverse-complemented), ``length`` and
        ``score`` against the anchor (NaN for the anchor itself).
    width
        Number of frame columns.
    """

    motifs: list[Motif]
    table: pd.DataFrame
    width: int

    def padded(self, kind: Literal["ICM", "PPM"] = "ICM", pseudocount: float = UM_PSEUDOCOUNT) -> list[np.ndarray]:
        """``(4, width)`` matrices with zeros outside each motif."""
        from .manipulate import icm

        out = []
        for m, off in zip(self.motifs, self.table["offset"]):
            mat = icm(m, pseudocount) if kind == "ICM" else ppm(m, pseudocount)
            full = np.zeros((4, self.width))
            full[:, off : off + m.length] = mat
            out.append(full)
        return out


def align_motifs(
    motifs: Any,
    *,
    method: Method = "ALLR",
    try_rc: bool = True,
    min_overlap: float = 6,
    min_mean_ic: float = 0.25,
    relative_entropy: bool = False,
    normalise_scores: bool = False,
    min_position_ic: float = 0.0,
    score_strat: ScoreStrat = "sum",
    anchor: int | str | None = None,
    pseudocount: float = UM_PSEUDOCOUNT,
    n_jobs: int | None = None,
) -> MotifAlignment:
    """Align motifs to one anchor motif for plotting or inspection.

    The alignment step of universalmotif's ``view_motifs``: each motif is
    aligned to the anchor (by default the motif with the highest total
    information content) at its best offset and strand, then all are
    shifted onto one frame. Motifs whose every alignment fails the IC
    filters are placed at offset 0 on the ``+`` strand.

    Unlike ``view_motifs``, which aligns the information content matrices,
    this aligns probability matrices, the same input as
    [`merge_motifs`][moodspy.merge_motifs].
    """
    from .manipulate import motif_ic

    _check_strat(method, score_strat)
    mots = as_motif_list(motifs)
    labels = motif_labels(mots)
    if anchor is None:
        a = int(np.argmax([motif_ic(m, pseudocount).sum() for m in mots]))
    elif isinstance(anchor, str):
        a = labels.index(anchor)
    elif isinstance(anchor, (bool, np.bool_)) or not isinstance(anchor, (int, np.integer)):
        raise TypeError(f"anchor must be None, a motif label or an int, got {type(anchor).__name__}")
    else:
        a = int(anchor)
        if a < 0:
            a += len(mots)
        if not 0 <= a < len(mots):
            raise IndexError(f"anchor index {anchor} out of range for {len(mots)} motifs")
    order = [a] + [i for i in range(len(mots)) if i != a]
    prep = _prepare([mots[i] for i in order], method, "PPM", relative_entropy, pseudocount)
    n = len(order)
    if n == 1:
        table = pd.DataFrame({"offset": [0], "strand": ["+"], "length": [mots[a].length],
                              "score": [np.nan]}, index=pd.Index([labels[a]], name="motif"))
        return MotifAlignment([mots[a].copy()], table, mots[a].length)
    idx1 = np.zeros(n - 1, dtype=np.int64)
    idx2 = np.arange(1, n, dtype=np.int64)
    score, rc, off = _run_pairs(prep, None, idx1, idx2, method, score_strat, min_overlap, try_rc,
                                min_mean_ic, normalise_scores, min_position_ic, n_jobs)
    starts = [0]
    out = [prep.motifs[0].copy()]
    strands = ["+"]
    for k in range(n - 1):
        m = prep.motifs[k + 1]
        failed = not np.isfinite(score[k]) or abs(score[k]) == _DBL_MAX
        use_rc = bool(rc[k]) and not failed
        m2 = m.reverse_complement() if use_rc else m.copy()
        mat2 = prep.raw[k + 1][::-1, ::-1] if use_rc else prep.raw[k + 1]
        a_frame, b_frame = _frame_pair(prep.raw[0], mat2, 0 if failed else int(off[k]), min_overlap)
        # position of the motif relative to the anchor's first column
        first_a = int(np.flatnonzero(a_frame[:, 0] >= 0)[0])
        first_b = int(np.flatnonzero(b_frame[:, 0] >= 0)[0])
        starts.append(first_b - first_a)
        out.append(m2)
        strands.append("-" if use_rc else "+")
        if failed:
            score[k] = np.nan
    starts = np.array(starts)
    shift = -starts.min()
    starts = starts + shift
    lengths = np.array([m.length for m in out])
    table = pd.DataFrame({
        "offset": starts, "strand": strands,
        "length": lengths, "score": np.concatenate([[np.nan], score]),
    }, index=pd.Index([labels[i] for i in order], name="motif"))
    return MotifAlignment(out, table, int((starts + lengths).max()))


# ====================================================================== tree / clustering
@dataclass
class MotifTree:
    """Hierarchical clustering of motifs (output of [`motif_tree`][moodspy.motif_tree]).

    Attributes
    ----------
    linkage
        SciPy linkage matrix (pass to ``scipy.cluster.hierarchy`` functions).
    distances
        The motifs x motifs distance matrix that was clustered.
    motifs
        The input motifs.
    """

    linkage: np.ndarray
    distances: pd.DataFrame
    motifs: list[Motif]

    @property
    def labels(self) -> list[str]:
        return list(self.distances.index)

    def clusters(self, threshold: float | None = None, n_clusters: int | None = None) -> pd.Series:
        """Cut the tree at a distance ``threshold`` or into ``n_clusters`` groups.

        Clusters are numbered 1, 2, ... by first appearance in the input.
        """
        from scipy.cluster.hierarchy import fcluster

        if (threshold is None) == (n_clusters is None):
            raise ValueError("give exactly one of threshold or n_clusters")
        if threshold is not None:
            g = fcluster(self.linkage, t=threshold, criterion="distance")
        else:
            g = fcluster(self.linkage, t=n_clusters, criterion="maxclust")
        _, first = np.unique(g, return_index=True)
        renum = {old: new for new, old in enumerate(g[np.sort(first)], start=1)}
        return pd.Series([renum[x] for x in g], index=pd.Index(self.labels, name="motif"), name="cluster")

    def leaves(self) -> list[str]:
        """Motif labels in dendrogram order."""
        from scipy.cluster.hierarchy import leaves_list

        return [self.labels[i] for i in leaves_list(self.linkage)]

    def plot(self, **kwargs):
        """Dendrogram with logos at the tips; see [`plot_motif_tree`][moodspy.plotting.plot_motif_tree]."""
        from .plotting import plot_motif_tree

        return plot_motif_tree(self, **kwargs)


def motif_tree(
    motifs: Any,
    *,
    method: Method = "EUCL",
    linkage: str = "complete",
    use_type: Literal["PPM", "ICM"] = "PPM",
    min_overlap: float = 6,
    min_position_ic: float = 0.0,
    try_rc: bool = True,
    min_mean_ic: float = 0.0,
    relative_entropy: bool = False,
    score_strat: ScoreStrat = "a.mean",
    pseudocount: float = UM_PSEUDOCOUNT,
    n_jobs: int | None = None,
) -> MotifTree:
    """Cluster motifs hierarchically from their pairwise distances.

    universalmotif's ``motif_tree`` builds the tree with R's ``hclust``
    (complete linkage) on [`compare_motifs`][moodspy.compare_motifs]
    distances; this returns the SciPy equivalent. Similarity metrics are
    turned into distances as ``self-similarity - similarity`` (e.g.
    ``1 - PCC``), which universalmotif does not allow for ``motif_tree``
    but does in ``merge_similar``. ``ALLR`` cannot be used.
    """
    from scipy.cluster.hierarchy import linkage as _linkage
    from scipy.spatial.distance import squareform

    if method in ("ALLR", "ALLR_LL"):
        raise ValueError("ALLR / ALLR_LL scores cannot be turned into distances")
    mots = as_motif_list(motifs)
    if len(mots) < 2:
        raise ValueError("motif_tree requires at least 2 motifs")
    comp = compare_motifs(mots, method=method, use_type=use_type, min_overlap=min_overlap,
                          min_position_ic=min_position_ic, try_rc=try_rc, min_mean_ic=min_mean_ic,
                          relative_entropy=relative_entropy, score_strat=score_strat,
                          pseudocount=pseudocount, n_jobs=n_jobs)
    d = _to_distance_matrix(comp.to_numpy(), method)
    dist = pd.DataFrame(d, index=comp.index, columns=comp.columns)
    return MotifTree(_linkage(squareform(d, checks=False), linkage), dist, mots)


def _average(x: np.ndarray, how: str) -> float:
    x = np.asarray(x, dtype=np.float64)
    if how not in ("a.mean", "g.mean", "median", "fzt"):
        raise ValueError("average must be 'a.mean', 'g.mean', 'median' or 'fzt'")
    return float(_combine(x, x, len(x), _STRATS[how]))


# ====================================================================== compare_motifs_lite
_PCC_BINS = 51


def _norm_cols(mat: np.ndarray) -> np.ndarray:
    """Centre columns on 0.25 and scale to unit L2 norm (zero if squared norm < 1e-12)."""
    d = mat - 0.25
    sq = (d * d).sum(axis=1)
    out = np.zeros_like(d)
    ok = sq >= 1e-12
    if ok.any():
        out[ok] = d[ok] / np.sqrt(sq[ok])[:, None]
    return np.ascontiguousarray(out)


@numba.njit(nogil=True, cache=True, error_model="numpy")
def _lite_align(qf, qf_rc, qoff, tf, toff, qi, ti, min_overlap, rc,
                out_score, out_L, out_off, out_strand, out_qstart, out_ntested):
    for p in range(qi.shape[0]):
        iq = qi[p]
        it = ti[p]
        q0, q1 = qoff[iq], qoff[iq + 1]
        t0, t1 = toff[it], toff[it + 1]
        wq = q1 - q0
        wt = t1 - t0
        mo = min(min_overlap, wq, wt)
        best = -np.inf
        nt = 0
        t = tf[t0:t1]
        for orient in range(2 if rc else 1):
            qq = qf[q0:q1] if orient == 0 else qf_rc[q0:q1]
            for d in range(mo - wt, wq - mo + 1):
                t_start = 0 if d >= 0 else -d
                t_end = min(wq - d, wt)
                L = t_end - t_start
                if L < mo:
                    continue
                q_start = d + t_start
                s = 0.0
                for j in range(L):
                    a = q_start + j
                    b = t_start + j
                    s += (qq[a, 0] * t[b, 0] + qq[a, 1] * t[b, 1]
                          + qq[a, 2] * t[b, 2] + qq[a, 3] * t[b, 3])
                nt += 1
                if s > best or nt == 1:
                    best = s
                    out_L[p] = L
                    out_off[p] = d
                    out_strand[p] = orient
                    out_qstart[p] = q_start
        out_score[p] = best
        out_ntested[p] = nt


def _bin_pcc(v: np.ndarray) -> np.ndarray:
    t = np.clip((v + 1.0) / 2.0, 0.0, 1.0)
    return np.clip(np.floor(t * (_PCC_BINS - 1) + 0.5).astype(np.int64), 0, _PCC_BINS - 1)


def _enum_cols(bkg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 56 columns of the K=5 simplex grid with Dirichlet-multinomial weights (alpha = 4 * bkg)."""
    from scipy.special import gammaln

    K = 5
    alpha = np.maximum(4.0 * bkg, 0.1)
    cols, lw = [], []
    for a in range(K + 1):
        for b in range(K + 1 - a):
            for c in range(K + 1 - a - b):
                cnt = np.array([a, b, c, K - a - b - c], dtype=np.float64)
                cols.append(cnt / K)
                w = gammaln(K + 1.0) - gammaln(cnt + 1).sum() + (gammaln(cnt + alpha) - gammaln(alpha)).sum()
                w -= gammaln(K + alpha.sum()) - gammaln(alpha.sum())
                lw.append(w)
    lw = np.array(lw)
    w = np.exp(lw - lw.max())
    return np.array(cols), w / w.sum()


def _lite_pvalues(q_norm, q_norm_rc, strand, qstart, L, score, ntested, null_norm_T, null_w):
    """Bonferroni-corrected p-values of one query's best alignments (Tomtom-style null)."""
    out = np.ones(len(score))
    for orient in (0, 1):
        sel = np.flatnonzero((strand == orient) & (L > 0) & (ntested > 0))
        if not len(sel):
            continue
        qq = q_norm if orient == 0 else q_norm_rc
        bins = _bin_pcc(qq @ null_norm_T)
        pmfs = np.zeros((len(qq), _PCC_BINS))
        for i in range(len(qq)):
            pmfs[i] = np.bincount(bins[i], weights=null_w, minlength=_PCC_BINS)
        qs_groups: dict[int, list[int]] = {}
        for k in sel:
            qs_groups.setdefault(int(qstart[k]), []).append(int(k))
        for qs, ks in qs_groups.items():
            needed = {int(L[k]) for k in ks}
            max_L = max(needed)
            tails: dict[int, np.ndarray] = {}
            pmf = pmfs[qs]
            if 1 in needed:
                tails[1] = np.cumsum(pmf[::-1])[::-1]
            for cur_L in range(2, max_L + 1):
                pmf = np.convolve(pmf, pmfs[qs + cur_L - 1])
                if cur_L in needed:
                    tails[cur_L] = np.cumsum(pmf[::-1])[::-1]
            for k in ks:
                lk = int(L[k])
                tail = tails[lk]
                per = (float(score[k]) / lk + 1.0) * 0.5
                if per < 0.0:
                    per = 0.0
                elif per > 1.0:
                    per = 1.0
                b_max = lk * (_PCC_BINS - 1)
                b = int(math.floor(per * b_max + 0.5))
                if b < 0:
                    b = 0
                elif b > b_max:
                    b = b_max
                if b < len(tail):
                    p = float(tail[b])
                    if p < 0.0:
                        p = 0.0
                    elif p > 1.0:
                        p = 1.0
                else:
                    p = 0.0
                pv = p * int(ntested[k])
                out[k] = 1.0 if pv > 1.0 else pv
    return out


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjustment, as R's ``p.adjust(method = "BH")``."""
    n = len(p)
    order = np.argsort(p)[::-1]
    adj = np.minimum.accumulate(p[order] * n / np.arange(n, 0, -1))
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def _iupac_range(mat: np.ndarray, start: int, length: int) -> str:
    """compare_motifs_lite's consensus: smallest letter set reaching 0.75 probability."""
    codes = {1: "A", 2: "C", 4: "G", 8: "T", 3: "M", 5: "R", 9: "W", 6: "S", 10: "Y", 12: "K",
             7: "V", 11: "H", 13: "D", 14: "B"}
    out = []
    for col in mat[start : start + length]:
        order = sorted(range(4), key=lambda i: -col[i])  # stable: ties keep A < C < G < T
        cum, mask = 0.0, 0
        for i in order:
            cum += col[i]
            mask |= 1 << i
            if cum >= 0.75:
                break
        out.append(codes.get(mask, "N"))
    return "".join(out)


def compare_motifs_lite(
    motifs: Any,
    targets: Any = None,
    *,
    qvalue: float = 0.1,
    min_overlap: int = 5,
    rc: bool = True,
    null: Literal["empirical", "parametric"] = "empirical",
    background: Any = None,
    matrix_out: Literal["score", "pvalue", "qvalue"] = "score",
    pseudocount: float = UM_PSEUDOCOUNT,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Fast PCC motif comparison with Tomtom-style p- and q-values.

    A port of universalmotif's ``compare_motifs_lite``. Each pair is aligned
    at every offset with at least ``min_overlap`` columns (and on the
    reverse complement with ``rc``); the alignment score is the sum of
    column Pearson correlations (centred on 0.25), reported as the mean
    over the overlap. Its p-value comes from the distribution of that sum
    under a null built per query column, Bonferroni-corrected for the
    number of alignments tried; q-values are Benjamini-Hochberg over all
    targets of a query.

    Parameters
    ----------
    motifs
        Query motifs.
    targets
        Database to search. ``None`` compares the motifs all against all and
        returns a square matrix of ``matrix_out``. With targets, a long
        table of matches is returned (universalmotif's ``compare.to`` mode,
        with the database being ``targets``).
    qvalue
        Keep matches with q-value at most this (long format only).
    min_overlap
        Minimum number of overlapping columns.
    rc
        Also align the reverse complement of each query.
    null
        ``"empirical"``: column PCCs of the query against every column of
        the target database. ``"parametric"``: a Dirichlet-multinomial
        weighting of the 56 columns of a 5-count simplex grid, with
        concentration ``4 * background``; better for small databases.
    background
        A, C, G, T frequencies for the parametric null (default uniform).
    matrix_out
        In all-vs-all mode: ``"score"`` (mean PCC), ``"pvalue"`` or ``"qvalue"``.
    pseudocount
        Pseudocount for count matrices; probability matrices are used as
        they are.

    Returns
    -------
    pandas.DataFrame
        All-vs-all: query x target matrix. Otherwise one row per match with
        ``query``, ``query_i``, ``target``, ``target_i`` (0-based),
        ``offset`` (query column, in the query's aligned orientation, that
        target column 0 sits on; negative when the target overhangs on the
        left), ``strand``, ``overlap``, ``score``, ``query_consensus``,
        ``target_consensus``, ``pvalue`` and ``qvalue``, sorted by q-value.

    Notes
    -----
    Mapping from R: ``compare_motifs_lite(c(q, db), compare.to = 1)`` is
    ``compare_motifs_lite([q], targets=[q] + db)``, because R searches the
    query against the whole input including itself.
    """
    from .motifs import check_background

    if not 0 < qvalue <= 1:
        raise ValueError("qvalue must be in (0, 1]")
    if min_overlap < 1:
        raise ValueError("min_overlap must be a positive integer")
    if null not in ("empirical", "parametric"):
        raise ValueError("null must be 'empirical' or 'parametric'")
    if matrix_out not in ("score", "pvalue", "qvalue"):
        raise ValueError(f"matrix_out must be 'score', 'pvalue' or 'qvalue', got {matrix_out!r}")
    bkg = np.full(4, 0.25) if background is None else check_background(background)
    qm = as_motif_list(motifs)
    matrix_mode = targets is None
    tm = qm if matrix_mode else as_motif_list(targets)
    if matrix_mode and len(qm) < 2:
        raise ValueError("need at least 2 motifs for all-vs-all mode")
    qmats = [np.ascontiguousarray(ppm(m, pseudocount).T) for m in qm]
    tmats = qmats if matrix_mode else [np.ascontiguousarray(ppm(m, pseudocount).T) for m in tm]
    qlab = motif_labels(qm)
    tlab = qlab if matrix_mode else motif_labels(tm)

    def flat_norm(mats):
        norms = [_norm_cols(x) for x in mats]
        offs = np.zeros(len(mats) + 1, dtype=np.int64)
        np.cumsum([len(x) for x in mats], out=offs[1:])
        return norms, np.ascontiguousarray(np.concatenate(norms)), offs

    qnorms, qnf, qoff = flat_norm(qmats)
    qnorms_rc = [np.ascontiguousarray(x[::-1, ::-1]) for x in qnorms]
    qnf_rc = np.ascontiguousarray(np.concatenate(qnorms_rc))
    if matrix_mode:
        tnf, toff = qnf, qoff
    else:
        _, tnf, toff = flat_norm(tmats)
    nq, nt = len(qmats), len(tmats)
    n = nq * nt
    jobs = _resolve_jobs(n_jobs)
    mo_int = int(min_overlap)
    rc_bool = bool(rc)

    def run_align(qi_arr, ti_arr, out_s, out_l, out_o, out_st, out_qs, out_nt):
        m = len(qi_arr)
        threads = min(jobs, max(1, m // 256))
        bounds = np.linspace(0, m, threads + 1).astype(np.int64)

        def work(c):
            a, b = bounds[c], bounds[c + 1]
            _lite_align(qnf, qnf_rc, qoff, tnf, toff, qi_arr[a:b], ti_arr[a:b],
                        mo_int, rc_bool, out_s[a:b], out_l[a:b], out_o[a:b],
                        out_st[a:b], out_qs[a:b], out_nt[a:b])

        if threads == 1:
            work(0)
        else:
            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(work, range(threads)))

    qi = np.repeat(np.arange(nq, dtype=np.int64), nt)
    ti = np.tile(np.arange(nt, dtype=np.int64), nq)
    score = np.empty(n, dtype=np.float64)
    L = np.zeros(n, dtype=np.int32)
    off = np.zeros(n, dtype=np.int32)
    strand = np.zeros(n, dtype=np.int8)
    qstart = np.zeros(n, dtype=np.int32)
    ntested = np.zeros(n, dtype=np.int32)
    run_align(qi, ti, score, L, off, strand, qstart, ntested)

    need_p = not matrix_mode or matrix_out != "score"
    pvals = np.full(n, np.nan)
    qvals = np.full(n, np.nan)
    if need_p:
        if null == "empirical":
            null_norm_T = np.ascontiguousarray(tnf.T)
            null_w = np.full(len(tnf), 1.0 / len(tnf))
        else:
            null_cols, null_w = _enum_cols(bkg)
            null_norm_T = np.ascontiguousarray(_norm_cols(null_cols).T)

        for k in range(nq):
            sl = slice(k * nt, (k + 1) * nt)
            pv = _lite_pvalues(qnorms[k], qnorms_rc[k], strand[sl], qstart[sl], L[sl],
                               score[sl], ntested[sl], null_norm_T, null_w)
            pvals[sl] = pv
            qvals[sl] = _bh(pv)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_pcc = np.where(L > 0, score / np.maximum(L, 1), np.nan)

    if matrix_mode:
        val = {"score": mean_pcc, "pvalue": pvals, "qvalue": qvals}[matrix_out]
        return pd.DataFrame(val.reshape(nq, nt), index=pd.Index(qlab, name="motif"), columns=pd.Index(tlab))

    keep = np.flatnonzero((qvals <= qvalue) & (L > 0))
    rows = []
    for k in keep:
        iq = int(qi[k])
        it = int(ti[k])
        wq = len(qmats[iq])
        qs_k = int(qstart[k])
        l_k = int(L[k])
        off_k = int(off[k])
        st_k = int(strand[k])
        q_orig = qs_k if st_k == 0 else wq - 1 - (qs_k + l_k - 1)
        rows.append({
            "query": qlab[iq], "query_i": iq, "target": tlab[it], "target_i": it,
            "offset": off_k, "strand": "-" if st_k == 1 else "+", "overlap": l_k,
            "score": mean_pcc[k],
            "query_consensus": _iupac_range(qmats[iq], q_orig, l_k),
            "target_consensus": _iupac_range(tmats[it], max(0, -off_k), l_k),
            "pvalue": pvals[k], "qvalue": qvals[k],
        })
    cols = ["query", "query_i", "target", "target_i", "offset", "strand", "overlap", "score",
            "query_consensus", "target_consensus", "pvalue", "qvalue"]
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df = df.sort_values(["qvalue", "pvalue", "target_i"], kind="mergesort", ignore_index=True)
    return df
