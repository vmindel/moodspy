"""Post-processing of motif hit tables."""

from __future__ import annotations

from typing import Literal

import numba
import numpy as np
import pandas as pd


@numba.njit(nogil=True, cache=True)
def _greedy_keep_grouped(s_code, m_code, start, end, reverse, score, order_by_pos, opposite_only, min_overlap):
    """Per-group greedy non-maximum suppression over position-sorted indices.

    ``order_by_pos`` sorts hits by ``(s_code, m_code, start, reverse)``.
    Each contiguous slice with identical ``(s_code, m_code)`` is processed
    independently in L1 cache:
      * size 1 -> always kept (no sort, no neighbour scan);
      * size 2 -> direct 2-element compare (fast path for palindrome pairs);
      * size >= 3 -> local score-descending sort + bounded outward walk.
    """
    n = start.shape[0]
    keep = np.zeros(n, dtype=np.bool_)
    if n == 0:
        return keep

    # Scratch arrays for size >= 3 groups (grown lazily)
    scratch_cap = 64
    local_idx = np.empty(scratch_cap, dtype=np.int64)
    local_keep = np.empty(scratch_cap, dtype=np.bool_)

    g_start = 0
    while g_start < n:
        i0 = order_by_pos[g_start]
        sc = s_code[i0]
        mc = m_code[i0]
        g_end = g_start + 1
        while g_end < n:
            ig = order_by_pos[g_end]
            if s_code[ig] != sc or m_code[ig] != mc:
                break
            g_end += 1

        size = g_end - g_start
        if size == 1:
            keep[i0] = True
        elif size == 2:
            i1 = order_by_pos[g_start + 1]
            # Overlap test (start[i0] <= start[i1])
            ov = min(end[i0], end[i1]) - start[i1]
            if ov < min_overlap or (opposite_only and reverse[i0] == reverse[i1]):
                keep[i0] = True
                keep[i1] = True
            else:
                # Higher score wins; tie goes to smaller start, then '+' before '-'
                # Since order_by_pos sorted by (start, reverse), i0 wins ties.
                if score[i1] > score[i0]:
                    keep[i1] = True
                else:
                    keep[i0] = True
        else:
            if size > scratch_cap:
                while size > scratch_cap:
                    scratch_cap *= 2
                local_idx = np.empty(scratch_cap, dtype=np.int64)
                local_keep = np.empty(scratch_cap, dtype=np.bool_)

            max_len = 0
            for t in range(size):
                idx = order_by_pos[g_start + t]
                local_idx[t] = t
                local_keep[t] = False
                length = end[idx] - start[idx]
                if length > max_len:
                    max_len = length

            # Sort local positions 0..size-1 by (-score, start, reverse).
            # Because positions 0..size-1 are already ordered by (start, reverse),
            # a stable descending sort by score preserves exact tie-breaking!
            # Insertion sort for small groups (fast, zero allocations); merge/heapsort-style
            # via NumPy argsort on -score for larger groups.
            if size <= 32:
                for a in range(1, size):
                    key_t = local_idx[a]
                    key_s = score[order_by_pos[g_start + key_t]]
                    b = a - 1
                    while b >= 0 and score[order_by_pos[g_start + local_idx[b]]] < key_s:
                        local_idx[b + 1] = local_idx[b]
                        b -= 1
                    local_idx[b + 1] = key_t
            else:
                # Build negated scores in position order and stable-sort
                neg_s = np.empty(size, dtype=np.float64)
                for t in range(size):
                    neg_s[t] = -score[order_by_pos[g_start + t]]
                ord_local = np.argsort(neg_s, kind="mergesort")
                for t in range(size):
                    local_idx[t] = ord_local[t]

            for a in range(size):
                r = local_idx[a]
                i = order_by_pos[g_start + r]
                si = start[i]
                ei = end[i]
                ri = reverse[i]
                ok = True

                # Left neighbours (smaller or equal starts)
                q = r - 1
                while ok and q >= 0:
                    j = order_by_pos[g_start + q]
                    if si - start[j] >= max_len:
                        break
                    if local_keep[q] and (not opposite_only or reverse[j] != ri):
                        if min(ei, end[j]) - si >= min_overlap:
                            ok = False
                    q -= 1

                # Right neighbours (larger or equal starts): once start[j] > ei - min_overlap
                # no further neighbour can overlap by min_overlap.
                right_limit = ei - min_overlap
                q = r + 1
                while ok and q < size:
                    j = order_by_pos[g_start + q]
                    sj = start[j]
                    if sj > right_limit:
                        break
                    if local_keep[q] and (not opposite_only or reverse[j] != ri):
                        if min(ei, end[j]) - sj >= min_overlap:
                            ok = False
                    q += 1

                if ok:
                    local_keep[r] = True
                    keep[i] = True

        g_start = g_end
    return keep


def _factor_column(series: pd.Series, name: str) -> np.ndarray:
    """Integer codes for grouping without MultiIndex object overhead; rejects NaN."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = np.asarray(series.cat.codes, dtype=np.int64)
        if (codes < 0).any():
            raise ValueError(f"hits[{name!r}] contains missing (NaN/None) values")
        return codes
    if pd.api.types.is_integer_dtype(series.dtype) and not series.isna().any():
        return series.to_numpy(dtype=np.int64)
    codes, _ = pd.factorize(series, sort=False)
    codes = np.asarray(codes, dtype=np.int64)
    if (codes < 0).any():
        raise ValueError(f"hits[{name!r}] contains missing (NaN/None) values")
    return codes


def _strand_reverse(series: pd.Series) -> np.ndarray:
    """Boolean array (True for '-', False for '+'); rejects invalid or missing values."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = [str(c) for c in series.cat.categories]
        if set(cats) <= {"+", "-"}:
            codes = np.asarray(series.cat.codes, dtype=np.int8)
            if (codes < 0).any():
                raise ValueError("hits['strand'] contains missing values")
            if not cats:
                return np.zeros(codes.shape[0], dtype=np.bool_)
            if cats == ["+", "-"]:
                return codes == 1
            if cats == ["-", "+"]:
                return codes == 0
            return np.full(codes.shape[0], cats[0] == "-", dtype=np.bool_)
    if series.isna().any():
        raise ValueError("hits['strand'] contains missing values")
    arr = series.astype(str).to_numpy()
    is_minus = arr == "-"
    is_plus = arr == "+"
    if not (is_minus | is_plus).all():
        bad = arr[~(is_minus | is_plus)][:5].tolist()
        raise ValueError(f"hits['strand'] must contain only '+' or '-', got {bad}")
    return is_minus


def remove_overlaps(
    hits: pd.DataFrame,
    strands: Literal["opposite", "any"] = "opposite",
    min_overlap: int = 1,
) -> pd.DataFrame:
    """Keep the best-scoring hit where hits of the same motif overlap.

    Palindromic and near-palindromic motifs (e.g. AP-1 ``TGASTCA``, or GRE
    and other inverted repeats) match one site on both strands, usually
    offset by a base or two. This collapses such pairs into one hit.

    Parameters
    ----------
    hits
        Output of ``match_motifs(..., out="positions")`` or
        [`Scanner.scan`][moodspy.Scanner.scan]: needs ``seq``, ``motif``,
        ``start``, ``end``, ``strand`` and ``score`` columns.
    strands
        ``"opposite"`` (default) only removes overlaps between a ``+`` and a
        ``-`` hit, i.e. the same site seen on both strands. ``"any"`` also
        removes overlapping hits on the same strand, so no two kept hits of a
        motif overlap (classic non-maximum suppression).
    min_overlap
        Minimum number of shared bases for two hits to count as overlapping.

    Returns
    -------
    pandas.DataFrame
        The kept rows of ``hits``, in their original order and with their
        original index.

    Notes
    -----
    The selection is greedy: hits are visited from the highest score down,
    and a hit is kept unless it overlaps one already kept. Ties are broken by
    position, then ``+`` before ``-``, so the result is deterministic. Hits
    of different motifs never suppress each other.
    """
    if strands not in ("opposite", "any"):
        raise ValueError("strands must be 'opposite' or 'any'")
    if isinstance(min_overlap, bool) or not isinstance(min_overlap, (int, np.integer)):
        raise ValueError(f"min_overlap must be an integer >= 1, got {min_overlap!r}")
    min_ov = int(min_overlap)
    if min_ov < 1:
        raise ValueError("min_overlap must be at least 1")
    missing = {"seq", "motif", "start", "end", "strand", "score"} - set(hits.columns)
    if missing:
        raise ValueError(f"hits is missing columns {sorted(missing)}")
    if len(hits) == 0:
        return hits.copy()

    s_code = _factor_column(hits["seq"], "seq")
    m_code = _factor_column(hits["motif"], "motif")
    if hits["start"].isna().any() or hits["end"].isna().any():
        raise ValueError("hits['start'] / hits['end'] contain missing values")
    start = hits["start"].to_numpy(dtype=np.int64)
    end = hits["end"].to_numpy(dtype=np.int64)
    if (end < start).any():
        raise ValueError("hits contain inverted intervals (end < start)")
    reverse = _strand_reverse(hits["strand"])
    score = hits["score"].to_numpy(dtype=np.float64)
    if np.isnan(score).any():
        raise ValueError("hits['score'] contains NaN values")

    # Fast single-integer sort key when (s_code, m_code, start, reverse) fits in int64
    min_s = int(s_code.min())
    min_m = int(m_code.min())
    n_m = int(m_code.max()) + 1
    n_s = int(s_code.max()) + 1
    min_st = int(start.min())
    span = int(start.max()) - min_st + 1
    if min_s >= 0 and min_m >= 0 and n_s * n_m * span * 2 < 2**62:
        key = (((s_code * n_m + m_code) * span + (start - min_st)) << 1) | reverse.astype(np.int64)
        order_by_pos = np.argsort(key, kind="stable")
    else:
        order_by_pos = np.lexsort((reverse, start, m_code, s_code))

    keep = _greedy_keep_grouped(
        s_code, m_code, start, end, reverse, score, order_by_pos, strands == "opposite", min_ov
    )
    return hits.loc[keep].copy()
