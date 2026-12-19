"""Numba kernels for multi-matrix scanning.

The algorithm is MOODS' lookahead filtration scanner. Every matrix gets a
"window" of ``w`` consecutive, most informative columns. For each of the
``4**w`` possible window contents we precompute which matrices could still
reach their threshold (window score + best possible score of the remaining
columns). Scanning then only needs one table lookup per sequence position;
the few candidates are verified column by column, most informative first,
abandoning as soon as the threshold is out of reach.

Units of work are ``(seq_index, scan_start, report_end, seq_end)`` rows in
absolute coordinates of the concatenated, encoded sequences. A unit reports
hits whose start lies in ``[scan_start, report_end)``, which lets long
sequences be split across threads without losing or duplicating hits.
"""

from __future__ import annotations

import numba
import numpy as np


@numba.njit(nogil=True, cache=True)
def valid_runs(codes, offsets, run):
    """Fill ``run[i]`` with the number of consecutive ACGT characters starting
    at ``i``, not crossing the end of the sequence that contains ``i``.

    Counts saturate at the largest value ``run``'s dtype can hold, so a small
    dtype is enough as long as it can represent the longest motif.
    """
    cap = np.iinfo(run.dtype).max
    for s in range(offsets.shape[0] - 1):
        nxt = 0
        for i in range(offsets[s + 1] - 1, offsets[s] - 1, -1):
            if codes[i] < 4:
                if nxt < cap:
                    nxt += 1
            else:
                nxt = 0
            run[i] = nxt
    return run


@numba.njit(nogil=True, cache=True)
def window_candidates(k_lo, k_hi, w, mat_flat, mat_off, mat_len, wp, thr, la0, store, max_entries):
    """Lookup-table entries of matrices ``k_lo .. k_hi - 1``.

    For each matrix, every ``w``-mer code whose window score plus the best
    score of the remaining columns (``la0``) reaches the threshold. The codes
    are enumerated depth first, most significant base first, and a prefix is
    abandoned once even the best completion falls short, so the cost follows
    the number of entries rather than ``4**w``. Entries come out ordered by
    matrix, then code. Window scores are summed left to right.

    Returns ``(code, matrix, window score, number of entries)``. With
    ``store=False`` the entries are only counted and the arrays are empty;
    if ``max_entries > 0`` counting aborts early once ``n > max_entries``.
    """
    cap = 4096 if store else 1
    o_code = np.empty(cap, dtype=np.uint32)
    o_mat = np.empty(cap, dtype=np.int32)
    o_score = np.empty(cap, dtype=np.float64)
    n = 0
    digit = np.zeros(w + 1, dtype=np.int64)
    prefix = np.zeros(w + 1)
    sufmax = np.zeros(w + 1)
    for k in range(k_lo, k_hi):
        mw = min(mat_len[k], w)
        if mw == 0:
            continue
        tk = thr[k]
        if np.isnan(tk) or tk == np.inf:
            continue
        base = mat_off[k] + wp[k] * 4
        free = 2 * (w - mw)
        n_free = 1 << free
        la_k = la0[k]
        if tk == -np.inf:
            limit = -np.inf
        else:
            scale = max(1.0, abs(tk), abs(la_k))
            sufmax[mw] = 0.0
            for d in range(mw - 1, -1, -1):
                mx = mat_flat[base + d * 4]
                for c in range(4):
                    v = mat_flat[base + d * 4 + c]
                    if v > mx:
                        mx = v
                    av = abs(v) * mw
                    if av > scale:
                        scale = av
                sufmax[d] = sufmax[d + 1] + mx
            # pruning bound, loosened so rounding can never drop a real entry
            limit = tk - la_k - 1e-9 * scale
        depth = 0
        digit[0] = 0
        prefix[0] = 0.0
        while depth >= 0:
            c = digit[depth]
            if c == 4:
                depth -= 1
                if depth >= 0:
                    digit[depth] += 1
                continue
            s = prefix[depth] + mat_flat[base + depth * 4 + c]
            if depth == mw - 1:
                if s + la_k >= tk:
                    if not store:
                        n += n_free
                        if max_entries > 0 and n > max_entries:
                            return o_code[:0].copy(), o_mat[:0].copy(), o_score[:0].copy(), n
                        digit[depth] += 1
                        continue
                    hi = 0
                    for t in range(mw):
                        hi = (hi << 2) | digit[t]
                    hi <<= free
                    if n + n_free > cap:
                        while n + n_free > cap:
                            cap *= 2
                        o_code = _grow_u32(o_code, cap)
                        o_mat = _grow_i32(o_mat, cap)
                        o_score = _grow_f64(o_score, cap)
                    for low in range(n_free):
                        o_code[n] = np.uint32(hi | low)
                        o_mat[n] = k
                        o_score[n] = s
                        n += 1
                digit[depth] += 1
            elif s + sufmax[depth + 1] < limit:
                digit[depth] += 1
            else:
                prefix[depth + 1] = s
                depth += 1
                digit[depth] = 0
    if not store:
        return o_code[:0].copy(), o_mat[:0].copy(), o_score[:0].copy(), n
    return o_code[:n].copy(), o_mat[:n].copy(), o_score[:n].copy(), n


@numba.njit(nogil=True, cache=True)
def bucket_table(n_codes, code, mat, score):
    """Stable counting sort of table entries by code.

    Returns ``(ptr, mat, score)``; the entries of code ``c`` are
    ``ptr[c] .. ptr[c + 1] - 1``, in their input order.
    """
    ptr = np.zeros(n_codes + 1, dtype=np.int64)
    for i in range(code.shape[0]):
        ptr[code[i] + 1] += 1
    for c in range(n_codes):
        ptr[c + 1] += ptr[c]
    fill = ptr[:n_codes].copy()
    s_mat = np.empty(mat.shape[0], dtype=np.int32)
    s_score = np.empty(score.shape[0], dtype=np.float64)
    for i in range(code.shape[0]):
        j = fill[code[i]]
        fill[code[i]] = j + 1
        s_mat[j] = mat[i]
        s_score[j] = score[i]
    return ptr, s_mat, s_score


@numba.njit(nogil=True, cache=True, inline="always")
def _verify(codes, start, k, score, thr, mat_flat, mat_off, la_off, la_order, la_bound):
    """Add the non-window columns to ``score``; -inf if the threshold is missed."""
    base = la_off[k]
    moff = mat_off[k]
    for t in range(la_off[k + 1] - base):
        if score + la_bound[base + t] < thr:
            return -np.inf
        col = la_order[base + t]
        score += mat_flat[moff + col * 4 + codes[start + col]]
    if score >= thr:
        return score
    return -np.inf


@numba.njit(nogil=True, cache=True, inline="always")
def _code_at(codes, t, seq_end):
    if t >= seq_end:
        return 0
    c = codes[t]
    if c > 3:
        return 0
    return c


@numba.njit(nogil=True, cache=True)
def scan_positions(
    codes, run, units, w, max_wp, min_rem,
    tab_ptr, tab_mat, tab_score,
    mat_flat, mat_off, mat_len, wp, full, thr,
    la_off, la_order, la_bound,
):
    """Return every hit as parallel arrays (seq, matrix, start, score)."""
    cap = 1024
    o_seq = np.empty(cap, dtype=np.int64)
    o_mat = np.empty(cap, dtype=np.int32)
    o_pos = np.empty(cap, dtype=np.int64)
    o_score = np.empty(cap, dtype=np.float64)
    n = 0
    mask = (1 << (2 * w)) - 1
    for u in range(units.shape[0]):
        sidx = units[u, 0]
        a = units[u, 1]
        rend = units[u, 2]
        e = units[u, 3]
        stop = min(rend + max_wp, e)
        code = 0
        for t in range(a, a + w - 1):
            code = (code << 2) | _code_at(codes, t, e)
        for i in range(a, stop):
            code = ((code << 2) | _code_at(codes, i + w - 1, e)) & mask
            if run[i] < min_rem:
                continue
            for ent in range(tab_ptr[code], tab_ptr[code + 1]):
                k = tab_mat[ent]
                start = i - wp[k]
                if start < a or start >= rend or run[start] < mat_len[k]:
                    continue
                if full[k]:
                    score = tab_score[ent]
                else:
                    score = _verify(codes, start, k, tab_score[ent], thr[k],
                                    mat_flat, mat_off, la_off, la_order, la_bound)
                    if score == -np.inf:
                        continue
                if n == cap:
                    cap *= 2
                    o_seq = _grow_i64(o_seq, cap)
                    o_mat = _grow_i32(o_mat, cap)
                    o_pos = _grow_i64(o_pos, cap)
                    o_score = _grow_f64(o_score, cap)
                o_seq[n] = sidx
                o_mat[n] = k
                o_pos[n] = start
                o_score[n] = score
                n += 1
    return o_seq[:n].copy(), o_mat[:n].copy(), o_pos[:n].copy(), o_score[:n].copy()


@numba.njit(nogil=True, cache=True)
def scan_summary(
    codes, run, units, w, max_wp, min_rem, n_motifs,
    tab_ptr, tab_mat, tab_score,
    mat_flat, mat_off, mat_len, wp, full, thr,
    la_off, la_order, la_bound,
):
    """Per (unit, motif) hit count and best score, both strands combined.

    Matrix ``k`` belongs to motif ``k % n_motifs`` (forward matrices come
    first, reverse complements second).
    """
    cnt = np.zeros(n_motifs, dtype=np.int64)
    best = np.full(n_motifs, -np.inf)
    touched = np.empty(n_motifs, dtype=np.int64)
    cap = 1024
    o_seq = np.empty(cap, dtype=np.int64)
    o_mot = np.empty(cap, dtype=np.int32)
    o_cnt = np.empty(cap, dtype=np.int64)
    o_best = np.empty(cap, dtype=np.float64)
    n = 0
    mask = (1 << (2 * w)) - 1
    for u in range(units.shape[0]):
        sidx = units[u, 0]
        a = units[u, 1]
        rend = units[u, 2]
        e = units[u, 3]
        stop = min(rend + max_wp, e)
        nt = 0
        code = 0
        for t in range(a, a + w - 1):
            code = (code << 2) | _code_at(codes, t, e)
        for i in range(a, stop):
            code = ((code << 2) | _code_at(codes, i + w - 1, e)) & mask
            if run[i] < min_rem:
                continue
            for ent in range(tab_ptr[code], tab_ptr[code + 1]):
                k = tab_mat[ent]
                start = i - wp[k]
                if start < a or start >= rend or run[start] < mat_len[k]:
                    continue
                if full[k]:
                    score = tab_score[ent]
                else:
                    score = _verify(codes, start, k, tab_score[ent], thr[k],
                                    mat_flat, mat_off, la_off, la_order, la_bound)
                    if score == -np.inf:
                        continue
                j = k - n_motifs if k >= n_motifs else k
                if cnt[j] == 0:
                    touched[nt] = j
                    nt += 1
                cnt[j] += 1
                if score > best[j]:
                    best[j] = score
        if n + nt > cap:
            while n + nt > cap:
                cap *= 2
            o_seq = _grow_i64(o_seq, cap)
            o_mot = _grow_i32(o_mot, cap)
            o_cnt = _grow_i64(o_cnt, cap)
            o_best = _grow_f64(o_best, cap)
        for t in range(nt):
            j = touched[t]
            o_seq[n] = sidx
            o_mot[n] = j
            o_cnt[n] = cnt[j]
            o_best[n] = best[j]
            n += 1
            cnt[j] = 0
            best[j] = -np.inf
    return o_seq[:n].copy(), o_mot[:n].copy(), o_cnt[:n].copy(), o_best[:n].copy()


@numba.njit(nogil=True, cache=True)
def dense_summary(codes, run, units, n_motifs, mat_flat, mat_off, mat_len):
    """Direct tiled summary when every placement passes threshold (e.g. ``p_cutoff=1``).

    Avoids building or walking a lookup table: scores forward and reverse
    strands directly in registers per (unit, motif).
    """
    cap = 1024
    o_seq = np.empty(cap, dtype=np.int64)
    o_mot = np.empty(cap, dtype=np.int32)
    o_cnt = np.empty(cap, dtype=np.int64)
    o_best = np.empty(cap, dtype=np.float64)
    n = 0
    tile = 2048
    cnt = np.zeros(n_motifs, dtype=np.int64)
    best = np.full(n_motifs, -np.inf)
    for u in range(units.shape[0]):
        sidx = units[u, 0]
        a = units[u, 1]
        rend = units[u, 2]
        for t0 in range(a, rend, tile):
            t1 = min(t0 + tile, rend)
            for j in range(n_motifs):
                m = mat_len[j]
                off_f = mat_off[j]
                off_r = mat_off[n_motifs + j]
                c_loc = cnt[j]
                b_loc = best[j]
                for i in range(t0, t1):
                    if run[i] < m:
                        continue
                    sf = 0.0
                    sr = 0.0
                    for c in range(m):
                        base_c = codes[i + c]
                        sf += mat_flat[off_f + c * 4 + base_c]
                        sr += mat_flat[off_r + c * 4 + base_c]
                    c_loc += 2
                    if sf > b_loc:
                        b_loc = sf
                    if sr > b_loc:
                        b_loc = sr
                cnt[j] = c_loc
                best[j] = b_loc
        if n + n_motifs > cap:
            while n + n_motifs > cap:
                cap *= 2
            o_seq = _grow_i64(o_seq, cap)
            o_mot = _grow_i32(o_mot, cap)
            o_cnt = _grow_i64(o_cnt, cap)
            o_best = _grow_f64(o_best, cap)
        for j in range(n_motifs):
            if cnt[j] > 0:
                o_seq[n] = sidx
                o_mot[n] = j
                o_cnt[n] = cnt[j]
                o_best[n] = best[j]
                n += 1
                cnt[j] = 0
                best[j] = -np.inf
    return o_seq[:n].copy(), o_mot[:n].copy(), o_cnt[:n].copy(), o_best[:n].copy()


@numba.njit(nogil=True, cache=True)
def dense_positions(codes, run, units, n_motifs, mat_flat, mat_off, mat_len):
    """Direct tiled position scan when every placement passes threshold (e.g. ``p_cutoff=1``)."""
    # Exact 2-pass count then fill avoids repeated reallocations
    n = 0
    for u in range(units.shape[0]):
        a = units[u, 1]
        rend = units[u, 2]
        for j in range(n_motifs):
            m = mat_len[j]
            for i in range(a, rend):
                if run[i] >= m:
                    n += 2
    o_seq = np.empty(n, dtype=np.int64)
    o_mat = np.empty(n, dtype=np.int32)
    o_pos = np.empty(n, dtype=np.int64)
    o_score = np.empty(n, dtype=np.float64)
    t = 0
    for u in range(units.shape[0]):
        sidx = units[u, 0]
        a = units[u, 1]
        rend = units[u, 2]
        for j in range(n_motifs):
            m = mat_len[j]
            off_f = mat_off[j]
            off_r = mat_off[n_motifs + j]
            for i in range(a, rend):
                if run[i] < m:
                    continue
                sf = 0.0
                sr = 0.0
                for c in range(m):
                    base_c = codes[i + c]
                    sf += mat_flat[off_f + c * 4 + base_c]
                    sr += mat_flat[off_r + c * 4 + base_c]
                o_seq[t] = sidx
                o_mat[t] = j
                o_pos[t] = i
                o_score[t] = sf
                t += 1
                o_seq[t] = sidx
                o_mat[t] = n_motifs + j
                o_pos[t] = i
                o_score[t] = sr
                t += 1
    return o_seq, o_mat, o_pos, o_score


@numba.njit(nogil=True, cache=True)
def dense_scores(codes, run, lo, hi, sel, mat_flat, mat_off, mat_len, out):
    """Score every placement starting in ``[lo, hi)`` for matrices ``sel``.

    ``out[j, i]`` gets the score of matrix ``sel[j]`` at absolute position
    ``i``, or NaN when the window runs past the sequence end or contains a
    non-ACGT character. Columns are summed left to right.
    """
    tile = 2048
    for t0 in range(lo, hi, tile):
        t1 = min(t0 + tile, hi)
        for j in range(sel.shape[0]):
            k = sel[j]
            m = mat_len[k]
            off = mat_off[k]
            for i in range(t0, t1):
                if run[i] < m:
                    out[j, i] = np.nan
                    continue
                s = 0.0
                for c in range(m):
                    s += mat_flat[off + c * 4 + codes[i + c]]
                out[j, i] = s


@numba.njit(nogil=True, cache=True)
def dense_scores_best(codes, run, lo, hi, n_motifs, mat_flat, mat_off, mat_len, out_score, out_rev):
    """Score both strands in one tiled pass, storing only the higher strand per placement.

    Ties go to ``+`` (``out_rev[j, i] = 0``). Invalid placements get ``NaN``.
    """
    tile = 2048
    for t0 in range(lo, hi, tile):
        t1 = min(t0 + tile, hi)
        for j in range(n_motifs):
            m = mat_len[j]
            off_f = mat_off[j]
            off_r = mat_off[n_motifs + j]
            for i in range(t0, t1):
                if run[i] < m:
                    out_score[j, i] = np.nan
                    out_rev[j, i] = 0
                    continue
                sf = 0.0
                sr = 0.0
                for c in range(m):
                    base_c = codes[i + c]
                    sf += mat_flat[off_f + c * 4 + base_c]
                    sr += mat_flat[off_r + c * 4 + base_c]
                if sr > sf:
                    out_score[j, i] = sr
                    out_rev[j, i] = 1
                else:
                    out_score[j, i] = sf
                    out_rev[j, i] = 0


@numba.njit(nogil=True, cache=True)
def collect_tracks_best(dense_score, dense_rev, offsets, n_motifs):
    """Flatten ``dense_scores_best`` output into rows ordered by (seq, motif, start)."""
    n = 0
    for j in range(n_motifs):
        for i in range(dense_score.shape[1]):
            if not np.isnan(dense_score[j, i]):
                n += 1
    o_seq = np.empty(n, dtype=np.int64)
    o_mot = np.empty(n, dtype=np.int64)
    o_pos = np.empty(n, dtype=np.int64)
    o_rev = np.empty(n, dtype=np.int8)
    o_score = np.empty(n, dtype=np.float64)
    t = 0
    for s in range(offsets.shape[0] - 1):
        a = offsets[s]
        b = offsets[s + 1]
        for j in range(n_motifs):
            for i in range(a, b):
                v = dense_score[j, i]
                if np.isnan(v):
                    continue
                o_seq[t] = s
                o_mot[t] = j
                o_pos[t] = i - a
                o_rev[t] = dense_rev[j, i]
                o_score[t] = v
                t += 1
    return o_seq, o_mot, o_pos, o_rev, o_score


@numba.njit(nogil=True, cache=True)
def collect_tracks(dense, offsets, n_motifs, row_rev, best):
    """Flatten dense placement scores into rows ordered by (seq, motif, strand, start).

    ``dense`` rows are ``strand_block * n_motifs + motif``; ``row_rev[r]``
    says whether row ``r`` is the reverse strand. With ``best``, ``dense``
    holds a forward block then a reverse block and each placement gives one
    row with the higher score (ties go to ``+``). NaN placements are skipped.
    """
    n_blocks = dense.shape[0] // n_motifs
    out_blocks = 1 if best else n_blocks
    n = 0
    for r in range(out_blocks * n_motifs):
        for i in range(dense.shape[1]):
            if not np.isnan(dense[r, i]):
                n += 1
    o_seq = np.empty(n, dtype=np.int64)
    o_mot = np.empty(n, dtype=np.int64)
    o_pos = np.empty(n, dtype=np.int64)
    o_rev = np.empty(n, dtype=np.int8)
    o_score = np.empty(n, dtype=np.float64)
    t = 0
    for s in range(offsets.shape[0] - 1):
        a = offsets[s]
        for j in range(n_motifs):
            for b in range(out_blocks):
                r = b * n_motifs + j
                for i in range(a, offsets[s + 1]):
                    v = dense[r, i]
                    if np.isnan(v):
                        continue
                    rev = row_rev[r]
                    if best:
                        w = dense[n_motifs + j, i]
                        if w > v:
                            v = w
                            rev = True
                    o_seq[t] = s
                    o_mot[t] = j
                    o_pos[t] = i - a
                    o_rev[t] = 1 if rev else 0
                    o_score[t] = v
                    t += 1
    return o_seq, o_mot, o_pos, o_rev, o_score


@numba.njit(nogil=True, cache=True)
def _grow_i64(arr, cap):
    out = np.empty(cap, dtype=np.int64)
    out[: arr.shape[0]] = arr
    return out


@numba.njit(nogil=True, cache=True)
def _grow_u32(arr, cap):
    out = np.empty(cap, dtype=np.uint32)
    out[: arr.shape[0]] = arr
    return out


@numba.njit(nogil=True, cache=True)
def _grow_i32(arr, cap):
    out = np.empty(cap, dtype=np.int32)
    out[: arr.shape[0]] = arr
    return out


@numba.njit(nogil=True, cache=True)
def _grow_f64(arr, cap):
    out = np.empty(cap, dtype=np.float64)
    out[: arr.shape[0]] = arr
    return out
