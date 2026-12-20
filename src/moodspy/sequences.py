"""Sequence manipulation: k-let backgrounds, shuffling, random sequences,
masking and motif implanting.

A port of universalmotif's sequence utilities (``get_bkg``,
``shuffle_sequences``, ``create_sequences``, ``mask_seqs``, ``mask_ranges``
and ``implant_motifs``). Every function takes sequences the way
[`match_motifs`][moodspy.match_motifs] does (a string, a list, a dict of
name -> sequence, a pandas Series or a FASTA path) and returns the same
container type (a FASTA path gives a dict).
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Iterable, Mapping
from itertools import product
from typing import Any, Literal

import numba
import numpy as np
import pandas as pd

from ._alphabet import _LUT, ALPHABET, encode_many
from .manipulate import RngLike, as_rng, ppm
from .motifs import as_motif_list, motif_labels

_COMP = str.maketrans("ACGTacgtNnRYMKSWHBVDrymkswhbvd", "TGCAtgcaNnYRKMSWDVBHyrkmswdvbh")
_COMP_BYTES = bytes.maketrans(b"ACGT", b"TGCA")


def revcomp(seq: str) -> str:
    """Reverse complement of a DNA string (IUPAC codes and case are kept)."""
    return seq.translate(_COMP)[::-1]


def _as_int(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    val = int(value)
    if val < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return val


def _next_seed(gen: np.random.Generator) -> np.uint64:
    return np.uint64(gen.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64, endpoint=True))


# ---------------------------------------------------------------------- local PRNG (thread-safe)
@numba.njit(nogil=True, cache=True)
def _sm64_next(state):
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state, z ^ (z >> np.uint64(31))


@numba.njit(nogil=True, cache=True)
def _sm64_float(state):
    state, r = _sm64_next(state)
    return state, (r >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@numba.njit(nogil=True, cache=True)
def _sm64_randrange(state, bound):
    """Unbiased uniform integer in ``[0, bound)`` (``bound >= 1``)."""
    ub = np.uint64(bound)
    limit = (np.uint64(0xFFFFFFFFFFFFFFFF) - ub + np.uint64(1)) % ub
    while True:
        state, r = _sm64_next(state)
        if r >= limit:
            return state, np.int64(r % ub)


# ---------------------------------------------------------------------- containers
def _unpack(seqs: Any) -> tuple[list[str], list[str], Any]:
    """Return (sequences, names, function that packs a list back into the input type)."""
    if isinstance(seqs, os.PathLike) or (isinstance(seqs, str) and os.path.isfile(seqs)):
        from .genome import read_fasta

        seqs = read_fasta(seqs)
    if isinstance(seqs, str):
        if re.search(r"[/\\.]", seqs):
            raise FileNotFoundError(
                f"{seqs!r} is not an existing file (strings are only treated as DNA "
                "when they contain no '/', '\\' or '.')"
            )
        return [seqs], ["seq0"], lambda out: out[0]
    if isinstance(seqs, pd.Series):
        index = seqs.index
        return [str(s) for s in seqs], [str(k) for k in index], lambda out: pd.Series(out, index=index, name=seqs.name)
    if isinstance(seqs, Mapping):
        keys = list(seqs)
        return [str(seqs[k]) for k in keys], [str(k) for k in keys], lambda out: dict(zip(keys, out))
    lst = [str(s) for s in seqs]
    return lst, [f"seq{i}" for i in range(len(lst))], lambda out: list(out)


def write_fasta(seqs: Any, path: str | os.PathLike, width: int = 80) -> None:
    """Write sequences to a FASTA file (unnamed sequences become ``seq0``, ``seq1``...)."""
    lst, names, _ = _unpack(seqs)
    with open(path, "w") as fh:
        for name, s in zip(names, lst):
            fh.write(f">{name}\n")
            fh.writelines(s[i : i + width] + "\n" for i in range(0, max(len(s), 1), width))


# ---------------------------------------------------------------------- k-let counting
def _klets(k: int) -> list[str]:
    return ["".join(p) for p in product(ALPHABET, repeat=k)]


@numba.njit(nogil=True, cache=True)
def _count_klets_into(codes, k, out, add_rc):
    idx = 0
    valid = 0
    mask = 4 ** (k - 1)
    for i in range(codes.shape[0]):
        c = np.int64(codes[i])
        if c >= 4:
            valid = 0
            idx = 0
            continue
        idx = (idx % mask) * 4 + c if k > 1 else c
        valid += 1
        if valid >= k:
            out[idx] += 1
    if add_rc:
        idx = 0
        valid = 0
        for i in range(codes.shape[0] - 1, -1, -1):
            c = np.int64(codes[i])
            if c >= 4:
                valid = 0
                idx = 0
                continue
            c = 3 - c
            idx = (idx % mask) * 4 + c if k > 1 else c
            valid += 1
            if valid >= k:
                out[idx] += 1


@numba.njit(nogil=True, cache=True)
def _count_klets(codes, k):
    out = np.zeros(4**k, dtype=np.int64)
    _count_klets_into(codes, k, out, False)
    return out


@numba.njit(nogil=True, cache=True)
def _count_klets_batch_merge(codes, offsets, k, add_rc):
    out = np.zeros(4**k, dtype=np.int64)
    for s in range(offsets.shape[0] - 1):
        _count_klets_into(codes[offsets[s] : offsets[s + 1]], k, out, add_rc)
    return out


@numba.njit(nogil=True, cache=True)
def _count_klets_batch_per_seq(codes, offsets, k, add_rc):
    nseq = offsets.shape[0] - 1
    out = np.zeros((nseq, 4**k), dtype=np.int64)
    for s in range(nseq):
        _count_klets_into(codes[offsets[s] : offsets[s + 1]], k, out[s], add_rc)
    return out


def _codes(seq: str) -> np.ndarray:
    return _LUT[np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)]


def get_bkg(
    seqs: Any,
    k: int | list[int] | range = (1, 2, 3),
    *,
    rc: bool = False,
    pseudocount: float = 0,
    merge: bool = True,
    meme_file: str | os.PathLike | None = None,
) -> pd.DataFrame:
    """Count k-lets (k-mers) and their frequencies.

    universalmotif's ``get_bkg``. k-lets containing anything other than
    ``ACGT`` (case-insensitive, so soft-masked bases count) are skipped.

    Parameters
    ----------
    seqs
        Sequences (string, list, dict, Series or FASTA path).
    k
        One or several k-let sizes.
    rc
        Also count the reverse complement, giving strand-symmetric frequencies.
    pseudocount
        Added to every count before computing probabilities.
    merge
        ``True``: one table summed over all sequences. ``False``: one block
        of rows per sequence, with a ``seq`` column.
    meme_file
        Also write a MEME background model (requires ``k`` = 1, 2, ..., n
        and no zero or one probabilities). Pass this to
        ``fimo --bfile`` or ``meme -bfile``.

    Returns
    -------
    pandas.DataFrame
        Columns ``klet``, ``count``, ``probability`` (and ``seq`` if
        ``merge=False``); probabilities sum to 1 within each k.
    """
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer >= 1")
    if isinstance(k, (int, np.integer)):
        ks = [int(k)]
    elif isinstance(k, (str, bytes)) or not isinstance(k, Iterable):
        raise ValueError("k must be an integer or iterable of integers >= 1")
    else:
        raw_k = list(k)
        for x in raw_k:
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
                raise ValueError("k values must be integers >= 1")
        ks = sorted({int(x) for x in raw_k})
    if not ks or min(ks) < 1:
        raise ValueError("k must be at least 1")
    kmax = max(ks)
    if kmax > 12:
        raise ValueError(f"k={kmax} is too large (dense 4**k table supports k <= 12)")
    if isinstance(pseudocount, (bool, np.bool_)) or not np.isfinite(pseudocount) or pseudocount < 0:
        raise ValueError("pseudocount must be a finite non-negative number")
    pc = float(pseudocount)
    lst, names, _ = _unpack(seqs)
    if lst and min(len(s) for s in lst) < kmax:
        raise ValueError("k must not exceed the length of the shortest sequence")
    codes, offsets = encode_many(lst)
    frames = []
    for kk in ks:
        klets = _klets(kk)
        if merge:
            c = _count_klets_batch_merge(codes, offsets, kk, rc).astype(np.float64)
            if pc:
                c += pc
            tot = c.sum()
            frames.append(
                pd.DataFrame({
                    "klet": klets,
                    "count": c,
                    "probability": c / tot if tot > 0 else 0.0,
                })
            )
        else:
            counts = _count_klets_batch_per_seq(codes, offsets, kk, rc).astype(np.float64)
            df = pd.DataFrame(counts, columns=klets)
            df["seq"] = names
            df = df.groupby("seq", sort=False).sum()
            if pc:
                df = df + pc
            prob = df.div(df.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
            klet_arr = np.tile(np.array(df.columns), len(df))
            frames.append(
                pd.DataFrame({
                    "seq": np.repeat(np.array(df.index), df.shape[1]),
                    "klet": klet_arr,
                    "count": df.to_numpy().ravel(),
                    "probability": prob.to_numpy().ravel(),
                })
            )
    out = pd.concat(frames, ignore_index=True)
    if not merge:
        order = {n: i for i, n in enumerate(dict.fromkeys(names))}
        key = out["seq"].map(order) * (kmax + 1) + out["klet"].str.len()
        out = out.iloc[np.argsort(key.to_numpy(), kind="stable")].reset_index(drop=True)
        out = out[["seq", "klet", "count", "probability"]]
    if meme_file is not None:
        if not merge or ks != list(range(1, kmax + 1)):
            raise ValueError("a MEME background needs merge=True and k = 1, 2, ..., n")
        p = out["probability"].to_numpy()
        if (p == 0).any() or (p == 1).any():
            raise ValueError("MEME backgrounds cannot contain 0 or 1; use a pseudocount")
        with open(meme_file, "w") as fh:
            for kk in ks:
                fh.write(f"#   order {kk - 1}\n")
                fh.writelines(
                    f"{row.klet:<8}{row.probability:.3e} \n"
                    for row in out[out["klet"].str.len() == kk].itertuples()
                )
    return out


# ---------------------------------------------------------------------- shuffling
@numba.njit(nogil=True, cache=True)
def _hash_kmer_init(arr, lo, km1):
    base = np.uint64(0x9E3779B185EBCA87)
    base_pow = np.uint64(1)
    for _ in range(km1 - 1):
        base_pow = base_pow * base
    h = np.uint64(0)
    for i in range(km1):
        h = h * base + (np.uint64(arr[lo + i]) + np.uint64(1))
    return h, base, base_pow


@numba.njit(nogil=True, cache=True)
def _mix64(h):
    return (h ^ (h >> np.uint64(32))) * np.uint64(0xBF58476D1CE4E5B9)


@numba.njit(nogil=True, cache=True)
def _eq_kmer(a, pa, b, pb, km1):
    for j in range(km1):
        if a[pa + j] != b[pb + j]:
            return False
    return True


@numba.njit(nogil=True, cache=True)
def _build_compact_graph(raw, lo, n, k, vid, rep, ht, deg, start, edge_c, edge_to):
    """Map observed (k-1)-mers of ``raw[lo:lo+n]`` to vertex IDs ``0..V-1`` and build CSR edges."""
    km1 = k - 1
    num_pos = n - k + 2
    cap = ht.shape[0]
    mask = np.uint64(cap - 1)
    mask_i = np.int64(mask)
    for i in range(cap):
        ht[i] = -1
    h, base, base_pow = _hash_kmer_init(raw, lo, km1)
    n_verts = 0
    for t in range(num_pos):
        if t > 0:
            out_b = np.uint64(raw[lo + t - 1]) + np.uint64(1)
            in_b = np.uint64(raw[lo + t + km1 - 1]) + np.uint64(1)
            h = (h - out_b * base_pow) * base + in_b
        slot = np.int64(_mix64(h) & mask)
        while True:
            v = ht[slot]
            if v == -1:
                ht[slot] = n_verts
                rep[n_verts] = t
                vid[t] = n_verts
                n_verts += 1
                break
            if _eq_kmer(raw, lo + rep[v], raw, lo + t, km1):
                vid[t] = v
                break
            slot = (slot + 1) & mask_i
    for v in range(n_verts):
        deg[v] = 0
    n_edges = n - k + 1
    for e in range(n_edges):
        deg[vid[e]] += 1
    start[0] = 0
    for v in range(n_verts):
        start[v + 1] = start[v] + deg[v]
    for v in range(n_verts):
        deg[v] = 0
    for e in range(n_edges):
        u = vid[e]
        pos = start[u] + deg[u]
        deg[u] += 1
        edge_c[pos] = raw[lo + km1 + e]
        edge_to[pos] = vid[e + 1]
    return n_verts, base, base_pow


@numba.njit(nogil=True, cache=True)
def _euler_dense(x, n, a, k, m, y, state, edges, deg, in_tree, nxt_c, start, used, lists):
    """Exact Altschul-Erickson / Wilson LERW Euler shuffle for small ``m = a**(k-1)``."""
    ma = m * a
    for i in range(ma):
        edges[i] = 0
    for i in range(m):
        deg[i] = 0
    v = 0
    for i in range(k - 1):
        v = v * a + x[i]
    first = v
    for i in range(k - 1, n):
        c = x[i]
        edges[v * a + c] += 1
        deg[v] += 1
        v = (v * a + c) % m
    last = v
    for u in range(m):
        in_tree[u] = deg[u] == 0
    in_tree[last] = True
    for i in range(m):
        u = i
        while not in_tree[u]:
            state, r = _sm64_randrange(state, deg[u])
            acc = 0
            row = u * a
            chosen = a - 1
            for c in range(a):
                acc += edges[row + c]
                if r < acc:
                    chosen = c
                    break
            nxt_c[u] = chosen
            u = (u * a + chosen) % m
        u = i
        while not in_tree[u]:
            in_tree[u] = True
            u = (u * a + nxt_c[u]) % m
    start[0] = 0
    for u in range(m):
        start[u + 1] = start[u] + deg[u]
    for u in range(m):
        du = deg[u]
        if du == 0:
            continue
        row = u * a
        lo = start[u]
        p = lo
        tc = nxt_c[u]
        for c in range(a):
            cnt = edges[row + c]
            if u != last and c == tc:
                cnt -= 1
            for _ in range(cnt):
                lists[p] = c
                p += 1
        for idx in range(p - 1, lo, -1):
            state, j = _sm64_randrange(state, idx - lo + 1)
            j += lo
            tmp = lists[idx]
            lists[idx] = lists[j]
            lists[j] = tmp
        if u != last:
            lists[p] = tc
    for i in range(k - 1):
        y[i] = x[i]
    for u in range(m):
        used[u] = 0
    v = first
    for i in range(k - 1, n):
        c = lists[start[v] + used[v]]
        used[v] += 1
        y[i] = c
        v = (v * a + c) % m
    return state


@numba.njit(nogil=True, cache=True)
def _euler_compact(raw, lo, n, k, out_buf, state):
    """Exact Altschul-Erickson / Wilson LERW Euler shuffle in ``O(n)`` memory."""
    km1 = k - 1
    num_pos = n - k + 2
    n_edges = n - k + 1
    cap = 8
    while cap < num_pos * 2:
        cap *= 2
    vid = np.empty(num_pos, dtype=np.int64)
    rep = np.empty(num_pos, dtype=np.int64)
    ht = np.empty(cap, dtype=np.int64)
    deg = np.empty(num_pos, dtype=np.int64)
    start = np.empty(num_pos + 1, dtype=np.int64)
    edge_c = np.empty(n_edges, dtype=np.uint8)
    edge_to = np.empty(n_edges, dtype=np.int64)
    n_verts, _, _ = _build_compact_graph(raw, lo, n, k, vid, rep, ht, deg, start, edge_c, edge_to)
    first = vid[0]
    last = vid[n_edges]
    in_tree = np.zeros(n_verts, dtype=np.bool_)
    nxt_e = np.zeros(n_verts, dtype=np.int64)
    for u in range(n_verts):
        if deg[u] == 0:
            in_tree[u] = True
    in_tree[last] = True
    for i in range(n_verts):
        u = i
        while not in_tree[u]:
            state, off = _sm64_randrange(state, deg[u])
            nxt_e[u] = off
            u = edge_to[start[u] + off]
        u = i
        while not in_tree[u]:
            in_tree[u] = True
            u = edge_to[start[u] + nxt_e[u]]
    for u in range(n_verts):
        du = deg[u]
        if du == 0:
            continue
        elo = start[u]
        p = elo + du
        if u != last:
            p -= 1
            ti = elo + nxt_e[u]
            tc = edge_c[ti]
            tt = edge_to[ti]
            edge_c[ti] = edge_c[p]
            edge_to[ti] = edge_to[p]
            edge_c[p] = tc
            edge_to[p] = tt
        for idx in range(p - 1, elo, -1):
            state, j = _sm64_randrange(state, idx - elo + 1)
            j += elo
            tc = edge_c[idx]
            tt = edge_to[idx]
            edge_c[idx] = edge_c[j]
            edge_to[idx] = edge_to[j]
            edge_c[j] = tc
            edge_to[j] = tt
    for i in range(km1):
        out_buf[lo + i] = raw[lo + i]
    used = np.zeros(n_verts, dtype=np.int64)
    v = first
    for e in range(n_edges):
        pos = start[v] + used[v]
        used[v] += 1
        out_buf[lo + km1 + e] = edge_c[pos]
        v = edge_to[pos]
    return state


@numba.njit(nogil=True, cache=True)
def _markov_dense(x, n, a, k, m, y, state, counts, row_sum):
    """Order-(k-1) Markov chain fitted to ``x`` for small ``m * a``."""
    ma = m * a
    for i in range(ma):
        counts[i] = 0
    for i in range(m):
        row_sum[i] = 0
    v = 0
    for i in range(k - 1):
        v = v * a + x[i]
    for i in range(k - 1, n):
        c = x[i]
        counts[v * a + c] += 1
        row_sum[v] += 1
        v = (v * a + c) % m
    state, spos = _sm64_randrange(state, n - k + 1)
    for i in range(k):
        y[i] = x[spos + i]
    prev = 0
    for i in range(1, k):
        prev = prev * a + y[i]
    for i in range(k, n):
        rs = row_sum[prev]
        if rs > 0:
            state, r = _sm64_randrange(state, rs)
            acc = 0
            row = prev * a
            chosen = a - 1
            for c in range(a):
                acc += counts[row + c]
                if r < acc:
                    chosen = c
                    break
        else:
            state, rpos = _sm64_randrange(state, n)
            chosen = x[rpos]
        y[i] = chosen
        prev = (prev * a + chosen) % m
    return state


@numba.njit(nogil=True, cache=True)
def _markov_compact(raw, lo, n, k, out_buf, state):
    """Order-(k-1) Markov chain fitted to ``raw[lo:lo+n]`` in ``O(n)`` memory."""
    km1 = k - 1
    num_pos = n - k + 2
    n_edges = n - k + 1
    cap = 8
    while cap < num_pos * 2:
        cap *= 2
    mask = np.uint64(cap - 1)
    mask_i = np.int64(mask)
    vid = np.empty(num_pos, dtype=np.int64)
    rep = np.empty(num_pos, dtype=np.int64)
    ht = np.empty(cap, dtype=np.int64)
    deg = np.empty(num_pos, dtype=np.int64)
    start = np.empty(num_pos + 1, dtype=np.int64)
    edge_c = np.empty(n_edges, dtype=np.uint8)
    edge_to = np.empty(n_edges, dtype=np.int64)
    _, base, base_pow = _build_compact_graph(raw, lo, n, k, vid, rep, ht, deg, start, edge_c, edge_to)
    state, spos = _sm64_randrange(state, n_edges)
    for i in range(k):
        out_buf[lo + i] = raw[lo + spos + i]
    h = np.uint64(0)
    for i in range(1, k):
        h = h * base + (np.uint64(out_buf[lo + i]) + np.uint64(1))
    for i in range(k, n):
        p_start = lo + i - km1
        slot = np.int64(_mix64(h) & mask)
        v = -1
        while True:
            cand = ht[slot]
            if cand == -1:
                break
            if _eq_kmer(raw, lo + rep[cand], out_buf, p_start, km1):
                v = cand
                break
            slot = (slot + 1) & mask_i
        if v != -1 and deg[v] > 0:
            state, off = _sm64_randrange(state, deg[v])
            c = edge_c[start[v] + off]
        else:
            state, rpos = _sm64_randrange(state, n)
            c = raw[lo + rpos]
        out_buf[lo + i] = c
        out_b = np.uint64(out_buf[p_start]) + np.uint64(1)
        in_b = np.uint64(c) + np.uint64(1)
        h = (h - out_b * base_pow) * base + in_b
    return state


@numba.njit(nogil=True, cache=True)
def _shuffle_batch(buf, out_buf, offsets, k, mode, seed):
    """mode: 0=perm(k=1), 1=markov_iid(k=1), 2=linear(k>=2), 3=euler(k>=2), 4=markov(k>=2)."""
    state = seed
    nseq = offsets.shape[0] - 1
    if mode == 0:
        for s in range(nseq):
            lo = offsets[s]
            hi = offsets[s + 1]
            n = hi - lo
            for i in range(n):
                out_buf[lo + i] = buf[lo + i]
            for i in range(n - 1, 0, -1):
                state, j = _sm64_randrange(state, i + 1)
                tmp = out_buf[lo + i]
                out_buf[lo + i] = out_buf[lo + j]
                out_buf[lo + j] = tmp
        return
    if mode == 1:
        for s in range(nseq):
            lo = offsets[s]
            hi = offsets[s + 1]
            n = hi - lo
            for i in range(n):
                state, j = _sm64_randrange(state, n)
                out_buf[lo + i] = buf[lo + j]
        return
    if mode == 2:
        for s in range(nseq):
            lo = offsets[s]
            hi = offsets[s + 1]
            n = hi - lo
            nblocks = n // k
            rem_start = nblocks * k
            for b in range(nblocks):
                base_idx = lo + b * k
                for t in range(k):
                    out_buf[base_idx + t] = buf[base_idx + t]
            for b in range(nblocks - 1, 0, -1):
                state, j = _sm64_randrange(state, b + 1)
                if j != b:
                    pb = lo + b * k
                    pj = lo + j * k
                    for t in range(k):
                        tmp = out_buf[pb + t]
                        out_buf[pb + t] = out_buf[pj + t]
                        out_buf[pj + t] = tmp
            for i in range(rem_start, n):
                out_buf[lo + i] = buf[lo + i]
        return
    max_len = 0
    for s in range(nseq):
        ln = offsets[s + 1] - offsets[s]
        if ln > max_len:
            max_len = ln
    lut = np.full(256, -1, dtype=np.int64)
    used_bytes = np.empty(256, dtype=np.uint8)
    x_buf = np.empty(max_len, dtype=np.int64)
    y_buf = np.empty(max_len, dtype=np.int64)
    edges = np.empty(1024, dtype=np.int64)
    deg = np.empty(256, dtype=np.int64)
    in_tree = np.empty(256, dtype=np.bool_)
    nxt_c = np.empty(256, dtype=np.int64)
    start = np.empty(257, dtype=np.int64)
    used = np.empty(256, dtype=np.int64)
    lists = np.empty(max_len, dtype=np.int64)
    for s in range(nseq):
        lo = offsets[s]
        hi = offsets[s + 1]
        n = hi - lo
        if n <= k:
            for i in range(n):
                out_buf[lo + i] = buf[lo + i]
            continue
        a = 0
        for i in range(n):
            b = np.int64(buf[lo + i])
            if lut[b] == -1:
                lut[b] = a
                used_bytes[a] = buf[lo + i]
                a += 1
        if a == 1:
            lut[np.int64(used_bytes[0])] = -1
            for i in range(n):
                out_buf[lo + i] = buf[lo + i]
            continue
        use_dense = True
        m = 1
        for _ in range(k - 1):
            if m > 256 // a:
                use_dense = False
                break
            m *= a
        if use_dense and m * a > 1024:
            use_dense = False
        if use_dense:
            for i in range(n):
                x_buf[i] = lut[np.int64(buf[lo + i])]
            for j in range(a):
                lut[np.int64(used_bytes[j])] = -1
            if mode == 3:
                state = _euler_dense(x_buf, n, a, k, m, y_buf, state, edges, deg, in_tree, nxt_c, start, used, lists)
            else:
                state = _markov_dense(x_buf, n, a, k, m, y_buf, state, edges, deg)
            for i in range(n):
                out_buf[lo + i] = used_bytes[y_buf[i]]
        else:
            for j in range(a):
                lut[np.int64(used_bytes[j])] = -1
            if mode == 3:
                state = _euler_compact(buf, lo, n, k, out_buf, state)
            else:
                state = _markov_compact(buf, lo, n, k, out_buf, state)


def shuffle_sequences(
    seqs: Any,
    k: int = 1,
    method: Literal["euler", "markov", "linear"] = "euler",
    rng: RngLike = None,
    *,
    n: int | None = None,
) -> Any:
    """Shuffle sequences while keeping their k-let composition.

    universalmotif's ``shuffle_sequences``. Each sequence is shuffled on its
    own, over the characters it contains (``N`` and lowercase are ordinary
    letters here).

    Parameters
    ----------
    k
        k-let size to preserve. ``k=1`` is a plain permutation (or i.i.d.
        resampling for ``method="markov"``); ``k=2`` keeps dinucleotide
        counts (CpG content), the usual choice for background sequences.
    method
        ``"euler"``: exact k-let counts, uniformly sampled among all such
        sequences (Altschul-Erickson / uShuffle algorithm); keeps the first
        k-1 letters. ``"markov"``: a new sequence from the order-(k-1)
        Markov chain of the original, so k-let counts are only preserved
        on average. ``"linear"``: cut into consecutive k-mers and shuffle
        those (fast, but only keeps the counts of those k-mers).
    rng
        Seed or ``numpy.random.Generator``.
    n
        Optional number of independent shuffled replicates to return (as a
        ``list`` of containers, reusing the encoded input buffer once across
        all replicates). When ``None`` (default), a single container matching
        ``seqs`` is returned.
    """
    if method not in ("euler", "markov", "linear"):
        raise ValueError("method must be 'euler', 'markov' or 'linear'")
    k_int = _as_int(k, "k", 1)
    n_rep = None if n is None else _as_int(n, "n", 1)
    lst, _, pack = _unpack(seqs)
    if not lst:
        return pack([]) if n_rep is None else [pack([]) for _ in range(n_rep)]
    if min(len(s) for s in lst) < k_int:
        raise ValueError("k must not exceed the length of the shortest sequence")
    gen = as_rng(rng)
    lengths = np.fromiter((len(s) for s in lst), dtype=np.int64, count=len(lst))
    offsets = np.zeros(len(lst) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    buf = np.frombuffer("".join(lst).encode("latin-1", errors="replace"), dtype=np.uint8)
    out_buf = np.empty(buf.shape[0], dtype=np.uint8)
    if k_int == 1:
        mode = 1 if method == "markov" else 0
    elif method == "linear":
        mode = 2
    elif method == "euler":
        mode = 3
    else:
        mode = 4
    if n_rep is None:
        _shuffle_batch(buf, out_buf, offsets, k_int, mode, _next_seed(gen))
        raw_out = out_buf.tobytes()
        return pack([raw_out[offsets[i] : offsets[i + 1]].decode("latin-1") for i in range(len(lst))])
    reps = []
    for _ in range(n_rep):
        _shuffle_batch(buf, out_buf, offsets, k_int, mode, _next_seed(gen))
        raw_out = out_buf.tobytes()
        reps.append(pack([raw_out[offsets[i] : offsets[i + 1]].decode("latin-1") for i in range(len(lst))]))
    return reps


# ---------------------------------------------------------------------- random sequences
@numba.njit(nogil=True, cache=True)
def _create_seqs_k1(n, length, p_cum, out, seed):
    state = seed
    c0 = p_cum[0]
    c1 = p_cum[1]
    c2 = p_cum[2]
    for i in range(n):
        for j in range(length):
            state, u = _sm64_float(state)
            if u < c0:
                out[i, j] = np.uint8(65)
            elif u < c1:
                out[i, j] = np.uint8(67)
            elif u < c2:
                out[i, j] = np.uint8(71)
            else:
                out[i, j] = np.uint8(84)


@numba.njit(nogil=True, cache=True)
def _create_seqs_markov(n, length, k, m, p_cum, trans_cum, out, seed):
    state = seed
    mask = m - 1
    limit = k if k < length else length
    n_p = p_cum.shape[0]
    for i in range(n):
        state, u = _sm64_float(state)
        lo = 0
        hi = n_p - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if u >= p_cum[mid]:
                lo = mid + 1
            else:
                hi = mid
        first = lo
        div = m
        for j in range(limit):
            c = (first // div) & 3
            if c == 0:
                out[i, j] = np.uint8(65)
            elif c == 1:
                out[i, j] = np.uint8(67)
            elif c == 2:
                out[i, j] = np.uint8(71)
            else:
                out[i, j] = np.uint8(84)
            div >>= 2
        prev = first & mask
        for j in range(k, length):
            state, u = _sm64_float(state)
            if u < trans_cum[prev, 0]:
                c = 0
                out[i, j] = np.uint8(65)
            elif u < trans_cum[prev, 1]:
                c = 1
                out[i, j] = np.uint8(67)
            elif u < trans_cum[prev, 2]:
                c = 2
                out[i, j] = np.uint8(71)
            else:
                c = 3
                out[i, j] = np.uint8(84)
            prev = ((prev << 2) | c) & mask


def create_sequences(
    n: int = 100,
    length: int = 100,
    freqs: Any = None,
    rng: RngLike = None,
) -> list[str]:
    """Random DNA sequences from a background model.

    universalmotif's ``create_sequences``. With k-let frequencies the
    sequences come from the order-(k-1) Markov chain they define: the first
    k letters are drawn from the k-let frequencies, then each next letter
    from ``P(next | previous k-1)``.

    Parameters
    ----------
    freqs
        ``None`` (uniform), 4 base frequencies, a mapping ``k-let ->
        frequency`` covering all ``4**k`` k-lets, or a
        [`get_bkg`][moodspy.get_bkg] table (its largest k is used).
    """
    n_int = _as_int(n, "n", 0)
    length_int = _as_int(length, "length", 0)
    gen = as_rng(rng)
    if freqs is None:
        p = np.full(4, 0.25, dtype=np.float64)
        k = 1
    else:
        if isinstance(freqs, pd.DataFrame):
            if freqs.empty or "klet" not in freqs.columns or "probability" not in freqs.columns:
                raise ValueError("freqs DataFrame must be non-empty with 'klet' and 'probability' columns")
            lens = freqs["klet"].astype(str).str.len()
            kmax = int(lens.max())
            if kmax < 1:
                raise ValueError("k must be at least 1")
            sub = freqs[lens == kmax]
            if sub["klet"].astype(str).str.upper().duplicated().any():
                raise ValueError("pass merge=True output from get_bkg")
            freqs = dict(zip(sub["klet"], sub["probability"]))
        if isinstance(freqs, (Mapping, pd.Series)):
            raw_d = dict(freqs)
            if not raw_d:
                raise ValueError("freqs must not be empty")
            d = {str(key).upper(): float(v) for key, v in raw_d.items()}
            k = len(next(iter(d)))
            if k < 1:
                raise ValueError("k must be at least 1")
            if k > 12:
                raise ValueError(f"k={k} is too large (supports k <= 12)")
            expected = 4**k
            present = sum(1 for key in d if len(key) == k and all(ch in "ACGT" for ch in key))
            missing = expected - present
            if missing:
                raise ValueError(f"freqs is missing {missing} of the {expected} {k}-lets")
            p = np.array([d[x] for x in _klets(k)], dtype=np.float64)
        else:
            p = np.asarray(freqs, dtype=np.float64).ravel()
            if p.size == 0:
                raise ValueError("freqs must not be empty")
            k = round(np.log(len(p)) / np.log(4))
            if k < 1 or 4**k != len(p):
                raise ValueError("freqs must have 4**k entries in ACGT order (k >= 1)")
    if not np.isfinite(p).all():
        raise ValueError("freqs must be finite (no NaN or inf)")
    if (p < 0).any() or p.sum() <= 0:
        raise ValueError("freqs must be non-negative and not all zero")
    if n_int == 0:
        return []
    if length_int == 0:
        return [""] * n_int
    p = p / p.sum()
    p_cum = np.cumsum(p)
    p_cum[-1] = 1.0
    out = np.empty((n_int, length_int), dtype=np.uint8)
    seed = _next_seed(gen)
    if k == 1:
        _create_seqs_k1(n_int, length_int, p_cum, out, seed)
    else:
        m = 4 ** (k - 1)
        trans = p.reshape(m, 4)
        rowsum = trans.sum(axis=1, keepdims=True)
        trans = np.where(rowsum > 0, trans / np.where(rowsum > 0, rowsum, 1.0), 0.25)
        trans_cum = np.cumsum(trans, axis=1)
        trans_cum[:, 3] = 1.0
        _create_seqs_markov(n_int, length_int, k, m, p_cum, trans_cum, out, seed)
    raw = out.tobytes()
    return [raw[i * length_int : (i + 1) * length_int].decode("ascii") for i in range(n_int)]


# ---------------------------------------------------------------------- masking
def mask_seqs(seqs: Any, pattern: str, rc: bool = False, letter: str = "N") -> Any:
    """Replace every occurrence of ``pattern`` (overlapping, case-insensitive) with ``letter``.

    universalmotif's ``mask_seqs``, which masks with ``"-"`` by default; here
    the default is ``"N"`` so the output stays a valid DNA FASTA. Masked
    bases never match a motif. With ``rc=True`` the reverse complement of
    the pattern is masked too.
    """
    if len(letter) != 1:
        raise ValueError("letter must be a single character")
    if not pattern:
        raise ValueError("empty pattern")
    lst, _, pack = _unpack(seqs)
    pats = {pattern.upper()}
    if rc:
        pats.add(revcomp(pattern.upper()))
    out = []
    for s in lst:
        up = s.upper()
        hit = np.zeros(len(s) + 1, dtype=np.int64)
        for pat in pats:
            i = up.find(pat)
            while i >= 0:
                hit[i] += 1
                hit[i + len(pat)] -= 1
                i = up.find(pat, i + 1)
        masked = np.cumsum(hit[:-1]) > 0
        out.append(_apply_mask(s, masked, letter))
    return pack(out)


def _apply_mask(s: str, masked: np.ndarray, letter: str) -> str:
    if not masked.any():
        return s
    arr = np.frombuffer(s.encode("latin-1", errors="replace"), dtype=np.uint8).copy()
    arr[masked] = ord(letter)
    return arr.tobytes().decode("latin-1")


def _resolve_one_seq(seq: Any, pos: dict[str, int], n_seqs: int) -> int:
    if seq is None or (isinstance(seq, (float, np.floating)) and np.isnan(seq)):
        raise ValueError("ranges['seq'] contains missing (None/NaN) values")
    if isinstance(seq, str):
        idx = pos.get(seq)
        if idx is None:
            raise KeyError(f"unknown sequence {seq!r}")
        return idx
    if isinstance(seq, (bool, np.bool_)):
        raise ValueError(f"invalid sequence index {seq!r}")
    if isinstance(seq, (int, np.integer)):
        i = int(seq)
        s_idx = pos.get(str(i))
        if s_idx is not None:
            return s_idx
        if 0 <= i < n_seqs:
            return i
        raise IndexError(f"sequence index {i} out of range for {n_seqs} sequences")
    if isinstance(seq, (float, np.floating)):
        raise ValueError(f"sequence index must be a name or integer, got float {seq!r}")
    skey = str(seq)
    idx = pos.get(skey)
    if idx is None:
        raise KeyError(f"unknown sequence {seq!r}")
    return idx


def _resolve_range_seqs(seq_col: Any, pos: dict[str, int], n_seqs: int) -> list[int]:
    if isinstance(seq_col.dtype, pd.CategoricalDtype):
        cat_vals = seq_col.cat.categories
        cats = [-1] * len(cat_vals)
        codes = seq_col.cat.codes.to_numpy()
        out = []
        for code in codes:
            if code < 0:
                raise KeyError("unknown sequence (missing value)")
            idx = cats[code]
            if idx == -1:
                idx = _resolve_one_seq(cat_vals[code], pos, n_seqs)
                cats[code] = idx
            out.append(idx)
        return out
    return [_resolve_one_seq(seq, pos, n_seqs) for seq in seq_col]


def mask_ranges(seqs: Any, ranges: pd.DataFrame, letter: str = "N") -> Any:
    """Mask the ``[start, end)`` ranges in ``ranges`` with ``letter``.

    ``ranges`` needs ``seq``, ``start`` and ``end`` columns with 0-based,
    half-open coordinates *within* each sequence, e.g. the output of
    [`Scanner.scan`][moodspy.Scanner.scan] or of
    ``match_motifs(..., out="positions")`` on plain sequences. ``seq`` holds
    sequence names (dict/Series input) or positions in the list. Use it to
    blank out hits of known motifs before rescanning or before motif
    discovery.
    """
    if len(letter) != 1:
        raise ValueError("letter must be a single character")
    missing = {"seq", "start", "end"} - set(ranges.columns)
    if missing:
        raise ValueError(f"ranges is missing columns {sorted(missing)}")
    lst, names, pack = _unpack(seqs)
    n_seqs = len(lst)
    pos = {n: i for i, n in enumerate(names)}
    indices = _resolve_range_seqs(ranges["seq"], pos, n_seqs)
    masks: list[np.ndarray | None] = [None] * n_seqs
    for i, start, end in zip(indices, ranges["start"], ranges["end"]):
        s_len = len(lst[i])
        st = max(int(start), 0)
        en = min(int(end), s_len)
        if en > st:
            m = masks[i]
            if m is None:
                m = np.zeros(s_len + 1, dtype=np.int64)
                masks[i] = m
            m[st] += 1
            m[en] -= 1
    return pack([s if m is None else _apply_mask(s, np.cumsum(m[:-1]) > 0, letter) for s, m in zip(lst, masks)])


# ---------------------------------------------------------------------- implanting
def implant_motifs(
    motifs: Any,
    seqs: Any,
    *,
    n_per_seq: int = 1,
    rate: float | None = None,
    positions: list | None = None,
    strand: Literal["both", "+"] = "both",
    centre_bias: int = 1,
    min_spacing: int = 0,
    max_retries: int = 100,
    rng: RngLike = None,
) -> tuple[Any, pd.DataFrame]:
    """Overwrite parts of sequences with sites sampled from motifs, recording where.

    universalmotif's ``implant_motifs``: ground-truth positives for
    benchmarking scans, enrichment or motif discovery. For each implant a
    motif is picked uniformly, a strand is chosen, a site is sampled column
    by column from the motif's probabilities and written over the sequence.

    Parameters
    ----------
    n_per_seq
        Implants per sequence (the default mode).
    rate
        Instead: implants per base; the count per sequence is
        ``Poisson(rate * length)``.
    positions
        Instead: a list with one list of 0-based start positions per
        sequence. Out-of-bounds positions are dropped with a warning.
    strand
        ``"both"`` (random strand) or ``"+"``.
    centre_bias
        1 for uniform positions; ``n > 1`` averages ``n`` uniforms
        (Irwin-Hall), concentrating implants near the centre, like ChIP or
        ATAC summits.
    min_spacing
        Minimum number of bases between implants in one sequence.
    max_retries
        Placement attempts per implant before giving up (with a warning).

    Returns
    -------
    (sequences, implants)
        The modified sequences (same container as ``seqs``) and a DataFrame
        with ``seq``, ``motif``, ``start``, ``end`` (0-based, half-open),
        ``strand`` and the implanted ``site`` (as it reads on the forward
        strand).
    """
    if strand not in ("both", "+"):
        raise ValueError("strand must be 'both' or '+'")
    n_per_seq_int = _as_int(n_per_seq, "n_per_seq", 0)
    centre_bias_int = _as_int(centre_bias, "centre_bias", 1)
    min_spacing_int = _as_int(min_spacing, "min_spacing", 0)
    max_retries_int = _as_int(max_retries, "max_retries", 1)
    mots = as_motif_list(motifs)
    labels = motif_labels(mots)
    widths = [m.length for m in mots]
    widths_arr = np.asarray(widths, dtype=np.int64)
    gen = as_rng(rng)
    lst, names, pack = _unpack(seqs)
    if positions is not None and len(positions) != len(lst):
        raise ValueError("positions must have one entry per sequence")
    cum_cols = []
    for m in mots:
        cum = np.cumsum(ppm(m), axis=0)
        cum[-1] = 1.0
        cum_cols.append(tuple(zip(cum[0].tolist(), cum[1].tolist(), cum[2].tolist())))
    if positions is not None:
        counts = [len(positions[i]) for i in range(len(lst))]
    elif rate is not None:
        counts = [int(gen.poisson(rate * len(s))) for s in lst]
    else:
        counts = [n_per_seq_int] * len(lst)
    n_total = sum(counts)
    n_mots = len(mots)
    if n_total > 0:
        mi_all = np.zeros(n_total, dtype=np.int64) if n_mots == 1 else gen.integers(n_mots, size=n_total)
        mi_list = mi_all.tolist()
        st_list = None if strand == "+" else gen.integers(2, size=n_total).tolist()
        u_first = gen.random(n_total).tolist() if positions is None and centre_bias_int == 1 else None
        site_u = gen.random(int(widths_arr[mi_all].sum())).tolist()
    else:
        mi_list = []
        st_list = None
        u_first = None
        site_u = []
    out, rows = [], []
    short = False
    too_long = False
    imp_idx = 0
    u_pos = 0
    for i, s in enumerate(lst):
        L = len(s)
        n_i = counts[i]
        if n_i == 0:
            out.append(s)
            continue
        buf = bytearray(s.encode("latin-1", errors="replace"))
        placed: list[tuple[int, int]] = []
        for j in range(n_i):
            mi = mi_list[imp_idx]
            st = "+" if st_list is None or st_list[imp_idx] == 0 else "-"
            u0 = u_first[imp_idx] if u_first is not None else 0.0
            imp_idx += 1
            w = widths[mi]
            us_start = u_pos
            u_pos += w
            if w > L:
                too_long = True
                if positions is not None:
                    warnings.warn(
                        f"motif {labels[mi]} (length {w}) is longer than sequence {names[i]} (length {L}); skipping",
                        stacklevel=2,
                    )
                continue
            if positions is not None:
                start = int(positions[i][j])
                if start < 0 or start + w > L:
                    warnings.warn(f"dropping out-of-bounds position {start} in sequence {names[i]}",
                                  stacklevel=2)
                    continue
            else:
                span = L - w + 1
                max_start = L - w
                for attempt in range(max_retries_int):
                    if u_first is not None and attempt == 0:
                        u = u0
                    elif centre_bias_int == 1:
                        u = gen.random()
                    else:
                        u = float(gen.random(centre_bias_int).mean())
                    start = min(int(u * span), max_start)
                    if not any(
                        start <= e + min_spacing_int - 1 and start + w + min_spacing_int - 1 >= b
                        for b, e in placed
                    ):
                        break
                else:
                    short = True
                    continue
            cols = cum_cols[mi]
            site_b = bytearray(w)
            for p_idx in range(w):
                u = site_u[us_start + p_idx]
                c0, c1, c2 = cols[p_idx]
                site_b[p_idx] = 65 if u < c0 else 67 if u < c1 else 71 if u < c2 else 84
            if st == "-":
                site_b = site_b.translate(_COMP_BYTES)[::-1]
            buf[start : start + w] = site_b
            placed.append((start, start + w))
            rows.append((names[i], labels[mi], start, start + w, st, site_b.decode("ascii")))
        out.append(buf.decode("latin-1"))
    if too_long and positions is None:
        warnings.warn(
            "some implants were skipped because the motif was longer than the sequence",
            stacklevel=2,
        )
    if short:
        warnings.warn("some implants could not be placed within max_retries attempts", stacklevel=2)
    table = pd.DataFrame(rows, columns=["seq", "motif", "start", "end", "strand", "site"])
    return pack(out), table
