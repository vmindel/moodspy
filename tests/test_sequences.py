from collections import Counter

import numpy as np
import pandas as pd
import pytest

import moodspy as mp
from moodspy.sequences import _codes, _count_klets


def _klet_counts(s, k):
    return Counter(s[i : i + k] for i in range(len(s) - k + 1))


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_euler_shuffle_preserves_klets_exactly(rng, k):
    seqs = ["".join(rng.choice(list("ACGTN"), p=[0.3, 0.2, 0.2, 0.28, 0.02], size=n)) for n in (k, 10, 57, 400)]
    out = mp.shuffle_sequences(seqs, k=k, method="euler", rng=1)
    for s, t in zip(seqs, out):
        assert _klet_counts(s, k) == _klet_counts(t, k)
        assert t[: k - 1] == s[: k - 1]
    # it does shuffle
    assert out[-1] != seqs[-1]


def test_shuffle_methods_and_containers(rng):
    s = "".join(rng.choice(list("ACGT"), size=300))
    for method in ("markov", "linear"):
        t = mp.shuffle_sequences(s, k=2, method=method, rng=0)
        assert isinstance(t, str) and len(t) == len(s)
    lin = mp.shuffle_sequences(s, k=3, method="linear", rng=0)
    assert sorted(lin[i : i + 3] for i in range(0, 300, 3)) == sorted(s[i : i + 3] for i in range(0, 300, 3))
    d = mp.shuffle_sequences({"a": s, "b": s[:50]}, k=2, rng=0)
    assert list(d) == ["a", "b"]
    ser = mp.shuffle_sequences(pd.Series([s], index=["x"]), rng=0)
    assert isinstance(ser, pd.Series) and ser.index[0] == "x"
    assert mp.shuffle_sequences(s, k=2, rng=5) == mp.shuffle_sequences(s, k=2, rng=5)
    with pytest.raises(ValueError):
        mp.shuffle_sequences("ACG", k=4)


def test_klet_counter_skips_invalid():
    assert _count_klets(_codes("ACNGT"), 2).sum() == 2
    assert _count_klets(_codes("acgt"), 1).tolist() == [1, 1, 1, 1]


def test_get_bkg_options(tmp_path):
    seqs = {"a": "AACGTT", "b": "GGGG"}
    per = mp.get_bkg(seqs, k=1, merge=False)
    assert list(per.columns) == ["seq", "klet", "count", "probability"]
    assert per.groupby("seq")["probability"].sum().tolist() == [1.0, 1.0]
    rc = mp.get_bkg("AAAC", k=1, rc=True)
    np.testing.assert_allclose(rc["probability"], [3 / 8, 1 / 8, 1 / 8, 3 / 8])  # AAAC + GTTT
    bfile = tmp_path / "bg.txt"
    mp.get_bkg(seqs, k=[1, 2], pseudocount=1, meme_file=bfile)
    text = bfile.read_text()
    assert text.startswith("#   order 0\nA") and "#   order 1" in text
    with pytest.raises(ValueError):
        mp.get_bkg(seqs, k=[2], meme_file=bfile)


def test_create_sequences_match_background():
    seqs = mp.create_sequences(50, 400, [0.1, 0.4, 0.4, 0.1], rng=0)
    assert len(seqs) == 50 and {len(s) for s in seqs} == {400}
    p = mp.get_bkg(seqs, k=1)["probability"].to_numpy()
    np.testing.assert_allclose(p, [0.1, 0.4, 0.4, 0.1], atol=0.01)
    # dinucleotide model with no CG: none generated
    di = {a + b: (0.0 if a + b == "CG" else 1.0) for a in "ACGT" for b in "ACGT"}
    out = mp.create_sequences(20, 200, di, rng=1)
    assert not any("CG" in s for s in out)
    bk = mp.get_bkg(out, k=[1, 2])
    more = mp.create_sequences(5, 100, bk, rng=2)
    assert not any("CG" in s for s in more)
    with pytest.raises(ValueError):
        mp.create_sequences(1, 10, {"AA": 1.0})


def test_mask_seqs_and_ranges():
    assert mp.mask_seqs("TTGACTCATT", "TGACTCA") == "TNNNNNNNTT"
    assert mp.mask_seqs("AAAA", "AA") == "NNNN"  # overlapping hits
    assert mp.mask_seqs("ACCGT", "ACG", rc=True, letter="-") == "AC---"
    seqs = ["ACGTACGT", "TTTT"]
    ranges = pd.DataFrame({"seq": [0, 0, 1], "start": [1, 2, 3], "end": [3, 5, 10]})
    assert mp.mask_ranges(seqs, ranges) == ["ANNNNCGT", "TTTN"]


def test_implant_motifs_ground_truth():
    motifs = mp.example_motifs()
    seqs = mp.create_sequences(30, 120, rng=4)
    out, truth = mp.implant_motifs(motifs, seqs, n_per_seq=2, min_spacing=5, rng=5)
    assert len(truth) == 60
    for row in truth.itertuples():
        s = out[int(row.seq[3:])]
        assert s[row.start : row.end] == row.site
    hits = mp.match_motifs(motifs, out, bg="even", out="positions", p_cutoff=1e-3)
    found = truth.merge(hits, left_on=["motif", "start", "end", "strand"],
                        right_on=["motif", "start", "end", "strand"], how="inner")
    assert len(found) > 40  # sampled sites mostly score above a loose threshold
    # explicit positions and the + strand only
    with pytest.warns(UserWarning, match="out-of-bounds"):
        _, truth2 = mp.implant_motifs(motifs[0], ["A" * 30], positions=[[3, 25]], strand="+", rng=0)
    assert truth2["start"].tolist() == [3] and set(truth2["strand"]) == {"+"}
    centred = mp.implant_motifs(motifs[0], ["A" * 1000] * 200, centre_bias=12, rng=1)[1]
    assert abs(centred["start"].mean() - 495) < 30 and centred["start"].std() < 120


def test_write_fasta_round_trip(tmp_path):
    p = tmp_path / "x.fa"
    mp.write_fasta({"a": "ACGT" * 30, "b": "GG"}, p)
    assert mp.read_fasta(p) == {"a": "ACGT" * 30, "b": "GG"}
    mp.write_fasta(["AC", "GT"], p)
    assert mp.read_fasta(p) == {"seq0": "AC", "seq1": "GT"}
    assert mp.revcomp("AACGTn") == "nACGTT"


def _all_euler_trails(s, k):
    from collections import defaultdict

    edges = defaultdict(Counter)
    for i in range(len(s) - k + 1):
        edges[s[i : i + k - 1]][s[i + k - 1]] += 1
    target_len = len(s)
    out = []

    def dfs(cur):
        if len(cur) == target_len:
            out.append(cur)
            return
        u = cur[-(k - 1) :]
        for c in sorted(edges[u]):
            if edges[u][c] > 0:
                edges[u][c] -= 1
                dfs(cur + c)
                edges[u][c] += 1

    dfs(s[: k - 1])
    return out


def test_fasta_names_preserved_and_missing_path_rejected(tmp_path):
    fa = tmp_path / "named.fa"
    out_fa = tmp_path / "copy.fa"
    expected = {"peak_alpha": "ACGTACGTACGT", "peak_beta": "TTCCGGTTAACC"}
    mp.write_fasta(expected, fa)

    for src in (fa, str(fa)):
        bkg = mp.get_bkg(src, k=1, merge=False)
        assert list(dict.fromkeys(bkg["seq"])) == ["peak_alpha", "peak_beta"]

        ranges = pd.DataFrame({"seq": ["peak_beta"], "start": [0], "end": [4]})
        masked = mp.mask_ranges(src, ranges)
        assert isinstance(masked, dict) and list(masked) == ["peak_alpha", "peak_beta"]
        assert masked["peak_beta"].startswith("NNNN")
        assert masked["peak_alpha"] == expected["peak_alpha"]

        motif = mp.example_motifs()[0]
        implanted, truth = mp.implant_motifs(motif, src, n_per_seq=1, rng=0)
        assert isinstance(implanted, dict) and list(implanted) == ["peak_alpha", "peak_beta"]
        assert set(truth["seq"]) == {"peak_alpha", "peak_beta"}
        for row in truth.itertuples():
            assert implanted[row.seq][row.start : row.end] == row.site

        mp.write_fasta(src, out_fa)
        assert mp.read_fasta(out_fa) == expected

    mp.write_fasta("ACGT", out_fa)
    assert mp.read_fasta(out_fa) == {"seq0": "ACGT"}

    missing = "missing.fa"
    with pytest.raises(FileNotFoundError):
        mp.get_bkg(missing, k=1)
    with pytest.raises(FileNotFoundError):
        mp.shuffle_sequences(missing, k=1)
    with pytest.raises(FileNotFoundError):
        mp.mask_seqs(missing, "AC")
    with pytest.raises(FileNotFoundError):
        mp.mask_ranges(missing, pd.DataFrame({"seq": ["a"], "start": [0], "end": [1]}))
    with pytest.raises(FileNotFoundError):
        mp.implant_motifs(mp.example_motifs()[0], missing)
    with pytest.raises(FileNotFoundError):
        mp.write_fasta(missing, out_fa)


@pytest.mark.parametrize(
    "seq,k,n_samples",
    [
        ("ABACBCABCA", 2, 6300),               # dense path, first == last (21 trails)
        ("AABABAB", 2, 3000),                  # dense path, first != last (3 trails)
        ("AAAAABAAAAACAAAAADAAAAA", 6, 3000),  # compact path, first == last (6 trails)
    ],
)
def test_euler_shuffle_uniformity_chisquare(seq, k, n_samples):
    from scipy.stats import chisquare

    trails = _all_euler_trails(seq, k)
    assert len(trails) >= 3
    shuffled = mp.shuffle_sequences([seq] * n_samples, k=k, method="euler", rng=42)
    counts = Counter(shuffled)
    assert set(counts) == set(trails)
    observed = [counts[t] for t in trails]
    _, pval = chisquare(observed)
    assert pval > 1e-4


def test_shuffle_edge_cases_and_thread_safety():
    # k=1, method="markov" resamples i.i.d. (not an exact permutation)
    base = "ACGT" * 20
    m_out = mp.shuffle_sequences([base] * 20, k=1, method="markov", rng=0)
    assert any(Counter(s) != Counter(base) for s in m_out)
    for method in ("euler", "linear"):
        p_out = mp.shuffle_sequences([base] * 10, k=1, method=method, rng=0)
        assert all(Counter(s) == Counter(base) for s in p_out)

    # Single-letter alphabet (a == 1)
    for k in (1, 2, 3):
        for method in ("euler", "markov", "linear"):
            assert mp.shuffle_sequences("AAAAA", k=k, method=method, rng=0) == "AAAAA"

    # first == last with DNA alphabet
    closed = "ACGTACGTA"
    sh = mp.shuffle_sequences(closed, k=2, method="euler", rng=7)
    assert _klet_counts(closed, 2) == _klet_counts(sh, 2)
    assert sh[0] == closed[0]

    # Large k on short sequence must not OOM (uses compact observed-vertex path)
    long_seq = "ACGT" * 8
    sh15 = mp.shuffle_sequences(long_seq, k=15, method="euler", rng=3)
    assert _klet_counts(long_seq, 15) == _klet_counts(sh15, 15)
    mk15 = mp.shuffle_sequences(long_seq, k=15, method="markov", rng=3)
    assert len(mk15) == len(long_seq)

    # Invalid k values
    for bad_k in (True, False, 1.5, 0, -1):
        with pytest.raises(ValueError):
            mp.shuffle_sequences("ACGT", k=bad_k)

    # Concurrent calls must be deterministic and independent
    from concurrent.futures import ThreadPoolExecutor

    seqs = ["".join(np.random.default_rng(i).choice(list("ACGT"), size=120)) for i in range(40)]
    expected = [mp.shuffle_sequences(seqs, k=2, method="euler", rng=seed) for seed in range(6)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        got = list(pool.map(lambda s: mp.shuffle_sequences(seqs, k=2, method="euler", rng=s), range(6)))
    assert got == expected


def test_get_bkg_validation_and_rc_parity():
    seqs = {"a": "AcGtNaAcCgGtT", "b": "ttggccaaR"}
    for merge in (True, False):
        got = mp.get_bkg(seqs, k=[1, 2, 3], rc=True, pseudocount=0.5, merge=merge)
        pooled = {k: v + "NNNN" + mp.revcomp(v) for k, v in seqs.items()}
        want = mp.get_bkg(pooled, k=[1, 2, 3], rc=False, pseudocount=0.5, merge=merge)
        assert list(got.columns) == list(want.columns)
        assert list(got["klet"]) == list(want["klet"])
        if not merge:
            assert list(got["seq"]) == list(want["seq"])
        np.testing.assert_allclose(got["count"], want["count"])
        np.testing.assert_allclose(got["probability"], want["probability"])

    for bad_pc in (-1, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            mp.get_bkg("ACGT", k=1, pseudocount=bad_pc)
    for bad_k in (True, False, [True], [1, False], 1.5, 13):
        with pytest.raises(ValueError):
            mp.get_bkg("ACGT", k=bad_k)


def test_create_sequences_validation_and_k2_distribution():
    assert mp.create_sequences(0, 10, rng=0) == []
    assert mp.create_sequences(4, 0, rng=0) == ["", "", "", ""]

    for bad_freqs in ([], {}, pd.DataFrame(), [1.0], {"": 1.0}, [np.nan, 0.25, 0.25, 0.25], [np.inf, 0.25, 0.25, 0.25]):
        with pytest.raises(ValueError):
            mp.create_sequences(2, 10, bad_freqs, rng=0)
    for bad_n, bad_len in ((-1, 10), (2, -5), (True, 10), (2, False)):
        with pytest.raises(ValueError):
            mp.create_sequences(bad_n, bad_len, rng=0)

    multi = mp.get_bkg({"a": "ACGTACGT", "b": "TTTTGGGG"}, k=[1, 2], merge=False)
    with pytest.raises(ValueError, match="merge=True"):
        mp.create_sequences(2, 10, multi, rng=0)

    # k=2 empirical dinucleotide frequencies match stationary input distribution
    p1 = np.array([0.4, 0.1, 0.2, 0.3])
    di = np.outer(p1, p1).ravel()
    sample = mp.create_sequences(2000, 200, di, rng=123)
    obs = mp.get_bkg(sample, k=2)["probability"].to_numpy()
    np.testing.assert_allclose(obs, di, atol=0.01)


def test_mask_ranges_validation_and_categorical():
    seqs = ["ACGTACGT", "TTTTTTTT"]
    with pytest.raises((IndexError, ValueError)):
        mp.mask_ranges(seqs, pd.DataFrame({"seq": [-1], "start": [0], "end": [2]}))
    with pytest.raises(IndexError):
        mp.mask_ranges(seqs, pd.DataFrame({"seq": [5], "start": [0], "end": [2]}))
    with pytest.raises(ValueError):
        mp.mask_ranges(seqs, pd.DataFrame({"seq": [0.5], "start": [0], "end": [2]}))
    with pytest.raises(ValueError):
        mp.mask_ranges(seqs, pd.DataFrame({"seq": [True], "start": [0], "end": [2]}))
    with pytest.raises(KeyError):
        mp.mask_ranges(seqs, pd.DataFrame({"seq": ["unknown"], "start": [0], "end": [2]}))
    with pytest.raises(KeyError):
        mp.mask_ranges(seqs, pd.DataFrame({"seq": ["0"], "start": [0], "end": [2]}))

    cat = pd.Categorical(["a"], categories=["a", "unused_missing"])
    masked = mp.mask_ranges({"a": "ACGTAC", "b": "TTTT"}, pd.DataFrame({"seq": cat, "start": [1], "end": [4]}))
    assert masked == {"a": "ANNNAC", "b": "TTTT"}


def test_implant_motifs_validation_and_short_seq_warning():
    motif = mp.example_motifs()[0]
    with pytest.raises(ValueError):
        mp.implant_motifs(motif, ["ACGT" * 10], n_per_seq=-1)
    with pytest.warns(UserWarning, match="longer than"):
        out, truth = mp.implant_motifs(motif, ["ACG"], n_per_seq=1, rng=0)
    assert out == ["ACG"] and truth.empty
    with pytest.warns(UserWarning, match="longer than"):
        out2, truth2 = mp.implant_motifs(motif, ["ACG"], positions=[[0]], rng=0)
    assert out2 == ["ACG"] and truth2.empty


def test_shuffle_sequences_replicates():
    seqs = ["AACGTTGCACGTATGC", "TGCAGTCAACGTTAGC"]
    reps = mp.shuffle_sequences(seqs, k=2, rng=0, n=4)
    assert len(reps) == 4
    assert all(isinstance(r, list) and len(r) == 2 for r in reps)
    assert len({r[0] for r in reps}) > 1
    ref_bkg = mp.get_bkg(seqs, k=2)["count"]
    for r in reps:
        np.testing.assert_array_equal(mp.get_bkg(r, k=2)["count"], ref_bkg)
    assert mp.shuffle_sequences([], k=2, n=3) == [[], [], []]
    with pytest.raises(ValueError):
        mp.shuffle_sequences(seqs, k=2, n=0)
