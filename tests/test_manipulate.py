import warnings

import numpy as np
import pytest

import moodspy as mp
from moodspy.manipulate import ppm


def test_ppm_conventions():
    counts = mp.Motif.from_counts([[3, 0], [1, 4], [0, 0], [0, 0]])
    np.testing.assert_allclose(ppm(counts)[:, 0], [3.25 / 5, 1.25 / 5, 0.25 / 5, 0.25 / 5])
    np.testing.assert_allclose(ppm(counts, 0.8), counts.probabilities(0.8))
    probs = mp.Motif.from_probabilities([[0.5, 0], [0.5, 1], [0, 0], [0, 0]], nsites=4)
    np.testing.assert_array_equal(ppm(probs), probs.matrix)  # no pseudocount for probabilities


def test_ic_and_icm():
    m = mp.create_motif("ANR")
    ic = mp.motif_ic(m)
    assert ic[0] > 1.9 and abs(ic[1]) < 1e-12 and 0.9 < ic[2] < 1.0
    np.testing.assert_allclose(mp.icm(m).sum(axis=0), ic)
    # relative entropy against the true background of a column is zero
    col = mp.Motif.from_probabilities(np.array([[0.4], [0.1], [0.1], [0.4]]))
    assert mp.motif_ic(col, background=[0.4, 0.1, 0.1, 0.4], relative_entropy=True)[0] == pytest.approx(0)


def test_iupac_consensus_and_create_motif_round_trip():
    for word in ("TGASTCA", "GGGRNTTYCC", "ACGTMKWSHBVD"):
        assert mp.iupac_consensus(mp.create_motif(word)) == word
    sites = mp.create_motif(["ACGT", "ACGA", "TCGA"])
    assert sites.kind == "counts" and sites.matrix.sum(axis=0).tolist() == [3, 3, 3, 3]
    with pytest.raises(ValueError):
        mp.create_motif(["ACG", "AC"])
    with pytest.raises(ValueError):
        mp.create_motif("ACGX")
    rnd = mp.create_motif(12, rng=1)
    assert rnd.length == 12 and rnd.kind == "probability"
    np.testing.assert_allclose(rnd.matrix.sum(axis=0), 1)


def test_trim_motifs():
    m = mp.create_motif("NNACGTNN", name="x")
    assert mp.trim_motifs(m)[0].length == 4
    assert mp.trim_motifs(m, trim_from="left")[0].length == 6
    assert mp.trim_motifs(m, trim_from="right")[0].length == 6
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = mp.trim_motifs([m, mp.create_motif("NNN", name="empty")])
    assert len(out) == 1 and "empty" in str(w[0].message)
    with pytest.raises(ValueError):
        mp.trim_motifs(mp.create_motif("NN"))


def test_shuffle_motifs_keeps_columns():
    ms = mp.example_motifs()
    for k in (1, 2, 3):
        sh = mp.shuffle_motifs(ms, k=k, rng=0)
        assert [m.length for m in sh] == [m.length for m in ms]
        before = np.sort(np.concatenate([ppm(m) for m in ms], axis=1), axis=1)
        after = np.sort(np.concatenate([ppm(m) for m in sh], axis=1), axis=1)
        np.testing.assert_allclose(before, after)


def test_sample_sites_follow_the_motif():
    m = mp.create_motif("ACGTN")
    sites = mp.sample_sites(m, 4000, rng=3)
    assert all(len(s) == 5 for s in sites)
    first = np.mean([s[0] == "A" for s in sites])
    assert first > 0.98
    last = np.array([[s[4] == b for b in "ACGT"] for s in sites]).mean(axis=0)
    np.testing.assert_allclose(last, 0.25, atol=0.03)
    back = mp.create_motif(sites)
    np.testing.assert_allclose(ppm(back, 0), ppm(m), atol=0.03)


def test_round_motif_and_score_match():
    m = mp.Motif.from_probabilities([[0.96, 0.5], [0.02, 0.5], [0.01, 0], [0.01, 0]])
    np.testing.assert_allclose(mp.round_motif(m).matrix, [[1, 0.5], [0, 0.5], [0, 0], [0, 0]])
    klf = mp.example_motifs()[0]
    site = "GCCCCGCCCC"
    hits = mp.match_motifs(klf, site, bg="even", out="positions", p_cutoff=1e-2)
    best = hits[hits["strand"] == "+"]["score"].max()
    assert mp.score_match(klf, site)[0] == pytest.approx(best)
    assert mp.score_match(klf, "GCCCCNCCCC")[0] == -np.inf


def test_motif_table():
    t = mp.motif_table(mp.example_motifs())
    assert list(t.index) == ["MA0599.1_KLF5", "MA0107.1_RELA", "MA0137.3_STAT1"]
    assert {"ic", "mean_ic", "consensus", "nsites"} <= set(t.columns)
    assert t.loc["MA0107.1_RELA", "consensus"] == "GGGRATTTCC"


def test_ppm_rejects_negative_pseudocount():
    m = mp.Motif.from_counts([[3, 0], [1, 4], [0, 0], [0, 0]])
    with pytest.raises(ValueError, match="pseudocount"):
        ppm(m, pseudocount=-0.5)


def test_ic_clamped_for_colsum_above_one():
    m = mp.Motif.from_probabilities(np.full((4, 3), 0.2502))
    assert (mp.icm(m) >= 0.0).all()
    assert (mp.motif_ic(m) >= 0.0).all()


def test_create_motif_rejects_bool():
    with pytest.raises(TypeError):
        mp.create_motif(True)
    with pytest.raises(TypeError):
        mp.create_motif(False)


def test_round_motif_zero_columns():
    flat = mp.Motif.from_probabilities([[0.25, 0.0], [0.25, 0.0], [0.25, 0.0], [0.25, 0.0]])
    rounded = mp.round_motif(flat, pct_tolerance=0.3)
    assert np.isfinite(rounded.matrix).all()
    np.testing.assert_allclose(rounded.matrix, np.full((4, 2), 0.25))


def test_sample_sites_never_draws_zero_prob_base(monkeypatch):
    class _FixedRng:
        def __init__(self, val):
            self._val = val

        def random(self, size):
            return np.full(size, self._val, dtype=np.float64)

    m = mp.Motif.from_probabilities([[0.0, 0.5], [0.0, 0.0], [0.0, 0.5], [1.0, 0.0]])
    monkeypatch.setattr(mp.manipulate, "as_rng", lambda r: r)
    assert mp.sample_sites(m, 5, rng=_FixedRng(0.0)) == ["TA"] * 5
    assert mp.sample_sites(m, 5, rng=_FixedRng(0.5)) == ["TG"] * 5


def test_score_match_vectorized_edge_cases():
    klf = mp.example_motifs()[0]
    sites = ["GCCCCGCCCC", "GCCCCNCCCC", "ACGTACGTAC"]
    got = mp.score_match(klf, sites)
    want = np.array([mp.score_match(klf, s)[0] for s in sites])
    np.testing.assert_array_equal(got, want)
    assert mp.score_match(klf, []).shape == (0,)
    with pytest.raises(ValueError, match="length"):
        mp.score_match(klf, ["GCCCCGCCCC", "ACG"])


def test_motif_to_ohe_consensus_and_ic_masking():
    m = mp.create_motif("ACNTG")
    ohe = mp.motif_to_ohe(m)
    assert ohe.shape == (4, 5)
    assert ohe.dtype == np.int8
    expected = np.array([
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 1, 0],
    ], dtype=np.int8)
    np.testing.assert_array_equal(ohe, expected)

    # min_ic=0 disables IC masking (uniform N column falls back to argmax 'A')
    unmasked = mp.motif_to_ohe(m, min_ic=0)
    assert unmasked.sum(axis=0).tolist() == [1, 1, 1, 1, 1]
    assert unmasked[:, 2].tolist() == [1, 0, 0, 0]

    # All columns below min_ic -> valid all-zero array (no error)
    all_n = mp.motif_to_ohe(mp.create_motif("NNN"))
    assert all_n.shape == (4, 3) and all_n.dtype == np.int8
    assert (all_n == 0).all()

    # Zero-sum probability column stays all-zero even at min_ic=0
    zero_col = mp.Motif.from_probabilities([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    got_zero = mp.motif_to_ohe(zero_col, min_ic=0)
    np.testing.assert_array_equal(got_zero, np.array([[0, 0], [0, 1], [0, 0], [0, 0]], dtype=np.int8))

    # Reverse complement agrees on unambiguous motifs
    rc_m = mp.create_motif("ACNTG").reverse_complement()
    np.testing.assert_array_equal(mp.motif_to_ohe(rc_m), ohe[::-1, ::-1])


def test_motif_to_ohe_sampled_and_parity_with_sample_sites():
    m = mp.create_motif("ANRGT")
    batch = mp.motif_to_ohe(m, n=4000, rng=7)
    assert batch.shape == (4000, 4, 5)
    assert batch.dtype == np.int8
    assert set(np.unique(batch)).issubset({0, 1})
    # Position 1 ('N', IC = 0) is masked across every draw; other columns sum to 1
    assert (batch[:, :, 1] == 0).all()
    assert (batch[:, :, [0, 2, 3, 4]].sum(axis=1) == 1).all()
    # Empirical frequencies at kept positions match PPM (including degenerate 'R' at pos 2)
    np.testing.assert_allclose(batch[:, :, [0, 2, 3, 4]].mean(axis=0), ppm(m)[:, [0, 2, 3, 4]], atol=0.03)

    # Exact RNG parity with sample_sites when unmasked
    sites = mp.sample_sites(m, 32, rng=11)
    ohe_full = mp.motif_to_ohe(m, min_ic=0, n=32, rng=11)
    decoded = ["".join("ACGT"[b] for b in row.argmax(axis=0)) for row in ohe_full]
    assert decoded == sites

    # Changing min_ic only masks columns and does not perturb kept columns' RNG stream
    ohe_strict = mp.motif_to_ohe(m, min_ic=1.2, n=32, rng=11)
    assert (ohe_strict[:, :, [1, 2]] == 0).all()
    np.testing.assert_array_equal(ohe_strict[:, :, [0, 3, 4]], ohe_full[:, :, [0, 3, 4]])

    # n=1 and n=0 edge cases
    one = mp.motif_to_ohe(m, n=1, rng=0)
    assert one.shape == (1, 4, 5) and one.dtype == np.int8
    empty = mp.motif_to_ohe(m, n=0, rng=0)
    assert empty.shape == (0, 4, 5) and empty.dtype == np.int8
    assert mp.sample_sites(m, n=0, rng=0) == []


def test_motif_to_ohe_options_inputs_and_validation():
    # dtype option
    m = mp.create_motif("ACGT")
    f32 = mp.motif_to_ohe(m, dtype=np.float32)
    assert f32.dtype == np.float32
    np.testing.assert_array_equal(f32, np.eye(4, dtype=np.float32))
    f32_batch = mp.motif_to_ohe(m, n=4, rng=0, dtype=np.float32)
    assert f32_batch.shape == (4, 4, 4) and f32_batch.dtype == np.float32

    # relative_entropy + background
    col = mp.Motif.from_probabilities(np.array([[0.4], [0.1], [0.1], [0.4]]))
    assert mp.motif_to_ohe(col, min_ic=0.15).sum() == 1
    assert mp.motif_to_ohe(col, min_ic=0.15, background=[0.4, 0.1, 0.1, 0.4], relative_entropy=True).sum() == 0

    # pseudocount changes IC for low-count motifs
    small = mp.Motif.from_counts([[2, 20], [0, 0], [0, 0], [0, 0]])
    # At pseudocount=0 both cols have IC=2.0; at pseudocount=10 col 0 has IC ~0.04 and col 1 has IC ~0.79
    assert mp.motif_to_ohe(small, min_ic=0.5, pseudocount=0).sum(axis=0).tolist() == [1, 1]
    assert mp.motif_to_ohe(small, min_ic=0.5, pseudocount=10).sum(axis=0).tolist() == [0, 1]

    # Accepts raw matrices (4, W) / (W, 4), log-odds Motif, DataFrame, dict
    import pandas as pd

    raw = np.eye(4)
    np.testing.assert_array_equal(mp.motif_to_ohe(raw), np.eye(4, dtype=np.int8))
    np.testing.assert_array_equal(
        mp.motif_to_ohe(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]])),
        np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 0]], dtype=np.int8),
    )
    lo = mp.Motif.from_log_odds(m.log_odds())
    np.testing.assert_array_equal(mp.motif_to_ohe(lo), np.eye(4, dtype=np.int8))
    df = pd.DataFrame({"A": [1, 0], "C": [0, 1], "G": [0, 0], "T": [0, 0]})
    np.testing.assert_array_equal(mp.motif_to_ohe(df), np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=np.int8))
    dct = {"A": [1, 0], "C": [0, 0], "G": [0, 1], "T": [0, 0]}
    np.testing.assert_array_equal(mp.motif_to_ohe(dct), np.array([[1, 0], [0, 0], [0, 1], [0, 0]], dtype=np.int8))

    # Validation errors
    for bad_ic in (-0.1, np.nan, np.inf, True, False, "0.15"):
        with pytest.raises(ValueError, match="min_ic"):
            mp.motif_to_ohe(m, min_ic=bad_ic)
    for bad_tol in (-0.01, 1.01, np.nan, np.inf, True, False, "0.05"):
        with pytest.raises(ValueError, match="round_tol"):
            mp.motif_to_ohe(m, round_tol=bad_tol)
        with pytest.raises(ValueError, match="round_tol"):
            mp.motif_to_ohe(m, n=4, round_tol=bad_tol)
    for bad_n in (-1, True, False, 1.5):
        with pytest.raises(ValueError, match="n must be"):
            mp.motif_to_ohe(m, n=bad_n)
        with pytest.raises(ValueError, match="n must be"):
            mp.sample_sites(m, n=bad_n)
    with pytest.raises(ValueError, match="background"):
        mp.motif_to_ohe(m, min_ic=0, background=[-1, 0, 0, 2])


def test_motif_to_ohe_round_tol():
    # Col 0 is flat noise (unrounded IC ~0.055 < 0.15), which rounding at 0.21
    # would inflate to [0.633, 0.367, 0, 0] (IC ~1.05). min_ic MUST run before rounding.
    m = mp.Motif.from_probabilities([
        [0.38, 0.92, 0.47],
        [0.22, 0.04, 0.03],
        [0.20, 0.02, 0.47],
        [0.20, 0.02, 0.03],
    ])
    assert mp.motif_ic(m)[0] < 0.15
    assert mp.motif_ic(mp.round_motif(m, 0.21))[0] > 0.5

    batch = mp.motif_to_ohe(m, min_ic=0.15, n=500, round_tol=0.21, rng=0)
    assert batch.shape == (500, 4, 3)
    assert (batch[:, :, 0] == 0).all()                  # unrounded IC < 0.15 stays masked
    assert (batch[:, 0, 1] == 1).all()                  # tail < 0.21 rounded away -> pure A
    assert (batch[:, [1, 3], 2] == 0).all()             # 3% C/T tails never sampled
    np.testing.assert_allclose(batch[:, [0, 2], 2].mean(axis=0), [0.5, 0.5], atol=0.06)

    # Count motif: round_tol drops zero-count pseudocount tails before sampling
    counts = mp.Motif.from_counts([[10, 5], [0, 5], [0, 0], [0, 0]])
    c_batch = mp.motif_to_ohe(counts, min_ic=0.15, n=200, round_tol=0.05, rng=1)
    assert (c_batch[:, 0, 0] == 1).all()
    assert (c_batch[:, [2, 3], 1] == 0).all()

    # Exact RNG match with round_motif when min_ic=0
    direct = mp.motif_to_ohe(m, min_ic=0, n=32, round_tol=0.05, rng=4)
    two_step = mp.motif_to_ohe(mp.round_motif(m, 0.05), min_ic=0, n=32, rng=4)
    np.testing.assert_array_equal(direct, two_step)


def test_motif_to_ohe_tangermeme_substitute():
    torch = pytest.importorskip("torch")
    ersatz = pytest.importorskip("tangermeme.ersatz")
    utils = pytest.importorskip("tangermeme.utils")

    bg = utils.random_one_hot((8, 4, 30), random_state=0)
    m = mp.create_motif("NNACGTNN")
    start = 10

    # Consensus substitution: masked flanks keep original background intact
    ohe = mp.motif_to_ohe(m, min_ic=0.15)
    sub = ersatz.substitute(bg, torch.from_numpy(ohe)[None], start=start)
    assert torch.equal(sub[:, :, start : start + 2], bg[:, :, start : start + 2])
    assert torch.equal(sub[:, :, start + 6 : start + 8], bg[:, :, start + 6 : start + 8])
    core = torch.from_numpy(ohe[:, 2:6])[None].expand(8, -1, -1)
    assert torch.equal(sub[:, :, start + 2 : start + 6], core)

    # 1-to-1 batched sampled substitution
    m_deg = mp.create_motif("NNRGTYNN")
    batch = mp.motif_to_ohe(m_deg, min_ic=0.15, n=8, rng=0)
    sub_b = ersatz.substitute(bg, torch.from_numpy(batch), start=start)
    assert torch.equal(sub_b[:, :, start : start + 2], bg[:, :, start : start + 2])
    assert torch.equal(sub_b[:, :, start + 6 : start + 8], bg[:, :, start + 6 : start + 8])
    assert torch.equal(sub_b[:, :, start + 2 : start + 6], torch.from_numpy(batch[:, :, 2:6]))
