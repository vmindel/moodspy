
import numpy as np
import pytest

import moodspy as mp


@pytest.fixture
def motifs():
    return mp.example_motifs() + [mp.create_motif("GGGAATTTCC", name="kB"),
                                  mp.create_motif("TTCCCGGAA", name="STATlike")]


def test_compare_is_symmetric_and_rc_invariant(motifs):
    res = mp.compare_motifs(motifs)
    np.testing.assert_allclose(res, res.T)
    rc = mp.compare_motifs([m.reverse_complement() for m in motifs])
    np.testing.assert_allclose(res, rc, atol=1e-12)
    norc = mp.compare_motifs(motifs, try_rc=False)
    assert (norc.to_numpy() <= res.to_numpy() + 1e-12).all()


def test_compare_input_validation(motifs):
    with pytest.raises(ValueError):
        mp.compare_motifs(motifs, method="XYZ")
    with pytest.raises(ValueError):
        mp.compare_motifs(motifs, method="PCC", score_strat="g.mean")
    with pytest.raises(ValueError):
        mp.compare_motifs(motifs, method="ALLR", use_type="ICM")
    with pytest.warns(UserWarning, match="low motif IC"):
        res = mp.compare_motifs(motifs + [mp.create_motif("NNNNNNNN", name="flat")])
    assert res.loc["flat"].isna().all()


def test_compare_lite_finds_planted_relatives(motifs):
    hits = mp.compare_motifs_lite(motifs[1:2], targets=motifs, qvalue=0.5)
    assert hits["target"].iloc[0] == "MA0107.1_RELA"
    assert "kB" in set(hits["target"])
    assert (hits["qvalue"].diff().dropna() >= 0).all()
    para = mp.compare_motifs_lite(motifs, null="parametric", matrix_out="pvalue")
    assert para.shape == (5, 5) and ((para >= 0) & (para <= 1)).all().all()


def test_merge_motifs_of_rc_copies_is_identity():
    m = mp.example_motifs()[2]
    merged = mp.merge_motifs([m, m.reverse_complement()], method="PCC")
    np.testing.assert_allclose(merged.matrix, mp.manipulate.ppm(m), atol=1e-12)
    assert mp.merge_motifs([m]).kind == m.kind


def test_merge_similar_groups_relatives(motifs):
    clusters = mp.merge_similar(motifs, threshold=0.9, return_clusters=True)
    labels = [[m.label for m in c] for c in clusters]
    assert ["MA0107.1_RELA", "kB"] in labels
    merged = mp.merge_similar(motifs, threshold=0.9)
    assert len(merged) == len(clusters)


def test_align_motifs(motifs):
    al = mp.align_motifs(motifs)
    assert al.table.index[0] == max(motifs, key=lambda m: mp.motif_ic(m).sum()).label
    assert (al.table["offset"] >= 0).all() and al.width >= max(m.length for m in motifs)
    t = al.table
    # RELA and its consensus sit on the same columns and strand
    assert t.loc["MA0107.1_RELA", "offset"] == t.loc["kB", "offset"]
    assert t.loc["MA0107.1_RELA", "strand"] == t.loc["kB", "strand"]
    pads = al.padded("PPM")
    assert all(p.shape == (4, al.width) for p in pads)


def test_motif_tree(motifs):
    tree = mp.motif_tree(motifs, method="PCC")
    assert tree.linkage.shape == (4, 4)
    cl = tree.clusters(n_clusters=3)
    assert cl.iloc[0] == 1 and cl["MA0107.1_RELA"] == cl["kB"]
    assert sorted(tree.leaves()) == sorted(m.label for m in motifs)
    d = mp.motif_tree(motifs).distances
    assert (np.diag(d) == 0).all()
    with pytest.raises(ValueError):
        mp.motif_tree(motifs, method="ALLR")
    with pytest.raises(ValueError):
        tree.clusters()


def test_average_ic():
    ms = mp.example_motifs()
    np.testing.assert_allclose(mp.average_ic(ms), [mp.motif_ic(m).mean() for m in ms])
    np.testing.assert_allclose(mp.average_ic(ms, "median"), [np.median(mp.motif_ic(m)) for m in ms])


def test_merge_similar_bhat_and_varying_diag():
    m_half = mp.create_motif("NNNNACGT", name="half")
    m_a = mp.create_motif("ACGTACGT", name="a")
    m_b = mp.create_motif("ACGTACGT", name="b")
    m_diff = mp.create_motif("TTTTTTTT", name="diff")
    # Varying diagonal: comp[0, 0] = 0.5 < comp[1, 2] = 1.0
    comp = mp.compare_motifs([m_half, m_a, m_b], method="PCC", min_position_ic=0.5,
                             normalise_scores=True, min_overlap=4, min_mean_ic=0.0)
    assert comp.iloc[0, 0] < comp.iloc[1, 2]
    clusters = mp.merge_similar([m_half, m_a, m_b], threshold=0.95, method="PCC",
                                min_position_ic=0.5, normalise_scores=True,
                                min_overlap=4, min_mean_ic=0.0, return_clusters=True)
    labels = [[m.label for m in c] for c in clusters]
    assert labels == [["half"], ["a", "b"]]
    bhat_clusters = mp.merge_similar([m_a, m_b, m_diff], threshold=0.95, method="BHAT",
                                     return_clusters=True)
    bhat_labels = [[m.label for m in c] for c in bhat_clusters]
    assert bhat_labels == [["a", "b"], ["diff"]]


@pytest.mark.parametrize("strat", ["median", "a.mean", "g.mean", "wa.mean", "fzt"])
def test_compare_zero_passing_positions_guarded(strat):
    m1 = mp.create_motif("NNACGTNN", name="m1")
    m2 = mp.create_motif("NNACGTNN", name="m2")
    res = mp.compare_motifs([m1, m2], method="SW", score_strat=strat,
                            min_position_ic=0.5, min_overlap=2, min_mean_ic=0.25)
    assert np.isfinite(res.to_numpy()).all()
    if strat != "g.mean":
        pcc = mp.compare_motifs([m1, m2], method="PCC", score_strat=strat,
                                min_position_ic=0.5, min_overlap=2, min_mean_ic=0.25)
        assert np.isfinite(pcc.to_numpy()).all()


@pytest.mark.parametrize("method", ["SEUCL", "MAN", "HELL"])
def test_compare_normalise_scores_distances(method):
    m_long = mp.create_motif("CCCCCCCC", name="long")
    m_short = mp.create_motif("AAAA", name="short")
    raw = mp.compare_motifs([m_long, m_short], method=method, min_overlap=4,
                            min_mean_ic=0.0, normalise_scores=False).iloc[0, 1]
    norm = mp.compare_motifs([m_long, m_short], method=method, min_overlap=4,
                             min_mean_ic=0.0, normalise_scores=True).iloc[0, 1]
    assert raw > 0
    np.testing.assert_allclose(norm, raw * 2.0, rtol=1e-12)


def test_align_motifs_negative_anchor_and_n_jobs(motifs):
    al_neg = mp.align_motifs(motifs, anchor=-1, n_jobs=2)
    al_pos = mp.align_motifs(motifs, anchor=len(motifs) - 1, n_jobs=1)
    assert len(al_neg.motifs) == len(motifs)
    assert list(al_neg.table.index) == list(al_pos.table.index)
    assert al_neg.table.index[0] == motifs[-1].label
    assert len(set(al_neg.table.index)) == len(motifs)
    pd_eq = al_neg.table.equals(al_pos.table)
    assert pd_eq
    with pytest.raises(IndexError):
        mp.align_motifs(motifs, anchor=-len(motifs) - 1)
    with pytest.raises(TypeError):
        mp.align_motifs(motifs, anchor=True)


def test_motif_tree_single_motif_raises():
    with pytest.raises(ValueError, match="at least 2 motifs"):
        mp.motif_tree([mp.example_motifs()[0]])


def test_compare_negative_min_overlap_and_bad_matrix_out(motifs):
    with pytest.raises(ValueError, match="min_overlap"):
        mp.compare_motifs(motifs, min_overlap=-1)
    with pytest.raises(ValueError, match="min_overlap"):
        mp.merge_motifs(motifs[:2], min_overlap=-1)
    with pytest.raises(ValueError, match="matrix_out"):
        mp.compare_motifs_lite(motifs, matrix_out="bad")


def test_compare_colsum_above_one_pcc():
    flat = mp.Motif.from_probabilities(np.full((4, 6), 0.2502), name="flat_hi")
    res = mp.compare_motifs([flat, flat], method="PCC", min_mean_ic=0.0)
    np.testing.assert_allclose(res.to_numpy(), 1.0, atol=1e-12)


def test_compare_motifs_lite_n_jobs_and_symmetry(motifs):
    for out in ("score", "pvalue", "qvalue"):
        r1 = mp.compare_motifs_lite(motifs, matrix_out=out, n_jobs=1)
        r2 = mp.compare_motifs_lite(motifs, matrix_out=out, n_jobs=2)
        np.testing.assert_allclose(r1.to_numpy(), r2.to_numpy(), rtol=1e-12, atol=1e-14)
    # Matrix-mode must agree with explicit rectangular all-vs-all, including on exact score ties.
    rect = mp.compare_motifs_lite(motifs, targets=motifs, qvalue=1.0, n_jobs=2)
    for out, col in (("score", "score"), ("pvalue", "pvalue"), ("qvalue", "qvalue")):
        mat = mp.compare_motifs_lite(motifs, matrix_out=out, n_jobs=2).to_numpy()
        got = mat[rect["query_i"].to_numpy(), rect["target_i"].to_numpy()]
        np.testing.assert_allclose(got, rect[col].to_numpy(), rtol=1e-12, atol=1e-14)

    tied = [mp.create_motif("AACC", name="t1"), mp.create_motif("CCAA", name="t2"), mp.create_motif("AAAAAAAAAA", name="t3")]
    mat_t = mp.compare_motifs_lite(tied, min_overlap=2, matrix_out="pvalue").to_numpy()
    rect_t = mp.compare_motifs_lite(tied, targets=tied, min_overlap=2, qvalue=1.0)
    got_t = mat_t[rect_t["query_i"].to_numpy(), rect_t["target_i"].to_numpy()]
    np.testing.assert_allclose(got_t, rect_t["pvalue"].to_numpy(), rtol=1e-12, atol=1e-14)


def test_compare_allr_asymmetric_background_rc():
    bg = [0.4, 0.2, 0.1, 0.3]
    m1 = mp.Motif.from_probabilities(mp.create_motif("AACCTTGG").probabilities(), name="m1", background=bg)
    m2 = mp.Motif.from_probabilities(mp.create_motif("CCAAAGGT").probabilities(), name="m2", background=bg)
    m2_rc = m2.reverse_complement()
    # ALLR RC must use unreversed background (matching Motifs with try_rc=False on m2.reverse_complement())
    a = mp.compare_motifs([m1], [m2], method="ALLR", try_rc=True, min_mean_ic=0.0).iloc[0, 0]
    b_fwd = mp.compare_motifs([m1], [m2], method="ALLR", try_rc=False, min_mean_ic=0.0).iloc[0, 0]
    b_rc = mp.compare_motifs([m1], [m2_rc], method="ALLR", try_rc=False, min_mean_ic=0.0).iloc[0, 0]
    assert a == pytest.approx(max(b_fwd, b_rc), rel=1e-12, abs=1e-12)
