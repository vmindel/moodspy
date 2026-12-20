import warnings

import numpy as np
import pytest

import moodspy as mp

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")

from moodspy import plotting


def _n_glyphs(ax) -> int:
    return sum(len(c.get_paths()) for c in ax.collections)


def test_plot_logo_kinds():
    m = mp.example_motifs()[0]
    for kind in ("ICM", "PPM", "PWM"):
        ax = plotting.plot_logo(m, kind=kind)
        assert len(ax.collections) == 1
        assert _n_glyphs(ax) > 10
        plt.close(ax.figure)
    with pytest.raises(ValueError):
        plotting.plot_logo(m, kind="XYZ")


def test_plot_logo_relative_entropy_and_flat_pwm():
    # Non-uniform background with relative_entropy=True exceeds 2.0 bits and must not clip
    m = mp.Motif.from_probabilities([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], name="CG")
    ax = plotting.plot_logo(m, kind="ICM", background=[0.4, 0.1, 0.1, 0.4], relative_entropy=True)
    assert ax.get_ylim()[1] > 3.0
    plt.close(ax.figure)

    # Flat uniform motif in PWM mode must not warn on singular (0, 0) ylim
    flat = mp.Motif.from_probabilities(np.full((4, 4), 0.25), name="flat")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ax2 = plotting.plot_logo(flat, kind="PWM")
    assert ax2.get_ylim()[0] < ax2.get_ylim()[1]
    assert not any("identical" in str(w.message).lower() for w in rec)
    plt.close(ax2.figure)


def test_view_motifs_and_tree():
    ms = mp.example_motifs() + [mp.create_motif("GGGAATTTCC", name="kB")]
    for sort_by in ("none", "ic", "similarity"):
        fig = plotting.view_motifs(ms, sort_by=sort_by)
        assert len(fig.axes) == 4
        assert _n_glyphs(fig.axes[0]) > 0
        plt.close(fig)
    fig = plotting.view_motifs(ms, align=False, kind="PPM")
    plt.close(fig)
    titles = [ax.get_title(loc="left") for ax in plotting.view_motifs(ms).axes]
    assert {t.replace(" [RC]", "") for t in titles} == {m.label for m in ms}
    plt.close("all")

    # Invalid kind rejected in view_motifs and plot_motif_tree
    with pytest.raises(ValueError, match="kind"):
        plotting.view_motifs(ms, kind="PWM")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind"):
        plotting.plot_motif_tree(ms, kind="PWM")  # type: ignore[arg-type]

    # plot_motif_tree forwards clustering kwargs (e.g. method="PCC") and rejects unknown kwargs
    fig = mp.motif_tree(ms, method="PCC").plot()
    assert len(fig.axes) == 2
    assert len(fig.axes[1].collections) == 1
    assert _n_glyphs(fig.axes[1]) > 10
    fig2 = plotting.plot_motif_tree(ms, method="PCC", logos=False)
    assert len(fig2.axes) == 1
    with pytest.raises(TypeError, match="unexpected keyword"):
        plotting.plot_motif_tree(ms, bogus_kwarg=1)
    # Long label on short motifs gets expanded xlim so it does not clip
    short = [mp.create_motif("ACGTAC", name="VERY_LONG_MOTIF_LABEL_NAME_1"),
             mp.create_motif("ACGTAT", name="VERY_LONG_MOTIF_LABEL_NAME_2")]
    fig3 = plotting.plot_motif_tree(short, method="PCC")
    assert fig3.axes[1].get_xlim()[1] > 15
    plt.close("all")
