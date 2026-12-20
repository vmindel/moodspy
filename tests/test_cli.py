import pandas as pd
import pytest

from moodspy.cli import main
from conftest import DATA


def test_cli_positions_and_matrix(tmp_path):
    out = tmp_path / "hits.tsv"
    assert main(["scan", "-m", str(DATA / "motifs.jaspar"), "-s", str(DATA / "seqs.fa"), "-o", str(out), "-j", "2"]) == 0
    hits = pd.read_csv(out, sep="\t")
    assert list(hits.columns) == ["motif", "seq", "start", "end", "strand", "score"]
    assert len(hits) > 100

    out_dedup = tmp_path / "hits_dedup.tsv"
    assert main([
        "scan", "-m", str(DATA / "motifs.jaspar"), "-s", str(DATA / "seqs.fa"),
        "--format", "jaspar", "--remove-overlaps", "--strands", "any", "-o", str(out_dedup), "-j", "2",
    ]) == 0
    dedup = pd.read_csv(out_dedup, sep="\t")
    assert 0 < len(dedup) <= len(hits)

    for mode in ("matches", "counts", "scores"):
        out_m = tmp_path / f"{mode}.tsv"
        assert main([
            "scan", "-m", str(DATA / "motifs.jaspar"), "-s", str(DATA / "seqs.fa"),
            "--out", mode, "--bg", "0.25,0.25,0.25,0.25", "-o", str(out_m),
        ]) == 0
        tbl = pd.read_csv(out_m, sep="\t", index_col=0)
        assert tbl.shape == (300, 10)


def test_cli_errors_and_version(tmp_path, capsys):
    bed = tmp_path / "r.bed"
    bed.write_text("chr1\t0\t10\n")
    assert main(["scan", "-m", str(DATA / "motifs.jaspar"), "-r", str(bed)]) == 2

    # Missing file, invalid p_cutoff, invalid --remove-overlaps with --out counts -> clean exit 2
    assert main(["scan", "-m", str(tmp_path / "missing.jaspar"), "-s", str(DATA / "seqs.fa")]) == 2
    assert main(["scan", "-m", str(DATA / "motifs.jaspar"), "-s", str(DATA / "seqs.fa"), "-p", "2.0"]) == 2
    assert main([
        "scan", "-m", str(DATA / "motifs.jaspar"), "-s", str(DATA / "seqs.fa"),
        "--out", "counts", "--remove-overlaps",
    ]) == 2
    assert "moodspy:" in capsys.readouterr().err

    # Bad --bg numeric syntax fails in argparse (SystemExit 2)
    with pytest.raises(SystemExit) as exc:
        main(["scan", "-m", str(DATA / "motifs.jaspar"), "-s", str(DATA / "seqs.fa"), "--bg", "a,b,c,d"])
    assert exc.value.code == 2

    # --version exits cleanly with code 0
    with pytest.raises(SystemExit) as exc_v:
        main(["--version"])
    assert exc_v.value.code == 0
    assert "moodspy " in capsys.readouterr().out
