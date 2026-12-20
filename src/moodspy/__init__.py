"""moodspy: fast PWM motif matching (MOODS algorithms, motifmatchr-style API)."""

from importlib.metadata import PackageNotFoundError, version

from .datasets import example_motifs
from .genome import FastaFile, read_bed, read_fasta, regions_frame
from .hits import remove_overlaps
from .io import (
    parse_hocomoco,
    parse_homer,
    parse_jaspar,
    parse_meme,
    parse_pfm,
    parse_transfac,
    read_motifs,
    write_jaspar,
    write_meme,
)
from .match import MotifMatches, match_motifs
from .motifs import Motif, check_background, motif_labels
from .scanner import Scanner
from .compare import (
    DISTANCE_METHODS,
    SIMILARITY_METHODS,
    MotifAlignment,
    MotifTree,
    align_motifs,
    compare_motifs,
    compare_motifs_lite,
    merge_motifs,
    merge_similar,
    motif_tree,
)
from .manipulate import (
    average_ic,
    create_motif,
    icm,
    iupac_consensus,
    motif_ic,
    motif_table,
    motif_to_ohe,
    round_motif,
    sample_sites,
    score_match,
    shuffle_motifs,
    trim_motifs,
)
from .sequences import (
    create_sequences,
    get_bkg,
    implant_motifs,
    mask_ranges,
    mask_seqs,
    revcomp,
    shuffle_sequences,
    write_fasta,
)
from .thresholds import pvalues_from_scores, threshold_from_p, thresholds_from_p
from .tracks import motif_tracks, select_motifs, write_bedgraph

try:
    __version__ = version("moodspy")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.1.0"

__all__ = [
    "DISTANCE_METHODS",
    "FastaFile",
    "Motif",
    "MotifAlignment",
    "MotifMatches",
    "MotifTree",
    "SIMILARITY_METHODS",
    "Scanner",
    "align_motifs",
    "average_ic",
    "check_background",
    "compare_motifs",
    "compare_motifs_lite",
    "create_motif",
    "create_sequences",
    "example_motifs",
    "get_bkg",
    "icm",
    "implant_motifs",
    "iupac_consensus",
    "mask_ranges",
    "mask_seqs",
    "match_motifs",
    "merge_motifs",
    "merge_similar",
    "motif_ic",
    "motif_labels",
    "motif_table",
    "motif_to_ohe",
    "motif_tracks",
    "motif_tree",
    "parse_hocomoco",
    "parse_homer",
    "parse_jaspar",
    "parse_meme",
    "parse_pfm",
    "parse_transfac",
    "pvalues_from_scores",
    "read_bed",
    "read_fasta",
    "read_motifs",
    "regions_frame",
    "remove_overlaps",
    "revcomp",
    "round_motif",
    "sample_sites",
    "score_match",
    "select_motifs",
    "shuffle_motifs",
    "shuffle_sequences",
    "threshold_from_p",
    "thresholds_from_p",
    "trim_motifs",
    "write_bedgraph",
    "write_fasta",
    "write_jaspar",
    "write_meme",
]
