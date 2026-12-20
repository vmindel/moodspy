"""Install the bundled moodspy Agent Skill for Claude Code.

This module backs the ``moodspy-install-skills`` console script. It copies
the skill that ships inside the installed package into a directory where
Claude Code discovers skills. That gives a coding agent moodspy-specific
guidance (API contracts, defaults that silently change results) in every
project.

Claude Code does not scan ``site-packages`` for skills, so the skill has to
be copied. The default destination is the personal skill root,
``~/.claude/skills/moodspy``, which makes the skill available in all of a
user's projects. ``--dest .claude/skills/moodspy`` installs it into a single
project instead. Copying is opt-in and never happens on import or
``pip install``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

SKILL_NAME = "moodspy"


def bundled_skill_dir() -> Path:
    """Directory of the skill shipped with this package (contains ``SKILL.md``)."""
    return Path(__file__).resolve().parent / "data"


def default_dest() -> Path:
    """``~/.claude/skills/moodspy``."""
    return Path.home() / ".claude" / "skills" / SKILL_NAME


def _is_safe_overwrite_dir(dest: Path) -> bool:
    """Allow ``--force`` replacement only for empty dirs, existing skill dirs, or ``moodspy``."""
    if dest.name == SKILL_NAME or (dest / "SKILL.md").is_file():
        return True
    try:
        next(dest.iterdir())
        return False
    except StopIteration:
        return True


def install_skill(dest: Path | None = None, force: bool = False) -> Path:
    """Copy the bundled skill to ``dest`` (default `default_dest`).

    An existing ``dest`` is only replaced when ``force`` is set, so that an
    upgrade reflects the installed moodspy version exactly. Replacement is
    staged in a sibling temporary directory and swapped atomically so a failed
    copy never leaves a half-deleted installation.
    """
    src = bundled_skill_dir()
    if not (src / "SKILL.md").is_file():
        raise FileNotFoundError(f"bundled skill not found at {src}; the package may be installed without its data")
    dest_path = default_dest() if dest is None else Path(dest).expanduser()
    src_res = src.resolve()
    dest_res = dest_path.resolve(strict=False)
    if dest_res == src_res or src_res in dest_res.parents or dest_res in src_res.parents:
        raise ValueError(f"refusing to install into {dest_path}: overlaps bundled skill directory {src}")

    exists = dest_path.exists() or dest_path.is_symlink()
    if exists:
        if not force:
            raise FileExistsError(f"{dest_path} already exists; re-run with --force to overwrite")
        if dest_path.is_dir() and not dest_path.is_symlink() and not _is_safe_overwrite_dir(dest_path):
            raise ValueError(
                f"refusing to overwrite non-empty directory {dest_path} without SKILL.md; "
                f"pass a subdirectory such as {dest_path / SKILL_NAME}"
            )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    stage_root = Path(tempfile.mkdtemp(prefix=f".{dest_path.name}.staging.", dir=dest_path.parent))
    staged = stage_root / SKILL_NAME
    backup: Path | None = None
    try:
        shutil.copytree(
            src,
            staged,
            ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints", ".DS_Store"),
        )
        if exists:
            if dest_path.is_symlink() or dest_path.is_file():
                dest_path.unlink()
            else:
                backup = stage_root / "backup"
                os.replace(dest_path, backup)
        try:
            os.replace(staged, dest_path)
        except Exception:
            if backup is not None and backup.exists() and not dest_path.exists():
                os.replace(backup, dest_path)
            raise
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    return dest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="moodspy-install-skills",
        description="Install the moodspy Agent Skill for Claude Code.",
    )
    parser.add_argument("--dest", type=Path, default=None,
                        help="destination directory (default: ~/.claude/skills/moodspy)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing installation")
    parser.add_argument("--print-path", action="store_true",
                        help="print the bundled skill directory and exit without installing")
    args = parser.parse_args(argv)

    if args.print_path:
        print(bundled_skill_dir())
        return 0
    try:
        dest = install_skill(args.dest, args.force)
    except (FileExistsError, FileNotFoundError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"Installed moodspy skill to {dest}")
    print("It will be available to Claude Code in your next session.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
