"""Locate the pre-renumbering data for historical reproduction scripts.

The 2026-11-29 scenario rebuild replaced the old nine-directory tree with twelve
sub-scenarios under `scenarios/01_defragmentation`, `scenarios/02_preemption` and
`scenarios/03_intensity` (the tree was named 场景/ before 2026-12-06).
The old tree
was moved OUT of the repository to a sibling folder, so it is not in git: a fresh clone
does not have it.

That makes this path an external dependency of every historical reproduction script
(`verify_golden_runs.py`, `benchmark_runner.py`, `ab_engine_diff.py`, ...). It used to
fail silently — the path simply did not exist and the caller got a confusing
FileNotFoundError deep inside a loader. `require_legacy_scenarios()` turns that into one
actionable message at the entry point.

Override with the environment variable `VMAGENTPRO_LEGACY_SCENES` if the backup lives
somewhere else on your machine.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEGACY_SCENARIOS = Path(os.environ.get(
    "VMAGENTPRO_LEGACY_SCENES", REPO.parent / "vmagentpro_旧场景备份" / "场景"
))


def require_legacy_scenarios(what="this script"):
    """Raise an actionable error when the external archive is missing.

    Call at the top of a reproduction entry point's main(), not at import time: the
    path gate and the test suite import this module without needing the archive, and
    raising on import would break both.
    """
    if LEGACY_SCENARIOS.is_dir():
        return LEGACY_SCENARIOS
    raise SystemExit(
        "{what} needs the pre-2026-11-29 scenario archive, which is NOT in git.\n"
        "  looked for: {path}\n"
        "  fix: restore the sibling folder 'vmagentpro_旧场景备份/场景' next to the\n"
        "       repository, or point VMAGENTPRO_LEGACY_SCENES at it.\n"
        "  note: the twelve CURRENT sub-scenarios under 场景/ are in git and need none\n"
        "       of this — only historical reproduction does.".format(
            what=what, path=LEGACY_SCENARIOS))
