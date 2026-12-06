"""Do the paths written down in this project still exist?

`check_doc_line_references.py` answers "does this line number still land inside the file".
This answers the other half: "does the file itself still exist". The 2026-11-23 move of all
scenario data into `场景/` rewrote 383 references across code and notes; the only way to know
the sweep got them all was a command that re-reads every reference and checks the disk.

Two exclusions, both deliberate:

  * the collaborator's hash-verified archive - its `manifest.sha256.json` covers the bytes of
    every file inside, so its scripts and documents are left exactly as they were, including
    any path they mention;
  * archived run records (`run_manifest.json`, `provenance.json`, ...) - they name the paths
    a run actually used, which is history, not a pointer to maintain.

    C:/Users/trw/anaconda3/python.exe tools/check_referenced_paths.py
    C:/Users/trw/anaconda3/python.exe tools/check_referenced_paths.py --quiet

A reference is anything that looks like `<topdir>/...` inside a string: code constants
(`REPO / "场景/02_主场景F/..."`) and document prose are both read. Tokens with a glob, a
format placeholder or an ellipsis are counted as prose and skipped, because they are how
people write about a path rather than a path.
"""
import argparse
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools.legacy_scenarios import LEGACY_SCENARIOS

# 2026-12-06: the one-off scripts of the old ten-scenario suite and the demo-scene builder
# were moved OUT of the repository next to the data they operate on. Only harness.py and
# its self-test stay, because the variant gate and two tests import harness. Documents
# still name the moved scripts on purpose, so a reference is historical when the file
# exists at its backup location — the same rule the 场景/ move already uses.
MOVED_EXPERIMENTS = {
    "experiments/preemption_20261107/": LEGACY_SCENARIOS.parent / "experiments_preemption_20261107",
    "experiments/spotgpu_demo/": LEGACY_SCENARIOS.parent / "experiments_spotgpu_demo",
}


def moved_experiment_exists(token):
    for prefix, dest in MOVED_EXPERIMENTS.items():
        if token.startswith(prefix):
            return (dest / token[len(prefix):]).exists()
        # A bare directory mention (the trailing slash is stripped by consider()) is
        # historical too, as long as the backup directory itself exists.
        if token == prefix.rstrip("/"):
            return dest.is_dir()
    return False

NOTES = [REPO.parent / "vmagentpro调研与改进方案", REPO.parent / "vmagentpro准备工作"]
# Roots that exist today are checked for existence. Roots that the 2026-11-23 move removed
# are counted as history: the change log and the superseded plans mention `runs/` and
# `benchmark任务/` on purpose, and calling that a dangling reference would make the command
# red for the wrong reason.
# "scenarios/" is the live tree (renamed from 场景/ on 2026-12-06); "场景/" is kept as a
# live prefix too because historical documents and the backup tree still use it, and the
# fallback below resolves those against LEGACY_SCENARIOS. Both must stay recognised.
LIVE = ("scenarios/", "场景/", "experiments/", "tools/", "tests/", "vmagent/")
REMOVED = ("runs/", "docs/", "benchmark任务/", "基准表/")
SKIP_DIR = re.compile(r"(\.git|__pycache__|node_modules|\.venv|outputs)[/\\]")
# Directory names pruned *before* descending. SKIP_DIR above filters results after the
# walk, which is too late: `root.rglob("*")` used to descend into a stale
# `组会汇报/.build_20261109/node_modules` in the notes folder and raise FileNotFoundError
# on a broken junction, so the gate crashed instead of reporting. A gate that cannot run
# is not a gate. Build/scratch directories are added here for the same reason.
SKIP_DIR_NAME = re.compile(r"(\.git|__pycache__|node_modules|\.venv|outputs|\.tmp|\.cache"
                           r"|\.pytest_cache|\.slidep|\.build_.*)$")
SKIP_FILE = re.compile(r"三指标数据评测工作文件_20261108|"
                       r"(run_manifest|provenance|verification_report|reproducibility_report)\.json$")
CODE_TOKEN = re.compile(r'"((?:%s)[^"]*)"' % "|".join(re.escape(r) for r in LIVE + REMOVED))
DOC_TOKEN = re.compile(r"(?<![0-9A-Za-z_一-鿿])((?:%s)[^\s`'\")\]},，。；:]+)"
                       % "|".join(re.escape(r) for r in LIVE + REMOVED))
# Anything containing whitespace is a sentence, not a path; a backslash is how a directory
# tree is drawn with `\|` connectors; a full-width parenthesis is prose glued to a path.
PROSE = re.compile(r"[\s*?{…\\（）]|\.\.\.|README\.md section|\bsection\b")


def files(roots, suffixes):
    for root in roots:
        if not root.is_dir():
            continue
        found = []
        # os.walk with in-place pruning, not rglob: descending into a skipped directory
        # is what crashed the gate, and filtering afterwards cannot undo that. os.walk
        # also ignores unreadable directories by default and does not follow symlinks,
        # so a broken junction in a notes folder is skipped rather than fatal.
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not SKIP_DIR_NAME.match(d))
            for name in filenames:
                path = Path(dirpath)/name
                if path.suffix.lower() not in suffixes:
                    continue
                rel = path.as_posix()
                if SKIP_DIR.search(rel) or SKIP_FILE.search(rel):
                    continue
                found.append(path)
        yield from sorted(found)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiet", action="store_true", help="print only the failures")
    args = ap.parse_args()

    deleted = set()
    if (REPO / ".git").exists():
        import subprocess
        out = subprocess.run(["git", "-C", str(REPO), "log", "--diff-filter=D",
                              "--name-only", "--pretty="],
                             capture_output=True, text=True, encoding="utf-8").stdout
        deleted = {l.strip() for l in out.splitlines() if l.strip()}
        # A deleted directory never appears as a deleted *file*, but documents name it
        # on purpose (`vmagent/schedgym`, `vmagent/controllers`). Reconstruct the set
        # from the removal commit instead of hard-coding a list that will go stale.
        for rev in ("71a599d",):
            listing = subprocess.run(["git", "-C", str(REPO), "show", "--name-only",
                                      "--pretty=", rev],
                                     capture_output=True, text=True,
                                     encoding="utf-8", errors="replace").stdout
            for line in listing.splitlines():
                parts = line.strip().split("/")
                for i in range(1, len(parts)):
                    deleted.add("/".join(parts[:i]))
        # Before the renumbering, reports outside the repo referred to these six
        # directories. Use the pre-renumbering tree, including its directory names.
        listing = subprocess.run(["git", "-C", str(REPO), "ls-tree", "-r", "-t", "-z",
                                  "--name-only", "c1f79dc", "--", "场景"],
                                 capture_output=True, text=True, encoding="utf-8").stdout
        deleted.update(listing.split("\0"))

    checked = prose = historical = removed = 0
    bad = []
    def consider(path, token, kind):
        nonlocal checked, prose, historical, removed, bad
        token = token.rstrip("/.,")
        # A path in this project never contains a space, and a bare top-level name is not
        # a reference to anything - both rules exist because the tool otherwise matches the
        # sentence it was written in, and its own list of roots.
        if not token or "/" not in token or PROSE.search(token):
            prose += 1
            return
        if token.startswith(REMOVED):
            removed += 1         # a mention of a top level the move deleted: history
            return
        checked += 1
        if (REPO / token).exists():
            return
        # A path that once existed and was deliberately deleted is history, not a bug:
        # the comparison documents still describe `vmagent/train.py`, and that is correct.
        # A path that never existed anywhere is the thing worth failing on.
        if token in deleted or (token.startswith("场景/") and
                                (LEGACY_SCENARIOS / token.split("/", 1)[1]).exists()) \
                or moved_experiment_exists(token):
            historical += 1
            return
        bad.append((path, token, kind))

    for path in files([REPO], {".py", ".bat"}):
        for token in CODE_TOKEN.findall(path.read_text(encoding="utf-8", errors="replace")):
            consider(path, token, "code")
    for path in files([REPO] + NOTES, {".md", ".py", ".bat"}):
        for token in DOC_TOKEN.findall(path.read_text(encoding="utf-8", errors="replace")):
            # Documents talk about the upstream tree (`vmagent/train.py`, `vmagent/schedgym`)
            # in prose that is deliberately historical, and about paths relative to the note
            # folder itself. Only the scenario tree is a live contract here: that is what the
            # 2026-11-23 move changed, and it is what a reader is meant to be able to open.
            if not token.startswith(("场景/", "scenarios/")):
                prose += 1
                continue
            consider(path, token, "prose")
    if not args.quiet or bad:
        for path, token, kind in bad:
            print("%-70s  %s  %s" % (path, kind, token))
    print("\n%d live path reference(s) verified" % checked)
    print("%d mention(s) of a removed top level, %d of a deliberately deleted file "
          "(both are history, both would fail if they were written as live paths)"
          % (removed, historical))
    print("%d prose/glob/ellipsis skipped" % prose)
    print("%d dangling" % len(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
