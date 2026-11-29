"""Locate the pre-renumbering data for historical reproduction scripts."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEGACY_SCENARIOS = Path(os.environ.get(
    "VMAGENTPRO_LEGACY_SCENES", REPO.parent / "vmagentpro_旧场景备份" / "场景"
))
