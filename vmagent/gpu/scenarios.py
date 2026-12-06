"""Built-in scenario files and run parameters shared by the CLI and dashboard."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_ROOT = ROOT / "scenarios"
DEFAULT_SCENE_ID = "03_01"
DEFAULT_SCENE_DIR = SCENARIO_ROOT / "03_intensity/03_01_low_gpu_low_cpu"


def scenarios():
    entries = {}
    for path in sorted(SCENARIO_ROOT.glob("*/*/scenario.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        models = " + ".join(f"{count} 台 {model}" for model, count in manifest["node_models"].items())
        initial_pods = manifest["initially_placed_tasks"]
        entries[manifest["id"]] = {
            "label": f'{manifest["id"]} {manifest["name"]}',
            "note": (f"{models} · "
                     f'{manifest["arrival_tasks"]:,} 条到达 + {initial_pods} 条开窗背景'),
            "run": manifest["run"],
            **{key: path.parent / name for key, name in manifest["inputs"].items()},
        }
    return entries
