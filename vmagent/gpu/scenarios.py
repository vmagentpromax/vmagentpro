"""Scenario manifests and run parameters shared by the simulator entry points."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_ROOT = ROOT / "scenarios"
DEFAULT_SCENE_ID = "03_01"
DEFAULT_SCENE_DIR = SCENARIO_ROOT / "03_intensity/03_01_low_gpu_low_cpu"


def read_scenario(path):
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    models = " + ".join(f"{count} 台 {model}" for model, count in manifest["node_models"].items())
    initial_pods = manifest["initially_placed_tasks"]
    return manifest["id"], {
        "label": f'{manifest["id"]} {manifest["name"]}',
        "note": (f"{models} · "
                 f'{manifest["arrival_tasks"]:,} 条到达 + {initial_pods} 条开窗背景'),
        "run": manifest["run"],
        **{key: path.parent / name for key, name in manifest["inputs"].items()},
    }


def scenarios():
    return dict(read_scenario(path) for path in sorted(SCENARIO_ROOT.glob("*/*/scenario.json")))


def scene_options(entry):
    """Map a scenario manifest's run parameters to a reproducible evaluation."""
    preset = entry["run"]
    start = preset.get("measurement_start_seconds", 0.)
    return {"clock": "fast", "queue_policy": preset.get("queue_policy", "backfill"),
            "measurement_window": (start, start+preset["measurement_seconds"]),
            "max_sim_time": preset["max_sim_time"],
            "cpu_background_fraction": preset.get("cpu_background_fraction", 0.),
            "checkpoint_interval": preset.get("checkpoint_interval", 3600.),
            "seed": preset.get("seed", 42)}
