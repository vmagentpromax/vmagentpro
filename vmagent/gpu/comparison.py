"""Find completed dashboard runs and align their recorded states in simulated time."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import re

from .policies import BUILTIN_POLICIES, LEGACY_POLICIES
from .replay import input_fingerprints, sample_node_resources


INPUT_KEYS = ("nodes", "tasks", "initial_placement")
MAX_FRAMES = 241
TRACE_FIELDS = ("gpu_reserved", "cpu_reserved_cores", "waiting", "running", "completed")


def run_catalog(root, labels):
    runs = []
    legacy_inputs = {}
    for folder in (root / "runs").glob("*"):
        if not re.fullmatch(r"[0-9a-f]{32}", folder.name) or folder.is_symlink():
            continue
        manifest_path = folder / "run_manifest.json"
        if not (folder / "events.csv").is_file() or not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if "branch" in manifest or manifest["policy"] not in (*BUILTIN_POLICIES, *LEGACY_POLICIES):
                continue
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            if summary["end_reason"] not in ("drained", "blocked", "max_sim_time"):
                continue
            fingerprints = manifest.get("comparison_inputs") or manifest.get("replay_inputs")
            if not fingerprints:
                sources = tuple(manifest.get(key) for key in INPUT_KEYS)
                if sources not in legacy_inputs:
                    legacy_inputs[sources] = input_fingerprints(manifest)
                fingerprints = legacy_inputs[sources]
            if not fingerprints.get("nodes") or not fingerprints.get("tasks"):
                continue
            options = manifest["options"]
            scenario = [
                [fingerprints.get(key) for key in INPUT_KEYS],
                list(map(float, summary["measurement_window_sec"])), float(options.get("max_sim_time", 600.)),
                float(options.get("cpu_background_fraction", 0.)), options.get("seed", 42),
            ]
            scene_id = manifest.get("scene_id")
            runs.append({
                "id": folder.name, "policy": manifest["policy"],
                "scenario": hashlib.sha256(json.dumps(scenario).encode("utf-8")).hexdigest(),
                "label": labels.get(scene_id, scene_id or "自定义场景"),
                "finished_at": datetime.fromtimestamp(manifest_path.stat().st_mtime, timezone.utc).isoformat(),
                "node_count": summary["node_count"], "task_count": summary["task_count"],
                "end_sec": summary["sim_time_sec"], "gpu_capacity": summary["gpu_capacity"],
                "cpu_capacity_cores": summary["cpu_capacity_cores"],
                "node_replay": bool(manifest.get("replay_inputs")) and (folder / "decisions.jsonl").is_file(),
            })
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(runs, key=lambda run: (run["finished_at"], run["id"]), reverse=True)


def _comparison_ticks(folders, ends):
    times = {0., *ends}
    for folder in folders:
        with (folder / "events.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                times.add(float(row["time_sec"]))
                if len(times) > MAX_FRAMES:
                    end = max(ends)
                    intervals = MAX_FRAMES - len(set(ends) - {0.})
                    grid = {end * i / intervals for i in range(intervals)}
                    return sorted(grid.union(ends)), True
    return sorted(times), False


def _sample_events(folder, ticks):
    with (folder / "events.csv").open(encoding="utf-8-sig", newline="") as handle:
        events = iter(csv.DictReader(handle))
        next_event = next(events, None)
        if next_event is None:
            raise ValueError("运行记录没有事件数据")
        values = {key: 0 for key in TRACE_FIELDS}
        frames = []
        for tick in ticks:
            while next_event is not None and float(next_event["time_sec"]) <= tick:
                values = {key: float(next_event[key]) for key in TRACE_FIELDS}
                next_event = next(events, None)
            frames.append(values)
        return frames


def compare_runs(root, labels, left, right, *, nodes=False):
    catalog = {run["id"]: run for run in run_catalog(root, labels)}
    if left not in catalog or right not in catalog:
        raise ValueError("请选择两次已完成的运行")
    runs = [catalog[left], catalog[right]]
    if runs[0]["scenario"] != runs[1]["scenario"] or runs[0]["policy"] == runs[1]["policy"]:
        raise ValueError("请选择同一场景下两种不同策略的运行记录")
    folders = [root / "runs" / run["id"] for run in runs]
    ends = [float(run["end_sec"]) for run in runs]
    ticks, sampled = _comparison_ticks(folders, ends)
    if nodes:
        if not all(run["node_replay"] for run in runs):
            raise ValueError("两次运行都要记录决策，才能对照逐服务器占用")
        tracks = [sample_node_resources(folder, [min(tick, end) for tick in ticks])
                  for folder, end in zip(folders, ends)]
        return {"time_sec": ticks, "tracks": tracks}
    return {"time_sec": ticks, "sampled": sampled, "runs": runs,
            "tracks": [_sample_events(folder, ticks) for folder in folders]}
