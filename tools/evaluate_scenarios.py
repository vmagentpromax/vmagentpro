"""Compare fixed-input baselines in a numbered suite, using formal arrival cohorts."""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vmagent.gpu.metrics import percentile_nearest_rank
from vmagent.gpu.run import make_environment
from vmagent.gpu.spotgpu import VARIANTS


def compare_case(job):
    path, preset, opening_hours = job
    manifest = json.loads(path.read_text(encoding="utf-8"))
    inputs = {key: path.parent / name for key, name in manifest["inputs"].items()}
    options = manifest["run"].copy()
    del options["policy"]
    start = options.pop("measurement_start_seconds")
    end = start + options.pop("measurement_seconds")
    if opening_hours is not None:
        end = min(end, start + opening_hours * 3600)
        options["max_sim_time"] = end
    options["measurement_window"] = [start, end]
    policy = "first_fit"
    if preset in ("none", "one_move", "cheap_multi"):
        options["migration"] = preset
    elif preset in ("preempt_on", "preempt_off", "random_victim"):
        policy = "spotgpu"
        options["spotgpu"] = {**VARIANTS["paper_cost"], "preemption": preset != "preempt_off"}
        if preset == "random_victim":
            options["spotgpu"]["victim_selection"] = "random"
    else:
        policy = preset
    env, _ = make_environment(inputs["nodes"], inputs["tasks"], inputs["initial_placement"], **options)
    summary = env.run(policy)
    first = {}
    for event in env.events:
        if event["event"] == "start":
            first.setdefault(event["pod_id"], event["time_sec"])

    background = env.initial_placement
    formal = [task for task in env.tasks
              if task.pod_id not in background and start <= task.submit_time < end]
    opening_last_arrival = manifest.get("evaluation", {}).get("opening_wave_last_arrival_sec")
    cohorts = {
        "all": formal,
        "cpu_only": [task for task in formal if task.gpu == 0],
        "gpu": [task for task in formal if task.gpu > 0],
        "large_gpu": [task for task in formal if task.gpu >= 4],
        "hp_gpu": [task for task in formal if task.gpu > 0 and task.priority == "HP"],
        "lp_gpu": [task for task in formal if task.gpu > 0 and task.priority == "LP"],
        "opening_large_gpu": [task for task in formal if task.gpu >= 4 and
                              (task.submit_time <= opening_last_arrival if opening_last_arrival is not None
                               else task.metadata.get("arrival_source") == "benchmark_opening_wave")],
    }
    row = {"scene": manifest["id"], "baseline": preset, "measurement_end_sec": end,
           "end_reason": summary["end_reason"],
           "completed": summary["completed"], "rejected": summary["rejected"], "unfinished": summary["unfinished"],
           "peak_queue": summary["peak_queue_length"],
           "gpu_effective_pct": round(100 * summary["effective_gpu_ratio"], 3),
           "cpu_reserved_pct": round(100 * summary["reserved_cpu_ratio"], 3),
           "preemptions": summary["preemptions"],
           "background_preemptions": sum(env.records[pid]["preemption_count"] for pid in background),
           "wasted_gpu_seconds": round(summary["wasted_gpu_sec"], 3),
           "moves": summary["migration"]["completed_count"],
           "gpu_pause_seconds": round(summary["migration"]["gpu_pause_sec"], 3)}
    for name, cohort in cohorts.items():
        waits = sorted(first[task.pod_id] - task.submit_time for task in cohort if task.pod_id in first)
        jct = [env.records[task.pod_id]["finish_time_sec"] - task.submit_time for task in cohort
               if env.records[task.pod_id]["status"] == "completed"]
        row[f"{name}_n"] = len(cohort)
        row[f"{name}_p95_wait_sec"] = round(percentile_nearest_rank(waits, .95), 3) if waits else ""
        row[f"{name}_starts_within_300_pct"] = round(100 * sum(wait <= 300 for wait in waits) / len(cohort), 3) if cohort else ""
        row[f"{name}_not_started"] = len(cohort) - len(waits)
        row[f"{name}_mean_jct_sec"] = round(sum(jct) / len(jct), 3) if jct else ""
    print(f'{manifest["id"]} {preset}: {summary["end_reason"]}, '
          f'GPU P95={row["gpu_p95_wait_sec"]}, HP P95={row["hp_gpu_p95_wait_sec"]}, '
          f'CPU P95={row["cpu_only_p95_wait_sec"]}, 背景抢占={row["background_preemptions"]}, '
          f'opening 4+ GPU P95={row["opening_large_gpu_p95_wait_sec"]}', flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "scenarios")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--opening-hours", type=float, help="optional measured prefix for opening-wave checks")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/gpu/scenario_baselines.csv")
    args = parser.parse_args()
    if args.opening_hours is not None and args.opening_hours <= 0:
        parser.error("--opening-hours must be positive")
    jobs = []
    for path in sorted(args.root.glob("*/*/scenario.json")):
        key = json.loads(path.read_text(encoding="utf-8"))["id"]
        if args.only and key not in args.only:
            continue
        if key.startswith("01"):
            baselines = ["none", "cheap_multi"]
            if key in ("01_02", "01_03"):
                baselines.insert(1, "one_move")
        elif key.startswith("02"):
            baselines = ["preempt_off", "preempt_on"]
            if key == "02_04":
                baselines.append("random_victim")
        else:
            baselines = ["first_fit", "best_fit", "worst_fit"]
        jobs.extend((path, baseline, args.opening_hours) for baseline in baselines)
    if not jobs:
        parser.error("No matching scenario manifests")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(compare_case, jobs))
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
