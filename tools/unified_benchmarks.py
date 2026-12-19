"""Run the HaoRu policy matrix on identical scenario inputs."""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from vmagent.gpu.policies import BUILTIN_POLICIES
from vmagent.gpu.run import environment_stamp, make_environment
from vmagent.gpu.scenarios import scenarios


def scene_options(entry):
    preset = entry["run"]
    start = preset.get("measurement_start_seconds", 0.)
    return {"clock": "fast", "queue_policy": preset.get("queue_policy", "backfill"),
            "measurement_window": (start, start+preset["measurement_seconds"]),
            "max_sim_time": preset["max_sim_time"],
            "cpu_background_fraction": preset.get("cpu_background_fraction", 0.),
            "checkpoint_interval": preset.get("checkpoint_interval", 3600.),
            "seed": preset.get("seed", 42)}


def run_cell(job):
    scene_id, policy, entry, options = job
    mark = time.perf_counter()
    env, _ = make_environment(entry["nodes"], entry["tasks"],
                              initial_placement=entry["initial_placement"], **options)
    summary = env.run(policy)
    metrics = env.grouped_metrics(summary)
    return {"scene": scene_id, "policy": policy, "wall_sec": time.perf_counter()-mark,
            "nodes": len(env.nodes), "tasks": len(env.tasks), "end_reason": env.end_reason,
            "options": options, "migration_mode": env.migration_mode, "metrics": metrics}


def comparison_row(result):
    metrics = result["metrics"]
    service = metrics["service_quality"]
    cost = metrics["scheduling_cost"]
    efficiency = metrics["resource_efficiency"]
    return {"scene": result["scene"], "policy": result["policy"], "nodes": result["nodes"],
            "tasks": result["tasks"], "wall_sec": result["wall_sec"], "end_reason": result["end_reason"],
            "gpu_reserved_ratio": efficiency["reserved_gpu_ratio"],
            "gpu_effective_ratio": efficiency["effective_gpu_ratio"],
            "cpu_reserved_ratio": efficiency["reserved_cpu_ratio"],
            "stranded_gpu_time_ratio": efficiency["fragmentation"]["stranded_gpu_time_ratio"],
            "completed": service["completed"], "rejected": service["rejected"], "unfinished": service["unfinished"],
            "hp_start_within_300": service["hp_gpu_start_rate_within_slo"],
            "gpu_a_300": service["gpu_start_within_300_sec"]["a_gpu_300"],
            "p95_jct_sec": service["completion_evaluation"]["by_cohort"]["all"]["p95_jct_sec"],
            "preemptions": cost["preemptions"], "preempt_loss_gpu_sec": cost["preemption_loss_gpu_sec_window"],
            "moves": cost["migration"]["completed_count"],
            "migration_gpu_pause_sec": cost["migration"]["gpu_pause_accrued_sec"]}


def main():
    available = scenarios()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=available, default=tuple(available))
    parser.add_argument("--policies", nargs="+", default=["first_fit", "spotgpu", *BUILTIN_POLICIES])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Keep successful cells with matching scene, policy and options")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    policies = [str(Path(p).resolve()) if Path(p).is_file() else p for p in args.policies]
    jobs = [(scene, policy, available[scene], scene_options(available[scene]))
            for scene in args.scenes for policy in policies]
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output/"cells.jsonl"
    expected = {(scene, policy): options for scene, policy, _, options in jobs}
    if len(expected) != len(jobs):
        parser.error("Scene and policy combinations must be unique")
    previous = {}
    if args.resume and log_path.is_file():
        with log_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a previous process may have stopped during this write
                key = row["scene"], row["policy"]
                if (key in expected and "metrics" in row
                        and row["options"] == json.loads(json.dumps(expected[key]))):
                    previous[key] = row
    results = list(previous.values())
    outstanding = [job for job in jobs if job[:2] not in previous]
    failures = []
    staging_log = log_path.with_suffix(".staging")
    with staging_log.open("w", encoding="utf-8") as output:
        for row in results:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    staging_log.replace(log_path)
    with log_path.open("a", encoding="utf-8") as log:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_cell, job): job[:2] for job in outstanding}
            for future in as_completed(futures):
                scene, policy = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    print(f"{scene} {Path(policy).name} {result['wall_sec']:.1f}s {result['end_reason']}",
                          flush=True)
                except Exception as exc:
                    result = {"scene": scene, "policy": policy, "error": f"{type(exc).__name__}: {exc}"}
                    failures.append(result)
                    print(f"{scene} {Path(policy).name} {result['error']}", flush=True)
                log.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+"\n")
                log.flush()
    rows = [comparison_row(item) for item in sorted(results, key=lambda r: (r["scene"], r["policy"]))]
    if rows:
        with (args.output/"comparison.csv").open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = {"scenes": args.scenes, "policies": policies, "workers": args.workers,
                "cells": len(jobs), "succeeded": len(results), "failures": failures,
                "resumed_cells": len(previous),
                "environment": environment_stamp()}
    (args.output/"matrix_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
