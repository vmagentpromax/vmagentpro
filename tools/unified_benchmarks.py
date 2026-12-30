"""Run the HaoRu policy matrix on identical scenario inputs."""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from vmagent.gpu.policies import BUILTIN_POLICIES
from vmagent.gpu.replay import input_fingerprints
from vmagent.gpu.run import environment_stamp, make_environment
from vmagent.gpu.scenarios import read_scenario, scene_options, scenarios


def run_cell(job):
    scene_id, policy, entry, options = job
    mark = time.perf_counter()
    env, _ = make_environment(entry["nodes"], entry["tasks"],
                              initial_placement=entry["initial_placement"], **options)
    summary = env.run(policy)
    metrics = env.grouped_metrics(summary)
    result = {"scene": scene_id, "policy": policy, "wall_sec": time.perf_counter()-mark,
              "nodes": len(env.nodes), "tasks": len(env.tasks), "end_reason": env.end_reason,
              "input_fingerprints": entry.get("input_fingerprints"),
              "options": options, "migration_mode": env.migration_mode, "metrics": metrics}
    if "source_manifest" in entry:
        result["source_manifest"] = str(entry["source_manifest"])
    return result


def comparison_row(result):
    metrics = result["metrics"]
    service = metrics["service_quality"]
    cost = metrics["scheduling_cost"]
    efficiency = metrics["resource_efficiency"]
    completion = service["completion_evaluation"]
    formal = completion["by_cohort"]["all"]
    lp_gpu = completion["by_cohort"]["lp_gpu"]
    gpu_start = service["gpu_start_within_300_sec"]
    # Older archives have only run-wide counts. Leave the corresponding
    # window columns empty rather than implying that no event occurred.
    window_cost = cost.get("window", {})
    window_migration = window_cost.get("migration", {})
    return {"scene": result["scene"], "policy": result["policy"], "nodes": result["nodes"],
            "tasks": result["tasks"], "wall_sec": result["wall_sec"], "end_reason": result["end_reason"],
            "gpu_reserved_ratio": efficiency["reserved_gpu_ratio"],
            "gpu_effective_ratio": efficiency["effective_gpu_ratio"],
            "cpu_reserved_ratio": efficiency["reserved_cpu_ratio"],
            "stranded_gpu_time_ratio": efficiency["fragmentation"]["stranded_gpu_time_ratio"],
            "completed": service["completed"], "rejected": service["rejected"], "unfinished": service["unfinished"],
            "hp_start_within_300": service["hp_gpu_start_rate_within_slo"],
            "gpu_a_300": gpu_start["a_gpu_300"],
            "p95_jct_sec": formal["p95_jct_sec"],
            "preemptions": cost["preemptions"], "preempt_loss_gpu_sec": cost["preemption_loss_gpu_sec_window"],
            "moves": cost["migration"]["completed_count"],
            "migration_gpu_pause_sec": cost["migration"]["gpu_pause_accrued_sec"],
            "measurement_window_complete": completion["measurement_window_complete"],
            "formal_arrived_tasks": formal["arrived_tasks"],
            "window_end_completed_tasks": formal["window_end_completed_tasks"],
            "window_end_completion_rate": formal["window_end_completion_rate"],
            "jct_completed_tasks": formal["jct_completed_tasks"],
            "hp_gpu_slo_cohort": service["hp_gpu_slo_cohort"],
            "gpu_a_300_arrived_gpus": gpu_start["arrived_gpus"],
            "gpu_a_300_deadline_censored_gpus": gpu_start["deadline_censored_gpus"],
            "lp_gpu_arrived_tasks": lp_gpu["arrived_tasks"],
            "lp_gpu_window_end_completion_rate": lp_gpu["window_end_completion_rate"],
            "lp_gpu_jct_completed_tasks": lp_gpu["jct_completed_tasks"],
            "lp_gpu_mean_jct_sec": service["lp_gpu_mean_jct_sec"],
            "window_preemptions": window_cost.get("preemptions"),
            "window_moves": window_migration.get("completed_count"),
            "window_migration_gpu_pause_sec": window_migration.get("gpu_pause_accrued_sec")}


def checked_fingerprints(manifest):
    """Keep unreadable inputs local to the affected cells of the matrix."""
    try:
        return input_fingerprints(manifest), None
    except OSError as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def resume_cells(log_path, expected):
    previous = {}
    # A partial last write can end even in the middle of a UTF-8 character.
    with log_path.open("rb") as handle:
        for line in handle:
            try:
                row = json.loads(line)
                key = row["scene"], row["policy"]
                if expected.get(key) != (row["options"], row["input_fingerprints"]):
                    continue
                comparison_row(row)  # Check that all current report columns can be recovered.
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            previous[key] = row
    return previous


def main():
    available = scenarios()
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--scenes", nargs="+", choices=available)
    selection.add_argument("--scenario-dir", action="append", type=Path,
                           help="Directory with scenario.json and generated inputs. Repeat to compare multiple scenarios.")
    parser.add_argument("--policies", nargs="+", default=["first_fit", "spotgpu", *BUILTIN_POLICIES])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse successful cells with matching options, input files and local policy files")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    policies = [str(Path(p).resolve()) if Path(p).is_file() else p for p in args.policies]
    if args.scenario_dir:
        available = {}
        try:
            for folder in (path.resolve() for path in args.scenario_dir):
                if folder.name in available:
                    parser.error("Scenario directory names must be unique")
                path = folder/"scenario.json"
                _, entry = read_scenario(path)
                entry["source_manifest"] = path
                available[folder.name] = entry
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"Could not load generated scenario: {exc}")
    selected = args.scenes or tuple(available)
    if len(set(selected)) != len(selected) or len(set(policies)) != len(policies):
        parser.error("Scene and policy combinations must be unique")
    policy_inputs = {p: checked_fingerprints({"policy": p}) for p in policies}
    jobs = []
    failures = []
    for scene in selected:
        entry = available[scene]
        scene_inputs, scene_error = checked_fingerprints(entry)
        options = scene_options(entry)
        for policy in policies:
            policy_files, policy_error = policy_inputs[policy]
            if scene_error or policy_error:
                failures.append({"scene": scene, "policy": policy, "error": scene_error or policy_error})
                continue
            inputs = {**scene_inputs, **policy_files}
            jobs.append((scene, policy, {**entry, "input_fingerprints": inputs}, options))
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output/"cells.jsonl"
    expected = {(scene, policy): (json.loads(json.dumps(options)), entry["input_fingerprints"])
                for scene, policy, entry, options in jobs}
    previous = resume_cells(log_path, expected) if args.resume and log_path.is_file() else {}
    results = list(previous.values())
    outstanding = [job for job in jobs if job[:2] not in previous]
    staging_log = log_path.with_suffix(".staging")
    with staging_log.open("w", encoding="utf-8") as output:
        for row in results:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        for row in failures:
            print(f"{row['scene']} {Path(row['policy']).name} {row['error']}", flush=True)
            output.write(json.dumps(row, ensure_ascii=False)+"\n")
    # Only cells.jsonl is resumable. Never show a previous run's summary while
    # the new matrix is incomplete or if every cell fails.
    comparison_path = args.output/"comparison.csv"
    manifest_path = args.output/"matrix_manifest.json"
    comparison_path.unlink(missing_ok=True)
    manifest_path.unlink(missing_ok=True)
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
        with comparison_path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = {"scenes": selected, "policies": policies, "workers": args.workers,
                "cells": len(selected)*len(policies), "succeeded": len(results), "failures": failures,
                "resumed_cells": len(previous),
                "environment": environment_stamp()}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
