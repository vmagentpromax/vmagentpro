"""Compare fixed-input baselines in a numbered suite, using formal arrival cohorts.

One row per (scenario, baseline). The columns come in two blocks, in this order: the
three that a preemption result is read from, then the diagnostics that explain them.
See `GpuSchedEnv.main_metrics` for what each one means and why the denominators are
chosen the way they are.
"""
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
from vmagent.gpu.spotgpu import ABLATIONS


def hours(seconds):
    """Empty cell, not a zero, when the window had no sample to average over."""
    return "" if seconds is None else round(seconds/3600., 4)


def pct(fraction):
    return "" if fraction is None else round(100*fraction, 3)


def compare_case(job):
    path, preset, opening_hours, hp_first_queue = job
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
        ablation = "no_preempt" if preset == "preempt_off" else preset
        options["spotgpu"] = {**ABLATIONS.get(ablation, {}), "hp_first_queue": hp_first_queue}
    else:
        policy = preset
    env, _ = make_environment(inputs["nodes"], inputs["tasks"], inputs["initial_placement"], **options)
    summary = env.run(policy)
    main = env.main_metrics()
    first = {}
    for event in env.events:
        if event["event"] == "start":
            first.setdefault(event["pod_id"], event["time_sec"])
    # The defragmentation suite is judged on the 4+ GPU arrivals of the opening wave,
    # which is a property of the scenario manifest rather than of any policy, so this
    # cohort lives here instead of in the engine.
    opening_last_arrival = manifest.get("evaluation", {}).get("opening_wave_last_arrival_sec")
    opening_large = [task for task in env.tasks if task.gpu >= 4
                     and task.pod_id not in env.initial_placement
                     and start <= task.submit_time < end
                     and (task.submit_time <= opening_last_arrival if opening_last_arrival is not None
                          else task.metadata.get("arrival_source") == "benchmark_opening_wave")]
    opening_waits = sorted(first[task.pod_id] - task.submit_time for task in opening_large
                           if task.pod_id in first)
    row = {"scene": manifest["id"], "baseline": preset, "hp_first_queue": int(hp_first_queue),
           "measurement_end_sec": end, "end_reason": summary["end_reason"],
           # --- main table ---
           "hp_gpu_start_rate_within_300s_pct": pct(main["hp_gpu_start_rate_within_slo"]),
           "lp_gpu_mean_jct_hours": hours(main["lp_gpu_mean_jct_sec"]),
           "preemption_loss_gpu_hours_window": round(main["preemption_loss_gpu_hours_window"], 3),
           # --- what the three columns above hide ---
           # `hp_gpu_started` counts first starts over the whole HP GPU cohort, while the
           # rate is judged on the mature subset, so both denominators have to be on the
           # row or the two numbers invite being subtracted from each other.
           "hp_gpu_cohort": main["hp_gpu_cohort"],
           "hp_gpu_slo_cohort": main["hp_gpu_slo_cohort"],
           "hp_gpu_slo_missed": main["hp_gpu_slo_missed"],
           "hp_gpu_started": main["hp_gpu_started"],
           "hp_gpu_response_p95_hours": hours(main["hp_gpu_response_p95_sec"]),
           "lp_gpu_cohort": main["lp_gpu_cohort"], "lp_gpu_completed": main["lp_gpu_completed"],
           # A cut run leaves cohort members that never arrived; without this the window
           # end completion rate cannot be told apart from "started and did not finish".
           "lp_gpu_not_arrived": main["lp_gpu_not_arrived"],
           "observation_horizon_sec": main["observation_horizon_sec"],
           "lp_gpu_completion_rate_pct": pct(main["lp_gpu_completion_rate_at_cutoff"]),
           "gpu_response_p95_hours": hours(main["gpu_response_p95_sec"]),
           "cpu_only_response_p95_hours": hours(main["cpu_only_response_p95_sec"]),
           "evictions": main["evictions"], "lossy_evictions": main["lossy_evictions"],
           "evicted_task_count": main["evicted_task_count"],
           "repeatedly_evicted_task_count": main["repeatedly_evicted_task_count"],
           "background_preemptions": main["background_evictions"],
           "preemption_loss_gpu_hours_full": round(main["preemption_loss_gpu_sec_full"]/3600., 3),
           "gpu_effective_pct": pct(summary["effective_gpu_ratio"]),
           "cpu_reserved_pct": pct(summary["reserved_cpu_ratio"]),
           "peak_queue": summary["peak_queue_length"],
           "completed": summary["completed"], "rejected": summary["rejected"],
           "unfinished": summary["unfinished"],
           # The defragmentation result is read on this cohort, and its P95 only ever
           # describes the pods that started, so the ones that never did stay on the row.
           "opening_large_gpu_n": len(opening_large),
           "opening_large_gpu_not_started": len(opening_large) - len(opening_waits),
           "opening_large_gpu_p95_response_hours": (hours(percentile_nearest_rank(opening_waits, .95))
                                                    if opening_waits else ""),
           "moves": summary["migration"]["completed_count"],
           "gpu_pause_seconds": round(summary["migration"]["gpu_pause_sec"], 3)}
    evaluation = summary["defragmentation_evaluation"]
    capacity = evaluation["protected_capacity"]
    evaluated_gpu = evaluation["gpu_start"]
    a_gpu = evaluated_gpu["a_gpu_300"]
    row.update(
        a_gpu_300_pct="" if a_gpu is None else round(100*a_gpu, 3),
        a_gpu_arrived_gpus=evaluated_gpu["arrived_gpus"],
        a_gpu_started_within_300_gpus=evaluated_gpu["started_within_300_gpus"],
        a_gpu_deadline_censored_gpus=evaluated_gpu["deadline_censored_gpus"],
        high_cpu_8_gpu_deadline_censored_tasks=evaluation["high_cpu_8_gpu_start"]["deadline_censored_tasks"],
        w_new_gpu_seconds=round(evaluation["w_new_gpu_seconds"], 3),
        w_new_observed_sec=evaluation["w_new_observed_sec"],
        c_pause_gpu_seconds=round(evaluation["c_pause_gpu_seconds"], 3),
        pause_elapsed_gpu_seconds=round(evaluation["pause_elapsed_gpu_seconds"], 3),
        migration_gpu_pause_budget=summary["migration"].get("gpu_pause_budget_sec", ""),
        protected_request_gpus=capacity["request_gpu"],
        protected_request_cpu=capacity["request_cpu"],
        protected_gpu_type=capacity["gpu_type"],
        protected_capacity_mean_nodes=capacity["mean_available_nodes"],
        protected_capacity_last_measured_nodes=capacity["available_nodes_last_measured_interval"],
        protected_capacity_node_seconds=round(capacity["node_seconds"], 3),
        evaluation_observed_sec=evaluation["observed_measurement_sec"],
    )
    for size in ("1", "2", "4", "8"):
        stats = evaluation["gpu_start_by_request_gpus"].get(size, {})
        ratio = stats.get("a_gpu_300")
        row[f"a_gpu_{size}_card_300_pct"] = "" if ratio is None else round(100*ratio, 3)
        row[f"a_gpu_{size}_card_deadline_censored_gpus"] = stats.get("deadline_censored_gpus", 0)
    for reason, seconds in evaluation["gpu_wait_task_seconds"].items():
        row[f"gpu_wait_{reason}_task_seconds"] = round(seconds, 3)
        row[f"high_cpu_8_gpu_wait_{reason}_task_seconds"] = round(
            evaluation["high_cpu_8_gpu_wait_task_seconds"][reason], 3)
    completion = summary["completion_evaluation"]
    row["completion_measurement_window_complete"] = completion["measurement_window_complete"]
    row["completion_window_observed_sec"] = completion["window_observed_seconds"]
    row["jct_followup_until_sec"] = completion["jct_followup_until_sec"]
    for name, metrics in completion["by_cohort"].items():
        for key, value in metrics.items():
            if key == "window_end_completion_rate":
                row[f"{name}_window_end_completion_pct"] = "" if value is None else round(100*value, 3)
            else:
                row[f"{name}_{key}"] = round(value, 3) if isinstance(value, float) else value
    print(f'{manifest["id"]} {preset}: {summary["end_reason"]}, '
          f'HP 300s启动率={row["hp_gpu_start_rate_within_300s_pct"]}% '
          f'(分母{row["hp_gpu_slo_cohort"]}), LP JCT={row["lp_gpu_mean_jct_hours"]}h '
          f'(窗末完成{row["lp_gpu_completion_rate_pct"]}%), '
          f'窗口抢占损失={row["preemption_loss_gpu_hours_window"]}GPU·h, '
          f'HP首响P95={row["hp_gpu_response_p95_hours"]}h, '
          f'CPU-only P95={row["cpu_only_response_p95_hours"]}h, '
          f'背景驱逐={row["background_preemptions"]}, '
          f'opening 4+ GPU P95={row["opening_large_gpu_p95_response_hours"]}h', flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "scenarios")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--opening-hours", type=float, help="optional measured prefix for opening-wave checks")
    parser.add_argument("--spotgpu-hp-first-queue", action="store_true",
                        help="try HP GPU tasks first in every SpotGPU comparison group (default: off)")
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
        jobs.extend((path, baseline, args.opening_hours, args.spotgpu_hp_first_queue) for baseline in baselines)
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
