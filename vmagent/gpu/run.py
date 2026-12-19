"""Run a GPU trace experiment: python -m vmagent.gpu.run --help."""
import argparse
import json
import platform
import sys
from pathlib import Path

from .environment import DEFAULT_NODES, DEFAULT_TASKS, ROOT, GpuSchedEnv, load_initial_placement, load_nodes, load_workload
from .policies import BUILTIN_POLICIES, LEGACY_POLICIES
from .scenarios import DEFAULT_SCENE_ID, scenarios
from .spotgpu import (ABLATIONS, ALIASES, CPU_AWARE_MODES, VARIANTS,
                      VICTIM_PREFIXES, VICTIM_SELECTIONS, variant_override)


def environment_stamp():
    """Record what produced a run.

    CPython 3.12 switched float sum() to Neumaier compensated summation, so the
    last 1-2 ULP of any aggregate differs between interpreters on identical code
    and identical input. Measured: per_model.XPU-A.offered_gpu_ratio is
    1.040616417218244 under 3.11.11 and 1.0406164172182435 under 3.13.14. Without
    this stamp a golden diff across environments looks like a regression.
    """
    return {"python": sys.version.split()[0], "python_implementation": platform.python_implementation(),
            "platform": platform.platform()}


def make_environment(nodes_path, tasks_path, initial_placement=None, **options):
    nodes = load_nodes(nodes_path)
    tasks, metadata = load_workload(tasks_path, compact=True)
    placement = load_initial_placement(initial_placement) if initial_placement else None
    window = options.pop("measurement_window", metadata.get("measurement_window_sec", [0., 120.]))
    for key, actual in [("gpu_capacity", sum(n.gpu_capacity for n in nodes)),
                        ("cpu_capacity_cores", sum(n.cpu_capacity for n in nodes))]:
        if key in metadata and abs(float(metadata[key])-actual) > 1e-7:
            raise ValueError("Task JSON {} disagrees with node inventory".format(key))
    if float(metadata.get("synthetic_cpu_background_cores", 0)) != 0:
        raise ValueError("Use cpu_background_fraction explicitly; nonzero background in task JSON is not silently applied")
    return GpuSchedEnv(nodes, tasks, measurement_window=window, initial_placement=placement,
                       **options), metadata


def main():
    catalog = scenarios()
    parser = argparse.ArgumentParser(description="Timed H20/CPU resource scheduling")
    parser.add_argument("--scene", choices=list(catalog), help=f"numbered scenario (default {DEFAULT_SCENE_ID})")
    parser.add_argument("--nodes", type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--initial-placement", type=Path, default=None,
                        help="CSV/JSON of {pod_id, server_id} already running at t=0; the policy "
                             "does not get to re-place these, which is what makes the "
                             "defragmentation benchmark's starting state survive")
    parser.add_argument("--policy", help=f"Legacy policy, one of {', '.join(BUILTIN_POLICIES)}, "
                                         "a qualified module:Class, or a trusted local Python policy file")
    parser.add_argument("--record-decisions", action="store_true", help="Export replayable decision JSONL (fast clock)")
    parser.add_argument("--proactive-period-sec", type=float)
    parser.add_argument("--proactive-fragmentation-threshold", type=float)
    parser.add_argument("--clock", choices=["realtime", "fast"])
    parser.add_argument("--speed", type=float, default=1., help="realtime simulated seconds per wall-clock second")
    parser.add_argument("--queue-policy", choices=["backfill", "fcfs"])
    parser.add_argument("--measurement-seconds", type=float,
                        help="measurement window length, starting at --measurement-start-seconds")
    parser.add_argument("--measurement-start-seconds", type=float, help="measurement window start")
    parser.add_argument("--max-sim-time", type=float)
    parser.add_argument("--cpu-background-fraction", type=float)
    parser.add_argument("--checkpoint-interval", type=float,
                        help="SpotGPU checkpoint interval in simulated seconds (default 3600)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--migration", choices=["none", "one_move", "cheap_multi", "first_multi"],
                        help="reactive defragmentation mode. 'one_move' is deprecated: it is "
                             "exactly 'cheap_multi --migration-max-plan-moves 1' (verified "
                             "decision-for-decision on 400 random layouts, 160 of which moved "
                             "pods). Kept accepted because archived benchmark tables name it. "
                             "This is NOT the paper's IPC — see migration.py's header")
    parser.add_argument("--migration-plan-time-weight", type=float, default=0.,
                        help="GPU-seconds charged per second of plan duration in cheap_multi")
    parser.add_argument("--migration-two-step-chain", action="store_true",
                        help="allow cheap_multi to make room on a migration destination first")
    parser.add_argument("--migration-gpu-pause-budget", type=float,
                        help="cap committed GPU-seconds of migration pause per run")
    parser.add_argument("--migration-slot-weight", type=float,
                        help="GPU-seconds credited for each extra node able to fit the protected request")
    parser.add_argument("--migration-protected-request", type=float, nargs=2, metavar=("GPU", "CPU"),
                        help="protected request shape for cheap_multi (default: 8 GPUs and 184 CPU cores)")
    parser.add_argument("--migration-protected-gpu-type",
                        help="count only nodes of this GPU type for the protected request")
    parser.add_argument("--migration-max-plan-moves", type=int, default=6)
    parser.add_argument("--migration-max-total-moves", type=int, default=80)
    parser.add_argument("--migration-base-sec", type=float, default=20.)
    parser.add_argument("--migration-per-gpu-sec", type=float, default=8.)
    parser.add_argument("--migration-per-cpu-core-sec", type=float, default=0.1)
    parser.add_argument("--release-source-when", choices=["end", "start"], default="end",
                        help="'end' is make-before-break with the source held through the "
                             "pause, which is what the benchmark archive was produced with")
    parser.add_argument("--no-pause-service", action="store_false", dest="pause_service",
                        help="do not extend the task's finish time by the migration pause")
    parser.add_argument("--no-block-admission", action="store_false", dest="block_admission",
                        help="keep admitting other tasks while a plan is executing")
    parser.add_argument("--no-reserve-destination", action="store_false", dest="reserve_destination",
                        help="break before make: book the destination only when the move lands")
    spotgpu_options = parser.add_argument_group("SpotGPU options and ablation experiments")
    experiment = spotgpu_options.add_mutually_exclusive_group()
    experiment.add_argument("--spotgpu-ablation", choices=ABLATIONS,
                            help="apply an ablation while keeping the selected queue order. "
                                 "paper_baseline combines random victims and packing-only placement")
    experiment.add_argument("--spotgpu-variant", choices=sorted(VARIANTS) + sorted(ALIASES), help=argparse.SUPPRESS)
    spotgpu_options.add_argument("--spotgpu-hp-first-queue", action=argparse.BooleanOptionalAction,
                                 help="try HP GPU tasks before the ordinary queue (default: off)")
    spotgpu_options.add_argument("--spotgpu-victim-selection", choices=VICTIM_SELECTIONS, default=None)
    spotgpu_options.add_argument("--spotgpu-victim-prefix", choices=VICTIM_PREFIXES, default=None,
                                 help="'gpu' is OSDI'26's literal prefix test sum(G_t)>=G_hp. "
                                      "'joint' requires both GPU and CPU (default)")
    spotgpu_options.add_argument("--spotgpu-placement-terms", default=None,
                                 help="comma separated prefix of packing,co_locate,history")
    spotgpu_options.add_argument("--spotgpu-cpu-aware", choices=CPU_AWARE_MODES, default=None,
                                 help="add CPU leftover to the packing term")
    spotgpu_options.add_argument("--no-spotgpu-preemption", action="store_false", dest="spotgpu_preemption",
                                 default=None, help="disable SpotGPU preemption")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    explicit_migration = args.migration
    explicit_inputs = any((args.nodes, args.tasks, args.initial_placement))
    if args.scene and explicit_inputs:
        parser.error("--scene cannot be combined with explicit input files")
    scene_id = args.scene or (None if explicit_inputs else DEFAULT_SCENE_ID)
    preset = {}
    if scene_id:
        if scene_id not in catalog:
            parser.error(f"Scenario {scene_id} is missing")
        entry = catalog[scene_id]
        args.nodes, args.tasks, args.initial_placement = (entry[key] for key in ("nodes", "tasks", "initial_placement"))
        preset = entry["run"]
    args.nodes = args.nodes or DEFAULT_NODES
    args.tasks = args.tasks or DEFAULT_TASKS
    args.output = args.output or ROOT / "outputs/gpu" / (scene_id or "latest")
    defaults = {"policy": "first_fit", "clock": "realtime", "queue_policy": "backfill",
                "measurement_start_seconds": 0., "measurement_seconds": None, "max_sim_time": 600.,
                "cpu_background_fraction": 0., "checkpoint_interval": 3600., "seed": 42, "migration": "none",
                "migration_gpu_pause_budget": None, "migration_slot_weight": 0.,
                "migration_protected_request": (8., 184.), "migration_protected_gpu_type": None}
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, preset.get(key, value))
    if args.policy not in LEGACY_POLICIES:
        args.migration = explicit_migration
    spotgpu = {}
    if args.spotgpu_ablation:
        spotgpu.update(ABLATIONS[args.spotgpu_ablation])
    elif args.spotgpu_variant:
        spotgpu = variant_override(args.spotgpu_variant)
    for key, value in [("victim_selection", args.spotgpu_victim_selection),
                       ("victim_prefix", args.spotgpu_victim_prefix),
                       ("hp_first_queue", args.spotgpu_hp_first_queue),
                       ("placement_cpu_aware", args.spotgpu_cpu_aware),
                       ("preemption", args.spotgpu_preemption)]:
        if value is not None:
            spotgpu[key] = value
    if args.spotgpu_placement_terms is not None:
        spotgpu["placement_terms"] = tuple(part.strip() for part in args.spotgpu_placement_terms.split(",") if part.strip())
    options = dict(clock=args.clock, speed=args.speed, queue_policy=args.queue_policy,
                   proactive_period_sec=args.proactive_period_sec,
                   proactive_fragmentation_threshold=args.proactive_fragmentation_threshold,
                   max_sim_time=args.max_sim_time, cpu_background_fraction=args.cpu_background_fraction,
                   checkpoint_interval=args.checkpoint_interval, seed=args.seed, spotgpu=spotgpu,
                   migration=args.migration, migration_max_plan_moves=args.migration_max_plan_moves,
                   migration_max_total_moves=args.migration_max_total_moves,
                   migration_plan_time_weight=args.migration_plan_time_weight,
                   migration_two_step_chain=args.migration_two_step_chain,
                   migration_gpu_pause_budget=args.migration_gpu_pause_budget,
                   migration_slot_weight=args.migration_slot_weight,
                   migration_protected_request=args.migration_protected_request,
                   migration_protected_gpu_type=args.migration_protected_gpu_type,
                   migration_base_sec=args.migration_base_sec,
                   migration_per_gpu_sec=args.migration_per_gpu_sec,
                   migration_per_cpu_core_sec=args.migration_per_cpu_core_sec,
                   release_source_when=args.release_source_when, pause_service=args.pause_service,
                   block_admission_during_plan=args.block_admission,
                   reserve_destination=args.reserve_destination)
    if args.measurement_seconds is not None:
        options["measurement_window"] = [args.measurement_start_seconds,
                                         args.measurement_start_seconds+args.measurement_seconds]
    try:
        manifest = {"scene_id": scene_id, "nodes": str(args.nodes.resolve()), "tasks": str(args.tasks.resolve()),
                    "initial_placement": str(args.initial_placement.resolve()) if args.initial_placement else None,
                    "policy": str(Path(args.policy).resolve()) if Path(args.policy).is_file() else args.policy,
                    "queue_policy": args.queue_policy, "options": options, "seed": args.seed,
                    "environment": environment_stamp()}
        if args.record_decisions:
            from .replay import input_fingerprints
            manifest["replay_inputs"] = input_fingerprints(manifest)
        env, metadata = make_environment(args.nodes, args.tasks,
                                         initial_placement=args.initial_placement, **options)
        if args.policy == "spotgpu":
            options["spotgpu"] = env.spotgpu
        print("Loaded {} nodes, {} unique pods; clock={}, policy={}".format(len(env.nodes), len(env.tasks), args.clock, args.policy), flush=True)
        try:
            env.run(args.policy, record_decisions=args.record_decisions)
        except KeyboardInterrupt:
            env.stop_requested.set()
            with env.lock:
                env._finish("cancelled")
        if args.record_decisions and manifest["replay_inputs"] != input_fingerprints(manifest):
            raise ValueError("Replay inputs changed during the simulation")
        summary = env.export(args.output)
        env._close_decision_log()
        manifest["workload_metadata"] = metadata
        (args.output/"run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("Results: " + str(args.output.resolve()))
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
