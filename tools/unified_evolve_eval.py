"""Evaluate an OpenEvolve candidate on synthetic short training windows."""
import ast
import math
from pathlib import Path

from tools.unified_evolve_seed import WeightedPolicy
from tools.unified_scale import fixture
from vmagent.gpu.environment import GpuSchedEnv
from vmagent.gpu.run import make_environment
from vmagent.gpu.scenarios import read_scenario, scene_options


TRAINING = ((8, 921), (14, 1137), (22, 1709))
WINDOW_SEC = 7200


def read_weights(program):
    """Parse only the literal weight tuple. Never import generated candidates."""
    return parse_weights(Path(program).read_text(encoding="utf-8"))


def parse_weights(source):
    if len(source) > 6000:
        raise ValueError("Candidate exceeds 6000 characters")
    tree = ast.parse(source)
    assignments = [item for item in tree.body if isinstance(item, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "WEIGHTS"
                           for target in item.targets)]
    if len(assignments) != 1:
        raise ValueError("Keep exactly one WEIGHTS assignment")
    weights = ast.literal_eval(assignments[0].value)
    if (not isinstance(weights, tuple) or len(weights) != 7
            or any(type(w) not in (int, float) or not -4 <= w <= 8
                   or not math.isfinite(w) for w in weights)):
        raise ValueError("WEIGHTS must be seven finite numeric literals in [-4, 8]")
    return weights


def training_environments(scenario_dirs):
    limits = {"migration_max_plan_moves": 2, "migration_max_total_moves": 16}
    if scenario_dirs:
        for folder in scenario_dirs:
            _, entry = read_scenario(Path(folder)/"scenario.json")
            env, _ = make_environment(entry["nodes"], entry["tasks"],
                                      initial_placement=entry["initial_placement"],
                                      **scene_options(entry), **limits)
            yield env
        return
    for size, seed in TRAINING:
        nodes, tasks, layout = fixture(size, seed, arrivals_per_node=14, seconds=WINDOW_SEC)
        yield GpuSchedEnv(nodes, tasks, clock="fast", initial_placement=layout,
                          measurement_window=(0., WINDOW_SEC), max_sim_time=10800., **limits)


def evaluate_weights(weights, scenario_dirs=(), *, window_cost=False):
    rows = []
    for env in training_environments(scenario_dirs):
        summary = env.run(WeightedPolicy(weights))
        metrics = env.grouped_metrics(summary)
        efficiency = metrics["resource_efficiency"]
        service = metrics["service_quality"]
        cost = metrics["scheduling_cost"]
        # Original experiments counted migration through the follow-up period.
        # For aligned short-window experiments clip both losses to the same window.
        migration = cost["window"]["migration"] if window_cost else cost["migration"]
        capacity = env.total_gpu*(env.measure_end-env.measure_start)
        completion = service["completion_evaluation"]["by_cohort"]["all"]["window_end_completion_rate"] or 0.
        hp_start = service["hp_gpu_start_rate_within_slo"] or 0.
        gpu_start = service["gpu_start_within_300_sec"]["a_gpu_300"] or 0.
        rows.append({
            "resource_efficiency": (efficiency["effective_gpu_ratio"]+efficiency["reserved_cpu_ratio"])/2.,
            "service_quality": .4*hp_start+.3*completion+.3*gpu_start,
            "scheduling_cost": (cost["preemption_loss_gpu_sec_window"]
                                + migration["gpu_pause_accrued_sec"])/capacity,
        })
    metrics = {key: sum(row[key] for row in rows)/len(rows) for key in rows[0]}
    metrics["combined_score"] = (.35*metrics["resource_efficiency"]+.65*metrics["service_quality"]
                                 -.20*metrics["scheduling_cost"])
    return metrics


def evaluate(program_path, scenario_dirs=(), window_cost=False):
    try:
        return evaluate_weights(read_weights(program_path), scenario_dirs, window_cost=window_cost)
    except (ValueError, SyntaxError, TypeError) as exc:
        from openevolve.evaluation_result import EvaluationResult
        return EvaluationResult(metrics={"combined_score": -1.}, artifacts={"error": str(exc)})
