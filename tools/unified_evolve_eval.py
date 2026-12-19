"""Evaluate an OpenEvolve candidate on synthetic short training windows."""
import ast
import math
from pathlib import Path

from tools.unified_evolve_seed import WeightedPolicy
from tools.unified_scale import fixture
from vmagent.gpu.environment import GpuSchedEnv


TRAINING = ((8, 921), (14, 1137), (22, 1709))
WINDOW_SEC = 7200


def read_weights(program):
    """Parse only the literal weight tuple. Never import generated candidates."""
    source = Path(program).read_text(encoding="utf-8")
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


def evaluate_weights(weights):
    rows = []
    for size, seed in TRAINING:
        nodes, tasks, layout = fixture(size, seed, arrivals_per_node=14, seconds=WINDOW_SEC)
        env = GpuSchedEnv(nodes, tasks, clock="fast", initial_placement=layout,
                          measurement_window=(0., WINDOW_SEC), max_sim_time=10800.,
                          migration_max_plan_moves=2, migration_max_total_moves=16)
        summary = env.run(WeightedPolicy(weights))
        metrics = env.grouped_metrics(summary)
        efficiency = metrics["resource_efficiency"]
        service = metrics["service_quality"]
        cost = metrics["scheduling_cost"]
        capacity = sum(node.gpu_capacity for node in nodes)*WINDOW_SEC
        completion = service["completion_evaluation"]["by_cohort"]["all"]["window_end_completion_rate"] or 0.
        hp_start = service["hp_gpu_start_rate_within_slo"] or 0.
        gpu_start = service["gpu_start_within_300_sec"]["a_gpu_300"] or 0.
        rows.append({
            "resource_efficiency": (efficiency["effective_gpu_ratio"]+efficiency["reserved_cpu_ratio"])/2.,
            "service_quality": .4*hp_start+.3*completion+.3*gpu_start,
            "scheduling_cost": (cost["preemption_loss_gpu_sec_window"]
                                + cost["migration"]["gpu_pause_accrued_sec"])/capacity,
        })
    metrics = {key: sum(row[key] for row in rows)/len(rows) for key in rows[0]}
    metrics["combined_score"] = (.35*metrics["resource_efficiency"]+.65*metrics["service_quality"]
                                 -.20*metrics["scheduling_cost"])
    return metrics


def evaluate(program_path):
    try:
        return evaluate_weights(read_weights(program_path))
    except (ValueError, SyntaxError, TypeError) as exc:
        from openevolve.evaluation_result import EvaluationResult
        return EvaluationResult(metrics={"combined_score": -1.}, artifacts={"error": str(exc)})
