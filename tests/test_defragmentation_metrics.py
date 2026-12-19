import pytest

from vmagent.gpu.contract import NodeSpec, TaskSpec
from vmagent.gpu.environment import GpuSchedEnv


def direct_case(window, cutoff=400):
    nodes = [NodeSpec(node, "cluster", "H20", 8, 192) for node in ("A", "B")]
    tasks = [
        TaskSpec("locked", 4, 20, ("H20",), 0, 500, metadata={"migratable": False}),
        TaskSpec("new4", 4, 20, ("H20",), 1, 200),
        TaskSpec("high", 8, 184, ("H20",), 2, 30),
    ]
    env = GpuSchedEnv(nodes, tasks, clock="fast", max_sim_time=cutoff,
                      measurement_window=window, initial_placement={"locked": "B"},
                      migration="cheap_multi")
    return env.run()["defragmentation_evaluation"]


def test_new_work_deducts_migration_pause_and_initial_work():
    stats = direct_case((0, 100))
    assert stats["gpu_start"]["a_gpu_300"] == 1
    assert stats["gpu_start_by_request_gpus"]["4"]["arrived_gpus"] == 4
    assert stats["high_cpu_8_gpu_start"]["arrived_gpus"] == 8
    assert stats["w_new_gpu_seconds"] == 420
    assert stats["c_pause_gpu_seconds"] == stats["pause_elapsed_gpu_seconds"] == 216
    assert stats["protected_capacity"]["node_seconds"] == 15
    assert stats["protected_capacity"]["mean_available_nodes"] == pytest.approx(.15)
    assert stats["gpu_wait_task_seconds"]["gpu_capacity_shortage"] == 54


def test_migration_crossing_window_keeps_its_full_committed_cost():
    stats = direct_case((2, 30))
    assert stats["gpu_start"]["arrived_gpus"] == 8
    # The arrival counts even though its on-time first start is after the window.
    assert stats["gpu_start"]["a_gpu_300"] == 1
    assert stats["w_new_gpu_seconds"] == 0
    assert stats["c_pause_gpu_seconds"] == 216
    assert stats["pause_elapsed_gpu_seconds"] == 112
    assert stats["observed_measurement_sec"] == stats["w_new_observed_sec"] == 28


def test_truncated_deadlines_are_reported_with_weighted_start_rate():
    stats = direct_case((0, 30), cutoff=20)
    assert stats["gpu_start"]["a_gpu_300"] == pytest.approx(1/3)
    assert stats["gpu_start"]["deadline_censored_gpus"] == 8
    assert stats["w_new_gpu_seconds"] == 4
    assert stats["pause_elapsed_gpu_seconds"] == 72
    assert stats["c_pause_gpu_seconds"] == 216


def test_fragmentation_wait_requires_total_capacity_and_resets():
    nodes = [NodeSpec(node, "cluster", "H20", 8, 192) for node in ("A", "B", "C")]
    tasks = [TaskSpec("a4", 4, 20, ("H20",), 0, 1000),
             TaskSpec("b5", 5, 20, ("H20",), 0, 1000),
             TaskSpec("c7", 7, 20, ("H20",), 0, 1000),
             TaskSpec("high", 8, 184, ("H20",), 1, 10)]
    env = GpuSchedEnv(nodes, tasks, clock="fast", max_sim_time=200, measurement_window=(0, 200),
                      initial_placement={"a4": "A", "b5": "B", "c7": "C"})
    stats = env.run()["defragmentation_evaluation"]
    assert stats["gpu_wait_task_seconds"]["fragmentation"] == 199
    assert stats["high_cpu_8_gpu_wait_task_seconds"]["fragmentation"] == 199
    assert stats["gpu_wait_task_seconds"]["gpu_capacity_shortage"] == 0
    assert stats["high_cpu_8_gpu_start"]["deadline_censored_tasks"] == 1
    assert stats["protected_capacity"]["mean_available_nodes"] == 0
    assert env.run()["defragmentation_evaluation"] == stats
