from vmagent.gpu.contract import NodeSpec, TaskSpec
from vmagent.gpu.environment import GpuSchedEnv


def _completion_case(cutoff):
    nodes = [NodeSpec("node", "cluster", "H20", 8, 192)]
    tasks = [
        TaskSpec("initial", 1, 1, ("H20",), 0, 12),
        TaskSpec("warmup", 1, 1, ("H20",), 5, 10),
        TaskSpec("start_boundary", 1, 1, ("H20",), 10, 4),
        TaskSpec("cpu", 0, 1, (), 12, 4),
        TaskSpec("rejected", 9, 1, ("H20",), 15, 10),
        TaskSpec("end_completion", 1, 1, ("H20",), 22, 8, "HP"),
        TaskSpec("after_window", 1, 1, ("H20",), 25, 15, "LP"),
        TaskSpec("end_arrival", 0, 1, (), 30, 1),
    ]
    env = GpuSchedEnv(nodes, tasks, clock="fast", measurement_window=(10, 30),
                      max_sim_time=cutoff, initial_placement={"initial": "node"})
    return env.run()["completion_evaluation"]


def test_arrival_cohort_differs_from_throughput_events():
    report = _completion_case(50)
    all_tasks = report["by_cohort"]["all"]
    assert report["measurement_window_complete"]
    assert report["window_observed_seconds"] == 20
    assert report["jct_followup_until_sec"] == 40
    assert all_tasks["arrived_tasks"] == 5
    assert all_tasks["rejected_tasks"] == 1
    assert all_tasks["jct_completed_tasks"] == 4
    assert all_tasks["jct_unfinished_tasks"] == 0
    assert all_tasks["p95_jct_sec"] == 15
    assert all_tasks["window_end_completed_tasks"] == 3
    assert all_tasks["window_end_completion_rate"] == 3/5
    assert all_tasks["window_completion_events"] == 4
    assert all_tasks["completion_throughput_tasks_per_hour"] == 720
    assert report["by_cohort"]["gpu"]["completion_throughput_tasks_per_hour"] == 540
    assert report["by_cohort"]["cpu_only"]["completion_throughput_tasks_per_hour"] == 180
    assert report["by_cohort"]["hp_gpu"]["window_end_completion_rate"] == 1
    assert report["by_cohort"]["hp_gpu"]["window_completion_events"] == 0
    assert report["by_cohort"]["lp_gpu"]["window_end_completion_rate"] == 0


def test_incomplete_window_keeps_counts_and_conditional_jct():
    report = _completion_case(25)
    all_tasks = report["by_cohort"]["all"]
    assert not report["measurement_window_complete"]
    assert report["window_observed_seconds"] == 15
    assert all_tasks["p95_jct_sec"] == 4
    assert all_tasks["jct_completed_tasks"] == 2
    assert all_tasks["jct_unfinished_tasks"] == 2
    assert all_tasks["rejected_tasks"] == 1
    assert all_tasks["window_end_completed_tasks"] is None
    assert all_tasks["window_end_completion_rate"] is None
    assert all_tasks["window_completion_events"] == 4
    assert all_tasks["completion_throughput_tasks_per_hour"] is None


def test_drain_before_end_preserves_the_nominal_throughput_denominator():
    nodes = [NodeSpec("node", "cluster", "H20", 8, 192)]
    tasks = [TaskSpec(f"t{i}", 0, 1, (), 0, i) for i in range(1, 21)]
    env = GpuSchedEnv(nodes, tasks, clock="fast", measurement_window=(0, 100), max_sim_time=100)
    report = env.run()["completion_evaluation"]
    all_tasks = report["by_cohort"]["all"]
    assert env.end_reason == "drained"
    assert report["window_observed_seconds"] == 20
    assert report["measurement_window_complete"]
    assert all_tasks["p95_jct_sec"] == 19
    assert all_tasks["window_end_completion_rate"] == 1
    assert all_tasks["completion_throughput_tasks_per_hour"] == 720
    assert report["by_cohort"]["gpu"]["p95_jct_sec"] is None
    assert report["by_cohort"]["gpu"]["window_end_completion_rate"] is None
    assert report["by_cohort"]["gpu"]["completion_throughput_tasks_per_hour"] == 0
