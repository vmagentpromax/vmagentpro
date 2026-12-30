from vmagent.gpu.contract import NodeSpec, TaskSpec
from vmagent.gpu.environment import GpuSchedEnv


def test_two_step_chain_checks_the_entire_budget_before_moving():
    nodes = [NodeSpec(node, "cluster", "H20", 8, 192) for node in "ABC"]
    tasks = [
        TaskSpec("a4", 4, 20, ("H20",), 0, 1000),
        TaskSpec("b1", 1, 20, ("H20",), 0, 1000),
        TaskSpec("b4_locked", 4, 20, ("H20",), 0, 1000, metadata={"migratable": False}),
        TaskSpec("c7_locked", 7, 20, ("H20",), 0, 1000, metadata={"migratable": False}),
        TaskSpec("high", 8, 192, ("H20",), 1, 10),
    ]
    placement = {"a4": "A", "b1": "B", "b4_locked": "B", "c7_locked": "C"}
    for chain_enabled, budget, expected_moves in [(False, 246, []), (True, 245, []),
                                                  (True, 246, ["b1", "a4"])]:
        env = GpuSchedEnv(nodes, tasks, clock="fast", max_sim_time=300, migration="cheap_multi",
                         initial_placement=placement, migration_two_step_chain=chain_enabled,
                         migration_plan_time_weight=1, migration_gpu_pause_budget=budget)
        migration = env.run()["migration"]
        assert [event["pod_id"] for event in env.events
                if event["event"] == "migration_start"] == expected_moves
        assert migration["gpu_pause_sec"] == (246 if expected_moves else 0)
        assert env.records["high"]["start_time_sec"] == (85 if expected_moves else None)
        if expected_moves:
            assert [env.records[pid]["server_id"] for pid in ("b1", "a4", "high")] == ["C", "B", "A"]


def test_live_chain_checks_each_landing_time_before_offering_the_first_move():
    nodes = [NodeSpec(node, "cluster", "H20", 8, 192) for node in "ABC"]
    placement = {"a4": "A", "b1": "B", "b4_locked": "B", "c7_locked": "C"}
    # The two moves would land at t=31 and t=85. A live task must still
    # be running when its move lands, including time spent waiting its turn.
    for first_end, second_end, expected in [(20, 1000, "wait"), (31, 1000, "wait"),
                                            (1000, 85, "wait"), (1000, 86, "migrate")]:
        tasks = [
            TaskSpec("a4", 4, 20, ("H20",), 0, second_end),
            TaskSpec("b1", 1, 20, ("H20",), 0, first_end),
            TaskSpec("b4_locked", 4, 20, ("H20",), 0, 1000, metadata={"migratable": False}),
            TaskSpec("c7_locked", 7, 20, ("H20",), 0, 1000, metadata={"migratable": False}),
            TaskSpec("high", 8, 192, ("H20",), 1, 10),
        ]
        env = GpuSchedEnv(nodes, tasks, clock="fast", max_sim_time=300, migration="cheap_multi",
                          initial_placement=placement, migration_two_step_chain=True, pause_service=False)
        env.start_policy("unified_cost_aware")
        assert env.next_decision().time_sec == 1
        # Fail at the first choice, before an invalid move can repeat forever.
        assert env.apply_decision().kind == expected
        env.finish_policy()
        assert env.current_time == 300
        assert all(event["event"] != "migration_chain_invalidated" for event in env.events)
        if expected == "migrate":
            assert env.migration_completed_moves == 2
            assert env.records["high"]["start_time_sec"] == 85


def test_live_multi_move_checks_the_serial_delay_for_each_pod():
    nodes = [NodeSpec(node, "cluster", "H20", 4, 32) for node in "AB"]
    tasks = [
        TaskSpec("a", 1, 2, ("H20",), 0, 100),
        TaskSpec("b", 1, 2, ("H20",), 0, 16),
        TaskSpec("locked", 2, 2, ("H20",), 0, 100, metadata={"migratable": False}),
        TaskSpec("high", 4, 4, ("H20",), 1, 5),
    ]
    for policy in ("unified_cost_aware", "first_fit"):
        env = GpuSchedEnv(nodes, tasks, clock="fast", migration="cheap_multi",
                          initial_placement={"a": "A", "b": "A", "locked": "B"},
                          migration_base_sec=10., migration_per_gpu_sec=0., migration_per_cpu_core_sec=0.,
                          pause_service=False)
        env.run(policy)
        # b can outlast one move but would finish before the second move lands.
        starts = [(event["pod_id"], event["time_sec"]) for event in env.events
                  if event["event"] == "migration_start"]
        assert starts == [("a", 16)]
        assert env.records["high"]["start_time_sec"] == 26


def test_capacity_score_preserves_a_slot_when_the_budget_allows():
    nodes = [NodeSpec(node, "cluster", "H20", 8, 192) for node in "ABCD"]
    tasks = [
        TaskSpec("a", 1, 140, ("H20",), 0, 1000),
        TaskSpec("b", 2, 120, ("H20",), 0, 1000),
        TaskSpec("c_locked", 0, 8, (), 0, 1000, metadata={"migratable": False}),
        TaskSpec("d_locked", 5, 60, ("H20",), 0, 1000, metadata={"migratable": False}),
        TaskSpec("request", 4, 192, ("H20",), 1, 10),
    ]
    placement = {"a": "A", "b": "B", "c_locked": "C", "d_locked": "D"}
    for weight, budget, expected_pod in [(0, None, "a"), (100, None, "b"), (100, 60, "a")]:
        env = GpuSchedEnv(nodes, tasks, clock="fast", max_sim_time=300, migration="cheap_multi",
                         initial_placement=placement, migration_plan_time_weight=1,
                         migration_slot_weight=weight, migration_gpu_pause_budget=budget)
        env.run()
        assert [event["pod_id"] for event in env.events
                if event["event"] == "migration_start"] == [expected_pod]
