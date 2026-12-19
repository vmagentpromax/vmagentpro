import json
import tempfile
import unittest
from pathlib import Path

from vmagent.gpu.compare import diff_summaries
from vmagent.gpu.environment import GpuSchedEnv, NodeSpec, TaskSpec
from vmagent.gpu.policies import load_policy
from vmagent.gpu.replay import fork, input_fingerprints, restore
from vmagent.gpu.run import make_environment


def fragmented_env(**options):
    nodes = [NodeSpec(sid, "c", "H20", 4., 8.) for sid in ("a", "b")]
    tasks = [TaskSpec("left", 2., 2., ("H20",), 0., 30., "LP"),
             TaskSpec("right", 2., 2., ("H20",), 0., 30., "LP"),
             TaskSpec("large", 4., 4., ("H20",), 10., 10., "HP")]
    settings = {"clock": "fast", "initial_placement": {"left": "a", "right": "b"},
                "migration_base_sec": 2., "migration_per_gpu_sec": 0., "migration_per_cpu_core_sec": 0.,
                "measurement_window": (0., 40.)}
    return GpuSchedEnv(nodes, tasks, **dict(settings, **options))


class UnifiedSchedulingTests(unittest.TestCase):
    def test_unified_strategy_compares_migration_preemption_and_wait(self):
        env = fragmented_env()
        env.start_policy("Unified-Cost-Aware")
        context = env.next_decision()
        self.assertEqual(context.time_sec, 10.)
        self.assertEqual({a.kind for a in context.actions}, {"preempt", "migrate", "wait"})
        self.assertEqual(context.nodes[0].lp, 1)
        self.assertEqual(context.running[0].uncheckpointed_sec, 10.)
        self.assertEqual([p.pod_id for p in context.waiting], ["large"])
        action = env.apply_decision()
        self.assertEqual((action.kind, action.gpu_cost_sec), ("migrate", 4.))
        env.finish_policy()
        self.assertEqual(env.records["large"]["start_time_sec"], 12.)
        self.assertEqual(env.grouped_metrics()["scheduling_cost"]["migration"]["completed_count"], 1)
        self.assertEqual(len([event for event in env.events if event["event"] == "migration_complete"]), 1)

    def test_cost_aware_picks_preemption_for_expensive_migration(self):
        env = fragmented_env(migration_base_sec=30.)
        result = env.run("unified_cost_aware")
        self.assertEqual(result["preemptions"], 1)
        self.assertEqual(env.records["large"]["start_time_sec"], 10.)
        self.assertEqual(result["wasted_gpu_sec"], 20.)

    def test_youngest_and_min_victims_choose_different_victims(self):
        node = NodeSpec("a", "c", "H20", 8., 16.)
        tasks = [TaskSpec("old", 4., 4., ("H20",), 0., 80., "LP")]
        tasks += [TaskSpec(f"young_{i}", 1., 1., ("H20",), 1., 80., "LP") for i in range(4)]
        tasks.append(TaskSpec("high", 4., 4., ("H20",), 5., 10., "HP"))
        for policy, expected in (
            ("youngest_first", tuple(f"young_{i}" for i in range(4))),
            ("min_victims", ("old",)),
        ):
            with self.subTest(policy=policy):
                env = GpuSchedEnv([node], tasks, clock="fast")
                env.start_policy(policy)
                context = env.next_decision()
                while context.time_sec < 5.:
                    env.apply_decision()
                    context = env.next_decision()
                self.assertEqual(env.apply_decision().victims, expected)

    def test_completed_migration_pause_is_excluded_from_checkpoint_progress(self):
        env = fragmented_env()
        env.start_policy("unified_cost_aware")
        env.next_decision()
        selected = env.apply_decision()
        env.next_decision()
        moved = selected.moves[0].pod_id
        self.assertEqual(env.current_time, 12.)
        self.assertEqual(env._elapsed_service(moved), 10.)
        self.assertEqual(env._spotgpu_victim_cost(moved), 20.)

    def test_periodic_migration_runs_without_a_blocked_request(self):
        node = lambda sid: NodeSpec(sid, "c", "H20", 4., 8.)
        tasks = [TaskSpec(pid, 2., 2., ("H20",), 0., 30., "LP") for pid in ("a", "b")]
        env = GpuSchedEnv([node("a"), node("b")], tasks, clock="fast",
                          initial_placement={"a": "a", "b": "b"}, proactive_period_sec=5.)
        env.start_policy("proactive_periodic")
        context = env.next_decision()
        self.assertEqual((context.time_sec, context.request), (5., None))
        self.assertEqual(env.apply_decision().kind, "migrate")
        env.finish_policy()
        self.assertEqual(env.migration_completed_moves, 1)

    def test_dynamic_policy_loads_and_selects_an_alternative(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"user_policy.py"
            path.write_text("from vmagent.gpu.policies import SchedulingPolicy\n"
                            "class Policy(SchedulingPolicy):\n"
                            "    def score(self, context, action):\n"
                            "        return {'place': 0, 'wait': 1, 'preempt': 2, 'migrate': 3}[action.kind]\n",
                            encoding="utf-8")
            self.assertEqual(type(load_policy(path)).__name__, "Policy")
            env = fragmented_env()
            env.run(path)
            self.assertEqual(env.records["large"]["start_time_sec"], 30.)

    def test_same_action_replays_and_other_action_branches(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            nodes, tasks, layout = folder/"nodes.csv", folder/"tasks.csv", folder/"layout.csv"
            nodes.write_text("server_id,cluster_id,gpu_spec_public,gpu_count,cpu_capacity_cores\n"
                             "a,c,H20,4,8\nb,c,H20,4,8\n", encoding="utf-8")
            tasks.write_text("pod_id,gpu_spec_public,gpu_request,cpu_request_cores,submit_time_sec,"
                             "service_sec,priority_class\nleft,H20,2,2,0,30,LP\nright,H20,2,2,0,30,LP\n"
                             "large,H20,4,4,10,10,HP\n", encoding="utf-8")
            layout.write_text("pod_id,server_id\nleft,a\nright,b\n", encoding="utf-8")
            opts = {"clock": "fast", "measurement_window": [0, 40], "migration_base_sec": 2,
                    "migration_per_gpu_sec": 0, "migration_per_cpu_core_sec": 0}
            policy = "unified_cost_aware"
            env, _ = make_environment(nodes, tasks, initial_placement=layout, **opts)
            env.run(policy, record_decisions=True)
            baseline = env.export(folder)
            env._close_decision_log()
            manifest = {"nodes": str(nodes), "tasks": str(tasks), "initial_placement": str(layout),
                        "policy": policy, "options": opts}
            manifest["replay_inputs"] = input_fingerprints(manifest)
            (folder/"run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            before, _, row = restore(folder, decision_id=0)
            self.assertEqual(before.current_time, 10.)
            between, _, _ = restore(folder, time_sec=11.)
            self.assertEqual(between.current_time, 11.)
            self.assertIsNotNone(between.migration_current)
            same = fork(folder, 0, row["selected"], folder/"same")
            self.assertEqual(diff_summaries(baseline, same), [])
            alternate = fork(folder, 0, 0, folder/"alternate")
            self.assertEqual(alternate["preemptions"], 1)
            self.assertEqual(alternate["migration"]["count"], 0)
            self.assertEqual(before.decision_count, 0)


if __name__ == "__main__":
    unittest.main()
