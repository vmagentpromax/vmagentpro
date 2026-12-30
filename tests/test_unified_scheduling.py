import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.unified_evolve_eval import evaluate
from vmagent.gpu.compare import diff_summaries
from vmagent.gpu.environment import GpuSchedEnv, NodeSpec, TaskSpec
from vmagent.gpu.policies import UnifiedCostAware, load_policy
from vmagent.gpu.replay import checkpoint_data, fork, input_fingerprints, restore, resume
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
    def test_compare_backfill_can_offer_all_four_actions_at_one_decision(self):
        class JointPolicy(UnifiedCostAware):
            compare_backfill = True

        def start(policy, queue="backfill"):
            setup = fragmented_env()
            small = TaskSpec("small", 1., 1., ("H20",), 10., 3., "LP")
            env = GpuSchedEnv(setup.nodes, [*setup.tasks, small], clock="fast", queue_policy=queue,
                              initial_placement=setup.initial_placement)
            env.start_policy(policy, record_decisions=True)
            self.addCleanup(env._close_decision_log)
            return env, env.next_decision()

        for kind in ("place", "preempt", "migrate", "wait"):
            with self.subTest(kind=kind):
                env, context = start(JointPolicy())
                self.assertEqual({a.kind for a in context.actions}, {"place", "preempt", "migrate", "wait"})
                self.assertEqual(context.request.pod_id, "large")
                self.assertEqual(context.backfill_request.pod_id, "small")
                index = next(i for i, a in enumerate(context.actions) if a.kind == kind)
                chosen = env.apply_decision(index)
                self.assertEqual(chosen.pod_id, "small" if kind == "place" else "large")
                self.assertEqual(env.finish_policy()["completed"], 4)
                env._decision_log.seek(0)
                row = json.loads(env._decision_log.readline())
                self.assertEqual(row["backfill_request"]["pod_id"], "small")
                self.assertEqual(row["selected"], index)
        _, regular = start(UnifiedCostAware())
        self.assertEqual({a.kind for a in regular.actions}, {"place", "wait"})
        _, strict = start(JointPolicy(), "fcfs")
        self.assertNotIn("place", [a.kind for a in strict.actions])

    def test_evolution_can_count_only_migration_pause_inside_the_training_window(self):
        seed = Path(__file__).resolve().parents[1]/"tools"/"unified_evolve_seed.py"
        # Moving two GPUs from t=10 to t=12 overlaps the window for one second.
        for window_cost, expected in ((True, 2.), (False, 4.)):
            env = fragmented_env(measurement_window=(0., 11.))
            with patch("tools.unified_evolve_eval.training_environments", return_value=[env]):
                metrics = evaluate(seed, window_cost=window_cost)
            self.assertAlmostEqual(metrics["scheduling_cost"], expected/(8*11))

    def test_placement_baselines_agree_with_recorded_candidate_scores(self):
        # Each node has 8 cards and 32 cores. The tuples describe free resources.
        cases = [
            ("fgd", (4, 8), (6, 12), (2, 4), "b"),
            ("tetris", (8, 16), (4, 32), (4, 4), "a"),
            ("tetris", (8, 16), (4, 32), (1, 16), "b"),
        ]
        for policy, left, right, request, expected in cases:
            with self.subTest(policy=policy, request=request):
                nodes = [NodeSpec(sid, "c", "H20", 8., 32.) for sid in ("a", "b")]
                tasks = [TaskSpec(sid, 8-gpu, 32-cpu, ("H20",), 0., 30., "LP")
                         for sid, (gpu, cpu) in zip(("a", "b"), (left, right))]
                tasks.append(TaskSpec("new", *request, ("H20",), 1., 5., "HP"))
                env = GpuSchedEnv(nodes, tasks, clock="fast", initial_placement={"a": "a", "b": "b"})
                env.run(policy)
                self.assertEqual(env.records["new"]["server_id"], expected)
                env.start_policy(policy)
                context = env.next_decision()
                self.assertEqual([a.server_id for a in context.actions if a.kind == "place"], ["a", "b"])
                self.assertEqual(env.apply_decision().server_id, expected)

    def test_checkpoint_between_events_includes_open_runs_and_migration(self):
        env = fragmented_env()
        env.start_policy("unified_cost_aware")
        self.assertIsNone(env.next_decision(until=5.))
        group = env.grouped_metrics()["by_task_group"]["gpu"]
        self.assertEqual(group["resource_efficiency"]["reserved_gpu_ratio"], .5)
        env.next_decision()
        self.assertEqual(env.apply_decision().kind, "migrate")
        self.assertIsNone(env.next_decision(until=11.))
        metrics = env.grouped_metrics()
        gpu = metrics["by_task_group"]["gpu"]
        for result in (metrics, gpu):
            self.assertAlmostEqual(result["resource_efficiency"]["reserved_gpu_ratio"], 46/88)
            self.assertAlmostEqual(result["resource_efficiency"]["effective_gpu_ratio"], 42/88)
            cost = result["scheduling_cost"]
            self.assertEqual(cost["migration"]["gpu_pause_accrued_sec"], 2.)
            self.assertEqual(cost["window"]["migration"]["gpu_pause_accrued_sec"], 2.)
        self.assertEqual(env.events[-1]["time_sec"], 10.)

    def test_realtime_projection_matches_checkpoint_without_accumulating_twice(self):
        env = fragmented_env(clock="realtime", measurement_window=(3., 10.5))
        env.start_policy("unified_cost_aware")
        with patch("vmagent.gpu.metrics.time.monotonic", return_value=env.wall_start+10.):
            env.next_decision()
            self.assertEqual(env.apply_decision().kind, "migrate")
        with patch("vmagent.gpu.metrics.time.monotonic", return_value=env.wall_start+11.):
            snapshot = env.summary()
            self.assertEqual(snapshot, env.summary())
            self.assertEqual(env.current_time, 10.)
            self.assertEqual(env.migration_pause_accrued, 0.)
            self.assertEqual(env.model_gpu_area["H20"], 28.)
            self.assertEqual(sum(env.defrag_wait_seconds.values()), 0.)
        reference = fragmented_env(measurement_window=(3., 10.5))
        reference.start_policy("unified_cost_aware")
        reference.next_decision()
        reference.apply_decision()
        reference.next_decision(until=11.)
        self.assertEqual(env.grouped_metrics(snapshot), reference.grouped_metrics())
        self.assertEqual(snapshot["defragmentation_evaluation"],
                         reference.summary()["defragmentation_evaluation"])
        self.assertEqual(snapshot["migration"]["gpu_pause_accrued_sec"], 2.)
        self.assertEqual(snapshot["defragmentation_evaluation"]["pause_elapsed_gpu_seconds"], 1.)

    def test_realtime_slo_and_reservations_use_the_sample_time(self):
        node = NodeSpec("a", "c", "H20", 4., 8.)
        task = TaskSpec("hp", 2., 2., ("H20",), 0., 500., "HP")
        env = GpuSchedEnv([node], [task], clock="realtime", speed=2., measurement_window=(0., 500.))
        env.start_policy("unified_first_fit")
        env.next_decision()
        env.apply_decision()
        with patch("vmagent.gpu.metrics.time.monotonic", return_value=env.wall_start+150.):
            metrics = env.grouped_metrics()
        for result in (metrics, metrics["by_task_group"]["hp_gpu"]):
            self.assertEqual(result["service_quality"]["hp_gpu_start_rate_within_slo"], 1.)
            self.assertEqual(result["resource_efficiency"]["reserved_gpu_ratio"], .5)
            self.assertEqual(result["resource_efficiency"]["effective_gpu_ratio"], .5)
        self.assertEqual(metrics["resource_efficiency"]["fragmentation"]["partial_node_time_sec"], 300.)
        self.assertEqual(metrics["resource_efficiency"]["per_model"]["H20"]["reserved_gpu_ratio"], .5)
        self.assertEqual(env.current_time, 0.)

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

    def test_scheduling_cost_window_and_episode_are_distinct(self):
        migrating = fragmented_env(measurement_window=(0., 11.))
        migrating.run("unified_cost_aware")
        metrics = migrating.grouped_metrics()
        cost = metrics["scheduling_cost"]
        self.assertEqual(cost["migration"]["completed_count"], 1)
        self.assertEqual(cost["migration"]["gpu_units_moved"], 2.)
        self.assertEqual(cost["migration"]["gpu_pause_accrued_sec"], 4.)
        self.assertEqual(cost["window"]["migration"], {
            "completed_count": 0, "gpu_units_moved": 2., "gpu_pause_accrued_sec": 2.})
        self.assertEqual(metrics["by_task_group"]["lp_gpu"]["scheduling_cost"]["window"]["migration"],
                         cost["window"]["migration"])
        self.assertEqual(metrics["by_task_group"]["hp_gpu"]["scheduling_cost"]["window"]["migration"],
                         {"completed_count": 0, "gpu_units_moved": 0., "gpu_pause_accrued_sec": 0.})

        # An eviction at the cutoff contributes no in-window event count;
        # its discarded work may still have occurred before the cutoff.
        preempting = fragmented_env(measurement_window=(0., 10.), migration_base_sec=30.)
        preempting.run("unified_cost_aware")
        metrics = preempting.grouped_metrics()
        cost = metrics["scheduling_cost"]
        self.assertEqual(cost["preemptions"], 1)
        self.assertEqual(cost["preemptions_with_loss"], 1)
        self.assertEqual(cost["window"]["preemptions"], 0)
        self.assertEqual(cost["window"]["preemptions_with_loss"], 0)
        self.assertEqual(cost["window"]["wasted_gpu_sec"], 20.)
        self.assertEqual(metrics["by_task_group"]["lp_gpu"]["scheduling_cost"]["window"], cost["window"])

    def test_grouped_metrics_preserve_cluster_denominators_and_task_attribution(self):
        nodes = [NodeSpec("n", "c", "H20", 4., 8.)]
        tasks = [TaskSpec("lp", 4., 2., ("H20",), 0., 30., "LP"),
                 TaskSpec("hp", 4., 2., ("H20",), 10., 10., "HP"),
                 TaskSpec("cpu", 0., 2., (), 1., 10., "HP")]
        env = GpuSchedEnv(nodes, tasks, clock="fast", measurement_window=(0., 60.),
                          cpu_background_fraction=.25)
        env.run("unified_cost_aware")
        metrics = env.grouped_metrics()
        groups = metrics["by_task_group"]
        cpu, gpu = groups["cpu_only"], groups["gpu"]
        for resource in ("offered_gpu_ratio", "reserved_gpu_ratio", "effective_gpu_ratio",
                         "offered_cpu_ratio", "reserved_cpu_ratio"):
            background = .25 if "cpu" in resource else 0.
            self.assertAlmostEqual(cpu["resource_efficiency"][resource] + gpu["resource_efficiency"][resource]
                                   + background, metrics["resource_efficiency"][resource])
        self.assertEqual(cpu["resource_efficiency"]["offered_gpu_ratio"], 0.)
        self.assertNotIn("fragmentation", cpu["resource_efficiency"])
        self.assertIsNone(cpu["service_quality"]["hp_gpu_start_rate_within_slo"])
        self.assertIsNone(cpu["service_quality"]["lp_gpu_mean_jct_sec"])
        self.assertEqual(cpu["service_quality"]["task_count"], 1)
        self.assertEqual(gpu["service_quality"]["task_count"], 2)
        self.assertEqual(groups["lp_gpu"]["scheduling_cost"]["preemptions"], 1)
        self.assertEqual(groups["hp_gpu"]["scheduling_cost"]["preemptions"], 0)
        self.assertAlmostEqual(gpu["scheduling_cost"]["wasted_gpu_sec"],
                               metrics["scheduling_cost"]["wasted_gpu_sec"])

        migrated = fragmented_env()
        migrated.run("unified_cost_aware")
        results = migrated.grouped_metrics()
        group = results["by_task_group"]["gpu"]
        for key in ("reserved_gpu_ratio", "reserved_cpu_ratio", "effective_gpu_ratio"):
            self.assertAlmostEqual(group["resource_efficiency"][key], results["resource_efficiency"][key])
        self.assertEqual(results["by_task_group"]["lp_gpu"]["scheduling_cost"]["migration"]["completed_count"], 1)
        self.assertEqual(results["by_task_group"]["hp_gpu"]["scheduling_cost"]["migration"]["completed_count"], 0)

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

    def test_threshold_cleanup_uses_only_compatible_receivers_and_refreshes_after_move(self):
        nodes = [NodeSpec(sid, "c", model, 4., 8.)
                 for sid, model in (("a", "H20"), ("b", "H20"), ("c", "XPU"))]
        tasks = [TaskSpec(n.server_id, 2., 2., (n.gpu_type,), 0., 100., "LP") for n in nodes]
        env = GpuSchedEnv(nodes, tasks, clock="fast", initial_placement={n.server_id: n.server_id for n in nodes},
                          proactive_fragmentation_threshold=.25)
        env.start_policy("proactive_periodic")
        context = env.next_decision()
        self.assertEqual(context.time_sec, 0.)
        moves = [a.moves[0] for a in context.actions if a.kind == "migrate"]
        self.assertEqual([(m.source, m.destination) for m in moves], [("a", "b"), ("b", "a")])
        env.apply_decision()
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

    def test_policy_file_reloaded_after_same_size_update_with_same_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"evolved_policy.py"
            for weight in (1, 2):
                path.write_text("from vmagent.gpu.policies import FirstFit\n"
                                f"class Policy(FirstFit):\n    weight = {weight}\n", encoding="utf-8")
                os.utime(path, (1700000000, 1700000000))
                self.assertEqual(load_policy(path).weight, weight)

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
            checkpoint = checkpoint_data(folder, time_sec=11.)
            self.assertIsNone(checkpoint["decision"])
            self.assertEqual(checkpoint["next_decision"]["time_sec"], 12.)
            self.assertEqual(checkpoint["waiting_ids"], ["large"])
            self.assertEqual(len(checkpoint["running"]), 2)
            self.assertEqual(checkpoint["migration_current"]["start_sec"], 10.)
            same = fork(folder, 0, row["selected"], folder/"same")
            self.assertEqual(diff_summaries(baseline, same), [])
            alternate = fork(folder, 0, 0, folder/"alternate")
            self.assertEqual(alternate["preemptions"], 1)
            self.assertEqual(alternate["migration"]["count"], 0)
            self.assertEqual(before.decision_count, 0)

            # A checkpoint before the manual choice must not undo it on resume.
            branch = folder/"alternate"
            for at in (0., 9., 10., 11.):
                with self.subTest(time=at):
                    output = folder/f"resume-{at}"
                    restored = resume(branch, output, time_sec=at)
                    self.assertEqual(diff_summaries(alternate, restored), [])
                    self.assertEqual((output/"decisions.jsonl").read_bytes(),
                                     (branch/"decisions.jsonl").read_bytes())
            resumed = resume(branch, folder/"by-id", decision_id=0)
            self.assertEqual(diff_summaries(alternate, resumed), [])
            changed = resume(folder, folder/"early", time_sec=9., candidate=0)
            self.assertEqual(diff_summaries(alternate, changed), [])
            info = json.loads((folder/"early"/"run_manifest.json").read_text(encoding="utf-8"))["branch"]
            self.assertEqual((info["time_sec"], info["applied_time_sec"], info["applied_decision_id"]),
                             (9., 10., 0))
            with self.assertRaisesRegex(ValueError, "No decision"):
                resume(folder, folder/"late", time_sec=29., candidate=0)

            log = folder/"decisions.jsonl"
            lines = log.read_text(encoding="utf-8").splitlines()
            # Losing a whole line leaves valid JSON, but not a complete replay.
            log.write_text("\n".join(lines[:-1])+"\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "before the last choice"):
                resume(folder, folder/"truncated", time_sec=9.)
            self.assertFalse((folder/"truncated"/"summary.json").exists())

            # Never let a stale action index silently select a different target.
            row["candidates"][0]["server_id"] = "changed"
            lines[0] = json.dumps(row)
            log.write_text("\n".join(lines), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "reconstructed candidate"):
                fork(folder, 0, 0, folder/"invalid")


if __name__ == "__main__":
    unittest.main()
