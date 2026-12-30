import unittest

from vmagent.gpu.environment import GpuSchedEnv, NodeSpec, TaskSpec


class CheckpointProgressTests(unittest.TestCase):
    def environment(self, start, eviction):
        node = NodeSpec("node", "cluster", "H20", 4., 8.)
        tasks = [TaskSpec("low", 4., 4., ("H20",), start, 10., "LP"),
                 TaskSpec("high", 4., 4., ("H20",), eviction, 2., "HP")]
        return GpuSchedEnv([node], tasks, clock="fast", checkpoint_interval=.1,
                           measurement_window=(start, start + 15.), max_sim_time=start + 15.)

    def test_fractional_checkpoints_agree_across_view_candidate_and_both_engines(self):
        # At a late timestamp, subtracting the start also loses precision.
        for start, eviction in [(0., 1.), (0., .3), (600000., 600000.1)]:
            with self.subTest(start=start, eviction=eviction):
                env = self.environment(start, eviction)
                env.start_policy("unified_cost_aware")
                env.next_decision()
                env.apply_decision()
                context = env.next_decision()
                self.assertEqual(context.running[0].checkpointed_sec, eviction - start)
                self.assertEqual(context.running[0].uncheckpointed_sec, 0.)
                self.assertEqual(env.apply_decision().gpu_cost_sec, 0.)
                env.finish_policy()
                legacy = self.environment(start, eviction)
                legacy.run("spotgpu")
                for run in (env, legacy):
                    self.assertEqual(run.summary()["preemptions"], 1)
                    self.assertEqual(run.summary()["preemptions_with_loss"], 0)
                    self.assertEqual(run.summary()["wasted_gpu_sec"], 0.)
                    self.assertEqual(run.main_metrics()["preemption_loss_gpu_sec_window"], 0.)
                    self.assertAlmostEqual(run.records["low"]["finish_time_sec"], start + 12.)

    def test_real_work_on_either_side_of_boundary_is_not_rounded_away(self):
        for eviction, saved in [(1. - 1e-11, .9), (1. + 1e-11, 1.)]:
            for policy in ("unified_cost_aware", "spotgpu"):
                with self.subTest(policy=policy, eviction=eviction):
                    env = self.environment(0., eviction)
                    summary = env.run(policy)
                    expected = 4. * (eviction - saved)
                    self.assertAlmostEqual(summary["wasted_gpu_sec"], expected, places=14)
                    self.assertAlmostEqual(env.main_metrics()["preemption_loss_gpu_sec_window"],
                                           expected, places=14)
