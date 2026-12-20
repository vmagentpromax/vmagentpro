"""Contracts specific to synthetic workloads and their simulator inputs."""

from pathlib import Path
import csv
from tempfile import TemporaryDirectory
import unittest

from tools.generate_scenario import generate, read_config
from vmagent.gpu.run import make_environment


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class GenerateScenarioTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = read_config(EXAMPLES / "synthetic_30.json")

    def test_fragmentation_redistributes_the_same_initial_gpu_occupancy(self):
        spread = generate(self.config, self.root / "spread")
        packed = generate(dict(self.config, initial_fragmentation="low"), self.root / "packed")
        self.assertEqual(spread["node_models"], {"H20": 20, "XPU-D": 10})
        self.assertEqual(spread["initial_layout"]["occupied_gpus"], packed["initial_layout"]["occupied_gpus"])
        self.assertGreater(spread["initial_layout"]["free_gpus_on_partially_occupied_nodes"],
                           packed["initial_layout"]["free_gpus_on_partially_occupied_nodes"])
        self.assertGreater(packed["initial_layout"]["empty_gpu_nodes"],
                           spread["initial_layout"]["empty_gpu_nodes"])

    def test_cold_run_and_zero_duration_burst(self):
        config = dict(self.config, initial_gpu_occupancy=0, cpu_load=0, high_priority_fraction=1,
                      bursts=[{"start_seconds": 30, "duration_seconds": 0, "weight": 1}])
        output = self.root / "cold"
        generate(config, output)
        env, _ = make_environment(output / "nodes.csv", output / "tasks.csv", output / "initial_placement.csv",
                                  clock="fast", measurement_window=[0, 600], max_sim_time=10000)
        with (output / "tasks.csv").open(encoding="utf-8", newline="") as handle:
            burst_ids = {row["pod_id"] for row in csv.DictReader(handle)
                         if row["arrival_generation"] == "burst-1"}
        burst = [row for row in env.tasks if row.pod_id in burst_ids]
        self.assertTrue(burst)
        self.assertTrue(all(row.submit_time == 30 for row in burst))
        self.assertTrue(all(row.priority == "HP" and row.cpu == 0 for row in env.tasks))
        env.run("first_fit")
        self.assertEqual(env.summary()["end_reason"], "drained")
        self.assertEqual(env.summary()["completed"], len(env.tasks))

    def test_invalid_burst_leaves_no_output(self):
        output = self.root / "invalid"
        config = dict(self.config, bursts=[{"start_seconds": 539, "duration_seconds": 2, "weight": 1}])
        with self.assertRaisesRegex(ValueError, "duration_seconds"):
            generate(config, output)
        self.assertFalse(output.exists())

    def test_duration_ranges_preserve_arrival_work_and_initial_layout(self):
        output = self.root / "ranges"
        config = dict(self.config, service_seconds=[30, 90], initial_service_seconds=[90, 180])
        ranged = generate(config, output)
        fixed = generate(self.config, self.root / "fixed")
        self.assertEqual(fixed["initial_layout"], ranged["initial_layout"])
        self.assertEqual(fixed["arrival_offered_load_ratio"], ranged["arrival_offered_load_ratio"])
        env, _ = make_environment(output / "nodes.csv", output / "tasks.csv", output / "initial_placement.csv",
                                  clock="fast", measurement_window=[0, 600], max_sim_time=10000)
        initial = [row for row in env.tasks if row.pod_id in env.initial_placement]
        arrivals = [row for row in env.tasks if row.pod_id not in env.initial_placement]
        for cohort, lower, upper in ((initial, 90, 180),
                                     ([row for row in arrivals if row.gpu], 30, 90),
                                     ([row for row in arrivals if row.cpu], 30, 90)):
            durations = {row.service_time for row in cohort}
            self.assertGreater(len(durations), 1)
            self.assertGreaterEqual(min(durations), lower)
            self.assertLessEqual(max(durations), upper)
        self.assertTrue(all(row.submit_time + row.service_time <= 600 for row in arrivals))
        for resource, capacity in (("gpu", env.total_gpu), ("cpu", env.total_cpu)):
            offered = sum(getattr(row, resource) * row.service_time for row in arrivals)
            self.assertAlmostEqual(offered / (capacity * 600), ranged["arrival_offered_load_ratio"][resource])
        env.run("first_fit")
        self.assertEqual(env.summary()["end_reason"], "drained")

    def test_reversed_duration_bounds_are_rejected(self):
        for key in ("service_seconds", "initial_service_seconds"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                generate(dict(self.config, **{key: [90, 30]}), self.root / "invalid")

    def test_equivalent_json_and_yaml_generate_identical_files(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("YAML inputs require PyYAML")
        json_output, yaml_output = self.root / "json", self.root / "yaml"
        generate(self.config, json_output)
        generate(read_config(EXAMPLES / "synthetic_30.yaml"), yaml_output)
        for path in json_output.iterdir():
            self.assertEqual(path.read_bytes(), (yaml_output / path.name).read_bytes(), path.name)
