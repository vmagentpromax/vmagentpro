"""Verify the released hundred-thousand-scale input contract and workload controls."""
import csv
import hashlib
import json
import unittest
from collections import Counter

from vmagent.gpu.dashboard import dataset_catalog
from vmagent.gpu.run import make_environment
from vmagent.gpu.scenarios import scenarios


class NumberedScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = scenarios()
        cls.manifests = {
            key: json.loads(entry["tasks"].with_name("scenario.json").read_text(encoding="utf-8"))
            for key, entry in cls.entries.items()
        }

    def test_catalog_inputs_and_common_headers(self):
        self.assertEqual([f"{group:02}_{case:02}" for group in range(1, 4) for case in range(1, 5)],
                         list(self.entries))
        for item in dataset_catalog():
            self.assertTrue(item["available"], item["missing_files"])
        for kind in ("nodes", "tasks", "initial_placement"):
            headers = set()
            for key, entry in self.entries.items():
                path = entry[kind]
                data = path.read_bytes()
                self.assertEqual(self.manifests[key]["sha256"][path.name], hashlib.sha256(data).hexdigest())
                headers.add(data.splitlines()[0])
            self.assertEqual(1, len(headers), kind)
        for key, manifest in self.manifests.items():
            with self.subTest(scene=key):
                self.assertTrue(117000 <= manifest["arrival_tasks"] <= 123000)
                self.assertEqual(3600, manifest["run"]["measurement_start_seconds"])
                self.assertEqual(8 * 86400, manifest["run"]["measurement_seconds"])
                self.assertGreater(manifest["initially_placed_tasks"], 0)

    def test_fragmentation_controls_and_source(self):
        manifests = [self.manifests[f"01_0{index}"] for index in range(1, 5)]
        self.assertEqual(1, len({m["sha256"]["nodes.csv"] for m in manifests}))
        self.assertEqual(1, len({m["sha256"]["tasks.csv"] for m in manifests[:3]}))
        self.assertEqual(3, len({m["sha256"]["initial_placement.csv"] for m in manifests}))
        self.assertEqual(manifests[1]["sha256"]["initial_placement.csv"],
                         manifests[3]["sha256"]["initial_placement.csv"])
        self.assertGreater(manifests[3]["offered_load_ratio"]["gpu"],
                           manifests[1]["offered_load_ratio"]["gpu"])

    def test_preemption_includes_independent_sources(self):
        f, h20, xpud, burst = (self.manifests[f"02_0{index}"] for index in range(1, 5))
        self.assertEqual(119495, f["arrival_tasks"] + f["warmup_tasks"])
        self.assertEqual({"H20": 19}, h20["node_models"])
        self.assertEqual({"XPU-D": 30}, xpud["node_models"])
        self.assertEqual(3, len({m["sha256"]["nodes.csv"] for m in (f, h20, xpud, burst)}))
        self.assertIn("P2_burst", burst["source_sha256"])

    def test_intensity_levels_use_same_slots_and_near_capacity_pressure(self):
        quotas = []
        for key in ("03_01", "03_02", "03_03", "03_04"):
            with self.entries[key]["tasks"].open(encoding="utf-8", newline="") as handle:
                quotas.append(Counter((row["submit_time_sec"], row["allowed_gpu_types"])
                                      for row in csv.DictReader(handle) if float(row["submit_time_sec"]) >= 3600))
        self.assertEqual([quotas[0]] * 4, quotas)
        for key, (gpu, cpu) in zip(("03_01", "03_02", "03_03", "03_04"),
                                  ((.78, .80), (.78, 1.04), (1.04, .80), (1.04, 1.04))):
            ratios = self.manifests[key]["offered_load_ratio"]
            self.assertAlmostEqual(gpu, ratios["gpu"], delta=.005)
            self.assertAlmostEqual(cpu, ratios["cpu"], delta=.005)

    def test_engine_applies_archived_initial_layout(self):
        key = "01_03"
        entry = self.entries[key]
        env, _ = make_environment(entry["nodes"], entry["tasks"], entry["initial_placement"],
                                  clock="fast", measurement_window=[3600, 694800])
        env.reset()
        self.assertEqual(self.manifests[key]["warmup_tasks"], len(env.initial_placement))
        self.assertEqual(560, env.total_gpu - sum(env.free_gpu))
        self.assertEqual(3, max(env.free_gpu))
