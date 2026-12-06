"""Verify the released hundred-thousand-scale input contract and workload controls."""
import csv
import hashlib
import json
import unittest
from collections import Counter
from itertools import zip_longest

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
        base_ids = [f"{group:02}_{case:02}" for group in range(1, 4) for case in range(1, 5)]
        self.assertCountEqual(base_ids + ["02_02_cold"], self.entries)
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
                self.assertEqual(0, manifest["run"]["measurement_start_seconds"])
                self.assertEqual(8 * 86400, manifest["run"]["measurement_seconds"])
                if key == "02_02_cold":
                    self.assertEqual(0, manifest["initially_placed_tasks"])
                else:
                    self.assertGreater(manifest["initially_placed_tasks"], 0)
                self.assertEqual(manifest["background_tasks"], manifest["initially_placed_tasks"])

    def test_background_tasks_are_placed_and_have_a_priority_at_opening(self):
        for key, entry in self.entries.items():
            with self.subTest(scene=key):
                with entry["initial_placement"].open(encoding="utf-8", newline="") as handle:
                    placed_ids = {row["pod_id"] for row in csv.DictReader(handle)}
                opening = {}
                roles = Counter()
                with entry["tasks"].open(encoding="utf-8", newline="") as handle:
                    for row in csv.DictReader(handle):
                        roles[row["task_role"]] += 1
                        if row["task_role"] == "initial_background":
                            self.assertEqual(0, float(row["submit_time_sec"]))
                            opening[row["pod_id"]] = row
                manifest = self.manifests[key]
                expected_roles = {"formal_arrival": manifest["arrival_tasks"]}
                if manifest["background_tasks"]:
                    expected_roles["initial_background"] = manifest["background_tasks"]
                self.assertEqual(roles, expected_roles)
                self.assertEqual(manifest["arrival_tasks"], sum(manifest["arrival_generation_counts"].values()))
                self.assertEqual(placed_ids, set(opening))
                self.assertTrue(all(row["priority_class"] in {"HP", "LP", "Other"} for row in opening.values()))
                self.assertTrue(all(float(row["service_sec"]) > 0 for row in opening.values()))
                gpu_priorities = Counter(row["priority_class"] for row in opening.values()
                                         if float(row["gpu_request"]) > 0)
                self.assertEqual(self.manifests[key]["background_gpu_priority_counts"], dict(gpu_priorities))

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
        self.assertEqual(118425, f["arrival_tasks"])
        self.assertGreater(h20["background_gpu_priority_counts"]["LP"], 0)
        self.assertGreater(xpud["background_gpu_priority_counts"]["LP"], 0)
        self.assertEqual({"H20": 19}, h20["node_models"])
        self.assertEqual({"XPU-D": 30}, xpud["node_models"])
        self.assertEqual(3, len({m["sha256"]["nodes.csv"] for m in (f, h20, xpud, burst)}))
        self.assertIn("P2_burst", burst["source_sha256"])

    def test_02_02_cold_starts_empty_with_the_same_formal_arrivals(self):
        base, cold = self.entries["02_02"], self.entries["02_02_cold"]
        self.assertEqual(base["nodes"].read_bytes(), cold["nodes"].read_bytes())
        self.assertEqual(base["run"], cold["run"])
        with base["tasks"].open(encoding="utf-8", newline="") as source:
            with cold["tasks"].open(encoding="utf-8", newline="") as target:
                arrivals = (row for row in csv.DictReader(source) if row["task_role"] == "formal_arrival")
                for expected, actual in zip_longest(arrivals, csv.DictReader(target)):
                    self.assertEqual(expected, actual)
        env, _ = make_environment(cold["nodes"], cold["tasks"], cold["initial_placement"],
                                  clock="fast", measurement_window=[0, 691200])
        env.reset()
        self.assertFalse(env.running)
        self.assertEqual(env.total_gpu, sum(env.free_gpu))
        self.assertEqual(env.total_cpu, sum(env.free_cpu))

    def test_intensity_levels_use_same_slots_and_near_capacity_pressure(self):
        quotas = []
        for key in ("03_01", "03_02", "03_03", "03_04"):
            with self.entries[key]["tasks"].open(encoding="utf-8", newline="") as handle:
                quotas.append(Counter((row["submit_time_sec"], row["allowed_gpu_types"])
                                      for row in csv.DictReader(handle) if row["task_role"] == "formal_arrival"))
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
                                  clock="fast", measurement_window=[0, 691200])
        env.reset()
        self.assertEqual(self.manifests[key]["background_tasks"], len(env.initial_placement))
        self.assertEqual(560, env.total_gpu - sum(env.free_gpu))
        self.assertEqual(3, max(env.free_gpu))
