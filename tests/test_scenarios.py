"""Check the released inputs and the interventions defining the numbered suite."""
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
        cls.manifests = {key: json.loads(entry["tasks"].with_name("scenario.json").read_text(encoding="utf-8"))
                         for key, entry in cls.entries.items()}

    def test_catalog_inputs_and_common_headers(self):
        self.assertEqual(["01_01", "01_02", "02_01", "03_01", "03_02", "03_03", "03_04"], list(self.entries))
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
        self.assertEqual(1, len({m["sha256"]["nodes.csv"] for m in self.manifests.values()}))
        self.assertEqual(1, len({self.manifests[key]["sha256"]["tasks.csv"] for key in ("01_01", "01_02")}))

    def test_intensity_levels_use_equal_hourly_quotas(self):
        quotas = []
        for key in ("03_01", "03_02", "03_03", "03_04"):
            with self.entries[key]["tasks"].open(encoding="utf-8", newline="") as handle:
                quotas.append(Counter((row["first_observed_hour"], float(row["gpu_request"]) > 0)
                                      for row in csv.DictReader(handle) if row["arrival_source"] != "warmup_boundary"))
        self.assertEqual([quotas[0]] * 4, quotas)
        ratios = [self.manifests[key]["offered_load_ratio"] for key in ("03_01", "03_02", "03_03", "03_04")]
        self.assertLess(max(row["gpu"] for row in ratios[:2]), min(row["gpu"] for row in ratios[2:]))
        self.assertLess(max(ratios[0]["cpu"], ratios[2]["cpu"]), min(ratios[1]["cpu"], ratios[3]["cpu"]))

    def run_scene(self, key, **overrides):
        entry = self.entries[key]
        options = {**entry["run"], **overrides}
        start = options.pop("measurement_start_seconds")
        options["measurement_window"] = [start, start + options.pop("measurement_seconds")]
        policy = options.pop("policy")
        env, _ = make_environment(entry["nodes"], entry["tasks"], entry["initial_placement"], **options)
        summary = env.run(policy)
        self.assertEqual(summary["task_count"], summary["completed"])
        self.assertEqual([3600, 219600], summary["measurement_window_sec"])
        manifest = self.manifests[key]
        self.assertEqual(manifest["warmup_tasks"], len(env.initial_placement))
        for resource in ("gpu", "cpu"):
            self.assertAlmostEqual(manifest["offered_load_ratio"][resource], summary[f"offered_{resource}_ratio"])
        return summary, env.records[manifest["probe_pod_id"]]["wait_sec"]

    def test_fragmentation_and_migration(self):
        _, packed_wait = self.run_scene("01_01")
        _, fragmented_wait = self.run_scene("01_02", migration="none")
        migrated, migrated_wait = self.run_scene("01_02")
        self.assertEqual(0, packed_wait)
        self.assertGreater(fragmented_wait, migrated_wait)
        self.assertGreater(migrated["migration"]["completed_count"], 0)

    def test_preemption_unblocks_hp_probe(self):
        baseline, baseline_wait = self.run_scene("02_01", policy="first_fit")
        spot, spot_wait = self.run_scene("02_01")
        self.assertEqual(0, baseline["preemptions"])
        self.assertGreater(baseline_wait, 0)
        self.assertEqual(0, spot_wait)
        self.assertGreater(spot["preemptions_with_loss"], 0)
