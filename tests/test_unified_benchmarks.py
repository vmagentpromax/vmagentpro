"""Matrix resume, failure isolation and comparison column semantics."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import unified_benchmarks
from tools.generate_scenario import generate, read_config
from vmagent.gpu.scenarios import read_scenario


class UnifiedBenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        source = Path(__file__).resolve().parents[1] / "examples" / "synthetic_30.json"
        self.inputs = root / "tiny"
        generate(dict(read_config(source), node_count=4, gpu_load=.2, cpu_load=.2), self.inputs)
        _, entry = read_scenario(self.inputs / "scenario.json")
        self.catalog = {"tiny": entry}
        self.output = root / "results"
        self.log = self.output / "cells.jsonl"
        self.csv = self.output / "comparison.csv"
        self.policy = root / "evolved_policy.py"
        self.policy.write_text("from vmagent.gpu.policies import FirstFit as Policy\n", encoding="utf-8")

    def matrix(self, *policies, expected_exit=0):
        args = ["unified_benchmarks", "--scenes", *self.catalog, "--policies", *policies,
                "--workers", "1", "--output", str(self.output), "--resume"]
        # Exercise the built-in catalog route with a small, editable trace.
        with (patch.object(unified_benchmarks, "scenarios", return_value=self.catalog),
              patch.object(unified_benchmarks, "ProcessPoolExecutor", ThreadPoolExecutor),
              patch.object(sys, "argv", args)):
            self.assertEqual(unified_benchmarks.main(), expected_exit)
        return json.loads((self.output / "matrix_manifest.json").read_text(encoding="utf-8"))

    def test_catalog_resume_checks_policy_inputs_and_interrupted_log(self):
        policies = ("fgd", str(self.policy))
        self.assertEqual(self.matrix(*policies)["succeeded"], 2)
        with self.log.open("ab") as stream:
            stream.write(b'{"scene":"\xe4\xb8')
        self.assertEqual(self.matrix(*policies)["resumed_cells"], 2)
        self.policy.write_text("from vmagent.gpu.policies import Tetris as Policy\n", encoding="utf-8")
        self.assertEqual(self.matrix(*policies)["resumed_cells"], 1)
        with (self.inputs / "tasks.csv").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        self.assertEqual(self.matrix(*policies)["resumed_cells"], 0)
        legacy = json.loads(self.log.read_text(encoding="utf-8").splitlines()[0])
        del legacy["input_fingerprints"]
        self.log.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
        self.assertEqual(self.matrix(*policies)["resumed_cells"], 0)

    def test_missing_input_isolated_and_failed_rerun_removes_previous_comparison(self):
        self.catalog["missing"] = dict(self.catalog["tiny"], tasks=self.inputs / "missing.csv")
        manifest = self.matrix("fgd", expected_exit=1)
        self.assertEqual((manifest["cells"], manifest["succeeded"]), (2, 1))
        self.assertEqual(manifest["failures"][0]["scene"], "missing")
        self.assertTrue(self.csv.is_file())
        del self.catalog["missing"]
        self.matrix(str(self.policy))
        self.policy.unlink()
        manifest = self.matrix(str(self.policy), expected_exit=1)
        self.assertEqual((manifest["succeeded"], manifest["resumed_cells"]), (0, 0))
        self.assertFalse(self.csv.exists())

    def test_window_costs_and_sample_sizes_are_distinct_from_run_totals(self):
        self.matrix("fgd")
        result = json.loads(self.log.read_text(encoding="utf-8"))
        service = result["metrics"]["service_quality"]
        cohorts = service["completion_evaluation"]["by_cohort"]
        with self.csv.open(encoding="utf-8-sig", newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(int(row["hp_gpu_slo_cohort"]), service["hp_gpu_slo_cohort"])
        self.assertEqual(int(row["lp_gpu_jct_completed_tasks"]), cohorts["lp_gpu"]["jct_completed_tasks"])
        self.assertEqual(float(row["lp_gpu_mean_jct_sec"]), service["lp_gpu_mean_jct_sec"])
        self.assertEqual(float(row["window_end_completion_rate"]), cohorts["all"]["window_end_completion_rate"])
        self.assertLess(int(row["formal_arrived_tasks"]), int(row["tasks"]))
        cost = result["metrics"]["scheduling_cost"]
        cost["preemptions"] = 8
        cost["migration"]["gpu_pause_accrued_sec"] = 15
        cost["window"]["preemptions"] = 3
        cost["window"]["migration"]["gpu_pause_accrued_sec"] = 6
        row = unified_benchmarks.comparison_row(result)
        self.assertEqual((row["preemptions"], row["window_preemptions"]), (8, 3))
        self.assertEqual((row["migration_gpu_pause_sec"], row["window_migration_gpu_pause_sec"]), (15, 6))
        del cost["window"]
        legacy = unified_benchmarks.comparison_row(result)
        self.assertIsNone(legacy["window_preemptions"])
        self.assertIsNone(legacy["window_migration_gpu_pause_sec"])
