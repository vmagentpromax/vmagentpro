import csv
import io
import json
import tempfile
from itertools import islice
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from vmagent.gpu.dashboard import DashboardState, handler_class
from vmagent.gpu.environment import DEFAULT_NODES, DEFAULT_TASKS


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.state = DashboardState(self.temp.name)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class(self.state))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:{}".format(self.server.server_port)

    def tearDown(self):
        if self.state.current_id:
            self.state.runs[self.state.current_id]["env"].stop_requested.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.temp.cleanup()

    def request(self, path, data=None):
        request = Request(self.url+path, data=json.dumps(data).encode() if data is not None else None,
                          headers={"Content-Type": "application/json"} if data is not None else {})
        with urlopen(request, timeout=20) as response:
            return response.read()

    def get_json(self, path, data=None):
        return json.loads(self.request(path, data))

    def wait_finished(self):
        deadline = time.monotonic()+25
        while time.monotonic() < deadline:
            state = self.get_json("/api/state")
            if state["status"] not in ("starting", "running", "stopping"):
                return state
            time.sleep(.05)
        self.fail("Dashboard experiment did not stop")

    def test_page_and_static_resources(self):
        self.assertIn("上传服务器表", self.request("/").decode("utf-8"))
        self.assertIn("id=\"builtin-datasets\"", self.request("/").decode("utf-8"))
        self.assertIn(b"/api/upload", self.request("/app.js"))
        self.assertIn(b"/api/builtin", self.request("/app.js"))
        self.assertIn(b".layout", self.request("/style.css"))
        self.assertTrue(self.get_json("/api/config")["defaults_available"])

    def test_synthetic_preset_uses_form_overrides_and_exports_unified_metrics(self):
        catalog = self.get_json("/api/config")
        self.assertIn("best_fit", catalog["legacy_policies"])
        self.assertIn("unified_first_fit", catalog["unified_policies"])
        presets = {item["id"]: item["config"] for item in catalog["synthetic_presets"]}
        self.assertEqual({"small_30", "medium_150", "large_600", "large_1000", "combined_30"}, presets.keys())
        config = {**presets["small_30"], "node_count": 3, "window_seconds": 20,
                  "service_seconds": [5, 10], "initial_service_seconds": [8, 12]}
        run_id = self.get_json("/api/run", {"synthetic_preset": "small_30", "synthetic_config": config,
                                            "policy": "unified_first_fit", "record_decisions": True})["run_id"]
        final = self.wait_finished()
        self.assertEqual("completed", final["status"])
        self.assertEqual(3, final["summary"]["node_count"])
        self.assertEqual([0, 20], final["summary"]["measurement_window_sec"])
        files = ("nodes.csv", "tasks.csv", "initial_placement.csv", "scenario.json")
        self.assertEqual(set(files), set(final["generated_input_files"]))
        for name in files:
            path = f"/api/generated-input/{run_id}/{name}"
            expected = (self.state.runs[run_id]["output"]/"inputs"/name).read_bytes()
            with urlopen(self.url+path, timeout=20) as response:
                self.assertEqual("text/plain", response.headers.get_content_type())
                self.assertIsNone(response.headers.get("Content-Disposition"))
                self.assertEqual(expected, response.read())
            with urlopen(self.url+path+"?download=1", timeout=20) as response:
                self.assertEqual(f'attachment; filename="{name}"', response.headers["Content-Disposition"])
                self.assertEqual(expected, response.read())
        with self.assertRaises(HTTPError) as unknown:
            self.request(f"/api/generated-input/{run_id}/metrics.json")
        self.assertEqual(404, unknown.exception.code)
        metrics = self.get_json(f"/api/download/{run_id}/metrics.json")
        self.assertEqual(final["metrics"], metrics)
        self.assertEqual(final["summary"]["reserved_gpu_ratio"], metrics["resource_efficiency"]["reserved_gpu_ratio"])
        self.assertEqual(final["summary"]["completed"], metrics["service_quality"]["completed"])
        manifest = self.get_json(f"/api/download/{run_id}/run_manifest.json")
        self.assertEqual("unified_first_fit", manifest["policy"])
        self.assertEqual(3, manifest["synthetic_config"]["node_count"])
        self.assertTrue(final["replay_available"])
        frames = self.get_json(f"/api/replay/timeline?run_id={run_id}")["frames"]
        frame = next(frame for frame in frames if frame["action"] == "place")
        path = f"/api/replay?run_id={run_id}&decision_id={frame['id']}"
        origin = self.get_json(path)
        decision = origin["decision"]
        chosen = next(i for i, action in enumerate(decision["candidates"])
                      if action["kind"] == "place" and i != decision["selected"])
        branch_id = self.get_json("/api/fork", {"run_id": run_id, "decision_id": frame["id"],
                                                 "candidate_index": chosen})["run_id"]
        for _ in range(100):
            branch = self.get_json(f"/api/branch?run_id={branch_id}")
            if branch["status"] not in ("starting", "running"):
                break
            time.sleep(.02)
        self.assertEqual("completed", branch["status"], branch.get("error"))
        self.assertEqual(frame["time_sec"], branch["comparison"]["time_sec"][0])
        self.assertEqual(len(branch["comparison"]["original"]), len(branch["comparison"]["alternative"]))
        self.assertEqual(origin["state"]["nodes"], self.get_json(path)["state"]["nodes"])
        self.assertEqual([5, 10], manifest["synthetic_config"]["service_seconds"])
        self.assertEqual([8, 12], manifest["synthetic_config"]["initial_service_seconds"])

    def test_recorded_unified_run_can_fork_through_http(self):
        nodes = self.get_json("/api/upload", {
            "kind": "nodes", "filename": "mini-nodes.csv",
            "content": "server_id,cluster_id,gpu_spec_public,gpu_count,cpu_capacity_cores\n"
                       "n,c,H20,4,8\n"})
        tasks = self.get_json("/api/upload", {
            "kind": "tasks", "filename": "mini-tasks.csv",
            "content": "pod_id,gpu_spec_public,gpu_request,cpu_request_cores,submit_time_sec,"
                       "service_sec,priority_class\nlow,H20,4,4,0,30,LP\nhigh,H20,4,4,10,10,HP\n"})
        run = self.get_json("/api/run", {"nodes_upload_id": nodes["upload_id"],
                                        "tasks_upload_id": tasks["upload_id"],
                                        "policy": "unified_cost_aware", "record_decisions": True})
        source = self.wait_finished()
        self.assertEqual(source["status"], "completed")
        self.assertNotIn("generated_input_files", source)
        with self.assertRaises(HTTPError) as unknown:
            self.request(f"/api/generated-input/{run['run_id']}/tasks.csv")
        self.assertEqual(404, unknown.exception.code)
        self.assertEqual(source["metrics"]["scheduling_cost"]["preemptions"], 1)
        self.assertTrue(source["replay_available"])
        checkpoint = self.get_json(f"/api/replay?run_id={run['run_id']}&time_sec=10")
        decision = checkpoint["decision"]
        alternate = next(j for j, action in enumerate(decision["candidates"]) if action["kind"] == "wait")
        branch = self.get_json("/api/fork", {"run_id": run["run_id"], "decision_id": decision["decision_id"],
                                           "candidate_index": alternate})
        deadline = time.monotonic()+10
        while time.monotonic() < deadline:
            result = self.get_json(f"/api/branch?run_id={branch['run_id']}")
            if result["status"] not in ("starting", "running"):
                self.assertEqual(result["status"], "completed", result.get("error"))
                self.assertEqual(result["metrics"]["scheduling_cost"]["preemptions"], 0)
                self.assertEqual(result["summary"]["completed"], 2)
                return
            time.sleep(.05)
        self.fail("Branch did not finish")

    def test_builtin_dataset_needs_no_upload(self):
        catalog = {item["id"]: item for item in self.get_json("/api/config")["builtin_datasets"]}
        demo = catalog["02_01"]
        self.assertTrue(demo["available"], demo["missing_files"])
        self.assertEqual("spotgpu", demo["run"]["policy"])
        selection = self.get_json("/api/builtin", {"dataset": "02_01"})
        self.assertEqual((30, 119263), (selection["node_count"], selection["task_count"]))
        self.assertEqual(0, selection["config"]["measurement_start_seconds"])
        self.assertEqual(8 * 24 * 3600, selection["config"]["measurement_seconds"])

    def test_unknown_builtin_dataset_is_rejected(self):
        with self.assertRaises(HTTPError) as error:
            self.request("/api/builtin", {"dataset": "does_not_exist"})
        self.assertEqual(error.exception.code, 400)

    def test_spotgpu_hp_first_is_off_by_default_and_changes_admission_when_enabled(self):
        node = "server_id,cluster_id,gpu_spec_public,gpu_count,cpu_capacity_cores\nn,c,H20,8,192\n"
        workload = (
            "pod_id,gpu_request,cpu_request_cores,submit_time_sec,service_sec,gpu_spec_public,priority_class\n"
            "resident,4,1,0,20,H20,LP\n"
            "a-lp,4,1,1,10,H20,LP\n"
            "b-hp,8,1,1,5,H20,HP\n"
        )
        nodes = self.get_json("/api/upload", {"kind": "nodes", "filename": "nodes.csv", "content": node})
        tasks = self.get_json("/api/upload", {"kind": "tasks", "filename": "tasks.csv", "content": workload})
        config = {"policy": "spotgpu", "clock": "fast", "nodes_upload_id": nodes["upload_id"],
                  "tasks_upload_id": tasks["upload_id"]}

        for queue_option, expected_starts in (({}, ["a-lp", "b-hp"]),
                                              ({"spotgpu_hp_first_queue": True}, ["b-hp"])):
            with self.subTest(queue_option=queue_option):
                run_id = self.get_json("/api/run", {**config, **queue_option})["run_id"]
                self.assertEqual("completed", self.wait_finished()["status"])
                manifest = self.get_json(f"/api/download/{run_id}/run_manifest.json")
                self.assertEqual(queue_option.get("spotgpu_hp_first_queue", False),
                                 manifest["options"]["spotgpu"]["hp_first_queue"])
                raw = self.request(f"/api/download/{run_id}/events.csv").decode("utf-8-sig")
                starts = [row["pod_id"] for row in csv.DictReader(io.StringIO(raw))
                          if row["event"] == "start" and float(row["time_sec"]) == 1.0]
                self.assertEqual(expected_starts, starts)

    def test_nonzero_measurement_start_excludes_warmup(self):
        node = "server_id,cluster_id,gpu_spec_public,gpu_count,cpu_capacity_cores\nn,c,H20,8,192\n"
        task = "pod_id,gpu_request,cpu_request_cores,submit_time_sec,service_sec\np,0,1,26,10\n"
        nodes = self.get_json("/api/upload", {"kind": "nodes", "filename": "nodes.csv", "content": node})
        tasks = self.get_json("/api/upload", {"kind": "tasks", "filename": "tasks.csv", "content": task})
        self.get_json("/api/run", {"clock": "fast", "measurement_start_seconds": 24,
                                  "measurement_seconds": 96, "nodes_upload_id": nodes["upload_id"],
                                  "tasks_upload_id": tasks["upload_id"]})
        final = self.wait_finished()
        self.assertEqual(final["summary"]["measurement_window_sec"], [24., 120.])
        self.assertEqual(final["summary"]["measurement_denominator_sec"], 96.)

    def test_upload_validation_run_download_and_cancel(self):
        nodes = self.get_json("/api/upload", {"kind": "nodes", "filename": DEFAULT_NODES.name,
                              "content": DEFAULT_NODES.read_text(encoding="utf-8-sig")})
        with DEFAULT_TASKS.open(encoding="utf-8", newline="") as handle:
            rows = list(islice(csv.DictReader(handle), 5))
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([{**row, "submit_time_sec": 1, "service_sec": 2} for row in rows])
        tasks = self.get_json("/api/upload", {"kind": "tasks", "filename": DEFAULT_TASKS.name,
                              "content": buffer.getvalue()})
        self.assertEqual(nodes["record_count"], 30)
        self.assertEqual(tasks["record_count"], 5)
        duplicate = rows[:1]*2
        with self.assertRaises(HTTPError) as error:
            self.request("/api/upload", {"kind": "tasks", "filename": "duplicate.json", "content": json.dumps(duplicate)})
        self.assertEqual(error.exception.code, 400)
        self.assertIn(b"Duplicate pod_id", error.exception.read())
        config = {"nodes_upload_id": nodes["upload_id"], "tasks_upload_id": tasks["upload_id"], "clock": "fast"}
        run = self.get_json("/api/run", config)
        final = self.wait_finished()
        self.assertEqual(final["summary"]["completed"], 5)
        self.assertEqual(final["summary"]["unfinished"], 0)
        self.assertTrue(all(abs(n["free_gpu"]-8) < 1e-8 and abs(n["free_cpu_cores"]-192) < 1e-8 for n in final["nodes"]))
        raw = self.request("/api/download/{}/tasks.csv".format(run["run_id"])).decode("utf-8-sig")
        output = list(csv.DictReader(io.StringIO(raw)))
        self.assertEqual(len(output), 5)
        self.assertEqual(len({row["pod_id"] for row in output}), 5)
        self.assertTrue(all(row["status"] == "completed" for row in output))
        with self.assertRaises(HTTPError):
            self.request("/api/download/{}/../summary.json".format(run["run_id"]))
        self.get_json("/api/run", {**config, "clock": "realtime"})
        self.get_json("/api/stop", {})
        stopped = self.wait_finished()
        self.assertEqual(stopped["status"], "cancelled")
        self.assertGreater(stopped["summary"]["unfinished"], 0)
        self.assertEqual(stopped["summary"]["task_count"], 5)


if __name__ == "__main__":
    unittest.main()
