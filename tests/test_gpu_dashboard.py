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
        with urlopen(request, timeout=3) as response:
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

    def test_builtin_dataset_needs_no_upload(self):
        catalog = {item["id"]: item for item in self.get_json("/api/config")["builtin_datasets"]}
        demo = catalog["02_01"]
        self.assertTrue(demo["available"], demo["missing_files"])
        self.assertEqual("spotgpu", demo["run"]["policy"])
        selection = self.get_json("/api/builtin", {"dataset": "02_01"})
        self.assertEqual((20, 9628), (selection["node_count"], selection["task_count"]))
        config = dict(selection["config"])
        config.update(nodes_upload_id=selection["nodes_upload_id"],
                      tasks_upload_id=selection["tasks_upload_id"])
        run = self.get_json("/api/run", config)
        final = self.wait_finished()
        self.assertEqual("completed", final["status"])
        self.assertEqual(9628, final["summary"]["completed"])
        self.assertEqual(0, final["summary"]["rejected"])
        self.assertGreater(final["summary"]["preemptions"], 0)
        self.assertGreater(final["summary"]["reserved_gpu_ratio"], 0.)
        event_csv = self.request("/api/download/{}/events.csv".format(run["run_id"])).decode("utf-8-sig")
        self.assertIn("preempt", {row["event"] for row in csv.DictReader(io.StringIO(event_csv))})

    def test_unknown_builtin_dataset_is_rejected(self):
        with self.assertRaises(HTTPError) as error:
            self.request("/api/builtin", {"dataset": "does_not_exist"})
        self.assertEqual(error.exception.code, 400)

    def test_nonzero_measurement_start_excludes_warmup(self):
        self.get_json("/api/run", {"clock": "fast", "measurement_start_seconds": 3624,
                                  "measurement_seconds": 96})
        final = self.wait_finished()
        self.assertEqual(final["summary"]["measurement_window_sec"], [3624., 3720.])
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
        self.assertEqual(nodes["record_count"], 20)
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
