"""Local upload, run and monitoring UI: python -m vmagent.gpu.dashboard."""
import argparse
import json
import mimetypes
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from tools.generate_scenario import FILES as SCENE_FILES, generate, read_config, validate

from .comparison import compare_runs, run_catalog
from .environment import DEFAULT_NODES, DEFAULT_TASKS, ROOT, load_nodes, load_workload
from .policies import BUILTIN_POLICIES, LEGACY_POLICIES
from .replay import checkpoint_data, compare_branches, fork, input_fingerprints, timeline
from .run import make_environment
from .scenarios import DEFAULT_SCENE_ID, scenarios
from .spotgpu import DEFAULTS as SPOTGPU_DEFAULTS

STATIC = Path(__file__).with_name("static")
RESULT_FILES = {"summary.json", "metrics.json", "tasks.csv", "events.csv", "resource_history.csv",
                "nodes_final.csv", "run_manifest.json"}
GENERATED_INPUT_FILES = (*SCENE_FILES.values(), "scenario.json")

BUILTIN_DATASETS = scenarios()
SYNTHETIC_PRESETS = {
    "small_30": ("小型 · 30 台", "unified_first_fit"),
    "medium_150": ("中型 · 150 台", "unified_first_fit"),
    "large_600": ("大型 · 600 台", "unified_first_fit"),
    "large_1000": ("大型 · 1000 台", "unified_first_fit"),
    "combined_30": ("综合 · 30 台 · 碎片、抢占、双高压", "unified_cost_aware"),
}
COMPARISON_SCENE_LABELS = {**{key: entry["label"] for key, entry in BUILTIN_DATASETS.items()},
                           **{key: label for key, (label, _) in SYNTHETIC_PRESETS.items()}}


def synthetic_catalog():
    directory = ROOT / "examples/scenario_suite"
    return [{"id": key, "label": label, "policy": policy, "config": validate(read_config(directory / (key + ".json")))}
            for key, (label, policy) in SYNTHETIC_PRESETS.items() if (directory / (key + ".json")).is_file()]


def dataset_catalog():
    """What the front end can offer without an upload, and whether the files are present."""
    catalog = []
    for dataset_id, entry in BUILTIN_DATASETS.items():
        missing = [str(path) for path in (entry["nodes"], entry["tasks"], entry["initial_placement"]) if not Path(path).is_file()]
        catalog.append({"id": dataset_id, "label": entry["label"], "note": entry["note"],
                        "run": dict(entry["run"]), "available": not missing, "missing_files": missing})
    return catalog


class DashboardState:
    def __init__(self, output_root):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.uploads, self.runs = {}, {}
        self.current_id = None

    def _register(self, kind, filename, path, token=None, scene_id=None):
        """Validate a file and make it selectable by upload id."""
        token = token or uuid.uuid4().hex
        count = len(load_nodes(path)) if kind == "nodes" else len(load_workload(path)[0])
        with self.lock:
            self.uploads[token] = {"path": Path(path), "kind": kind, "filename": filename, "count": count,
                                   "scene_id": scene_id}
        return {"upload_id": token, "filename": filename, "record_count": count, "kind": kind}

    def upload(self, kind, filename, content):
        if kind not in ("nodes", "tasks") or not isinstance(filename, str) or not isinstance(content, str):
            raise ValueError("Upload kind, filename and text content are required")
        suffix = Path(filename).suffix.lower()
        if suffix not in (".csv", ".json"):
            raise ValueError("Upload a UTF-8 .csv or .json file")
        token = uuid.uuid4().hex
        path = self.output_root/"uploads"/(token+suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        try:
            return self._register(kind, filename, path, token)
        except Exception:
            path.unlink()
            raise

    def builtin(self, dataset_id):
        """Select a dataset that ships with the repository."""
        entry = BUILTIN_DATASETS.get(dataset_id)
        if entry is None:
            raise ValueError("Unknown built-in dataset")
        for field in ("nodes", "tasks", "initial_placement"):
            if not entry[field].is_file():
                raise ValueError("Built-in dataset file is missing: " + str(entry[field]))
        handles = {}
        for kind in ("nodes", "tasks"):
            path = Path(entry[kind])
            handles[kind] = self._register(kind, path.name, path, scene_id=dataset_id)
        return {"dataset": dataset_id, "label": entry["label"], "note": entry["note"],
                "config": dict(entry["run"]),
                "nodes_upload_id": handles["nodes"]["upload_id"],
                "tasks_upload_id": handles["tasks"]["upload_id"],
                "nodes_filename": handles["nodes"]["filename"], "node_count": handles["nodes"]["record_count"],
                "tasks_filename": handles["tasks"]["filename"], "task_count": handles["tasks"]["record_count"]}

    def _file_inputs(self, config):
        paths, scene_ids = {}, []
        for kind, default in [("nodes", DEFAULT_NODES), ("tasks", DEFAULT_TASKS)]:
            token = config.get(kind+"_upload_id")
            upload = self.uploads.get(token) if token else None
            if token and (upload is None or upload["kind"] != kind):
                raise ValueError("Invalid upload ID for " + kind)
            paths[kind] = upload["path"] if upload else default
            scene_ids.append(upload["scene_id"] if upload else None)
        default_inputs = not (config.get("nodes_upload_id") or config.get("tasks_upload_id"))
        scene_id = DEFAULT_SCENE_ID if default_inputs else (scene_ids[0] if scene_ids[0] == scene_ids[1] else None)
        return paths, scene_id, BUILTIN_DATASETS.get(scene_id, {})

    @staticmethod
    def _validate_policy(policy, record):
        if not isinstance(policy, str) or policy not in (*LEGACY_POLICIES, *BUILTIN_POLICIES):
            raise ValueError("Unknown scheduling policy")
        if not isinstance(record, bool) or (record and policy in LEGACY_POLICIES):
            raise ValueError("record_decisions requires a unified policy and a boolean flag")

    def launch(self, config):
        with self.lock:
            if self.current_id and self.runs[self.current_id]["status"] in ("starting", "running", "stopping"):
                raise ValueError("An experiment is already running; stop it or wait for completion")
            run_id = uuid.uuid4().hex
            folder = self.output_root/"runs"/run_id
            if "synthetic_config" in config:
                scene_id = config.get("synthetic_preset")
                if scene_id not in SYNTHETIC_PRESETS:
                    raise ValueError("Unknown synthetic preset")
                if config.get("nodes_upload_id") or config.get("tasks_upload_id"):
                    raise ValueError("Use generated inputs or uploaded files for one experiment")
                policy = config.get("policy", SYNTHETIC_PRESETS[scene_id][1])
                self._validate_policy(policy, config.get("record_decisions", False))
                inputs = folder/"inputs"
                generated = generate(config["synthetic_config"], inputs)
                paths = {key: inputs/name for key, name in SCENE_FILES.items()}
                scene = {**paths, "run": {**generated["run"], "policy": policy}}
            else:
                generated = None
                paths, scene_id, scene = self._file_inputs(config)
            preset = scene.get("run", {})
            policy = config.get("policy", preset.get("policy", "first_fit"))
            record = config.get("record_decisions", False)
            self._validate_policy(policy, record)
            options = {key: config.get(key, preset.get(key, default)) for key, default in
                       [("clock", "realtime"), ("speed", 1.), ("queue_policy", "backfill"),
                        ("max_sim_time", 600.), ("cpu_background_fraction", 0.),
                        ("checkpoint_interval", 3600.), ("seed", 42), ("migration", "none")]}
            if policy in BUILTIN_POLICIES:
                options["migration"] = config.get("migration")
                options["proactive_period_sec"] = config.get("proactive_period_sec")
                options["proactive_fragmentation_threshold"] = config.get("proactive_fragmentation_threshold")
            if record:
                if config.get("clock", "fast") != "fast":
                    raise ValueError("Decision replay requires fast clock")
                options["clock"] = "fast"
            if policy == "spotgpu":
                hp_first = config.get("spotgpu_hp_first_queue", SPOTGPU_DEFAULTS["hp_first_queue"])
                if not isinstance(hp_first, bool):
                    raise ValueError("SpotGPU HP-first queue option must be true or false")
                options["spotgpu"] = {"hp_first_queue": hp_first}
            duration = config.get("measurement_seconds", preset.get("measurement_seconds"))
            if duration is not None:
                start = float(config.get("measurement_start_seconds", preset.get("measurement_start_seconds", 0.)))
                options["measurement_window"] = [start, start + float(duration)]
            placement = scene.get("initial_placement")
            env, metadata = make_environment(paths["nodes"], paths["tasks"], initial_placement=placement, **options)
            manifest = {"scene_id": scene_id, "initial_placement": str(placement) if placement else None,
                        "nodes": str(paths["nodes"].resolve()), "tasks": str(paths["tasks"].resolve()),
                        "policy": policy, "options": options, "workload_metadata": metadata}
            if generated is not None:
                manifest["synthetic_config"] = generated["config"]
            fingerprints = input_fingerprints(manifest)
            manifest["comparison_inputs"] = fingerprints
            if record:
                manifest["replay_inputs"] = fingerprints
            run = {"status": "starting", "env": env, "output": folder, "error": None, "manifest": manifest}
            self.runs[run_id], self.current_id = run, run_id

            def worker():
                try:
                    run["status"] = "running"
                    env.run(policy, record_decisions=record)
                    env.export(folder)
                    (folder/"run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                    run["status"] = "cancelled" if env.end_reason == "cancelled" else "completed"
                except Exception as exc:
                    run["error"] = str(exc)
                    run["status"] = "failed"
                    traceback.print_exc()
                finally:
                    env._close_decision_log()
            threading.Thread(target=worker, daemon=True).start()
            return {"run_id": run_id}

    def snapshot(self):
        with self.lock:
            if self.current_id is None:
                return {"status": "idle"}
            run = self.runs[self.current_id]
            result = {"status": run["status"], "run_id": self.current_id, "error": run["error"],
                      "output_folder": str(run["output"].resolve())}
            if run["env"].initialized:
                result.update(run["env"].snapshot())
            if run["status"] in ("completed", "cancelled") and (run["output"]/"metrics.json").is_file():
                result["metrics"] = json.loads((run["output"]/"metrics.json").read_text(encoding="utf-8"))
                result["replay_available"] = (run["status"] == "completed"
                                              and (run["output"]/"decisions.jsonl").is_file())
            if run["status"] == "completed" and "synthetic_config" in run["manifest"]:
                result["generated_input_files"] = [
                    name for name in GENERATED_INPUT_FILES if (run["output"]/"inputs"/name).is_file()
                ]
            return result

    def replay_folder(self, run_id):
        with self.lock:
            run = self.runs.get(run_id)
            if (run is None or run["status"] != "completed"
                    or not (run["output"]/"decisions.jsonl").is_file()):
                raise ValueError("Unknown, incomplete, or unrecorded run")
            return run["output"]

    def create_branch(self, config):
        source = config.get("run_id")
        base = self.replay_folder(source)
        decision, candidate = config.get("decision_id"), config.get("candidate_index")
        if type(decision) is not int or decision < 0 or type(candidate) is not int or candidate < 0:
            raise ValueError("decision_id and candidate_index must be nonnegative integers")
        branch_id = uuid.uuid4().hex
        folder = self.output_root/"runs"/branch_id
        row = {"status": "starting", "output": folder, "source_run_id": source, "error": None}
        with self.lock:
            self.runs[branch_id] = row

        def worker():
            row["status"] = "running"
            try:
                fork(base, decision, candidate, folder)
                row["comparison"] = compare_branches(base, folder, decision)
                row["status"] = "completed"
            except (ValueError, RuntimeError, OSError) as exc:
                row["error"] = str(exc)
                row["status"] = "failed"

        threading.Thread(target=worker, daemon=True).start()
        return {"run_id": branch_id, "source_run_id": source}

    def branch_status(self, run_id):
        with self.lock:
            run = self.runs.get(run_id)
            if run is None or "source_run_id" not in run:
                raise ValueError("Unknown branch")
            result = {key: run[key] for key in ("status", "error", "source_run_id")}
            ready, folder = run["status"] == "completed", run["output"]
        if ready:
            result["comparison"] = run["comparison"]
            for filename in ("summary", "metrics"):
                result[filename] = json.loads((folder/(filename+".json")).read_text(encoding="utf-8"))
        return result


def handler_class(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Polling requests otherwise fill the terminal every half second.
            if args and str(args[0]).startswith("POST"):
                super().log_message(format, *args)

        def send_bytes(self, data, content_type, status=200, filename=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if filename:
                self.send_header("Content-Disposition", 'attachment; filename="{}"'.format(filename))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, value, status=200):
            self.send_bytes(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self):
            url = urlparse(self.path)
            path = url.path
            if path == "/api/config":
                self.send_json({"default_nodes": str(DEFAULT_NODES), "default_tasks": str(DEFAULT_TASKS),
                                "defaults_available": DEFAULT_NODES.is_file() and DEFAULT_TASKS.is_file(),
                                "default_scene_id": DEFAULT_SCENE_ID, "builtin_datasets": dataset_catalog(),
                                "legacy_policies": LEGACY_POLICIES, "unified_policies": tuple(BUILTIN_POLICIES),
                                "synthetic_presets": synthetic_catalog()})
            elif path == "/api/state":
                self.send_json(state.snapshot())
            elif path == "/api/comparison/runs":
                self.send_json(run_catalog(state.output_root, COMPARISON_SCENE_LABELS))
            elif path in ("/api/comparison", "/api/comparison/nodes"):
                query = parse_qs(url.query)
                try:
                    self.send_json(compare_runs(state.output_root, COMPARISON_SCENE_LABELS,
                                                query["left"][0], query["right"][0],
                                                nodes=path == "/api/comparison/nodes"))
                except (ValueError, RuntimeError, KeyError, IndexError, TypeError, OSError) as exc:
                    self.send_json({"error": str(exc)}, 400)
            elif path in ("/api/replay", "/api/replay/timeline", "/api/branch"):
                query = {key: values[0] for key, values in parse_qs(url.query).items()}
                try:
                    run_id = query["run_id"]
                    if path == "/api/branch":
                        return self.send_json(state.branch_status(run_id))
                    folder = state.replay_folder(run_id)
                    if path == "/api/replay/timeline":
                        return self.send_json(timeline(folder))
                    decision = int(query["decision_id"]) if "decision_id" in query else None
                    at = float(query["time_sec"]) if "time_sec" in query else None
                    self.send_json(checkpoint_data(folder,
                                                   decision_id=decision, time_sec=at))
                except (ValueError, KeyError, OSError) as exc:
                    self.send_json({"error": str(exc)}, 400)
            elif path.startswith("/api/generated-input/"):
                parts = path.split("/")
                if len(parts) != 5 or parts[4] not in GENERATED_INPUT_FILES:
                    return self.send_json({"error": "Unknown generated input file"}, 404)
                run = state.runs.get(parts[3])
                if run is None or "synthetic_config" not in run.get("manifest", {}):
                    return self.send_json({"error": "Unknown generated input file"}, 404)
                if run["status"] != "completed":
                    return self.send_json({"error": "Generated inputs become available after completion"}, 409)
                file = run["output"]/"inputs"/parts[4]
                try:
                    data = file.read_bytes()
                except OSError:
                    return self.send_json({"error": "Generated input file unavailable"}, 404)
                download = parse_qs(url.query).get("download") == ["1"]
                self.send_bytes(data, "text/plain; charset=utf-8", filename=file.name if download else None)
            elif path.startswith("/api/download/"):
                parts = path.split("/")
                if len(parts) != 5 or parts[3] not in state.runs or parts[4] not in RESULT_FILES:
                    return self.send_json({"error": "Unknown output file"}, 404)
                run = state.runs[parts[3]]
                file = run["output"]/parts[4]
                if run["status"] in ("starting", "running", "stopping") or not file.is_file():
                    return self.send_json({"error": "Outputs become available after the run stops"}, 409)
                self.send_bytes(file.read_bytes(), "application/octet-stream", filename=file.name)
            elif path in ("/", "/app.js", "/replay.js", "/comparison.js", "/style.css", "/vmagent-logo.svg"):
                file = STATIC/("index.html" if path == "/" else path.lstrip("/"))
                content_type = mimetypes.guess_type(file.name)[0] or "text/plain"
                self.send_bytes(file.read_bytes(), content_type+"; charset=utf-8")
            else:
                self.send_json({"error": "Not found"}, 404)

        def do_POST(self):
            try:
                # No CORS; reject foreign browser origins for local mutations.
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    return self.send_json({"error": "Foreign origin rejected"}, 403)
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 64*1024*1024:
                    return self.send_json({"error": "Request must be between 1 byte and 64 MiB"}, 413)
                config = json.loads(self.rfile.read(length))
                if not isinstance(config, dict):
                    raise ValueError("Request must contain a JSON object")
                path = urlparse(self.path).path
                if path == "/api/upload":
                    self.send_json(state.upload(config.get("kind"), config.get("filename"), config.get("content")))
                elif path == "/api/builtin":
                    self.send_json(state.builtin(config.get("dataset")))
                elif path == "/api/run":
                    self.send_json(state.launch(config))
                elif path == "/api/fork":
                    self.send_json(state.create_branch(config), 202)
                elif path == "/api/stop":
                    with state.lock:
                        if state.current_id:
                            run = state.runs[state.current_id]
                            if run["status"] in ("starting", "running"):
                                run["status"] = "stopping"
                                run["env"].stop_requested.set()
                    self.send_json({"ok": True})
                else:
                    self.send_json({"error": "Not found"}, 404)
            except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
                self.send_json({"error": str(exc)}, 400)
    return Handler


def main():
    parser = argparse.ArgumentParser(description="Local VMAgent GPU scheduling dashboard")
    parser.add_argument("--host", choices=["127.0.0.1", "localhost"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/gpu/dashboard")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), handler_class(DashboardState(args.output)))
    print("Open http://{}:{} (keep this terminal open; Ctrl+C to stop)".format(args.host, server.server_port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
