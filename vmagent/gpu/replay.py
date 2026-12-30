"""Rebuild fast-clock state from an input manifest and recorded choices."""
import argparse
import csv
import hashlib
from dataclasses import asdict
from itertools import chain, islice, zip_longest
import json
from pathlib import Path

from .contract import number
from .run import make_environment


def input_fingerprints(manifest):
    paths = {key: manifest[key] for key in ("nodes", "tasks", "initial_placement") if manifest.get(key)}
    policy = manifest.get("policy")
    if policy and Path(policy).is_file():
        paths["policy"] = Path(policy)
    return {key: _file_digest(Path(path)) for key, path in paths.items()}


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _recording_fingerprints(folder):
    return {name: _file_digest(Path(folder)/name) for name in ("run_manifest.json", "decisions.jsonl")}


def _recorded_environment(folder, record_decisions=False):
    manifest = json.loads((folder/"run_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("replay_inputs") or manifest["replay_inputs"] != input_fingerprints(manifest):
        raise ValueError("The run lacks a replay manifest or its input files have changed")
    env, _ = make_environment(manifest["nodes"], manifest["tasks"],
                              initial_placement=manifest["initial_placement"], **manifest["options"])
    env.start_policy(manifest["policy"], record_decisions=record_decisions)
    return env, manifest


def restore(folder, *, decision_id=None, time_sec=None, record_decisions=False):
    """Return (environment, manifest, decision row) at the requested position.

    A time denotes the state before the first choice at that time. Decision IDs
    disambiguate multiple choices with the same timestamp.
    """
    with (Path(folder)/"decisions.jsonl").open(encoding="utf-8") as handle:
        env, manifest, row = _restore_position(folder, map(json.loads, handle), decision_id,
                                                time_sec, record_decisions)
    return env, manifest, row if row and row["time_sec"] == env.current_time else None


def _check_decision(env, context, row, *, all_candidates=False):
    if (context is None or context.time_sec != row["time_sec"]
            or env.decision_count != row["decision_id"]
            or (context.request.pod_id if context.request else None) != row["pod_id"]):
        raise ValueError("Timeline differs from the recorded run")
    index = row["selected"]
    if (type(index) is not int or not 0 <= index < len(context.actions)
            or len(row["candidates"]) != len(context.actions)):
        raise ValueError("Invalid candidate list or selection in the recorded run")
    # At a fork the user may select any of the recorded alternatives.
    indices = range(len(context.actions)) if all_candidates else (index,)
    for i in indices:
        detail = context.actions[i].detail()
        if json.dumps(detail, sort_keys=True) != json.dumps(row["candidates"][i], sort_keys=True):
            raise ValueError("Recorded choice differs from the reconstructed candidate")


def _restore_position(folder, rows, decision_id, time_sec, record_decisions):
    """Keep the first unconsumed row even when the target is between decisions."""
    if (decision_id is None) == (time_sec is None):
        raise ValueError("Specify exactly one of decision_id and time_sec")
    if decision_id is not None and (type(decision_id) is not int or decision_id < 0):
        raise ValueError("decision_id must be a nonnegative integer")
    if time_sec is not None:
        time_sec = number(time_sec, "time_sec")
    folder = Path(folder)
    env, manifest = _recorded_environment(folder, record_decisions)
    try:
        for row in rows:
            if time_sec is not None and time_sec < row["time_sec"]:
                if env.next_decision(until=time_sec) is not None:
                    raise ValueError("Timeline differs from the recorded run")
                return env, manifest, row
            context = env.next_decision(until=time_sec)
            at_target = decision_id == row["decision_id"] or time_sec == row["time_sec"]
            _check_decision(env, context, row, all_candidates=at_target)
            if at_target:
                return env, manifest, row
            env.apply_decision(row["selected"])
        if time_sec is None:
            raise ValueError("Decision does not exist in the recorded run")
        if env.next_decision(until=time_sec) is not None:
            raise ValueError("Timeline ended before the requested position")
        if env.current_time+1e-9 < time_sec:
            raise ValueError("Requested time is past the end of the recorded run")
        return env, manifest, None
    except Exception:
        env._close_decision_log()
        raise


def checkpoint_data(folder, *, decision_id=None, time_sec=None):
    with (Path(folder)/"decisions.jsonl").open(encoding="utf-8") as handle:
        env, manifest, pending = _restore_position(folder, map(json.loads, handle), decision_id,
                                                   time_sec, False)
    row = pending if pending and pending["time_sec"] == env.current_time else None
    task = env.by_id.get(row["pod_id"]) if row else None
    return {
        "schema_version": 1, "run_folder": str(Path(folder).resolve()),
        "position": {"decision_id": decision_id} if decision_id is not None else {"time_sec": time_sec},
        "policy": manifest["policy"],
        "decision": row, "state": env.snapshot(),
        "next_decision": pending if row is None else None,
        "waiting_ids": list(env.waiting),
        "running": [asdict(item) for item in env._running_views()],
        "migration_current": env.migration_current,
        "request": {"gpu": task.gpu, "cpu": task.cpu, "allowed_gpu_types": task.allowed_gpu_types} if task else None,
    }


def decision_rows(folder):
    with (Path(folder)/"decisions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def sample_node_resources(folder, ticks):
    """Read sorted timestamps in one pass, including all choices at each timestamp."""
    env, _ = _recorded_environment(folder)
    nodes = [{"server_id": node.server_id, "gpu_type": node.gpu_type, "gpu_capacity": node.gpu_capacity,
              "cpu_capacity_cores": node.cpu_capacity} for node in env.nodes]
    frames = []
    previous_tick = None
    rows = decision_rows(folder)
    try:
        row = next(rows, None)
        for tick in ticks:
            if tick == previous_tick:
                frames.append(frames[-1])
                continue
            while row is not None and row["time_sec"] <= tick:
                _check_decision(env, env.next_decision(until=tick), row)
                env.apply_decision(row["selected"])
                row = next(rows, None)
            if env.next_decision(until=tick) is not None:
                raise ValueError("Timeline differs from the recorded run")
            frames.append([(max(0., gpu), max(0., cpu)) for gpu, cpu in zip(env.free_gpu, env.free_cpu)])
            previous_tick = tick
    finally:
        rows.close()
    return {"nodes": nodes, "frames": frames}


def timeline(folder):
    frames = [{"id": row["decision_id"], "time_sec": row["time_sec"], "pod_id": row["pod_id"],
               "reason": row["reason"], "action": row["candidates"][row["selected"]]["kind"]}
              for row in decision_rows(folder)]
    return {"schema_version": 1, "frames": frames}


def _sample_usage(folder, ticks):
    """Sample the last recorded state at or before each shared simulated time."""
    samples = []
    with (folder/"events.csv").open(encoding="utf-8-sig", newline="") as handle:
        events = csv.DictReader(handle)
        current, upcoming = None, next(events, None)
        for tick in ticks:
            while upcoming is not None and float(upcoming["time_sec"]) <= tick:
                current, upcoming = upcoming, next(events, None)
            samples.append({key: float(current[key]) for key in
                            ("gpu_reserved", "cpu_reserved_cores", "waiting", "completed")})
    return samples


def compare_branches(original, alternative, decision_id):
    original, alternative = Path(original), Path(alternative)
    start = next(row["time_sec"] for row in decision_rows(original) if row["decision_id"] == decision_id)
    summaries = [json.loads((folder/"summary.json").read_text(encoding="utf-8"))
                 for folder in (original, alternative)]
    end = max(summary["sim_time_sec"] for summary in summaries)
    ticks = [start + (end-start)*i/100 for i in range(100)] + [end] if end > start else [start]
    with (original/"events.csv").open(encoding="utf-8-sig", newline="") as left, \
            (alternative/"events.csv").open(encoding="utf-8-sig", newline="") as right:
        traces = [csv.DictReader(handle) for handle in (left, right)]
        after = [(row for row in trace if float(row["time_sec"]) >= start) for trace in traces]
        first_difference = next(((a, b) for a, b in zip_longest(*after) if a != b), (None, None))
        events = [[{key: row[key] for key in ("time_sec", "event", "pod_id")}
                   for row in (first, *islice(rest, 5)) if row is not None]
                  for first, rest in zip(first_difference, after)]
    return {"time_sec": ticks, "original": _sample_usage(original, ticks),
            "alternative": _sample_usage(alternative, ticks), "original_summary": summaries[0],
            "original_events": events[0], "alternative_events": events[1]}


def resume(folder, output, *, decision_id=None, time_sec=None, candidate=None):
    """Follow recorded choices unless explicitly branching at the next decision."""
    if Path(folder).resolve() == Path(output).resolve():
        raise ValueError("Use a separate output folder for the branch")
    with (Path(folder)/"decisions.jsonl").open(encoding="utf-8") as handle:
        rows = map(json.loads, handle)
        env, manifest, pending = _restore_position(folder, rows, decision_id, time_sec, True)
        try:
            if candidate is None:
                # The original may itself be a manually chosen branch. Scoring
                # again would silently undo overrides later in its timeline.
                for row in chain((pending,) if pending is not None else (), rows):
                    _check_decision(env, env.next_decision(), row)
                    env.apply_decision(row["selected"])
                # A truncated log can still end on a perfectly valid JSON line.
                # Do not silently invent the missing tail with fresh decisions.
                if env.next_decision() is not None:
                    raise ValueError("Decision log ended before the last choice")
            else:
                if pending is None:
                    raise ValueError("No decision at or after the requested position")
                _check_decision(env, env.next_decision(), pending, all_candidates=True)
                env.apply_decision(candidate)
        except Exception:
            env._close_decision_log()
            raise
    try:
        env.finish_policy()
        summary = env.export(output)
        manifest["branch"] = {"source_run": str(Path(folder).resolve()), "decision_id": decision_id,
                              "time_sec": time_sec,
                              "candidate_index": candidate}
        if candidate is not None:
            manifest["branch"].update(applied_decision_id=pending["decision_id"],
                                      applied_time_sec=pending["time_sec"])
        (Path(output)/"run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    finally:
        env._close_decision_log()


def fork(folder, decision_id, candidate, output):
    return resume(folder, output, decision_id=decision_id, candidate=candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path)
    position = parser.add_mutually_exclusive_group(required=True)
    position.add_argument("--decision", type=int)
    position.add_argument("--time", type=float)
    position.add_argument("--checkpoint", action="store_true", help="Read position from checkpoint JSON")
    parser.add_argument("--candidate", type=int, help="Override the first choice at or after the position")
    parser.add_argument("--output", type=Path, help="Checkpoint JSON file or branch output folder")
    args = parser.parse_args()
    try:
        folder, decision, at = args.run_folder, args.decision, args.time
        if args.checkpoint:
            checkpoint = json.loads(folder.read_text(encoding="utf-8"))
            folder = checkpoint["run_folder"]
            if ("recording" in checkpoint
                    and checkpoint["recording"] != _recording_fingerprints(folder)):
                raise ValueError("The source run or decision log has changed since this checkpoint was saved")
            decision, at = (checkpoint["position"].get(key) for key in ("decision_id", "time_sec"))
        if args.candidate is not None or args.checkpoint and args.output is not None:
            if args.output is None:
                parser.error("--candidate requires a separate --output folder")
            result = resume(folder, args.output, decision_id=decision, time_sec=at, candidate=args.candidate)
        else:
            result = checkpoint_data(folder, decision_id=decision, time_sec=at)
            if args.output:
                result["recording"] = _recording_fingerprints(folder)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=True, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
