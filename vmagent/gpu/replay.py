"""Rebuild fast-clock state from an input manifest and recorded choices."""
import argparse
import csv
import hashlib
from itertools import islice, zip_longest
import json
from pathlib import Path

from .contract import number
from .run import make_environment


def input_fingerprints(manifest):
    paths = {key: manifest[key] for key in ("nodes", "tasks", "initial_placement") if manifest.get(key)}
    policy_file = Path(manifest["policy"])
    if policy_file.is_file():
        paths["policy"] = policy_file
    result = {}
    for key, path in paths.items():
        with Path(path).open("rb") as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024*1024), b""):
                digest.update(chunk)
            result[key] = digest.hexdigest()
    return result


def _recorded_environment(folder, record_decisions=False):
    manifest = json.loads((folder/"run_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("replay_inputs") or manifest["replay_inputs"] != input_fingerprints(manifest):
        raise ValueError("The run lacks a replay manifest or its input files have changed")
    env, _ = make_environment(manifest["nodes"], manifest["tasks"],
                              initial_placement=manifest["initial_placement"], **manifest["options"])
    env.start_policy(manifest["policy"], record_decisions=record_decisions)
    return env, manifest


def _recorded_context(env, row, until=None):
    context = env.next_decision(until=until)
    if (context is None or context.time_sec != row["time_sec"]
            or env.decision_count != row["decision_id"]
            or (context.request.pod_id if context.request else None) != row["pod_id"]):
        raise ValueError("Timeline differs from the recorded run")
    return context


def _apply_recorded_choice(env, context, row):
    index = row["selected"]
    actual = json.dumps(context.actions[index].detail(), sort_keys=True)
    if actual != json.dumps(row["candidates"][index], sort_keys=True):
        raise ValueError("Recorded choice differs from the reconstructed candidate")
    env.apply_decision(index)


def restore(folder, *, decision_id=None, time_sec=None, record_decisions=False):
    """Return (environment, manifest, decision row) at the requested position.

    A time denotes the state before the first choice at that time. Decision IDs
    disambiguate multiple choices with the same timestamp.
    """
    if (decision_id is None) == (time_sec is None):
        raise ValueError("Specify exactly one of decision_id and time_sec")
    if decision_id is not None and (type(decision_id) is not int or decision_id < 0):
        raise ValueError("decision_id must be a nonnegative integer")
    if time_sec is not None:
        time_sec = number(time_sec, "time_sec")
    folder = Path(folder)
    env, manifest = _recorded_environment(folder, record_decisions)
    with (folder/"decisions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if time_sec is not None and time_sec < row["time_sec"]:
                if env.next_decision(until=time_sec) is not None:
                    raise ValueError("Timeline differs from the recorded run")
                return env, manifest, None
            context = _recorded_context(env, row, time_sec)
            if decision_id == row["decision_id"] or time_sec == row["time_sec"]:
                return env, manifest, row
            _apply_recorded_choice(env, context, row)
    if time_sec is None:
        raise ValueError("Decision does not exist in the recorded run")
    if env.next_decision(until=time_sec) is not None:
        raise ValueError("Timeline ended before the requested position")
    if env.current_time+1e-9 < time_sec:
        raise ValueError("Requested time is past the end of the recorded run")
    return env, manifest, None


def checkpoint_data(folder, *, decision_id=None, time_sec=None):
    env, manifest, row = restore(folder, decision_id=decision_id, time_sec=time_sec)
    task = env.by_id.get(row["pod_id"]) if row else None
    return {
        "schema_version": 1, "run_folder": str(Path(folder).resolve()),
        "position": {"decision_id": decision_id} if decision_id is not None else {"time_sec": time_sec},
        "policy": manifest["policy"],
        "decision": row, "state": env.snapshot(),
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
                _apply_recorded_choice(env, _recorded_context(env, row, tick), row)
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
    if Path(folder).resolve() == Path(output).resolve():
        raise ValueError("Use a separate output folder for the branch")
    env, manifest, _ = restore(folder, decision_id=decision_id, time_sec=time_sec, record_decisions=True)
    try:
        if candidate is not None:
            if env._decision is None:
                raise ValueError("Choose a candidate at a decision point")
            env.apply_decision(candidate)
        env.finish_policy()
        summary = env.export(output)
        manifest["branch"] = {"source_run": str(Path(folder).resolve()), "decision_id": decision_id,
                              "time_sec": time_sec,
                              "candidate_index": candidate}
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
    parser.add_argument("--candidate", type=int, help="Override one candidate and run to the end")
    parser.add_argument("--output", type=Path, help="Checkpoint JSON file or branch output folder")
    args = parser.parse_args()
    try:
        folder, decision, at = args.run_folder, args.decision, args.time
        if args.checkpoint:
            checkpoint = json.loads(folder.read_text(encoding="utf-8"))
            folder = checkpoint["run_folder"]
            decision, at = (checkpoint["position"].get(key) for key in ("decision_id", "time_sec"))
        if args.candidate is not None or args.checkpoint and args.output is not None:
            if args.output is None:
                parser.error("--candidate requires a separate --output folder")
            result = resume(folder, args.output, decision_id=decision, time_sec=at, candidate=args.candidate)
        else:
            result = checkpoint_data(folder, decision_id=decision, time_sec=at)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=True, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
