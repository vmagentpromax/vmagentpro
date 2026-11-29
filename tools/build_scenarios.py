"""Build the numbered scenario suite from the extracted Alibaba GPU v2026 Parquet tables."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = "1f28e063c4e5e1bc48ff55269617dd2f"
MODEL = "H20"
NODE_COUNT = 20
GPU, CPU = 8, 192
HOUR = 3600
START = 109 * 24
ARRIVAL_HOURS, OBSERVED_HOURS = 60, 72
MEASURE_END = (1 + ARRIVAL_HOURS) * HOUR
SEED = 42
NODE_COLUMNS = ("server_id", "cluster_id", "gpu_spec_public", "gpu_count", "cpu_capacity_cores", "asw_id")
TASK_COLUMNS = ("pod_id", "workload_id", "allowed_gpu_types", "gpu_request", "cpu_request_cores",
                "priority_class", "job_type_public", "submit_time_sec", "service_sec", "arrival_source",
                "duration_match_status", "execution_span_matches", "source_server_id",
                "first_observed_hour", "last_observed_hour", "observed_hours", "right_censored")


def digest(label, identifier):
    return hashlib.sha256(f"{SEED}:{label}:{identifier}".encode()).hexdigest()


def partition(root, table, hour):
    day, clock_hour = divmod(START + hour, 24)
    folder = root / f"asi_opensource_{table}" / f"day={day}" / f"hour={clock_hour:02}"
    files = sorted(str(path) for path in folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(folder)
    return files


def query(db, sql, params):
    cursor = db.execute(sql, params)
    columns = [col[0] for col in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def select_nodes(db, root):
    samples = []
    for hour in range(-1, OBSERVED_HOURS):
        samples.extend((path, hour) for path in partition(root, "server_hourly", hour))
    db.execute("CREATE TEMP TABLE inventory_partitions(filename VARCHAR, relative_hour INTEGER)")
    db.executemany("INSERT INTO inventory_partitions VALUES (?, ?)", samples)
    inventory = """
        SELECT server_id, cluster_id, gpu_spec_public, gpu_count, cpu_capacity_cores, asw_id, relative_hour
        FROM read_parquet(?, union_by_name = true) JOIN inventory_partitions USING(filename)
        WHERE cluster_id = ? AND gpu_spec_public = ? AND gpu_count = ? AND cpu_capacity_cores = ?
    """
    db.execute("CREATE TEMP TABLE inventory AS " + inventory, [[path for path, _ in samples], CLUSTER, MODEL, GPU, CPU])
    snapshot = query(db, "SELECT * FROM inventory WHERE relative_hour = 0", [])
    stable = {row["server_id"] for row in query(db, """
        SELECT server_id FROM inventory GROUP BY server_id
        HAVING count(*) = ? AND count(DISTINCT relative_hour) = ?
    """, [OBSERVED_HOURS + 1, OBSERVED_HOURS + 1])}
    eligible = [row for row in snapshot if row["server_id"] in stable]
    eligible.sort(key=lambda row: (hashlib.sha256(f'{SEED}:{row["server_id"]}'.encode()).hexdigest(),
                                   row["server_id"]))
    nodes = sorted(eligible[:NODE_COUNT], key=lambda row: row["server_id"])
    if len(nodes) != NODE_COUNT:
        raise ValueError(f"Need {NODE_COUNT} stable nodes, found {len(nodes)}")
    return nodes, {"snapshot_candidates": len(snapshot), "stable_candidates": len(eligible),
                   "snapshot": "109/00", "verified_first_hour": "108/23", "verified_last_hour": "111/23",
                   "verified_hours": OBSERVED_HOURS + 1, "cluster_id": CLUSTER,
                   "order": "ascending SHA256('42:' + server_id), then server_id, without replacement"}


def read_tasks(db, root, nodes):
    db.execute("CREATE TEMP TABLE node_ids(server_id VARCHAR PRIMARY KEY)")
    db.executemany("INSERT INTO node_ids VALUES (?)", [(node["server_id"],) for node in nodes])
    db.execute("CREATE TEMP TABLE warm_ids(pod_id VARCHAR PRIMARY KEY)")
    warm_files = [path for hour in (-1, 0, 1) for path in partition(root, "pod_hourly", hour)]
    candidates = query(db, """
        SELECT pod_id FROM read_parquet(?) WHERE cluster_id = ? AND gpu_spec_public = ?
          AND gpu_request = 1 AND cpu_request_cores BETWEEN 0 AND 24
          AND priority_class = 'LP' AND used_gpu_hours > 0 AND pod_id IS NOT NULL
        GROUP BY pod_id HAVING count(DISTINCT (day, hour)) = 3 AND min(cpu_request_cores) = max(cpu_request_cores)
    """, [warm_files, CLUSTER, MODEL])
    warm_ids = sorted((row["pod_id"] for row in candidates), key=lambda pid: (digest("warm", pid), pid))
    warm_ids = warm_ids[:6 * NODE_COUNT]
    if len(warm_ids) != 6 * NODE_COUNT:
        raise ValueError("Insufficient trace LPs for the controlled warm-up")
    db.executemany("INSERT INTO warm_ids VALUES (?)", [(pid,) for pid in warm_ids])
    for hour in range(-1, OBSERVED_HOURS):
        files = partition(root, "pod_hourly", hour)
        sql = """
            SELECT p.pod_id, p.workload_id::VARCHAR AS workload_id, p.server_id, p.gpu_request, p.cpu_request_cores,
                   p.priority_class, p.job_type_public, p.used_gpu_hours, ?::INTEGER AS relative_hour,
                   w.pod_id IS NOT NULL AS warm
            FROM read_parquet(?) p LEFT JOIN node_ids n USING(server_id) LEFT JOIN warm_ids w USING(pod_id)
            WHERE (n.server_id IS NOT NULL OR w.pod_id IS NOT NULL)
              AND p.cluster_id = ? AND p.gpu_spec_public = ? AND p.pod_id IS NOT NULL
              AND p.gpu_request BETWEEN 0 AND ? AND p.cpu_request_cores BETWEEN 0 AND ?
              AND (p.gpu_request > 0 OR p.cpu_request_cores > 0)
        """
        if hour == -1:
            db.execute("CREATE TEMP TABLE observations AS " + sql, [hour, files, CLUSTER, MODEL, GPU, CPU])
        else:
            db.execute("INSERT INTO observations " + sql, [hour, files, CLUSTER, MODEL, GPU, CPU])
        if hour % 12 == 0:
            print(f"Read through relative hour {hour}", flush=True)

    db.execute("""
        CREATE TEMP TABLE task_shapes AS
        WITH spans AS (
            SELECT pod_id, min(relative_hour) AS first_observed_hour, max(relative_hour) AS last_observed_hour,
                   count(DISTINCT relative_hour) AS observed_hours
            FROM observations GROUP BY pod_id
        )
        SELECT o.* EXCLUDE (relative_hour, used_gpu_hours), s.* EXCLUDE (pod_id)
        FROM observations o JOIN spans s USING(pod_id)
        WHERE o.relative_hour = s.first_observed_hour AND
              ((warm AND relative_hour = -1 AND gpu_request = 1 AND priority_class = 'LP'
                AND cpu_request_cores <= 24 AND used_gpu_hours > 0)
               OR (NOT warm AND relative_hour >= 0 AND relative_hour < ?))
        QUALIFY row_number() OVER (PARTITION BY pod_id ORDER BY server_id, gpu_request, cpu_request_cores,
                                   priority_class, workload_id, job_type_public) = 1
    """, [ARRIVAL_HOURS])
    summary = sorted(str(path) for path in (root / "asi_opensource_job_execution_summary").glob("*.parquet"))
    if not summary:
        raise FileNotFoundError(root / "asi_opensource_job_execution_summary")
    records = query(db, """
        WITH execution AS (
            SELECT j.pod_id, median(j.duration_hours) * 3600 AS span_seconds, count(*) AS n
            FROM read_parquet(?) j JOIN task_shapes s USING(pod_id)
            WHERE NOT s.warm AND j.gpu_spec_public = ? AND j.gpu_request = s.gpu_request
              AND j.gpu_request > 0 AND isfinite(j.duration_hours) AND j.duration_hours > 0
            GROUP BY j.pod_id
        )
        SELECT s.*, e.span_seconds, coalesce(e.n, 0) AS execution_span_matches
        FROM task_shapes s LEFT JOIN execution e USING(pod_id) ORDER BY pod_id
    """, [summary, MODEL])
    warm_hours = defaultdict(set)
    for row in query(db, "SELECT DISTINCT pod_id, relative_hour FROM observations WHERE warm", []):
        warm_hours[row["pod_id"]].add(row["relative_hour"])

    warm, arrivals = {}, []
    for row in records:
        task = task_record(row, warm_hours[row["pod_id"]] if row["warm"] else None)
        if row["warm"]:
            warm[row["pod_id"]] = task
        else:
            arrivals.append(task)
    return [warm[pid] for pid in warm_ids], arrivals, len(candidates)


def task_record(row, warm_hours):
    first, last = row["first_observed_hour"], row["last_observed_hour"]
    matches = row["execution_span_matches"]
    if warm_hours is not None:
        last = -1
        while last + 1 in warm_hours:
            last += 1
        if last < 1:
            raise ValueError(f'Warm-up Pod {row["pod_id"]} does not persist through the boundary')
        submit, service = 0, (last + 2) * HOUR
        arrival_source, duration_source = "warmup_boundary", "presence_remaining"
    else:
        offset = int(digest("arrival", row["pod_id"])[:12], 16) / 16**12
        submit = (first + 1 + offset) * HOUR
        arrival_source = "first_observed_hour_hash"
        if matches:
            service = row["span_seconds"]
            duration_source = "single_matching_span" if matches == 1 else "job_median_duration"
        else:
            service = (last - first + 1) * HOUR
            duration_source = "observed_presence_span"
    return {
        "pod_id": row["pod_id"], "workload_id": row["workload_id"] or "",
        "allowed_gpu_types": json.dumps([MODEL] if row["gpu_request"] else []),
        "gpu_request": row["gpu_request"], "cpu_request_cores": row["cpu_request_cores"],
        "priority_class": row["priority_class"] or "Other", "job_type_public": row["job_type_public"] or "unknown",
        "submit_time_sec": submit, "service_sec": service, "arrival_source": arrival_source,
        "duration_match_status": duration_source, "execution_span_matches": matches,
        "source_server_id": row["server_id"], "first_observed_hour": first, "last_observed_hour": last,
        "observed_hours": (last + 2) if warm_hours is not None else row["observed_hours"],
        "right_censored": int(last == OBSERVED_HOURS - 1),
    }


def window_work(task, resource):
    start = task["submit_time_sec"]
    overlap = max(0, min(MEASURE_END, start + task["service_sec"]) - max(HOUR, start))
    return task[resource] * overlap


def select_intensities(arrivals):
    """Use identical per-hour GPU and CPU-only quotas in the four workloads."""
    groups = defaultdict(list)
    for task in arrivals:
        groups[(task["first_observed_hour"], task["gpu_request"] > 0)].append(task)
    levels = {kind: [[], []] for kind in (True, False)}
    for (_, gpu_task), tasks in sorted(groups.items()):
        count = max(1, len(tasks) * 3 // 4)
        for level, direction in enumerate((-1, 1)):
            def rank(task):
                cpu_work = window_work(task, "cpu_request_cores") / CPU
                gpu_work = window_work(task, "gpu_request") / GPU
                score = direction * gpu_work - 1.05 * cpu_work if gpu_task else direction * cpu_work
                return -score, digest("intensity", task["pod_id"])

            levels[gpu_task][level].extend(sorted(tasks, key=rank)[:count])
    return levels


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_scene(folder, name, nodes, warm, per_node, arrivals, selection, method, **options):
    folder.mkdir(parents=True, exist_ok=True)
    tasks = sorted([*warm, *arrivals], key=lambda row: (row["submit_time_sec"], row["pod_id"]))
    placement = [{"pod_id": task["pod_id"], "server_id": nodes[index // per_node]["server_id"]}
                 for index, task in enumerate(warm)]
    write_csv(folder / "nodes.csv", NODE_COLUMNS, nodes)
    write_csv(folder / "tasks.csv", TASK_COLUMNS, tasks)
    write_csv(folder / "initial_placement.csv", ("pod_id", "server_id"), placement)
    ratios = {label: sum(window_work(task, field) for task in tasks) / (capacity * NODE_COUNT * ARRIVAL_HOURS * HOUR)
              for label, field, capacity in (("gpu", "gpu_request", GPU), ("cpu", "cpu_request_cores", CPU))}
    manifest = {
        "schema_version": 1, "id": folder.name[:5],
        "name": name, "method": method,
        "inputs": {key: filename for key, filename in (("nodes", "nodes.csv"), ("tasks", "tasks.csv"),
                                                       ("initial_placement", "initial_placement.csv"))},
        "node_selection": selection, "node_count": len(nodes), "warmup_tasks": len(warm),
        "arrival_tasks": len(arrivals), "gpu_arrival_tasks": sum(task["gpu_request"] > 0 for task in arrivals),
        "probe_pod_id": next((task["pod_id"] for task in arrivals
                              if task["arrival_source"] == "measurement_boundary_probe"), None),
        "warmup_pods_per_occupied_node": per_node,
        "task_duration_sources": dict(sorted(Counter(task["duration_match_status"] for task in tasks).items())),
        "presence_proxy_right_censored_tasks": sum(task["right_censored"] for task in tasks
                                                   if not task["execution_span_matches"]),
        "offered_load_ratio": ratios,
        "run": {"clock": "fast", "queue_policy": "backfill", "measurement_start_seconds": HOUR,
                "measurement_seconds": ARRIVAL_HOURS * HOUR, "max_sim_time": 90 * 24 * HOUR,
                "cpu_background_fraction": 0, "checkpoint_interval": HOUR, "seed": SEED,
                "policy": "first_fit", "migration": "none", **options},
        "sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                   for name in ("nodes.csv", "tasks.csv", "initial_placement.csv")},
    }
    with (folder / "scenario.json").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"{folder.name}: {len(warm)} + {len(arrivals)} tasks, offered {ratios}", flush=True)
    return ratios


def build(root, out):
    with duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='2GB'")
        nodes, selection = select_nodes(db, root)
        print(f"Selected {len(nodes)} nodes: {selection}", flush=True)
        warm, arrivals, warm_candidates = read_tasks(db, root, nodes)
    write_suite(out, nodes, selection, warm, arrivals, warm_candidates)


def write_suite(out, nodes, selection, warm, arrivals, warm_candidates):
    selection.update(warmup_candidate_pods=warm_candidates, eligible_source_arrival_pods=len(arrivals))
    levels = select_intensities(arrivals)
    warm_standard = warm[:4 * NODE_COUNT]
    probe = min((task for task in arrivals if task["gpu_request"] == GPU and task["priority_class"] == "HP"),
                key=lambda task: (task["submit_time_sec"], task["pod_id"]))
    controlled = [task for task in levels[True][1] + levels[False][1] if task["pod_id"] != probe["pod_id"]]
    probe_time = HOUR + 60
    if probe_time >= min(task["submit_time_sec"] for task in controlled):
        raise ValueError("The probe must precede ordinary arrivals")
    controlled.append({**probe, "submit_time_sec": probe_time, "arrival_source": "measurement_boundary_probe"})
    for slug, name, count, migration in (
        ("01_01_packed", "碎片整理 · 紧凑布局对照", 8, "none"),
        ("01_02_fragmented", "碎片整理 · 分散布局", 4, "cheap_multi"),
    ):
        write_scene(out / "01_defragmentation" / slug, name, nodes, warm_standard, count, controlled, selection,
                    "高 GPU / 高 CPU 到达序列与同一 8 卡 HP 探针，初始任务相同，布局不同。",
                    migration=migration)
    write_scene(out / "02_preemption/02_01_hp_over_lp", "抢占 · HP 到达后驱逐 LP", nodes, warm, 6,
                controlled, selection, "每台预热 6 个 1 卡 LP，测量开始后 60 秒到达一条 8 卡 HP 探针。",
                policy="spotgpu")
    loads = []
    for gpu_level in (0, 1):
        for cpu_level in (0, 1):
            index = 2 * gpu_level + cpu_level + 1
            gpu_name, cpu_name = ["low", "high"][gpu_level], ["low", "high"][cpu_level]
            name = f"强度 · {'高' if gpu_level else '低'} GPU / {'高' if cpu_level else '低'} CPU"
            folder = out / "03_intensity" / f"03_{index:02}_{gpu_name}_gpu_{cpu_name}_cpu"
            loads.append(write_scene(folder, name, nodes, warm_standard, 8,
                                     levels[True][gpu_level] + levels[False][cpu_level], selection,
                                     "逐小时从 GPU Pod 与 CPU-only Pod 中等量选取，按所需强度排序。"))
    if max(row["gpu"] for row in loads[:2]) >= min(row["gpu"] for row in loads[2:]):
        raise ValueError("GPU levels do not separate")
    if max(loads[index]["cpu"] for index in (0, 2)) >= min(loads[index]["cpu"] for index in (1, 3)):
        raise ValueError("CPU levels do not separate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="extracted Alibaba GPU v2026 tables")
    parser.add_argument("--out", type=Path, default=ROOT / "场景")
    args = parser.parse_args()
    build(args.data, args.out)
