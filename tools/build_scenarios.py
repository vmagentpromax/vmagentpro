"""Build the numbered workload suite from the frozen Alibaba trace reconstructions."""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.legacy_scenarios import LEGACY_SCENARIOS

PREEMPTION_BACKUP = LEGACY_SCENARIOS / "03_碎片整理与十场景/十场景抢占实验存档_20261111/02_原始输入"

HOUR = 3600
DAY = 24 * HOUR
WINDOW = 8 * DAY
END = HOUR + WINDOW
SEED = 20261129
NODE_COLUMNS = ("server_id", "cluster_id", "gpu_spec_public", "gpu_count", "cpu_capacity_cores", "asw_id")
TASK_COLUMNS = ("pod_id", "source_pod_id", "workload_id", "allowed_gpu_types", "gpu_request", "cpu_request_cores",
                "priority_class", "job_type_public", "submit_time_sec", "service_sec", "arrival_source",
                "duration_match_status", "migratable", "first_observed_hour", "last_observed_hour",
                "observed_hours", "right_censored")


def digest(label, identifier):
    return hashlib.sha256(f"{SEED}:{label}:{identifier}".encode()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    with path.open("rb") as handle:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_nodes(rows):
    nodes = [dict(row, gpu_count=float(row["gpu_count"]), cpu_capacity_cores=float(row["cpu_capacity_cores"]))
             for row in rows]
    return sorted(nodes, key=lambda row: row["server_id"])


def normalize(row, submit, arrival_source, duration=None):
    gpu = float(row["gpu_request"])
    return {
        "pod_id": row["pod_id"], "source_pod_id": row.get("source_pod_id") or row["pod_id"],
        "workload_id": row.get("workload_id") or "",
        "allowed_gpu_types": json.dumps([row["gpu_spec_public"]] if gpu else [], separators=(",", ":")),
        "gpu_request": gpu, "cpu_request_cores": float(row["cpu_request_cores"]),
        "priority_class": row.get("priority_class") or "Other", "job_type_public": row.get("job_type_public") or "unknown",
        "submit_time_sec": round(submit, 6),
        "service_sec": float(row["service_sec"]) if duration is None else duration,
        "arrival_source": arrival_source, "duration_match_status": row.get("duration_match_status") or "unknown",
        "migratable": row.get("migratable", "true"),
        "first_observed_hour": row.get("first_relative_hour", ""), "last_observed_hour": row.get("last_relative_hour", ""),
        "observed_hours": row.get("seen_hours", ""), "right_censored": row.get("right_boundary_observed", ""),
    }


def trace_rows(rows, shifted=False):
    """Recover the source hour and use a common deterministic offset within it."""
    warm, arrivals = [], []
    for row in rows:
        old = float(row["submit_time_sec"])
        if old == 0:
            service = float(row["service_sec"]) + (0 if shifted else HOUR)
            warm.append(normalize(row, 0, "warmup_boundary", duration=service))
        else:
            hour = int((old - (HOUR if shifted else 0)) // HOUR)
            if not 0 <= hour < WINDOW // HOUR:
                continue
            offset = int(digest("arrival", row["pod_id"])[:12], 16) / 16**12
            arrivals.append(normalize(row, HOUR * (1 + hour + offset), "first_observed_hour_hash"))
    return warm, arrivals


def seed_layout(nodes, warm):
    """Shared, policy-independent initial admission. Overflow stays in the t=0 queue."""
    free = [[n["gpu_count"], n["cpu_capacity_cores"]] for n in nodes]
    result = []
    for task in sorted(warm, key=lambda row: (row["allowed_gpu_types"] == "[]", row["pod_id"])):
        g, c = task["gpu_request"], task["cpu_request_cores"]
        for index, node in enumerate(nodes):
            if g and json.dumps([node["gpu_spec_public"]]) != task["allowed_gpu_types"]:
                continue
            if g > free[index][0] + 1e-9 or c > free[index][1] + 1e-9:
                continue
            free[index][0] -= g
            free[index][1] -= c
            result.append({"pod_id": task["pod_id"], "server_id": node["server_id"]})
            break
    return result


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def work(task, resource, submit=None):
    start = task["submit_time_sec"] if submit is None else submit
    overlap = max(0, min(END, start + task["service_sec"]) - max(HOUR, start))
    return task[resource] * overlap


def write_scene(out, slug, name, nodes, warm, arrivals, placement, selection, sources, method, **options):
    folder = out / slug
    folder.mkdir(parents=True, exist_ok=True)
    tasks = sorted([*warm, *arrivals], key=lambda row: (row["submit_time_sec"], row["pod_id"]))
    if len({row["pod_id"] for row in tasks}) != len(tasks) or not 100000 <= len(arrivals) <= 135000:
        raise ValueError(f"Invalid sequence size or duplicate ID in {slug}: {len(arrivals)}")
    if not placement or len({item["pod_id"] for item in placement}) != len(placement):
        raise ValueError(f"Invalid initial placement in {slug}")
    model_cap = Counter()
    for node in nodes:
        model_cap[node["gpu_spec_public"]] += node["gpu_count"]
    ratios = {
        "gpu": math.fsum(work(task, "gpu_request") for task in tasks) / (sum(model_cap.values()) * WINDOW),
        "cpu": math.fsum(work(task, "cpu_request_cores") for task in tasks)
        / (sum(n["cpu_capacity_cores"] for n in nodes) * WINDOW),
    }
    per_model = {
        model: math.fsum(work(task, "gpu_request") for task in tasks
                         if task["allowed_gpu_types"] == json.dumps([model])) / (cap * WINDOW)
        for model, cap in model_cap.items()
    }
    write_csv(folder / "nodes.csv", NODE_COLUMNS, nodes)
    write_csv(folder / "tasks.csv", TASK_COLUMNS, tasks)
    write_csv(folder / "initial_placement.csv", ("pod_id", "server_id"), placement)
    files = {key: filename for key, filename in (("nodes", "nodes.csv"), ("tasks", "tasks.csv"),
                                                 ("initial_placement", "initial_placement.csv"))}
    manifest = {
        "schema_version": 2, "id": folder.name[:5], "name": name, "method": method,
        "inputs": files, "node_selection": selection, "source_sha256": sources,
        "node_count": len(nodes), "node_models": dict(sorted(Counter(n["gpu_spec_public"] for n in nodes).items())),
        "warmup_tasks": len(warm), "initially_placed_tasks": len(placement), "arrival_tasks": len(arrivals),
        "gpu_arrival_tasks": sum(task["gpu_request"] > 0 for task in arrivals),
        "task_duration_sources": dict(sorted(Counter(task["duration_match_status"] for task in tasks).items())),
        "offered_load_ratio": ratios, "offered_gpu_ratio_by_model": per_model,
        "run": {"clock": "fast", "queue_policy": "backfill", "measurement_start_seconds": HOUR,
                "measurement_seconds": WINDOW, "max_sim_time": HOUR + 90 * DAY,
                "cpu_background_fraction": 0, "checkpoint_interval": HOUR, "seed": 42,
                "policy": "first_fit", "migration": "none", "migration_max_total_moves": 80, **options},
        "sha256": {name: sha(folder / name) for name in files.values()},
    }
    with (folder / "scenario.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f'{manifest["id"]}: {len(nodes)} nodes, {len(warm)}+{len(arrivals)} tasks, '
          f'GPU={ratios["gpu"]:.3f} CPU={ratios["cpu"]:.3f}', flush=True)


def select_cpu(rows, count):
    gpu = [task for task in rows if task["gpu_request"] > 0]
    cpu = [task for task in rows if task["gpu_request"] == 0]
    count -= len(gpu)
    if not 0 < count <= len(cpu):
        raise ValueError("CPU-only sample cannot reach the requested size")
    # Systematic sample in time order, preserving the temporal distribution without changing time.
    cpu.sort(key=lambda task: (task["submit_time_sec"], task["pod_id"]))
    return gpu + [cpu[(2 * index + 1) * len(cpu) // (2 * count)] for index in range(count)]


def read_trace(path, shifted=False, nodes_path=None):
    nodes_path, tasks_path = nodes_path or path / "nodes.csv", path / "tasks.csv"
    warm, arrivals = trace_rows(read_csv(tasks_path), shifted)
    return read_nodes(read_csv(nodes_path)), warm, arrivals, {name.name: sha(name) for name in (nodes_path, tasks_path)}


F_SELECTION = ("沿用 F 的30台：day109/00 同一异构 ASW，从长周期与回放窗口内规格稳定的节点中，"
               "按八天 Pod 观测数分别取20台 XPU-A 和10台 H20；每台8卡192核。")
FRAG_SELECTION = ("继承 S1–S4 的 day0/00 库存样本：同集群 H20、8卡192核的100台真实服务器，"
                  "旧基准以固定种子20261108无放回选取；沿用原库存与布局 ID。")


def raw_inventory(db, root, day, nodes):
    snapshot = root / "asi_opensource_server_hourly" / f"day={day}" / "hour=00"
    files = sorted(str(path) for path in snapshot.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(snapshot)
    observed = set(db.execute("""
        SELECT server_id, cluster_id, gpu_spec_public, gpu_count, cpu_capacity_cores
        FROM read_parquet(?)
        """, [files]).fetchall())
    if any(tuple(node[key] for key in NODE_COLUMNS[:5]) not in observed for node in nodes):
        raise ValueError(f"Archive inventory disagrees with {snapshot}")


def preemption(out, archive, f, db, raw):
    nodes, warm, arrivals, source = f
    write_scene(out, "02_preemption/02_01_f_heterogeneous", "抢占 · F 异构回放",
                nodes, warm, arrivals, seed_layout(nodes, warm), F_SELECTION,
                {"P0_real_F8d": source}, "承接 F/P0 的原始窗口、优先级与需求，八天连续回放。", policy="spotgpu")
    for sid, folder, name, size, day, text in (
        ("02_02_h20_capacity", "P7_real_H20_15d", "抢占 · 独立 H20 缩池", 19, 158,
         "沿用 P9 缩池办法，从 P7 选出的30台 8卡224核 H20 按 server_id 取前19台；保留30台源池的到达负载。"),
        ("02_03_xpud_trace", "P8_real_XPUD_15d", "抢占 · 独立 XPU-D 回放", 30, 132,
         "沿用 P8 的30台 8卡192核 XPU-D；从15天每日00点规格稳定的节点中，按首小时 min(HP,LP) GPU小时降序取前30。"),
    ):
        nodes, warm, arrivals, hashes = read_trace(archive / folder)
        nodes = nodes[:size]
        raw_inventory(db, raw, day, nodes)
        tasks = select_cpu(arrivals, 119000)
        write_scene(out, "02_preemption/" + sid, name, nodes, warm, tasks, seed_layout(nodes, warm), text,
                    {folder: hashes}, f"采用 {folder} 前8天，全部 GPU 到达及边界任务，CPU-only 按时间等距抽样。",
                    policy="spotgpu")

    nodes, warm, arrivals, source = f
    warm = [task for task in warm if task["gpu_request"] > 0 and task["service_sec"] <= HOUR + DAY]
    path = archive / "P2_burst" / "tasks.csv"
    burst = []
    for row in read_csv(path):
        time = float(row["submit_time_sec"])
        if 0 <= time < WINDOW:
            burst.append(normalize(row, HOUR + time, "archived_hp_burst"))
    cpu_slots = select_cpu([task for task in arrivals if not task["gpu_request"]], 119000 - len(burst))
    target = .76 * WINDOW * sum(n["cpu_capacity_cores"] for n in nodes)
    contribution = math.fsum(work(task, "cpu_request_cores") for task in warm + burst)
    cpu = mix_templates(cpu_slots, cpu_slots, "cpu_request_cores", target - contribution, "burst-cpu")
    write_scene(out, "02_preemption/02_04_f_hp_bursts", "抢占 · F 的 HP 周期突发",
                nodes, warm, burst + cpu, seed_layout(nodes, warm), F_SELECTION,
                {"P0_real_F8d": source, "P2_burst": {"tasks.csv": sha(path)}},
                "保留 P2 前8天的 GPU 到达与时长，每6小时的前30分钟集中释放 HP；预热只载入 F 中剩余时长至多一天的 GPU 边界任务，CPU 背景校准约76%。",
                policy="spotgpu")


def parquet_rows(db, path):
    cursor = db.execute("SELECT * FROM read_parquet(?)", [str(path)])
    keys = [column[0] for column in cursor.description]
    return [dict(zip(keys, row)) for row in cursor.fetchall()]


def fragmentation(out, archive, f, h20, db, raw):
    _, _, f_arrivals, f_hashes = f
    _, _, h20_arrivals, h20_hashes = h20
    cpu = select_cpu([row for row in f_arrivals if row["gpu_request"] == 0], 100000)
    templates = defaultdict(list)
    for task in h20_arrivals:
        size = task["gpu_request"]
        if size in (1, 2, 4, 8) and task["cpu_request_cores"] <= 192 and 900 <= task["service_sec"] <= 7200:
            templates[size].append(task)
    for pool in templates.values():
        pool.sort(key=lambda task: task["pod_id"])

    for i, name, slug in ((1, "低碎片布局", "low_fragmentation"), (2, "不同迁移成本", "migration_cost"),
                          (3, "多步整理", "multi_move"), (4, "大任务突发", "large_bursts")):
        source = archive / f"S{i}_selected"
        files = {name: source / (name + ".parquet") for name in ("servers", "initial_pods", "arrivals")}
        nodes = read_nodes(parquet_rows(db, files["servers"]))
        raw_inventory(db, raw, 0, nodes)
        warm, placement = [], []
        for row in parquet_rows(db, files["initial_pods"]):
            warm.append(normalize(dict(row, duration_match_status="benchmark_residual_proxy"), 0, "warmup_boundary",
                                  duration=HOUR + row["remaining_duration_sec"]))
            placement.append({"pod_id": row["pod_id"], "server_id": row["server_id"]})
        placement.sort(key=lambda row: row["pod_id"])

        pattern = sorted(parquet_rows(db, files["arrivals"]), key=lambda row: (row["arrival_time_sec"], row["pod_id"]))
        first = []
        for row in pattern:
            first.append(normalize(dict(row, duration_match_status="benchmark_duration_proxy"),
                                   HOUR + row["arrival_time_sec"], "benchmark_opening_wave",
                                   duration=row["duration_sec"]))
        # The opening wave and initial state reproduce the original pressure experiment.
        # Later waves reuse its gap/size pattern with independent, empirically timed templates.
        rng = random.Random(SEED)
        later = []
        for wave in range(1, 48):
            for stream in range(3):
                for index, row in enumerate(pattern):
                    task = rng.choice(templates[float(row["gpu_request"])])
                    submit = HOUR + wave * 4 * HOUR + stream * 120 + row["arrival_time_sec"]
                    later.append(dict(task, pod_id=f"wave{wave:02d}-{stream}-{index:03d}",
                                      submit_time_sec=round(submit, 6), arrival_source="benchmark_repeated_wave"))
        warm_ids = {row["pod_id"] for row in warm + first}
        background = [row for row in cpu if row["pod_id"] not in warm_ids]
        write_scene(out, f"01_defragmentation/01_{i:02d}_{slug}", "碎片整理 · " + name, nodes, warm,
                    background + first + later, placement, FRAG_SELECTION,
                    {f"S{i}_selected": {key: sha(path) for key, path in files.items()},
                     "P0_real_F8d": f_hashes, "P7_real_H20_15d": h20_hashes},
                    f"沿用 S{i} 初态和首轮；每四小时三股错峰复用卡数与到达间隔；F 的十万条 CPU-only 任务作共同背景。",
                    migration="none" if i == 1 else "cheap_multi")


def mix_templates(slots, pool, resource, total, label):
    """Select a deterministic mixture at a fixed set of arrival slots."""
    if not pool:
        raise ValueError(f"Empty template pool: {label}")
    rng = random.Random(int(digest("mix", label)[:12], 16))
    ordered = sorted(pool, key=lambda task: (task[resource] * task["service_sec"], task["pod_id"]))
    q = max(1, len(ordered) // 4)
    low, high = ordered[:q], ordered[-q:]
    candidates = []
    for slot in slots:
        time = slot["submit_time_sec"]
        a, b = rng.choice(low), rng.choice(high)
        wa, wb = work(a, resource, time), work(b, resource, time)
        if wb < wa:
            a, b, wa, wb = b, a, wb, wa
        candidates.append((slot, a, b, wa, wb))
    base = math.fsum(row[3] for row in candidates)
    ceiling = math.fsum(row[4] for row in candidates)
    if not base <= total <= ceiling:
        raise ValueError(f"{label} target {total:.0f} outside [{base:.0f}, {ceiling:.0f}]")
    candidates.sort(key=lambda row: digest("mix-slot:" + label, row[0]["pod_id"]))
    chosen = []
    balance = total - base
    for slot, a, b, wa, wb in candidates:
        if balance > (wb - wa) / 2:
            template = b
            balance -= wb - wa
        else:
            template = a
        chosen.append(dict(template, pod_id=slot["pod_id"], submit_time_sec=slot["submit_time_sec"],
                           arrival_source="fixed_trace_hour_slot_template", workload_id=""))
    return chosen


def intensity(out, f):
    nodes, warm, arrivals, source = f
    placement = seed_layout(nodes, warm)
    groups = defaultdict(list)
    for task in sorted(arrivals, key=lambda row: (row["submit_time_sec"], row["pod_id"])):
        groups[task["allowed_gpu_types"]].append(task)
    gpu_parts = {}
    for gpu_level, gpu_target in enumerate((.78, 1.04)):
        chunks = []
        for model in ("H20", "XPU-A"):
            key = json.dumps([model])
            capacity = sum(n["gpu_count"] for n in nodes if n["gpu_spec_public"] == model)
            target = capacity * WINDOW * gpu_target - math.fsum(
                work(task, "gpu_request") for task in warm if task["allowed_gpu_types"] == key)
            chunks += mix_templates(groups[key], groups[key], "gpu_request", target, model)
        gpu_parts[gpu_level] = chunks

    cap_cpu = sum(n["cpu_capacity_cores"] for n in nodes)
    for gi, g_name in enumerate(("low", "high")):
        gpu_tasks = gpu_parts[gi]
        base_cpu = math.fsum(work(task, "cpu_request_cores") for task in warm + gpu_tasks)
        for ci, (c_name, target) in enumerate((("low", .80), ("high", 1.04))):
            slots = groups["[]"]
            cpu = mix_templates(slots, slots, "cpu_request_cores", cap_cpu * WINDOW * target - base_cpu, "cpu")
            write_scene(out, f"03_intensity/03_{2 * gi + ci + 1:02d}_{g_name}_gpu_{c_name}_cpu",
                        f"强度 · {'高' if gi else '低'} GPU / {'高' if ci else '低'} CPU",
                        nodes, warm, gpu_tasks + cpu, placement, F_SELECTION, {"P0_real_F8d": source},
                        "固定 F 的到达时刻、每小时任务数和机型。按完整任务模板的资源工作量混合出四个容量档。")


def build(out, raw, preemption_archive, benchmark_archive):
    import duckdb

    with duckdb.connect() as db:
        db.execute("SET threads=4")
        f = read_trace(preemption_archive / "P0_real_F8d", shifted=True, nodes_path=preemption_archive / "nodes.csv")
        raw_inventory(db, raw, 109, f[0])
        h20 = read_trace(preemption_archive / "P7_real_H20_15d")
        fragmentation(out, benchmark_archive, f, h20, db, raw)
        preemption(out, preemption_archive, f, db, raw)
        intensity(out, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("D:/cluster-trace-gpu-v2026"))
    parser.add_argument("--preemption-archive", type=Path, default=(PREEMPTION_BACKUP if PREEMPTION_BACKUP.is_dir()
                                 else Path("D:/vmagent_scenarios_preemption_20261107")))
    parser.add_argument("--benchmark-archive", type=Path, default=LEGACY_SCENARIOS /
                        "03_碎片整理与十场景/三指标数据评测工作文件_20261108/01_场景数据与构建")
    args = parser.parse_args()
    build(args.out, args.data, args.preemption_archive, args.benchmark_archive)
