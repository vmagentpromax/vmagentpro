"""Fixed-seed synthetic fixtures for backend scale and holdout checks."""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from vmagent.gpu.contract import NodeSpec, TaskSpec
from vmagent.gpu.environment import GpuSchedEnv
from vmagent.gpu.run import environment_stamp


def fixture(size, seed, *, arrivals_per_node=4, seconds=7200):
    """Mixed 4/8-GPU cluster with a fragmented warm start and burst arrivals."""
    rng = random.Random(seed)
    nodes, tasks, layout = [], [], {}
    prefix = f"s{seed}-"
    for j in range(size):
        model = "H20" if j % 3 else "XPU-A"
        gpu, cpu = (8., 192.) if model == "H20" else (4., 96.)
        node = NodeSpec(f"n{j:05d}", "synthetic", model, gpu, cpu)
        nodes.append(node)
        pod = f"{prefix}warm-{j:05d}"
        tasks.append(TaskSpec(pod, gpu/2, cpu/3, (model,), 0., rng.randint(600, 2200), "LP"))
        layout[pod] = node.server_id
    for i in range(size*arrivals_per_node):
        burst = (i % 4)*(seconds//4)
        at = burst+rng.randint(0, max(1, seconds//8))
        gpu = rng.choice((0., 0., 1., 2., 4., 4., 8.))
        allowed = ("H20",) if gpu == 8 else (rng.choice(("H20", "XPU-A")),)
        cpu = rng.choice((8., 24., 48., 72.))
        tasks.append(TaskSpec(f"{prefix}job-{i:06d}", gpu, cpu, allowed if gpu else (),
                              at, rng.randint(200, 2000), "HP" if i % 5 == 0 else "LP"))
    return nodes, sorted(tasks, key=lambda t: (t.submit_time, t.pod_id)), layout


def execute(size, seed, policy, record, arrivals_per_node):
    mark = time.perf_counter()
    cpu_mark = time.process_time()
    nodes, tasks, layout = fixture(size, seed, arrivals_per_node=arrivals_per_node)
    env = GpuSchedEnv(nodes, tasks, clock="fast", initial_placement=layout,
                      measurement_window=(0., 7200.), max_sim_time=14400.,
                      migration_max_plan_moves=2, migration_max_total_moves=32)
    try:
        summary = env.run(policy, record_decisions=record)
        grouped = env.grouped_metrics(summary)
        log_bytes = env._decision_log.tell() if record else 0
        return {"nodes": size, "tasks": len(tasks), "seed": seed, "policy": str(policy), "record": record,
                "decision_count": env.decision_count, "decision_log_bytes": log_bytes,
                "completed": summary["completed"], "unfinished": summary["unfinished"],
                "end_reason": summary["end_reason"], "metrics": grouped,
                "elapsed_sec": time.perf_counter()-mark, "cpu_sec": time.process_time()-cpu_mark}
    finally:
        env._close_decision_log()


def peak_rss_bytes():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else 1024*peak


def profile(size, seed, policy, record, arrivals_per_node):
    args = [sys.executable, "-m", "tools.unified_scale",
            "--child", "--sizes", str(size), "--seed", str(seed), "--policy", str(policy),
            "--arrivals-per-node", str(arrivals_per_node)]
    if record:
        args.append("--record")
    child = subprocess.run(args, capture_output=True, encoding="utf-8", check=True)
    return json.loads(child.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=(30, 150, 500, 1000, 1200))
    parser.add_argument("--seed", type=int, default=8174)
    parser.add_argument("--policy", default="unified_cost_aware")
    parser.add_argument("--arrivals-per-node", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--record", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.arrivals_per_node < 1:
        parser.error("Sizes and arrival counts must be positive")
    if args.child:
        row = execute(args.sizes[0], args.seed, args.policy, args.record, args.arrivals_per_node)
        print(json.dumps(dict(row, peak_rss_bytes=peak_rss_bytes())))
        return
    rows = []
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        for record in False, True:
            row = profile(size, args.seed, args.policy, record, args.arrivals_per_node)
            rows.append(row)
            print(f"{size:5d} nodes  record={record}  {row['elapsed_sec']:.2f}s  "
                  f"{row['peak_rss_bytes']/1048576:.1f} MiB", flush=True)
            if args.output:
                (args.output/"scale.json").write_text(
                    json.dumps({"environment": environment_stamp(), "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
