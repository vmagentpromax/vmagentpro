"""Generate simulator input from a small JSON or YAML configuration."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from tools.build_scenarios import write_csv


LOAD_LEVELS = {"low": 0.80, "high": 1.04}
FRAGMENTATION_LEVELS = {"low": 0.0, "medium": 0.5, "high": 1.0}
FILES = {"nodes": "nodes.csv", "tasks": "tasks.csv", "initial_placement": "initial_placement.csv"}
NODE_FIELDS = ("server_id", "cluster_id", "gpu_spec_public", "gpu_count", "cpu_capacity_cores")
TASK_FIELDS = ("pod_id", "gpu_request", "cpu_request_cores", "allowed_gpu_types", "submit_time_sec",
               "service_sec", "priority_class", "task_role", "arrival_generation")


def read_config(path):
    path = Path(path)
    if path.suffix.lower() not in (".json", ".yaml", ".yml"):
        raise ValueError("Config must have a .json, .yaml or .yml extension")
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError:
        raise ValueError("YAML configs require PyYAML: python -m pip install PyYAML") from None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML: {exc}") from exc


def fields(value, label, required=(), optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing:
        raise ValueError(f"{label} is missing {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{label} has unknown fields: {', '.join(sorted(map(str, unknown)))}")


def integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def duration_setting(value, label):
    if not isinstance(value, list):
        return integer(value, label)
    if len(value) != 2:
        raise ValueError(f"{label} must be a positive integer or [minimum, maximum]")
    lower, upper = (integer(part, label) for part in value)
    if lower > upper:
        raise ValueError(f"{label} minimum must be <= maximum")
    return lower if lower == upper else [lower, upper]


def duration_bounds(setting):
    return tuple(setting) if isinstance(setting, list) else (setting, setting)


def quantity(value, label, *, levels=None, minimum=0, maximum=math.inf):
    if isinstance(value, str) and levels:
        value = levels.get(value, value)
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be a finite number in [{minimum}, {maximum}]"
                         + (f" or one of {', '.join(levels)}" if levels else ""))
    return value


def apportion(total, weights):
    # Largest-remainder rounding preserves the exact total, including small pools.
    scale = max(weights)
    weights = [weight / scale for weight in weights]
    weight_sum = math.fsum(weights)
    quotas = [total * (weight / weight_sum) for weight in weights]
    shares = [math.floor(quota) for quota in quotas]
    order = sorted(range(len(shares)), key=lambda i: quotas[i] - shares[i], reverse=True)
    for i in order[:total - sum(shares)]:
        shares[i] += 1
    return shares


def validate(config):
    fields(config, "config", ("node_count", "node_types", "gpu_load", "cpu_load"),
           ("seed", "window_seconds", "service_seconds", "high_priority_fraction", "bursts",
            "initial_gpu_occupancy", "initial_fragmentation", "initial_service_seconds"))
    result = dict(config)
    result["node_count"] = integer(config["node_count"], "node_count")
    result["seed"] = integer(config.get("seed", 42), "seed", 0)
    window = integer(config.get("window_seconds", 600), "window_seconds", 2)
    service = duration_setting(config.get("service_seconds", 60), "service_seconds")
    _, longest = duration_bounds(service)
    if longest >= window:
        raise ValueError("service_seconds maximum must be less than window_seconds")
    result.update(window_seconds=window, service_seconds=service)
    result["initial_service_seconds"] = duration_setting(config.get("initial_service_seconds", service),
                                                         "initial_service_seconds")
    for key, default in (("high_priority_fraction", 0.2), ("initial_gpu_occupancy", 0.5)):
        result[key] = quantity(config.get(key, default), key, maximum=1)
    result["initial_fragmentation"] = quantity(config.get("initial_fragmentation", "low"),
                                              "initial_fragmentation", levels=FRAGMENTATION_LEVELS, maximum=1)
    for key in ("gpu_load", "cpu_load"):
        result[key] = quantity(config[key], key, levels=LOAD_LEVELS)

    profiles = config["node_types"]
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("node_types must be a nonempty list")
    for i, profile in enumerate(profiles):
        label = f"node_types[{i}]"
        fields(profile, label, ("model", "weight", "gpu_count", "cpu_cores"))
        model = profile["model"]
        if not isinstance(model, str) or not model.strip() or model != model.strip():
            raise ValueError(f"{label}.model must be a nonempty model label without surrounding spaces")
        quantity(profile["weight"], f"{label}.weight", minimum=0)
        for key in ("gpu_count", "cpu_cores"):
            integer(profile[key], f"{label}.{key}")
    if not any(profile["weight"] for profile in profiles):
        raise ValueError("At least one node type must have a positive weight")

    bursts = config.get("bursts", [])
    if not isinstance(bursts, list):
        raise ValueError("bursts must be a list")
    for i, burst in enumerate(bursts):
        label = f"bursts[{i}]"
        fields(burst, label, ("start_seconds", "duration_seconds", "weight"))
        start = quantity(burst["start_seconds"], f"{label}.start_seconds", maximum=window - longest)
        quantity(burst["duration_seconds"], f"{label}.duration_seconds", maximum=window - longest - start)
        if not quantity(burst["weight"], f"{label}.weight"):
            raise ValueError(f"{label}.weight must be positive")
    result["bursts"] = bursts
    return result


def task(pod_id, gpu, cpu, models, submit, service, generation):
    return {"pod_id": pod_id, "gpu_request": gpu, "cpu_request_cores": cpu,
            "allowed_gpu_types": json.dumps(models, ensure_ascii=False), "submit_time_sec": submit,
            "service_sec": service, "priority_class": "LP",
            "task_role": "initial_background" if generation == "initial" else "formal_arrival",
            "arrival_generation": generation}


def task_shapes(budget, shapes, shortest, longest, rng):
    if shortest == longest:
        while budget:
            size = min(budget, rng.choice(shapes))
            yield size, shortest
            budget -= size
        return

    # A one-unit task can use any duration in the interval. The feasible work
    # totals for k such tasks are every integer from k*shortest to k*longest.
    slots = budget // shortest
    if budget > slots * longest:
        budget = min((slots * longest, (slots + 1) * shortest), key=lambda work: abs(work - budget))
    while budget:
        service = rng.randint(shortest, longest)
        size = max(1, min(budget // service, rng.choice(shapes)))
        remaining = budget - size * service
        if remaining < 0 or remaining > (remaining // shortest) * longest:
            # Keep the rest representable by choosing one feasible unit task.
            size = 1
            remaining_slots = (budget + longest - 1) // longest - 1
            service = rng.randint(max(shortest, budget - remaining_slots * longest),
                                  min(longest, budget - remaining_slots * shortest))
        yield size, service
        budget -= size * service


def generate(config, output):
    config = validate(config)
    rng = random.Random(config["seed"])
    opening_rng = random.Random(f'{config["seed"]}:initial')
    window = config["window_seconds"]
    shortest, longest = duration_bounds(config["service_seconds"])
    initial_shortest, initial_longest = duration_bounds(config["initial_service_seconds"])
    profiles = config["node_types"]
    node_counts = apportion(config["node_count"], [profile["weight"] for profile in profiles])
    nodes, background, placement = [], [], []
    gpu_capacity_by_model, max_cards_by_model = Counter(), Counter()
    partial_free, empty_nodes = 0, 0
    for profile, count in zip(profiles, node_counts):
        if not count:
            continue
        model, cards, cores = (profile[key] for key in ("model", "gpu_count", "cpu_cores"))
        gpu_capacity_by_model[model] += count * cards
        max_cards_by_model[model] = max(max_cards_by_model[model], cards)
        used = round(count * cards * config["initial_gpu_occupancy"])
        packed = (used + cards - 1) // cards
        spread = min(count, used)
        active = packed + round((spread - packed) * config["initial_fragmentation"])
        per_node, extra = divmod(used, active) if active else (0, 0)
        for i in range(count):
            sid = f"node-{len(nodes) + 1:05d}"
            nodes.append(dict(zip(NODE_FIELDS, (sid, "synthetic", model, cards, cores))))
            busy = per_node + (i < extra) if i < active else 0
            if busy:
                pid = f"initial-{sid}"
                remaining = opening_rng.randint(initial_shortest, initial_longest)
                background.append(task(pid, busy, 0, [model], 0, remaining, "initial"))
                placement.append({"pod_id": pid, "server_id": sid})
                partial_free += cards - busy
            else:
                empty_nodes += 1

    windows = [{"start_seconds": 0, "duration_seconds": window - longest, "weight": 1}, *config["bursts"]]
    weights = [wave["weight"] for wave in windows]
    cpu_capacity = sum(node["cpu_capacity_cores"] for node in nodes)
    gpu_capacity = sum(gpu_capacity_by_model.values())
    cpu_shape = max(1, min(node["cpu_capacity_cores"] for node in nodes) // 4)
    # Fixed-duration presets apportion demand in task-sized time units as before.
    # Ranges apportion card-seconds and core-seconds directly.
    budget_unit = shortest if shortest == longest else 1
    gpu_budget = round(gpu_capacity * config["gpu_load"] * window / budget_unit)
    cpu_budget = round(cpu_capacity * config["cpu_load"] * window / budget_unit)
    models = sorted(gpu_capacity_by_model)
    budgets = apportion(gpu_budget, [gpu_capacity_by_model[model] for model in models])
    streams = [(model, amount, max_cards_by_model[model]) for model, amount in zip(models, budgets)]
    streams.append((None, cpu_budget, cpu_shape))

    arrivals = []
    offered_work = Counter()
    for model, amount, largest in streams:
        shapes = sorted({max(1, largest // 2), largest})
        for i, (wave, budget) in enumerate(zip(windows, apportion(amount, weights))):
            for size, service in task_shapes(budget, shapes, shortest, longest, rng):
                submit = wave["start_seconds"] + rng.random() * wave["duration_seconds"]
                gpu, cpu, allowed = (size, 0, [model]) if model else (0, size, [])
                offered_work["gpu" if model else "cpu"] += size * service
                pid = f"arrival-{len(arrivals) + 1:07d}"
                arrivals.append(task(pid, gpu, cpu, allowed, submit, service, "baseline" if i == 0 else f"burst-{i}"))
    for row in rng.sample(arrivals, round(len(arrivals) * config["high_priority_fraction"])):
        row["priority_class"] = "HP"
    if not arrivals and not background:
        raise ValueError("This configuration generates no tasks; increase a load or the initial GPU occupancy")
    arrivals.sort(key=lambda row: (row["submit_time_sec"], row["pod_id"]))

    manifest = {
        "id": "synthetic", "name": "Synthetic scenario", "inputs": FILES, "config": config,
        "node_count": len(nodes), "node_models": dict(Counter(node["gpu_spec_public"] for node in nodes)),
        "arrival_tasks": len(arrivals), "initially_placed_tasks": len(placement),
        "arrival_priority_counts": dict(Counter(row["priority_class"] for row in arrivals)),
        "arrival_generation_counts": dict(Counter(row["arrival_generation"] for row in arrivals)),
        "arrival_offered_load_ratio": {"gpu": offered_work["gpu"] / (gpu_capacity * window),
                                       "cpu": offered_work["cpu"] / (cpu_capacity * window)},
        "initial_layout": {"occupied_gpus": sum(row["gpu_request"] for row in background),
                           "free_gpus_on_partially_occupied_nodes": partial_free, "empty_gpu_nodes": empty_nodes},
        "run": {"clock": "fast", "measurement_seconds": window, "seed": config["seed"],
                "max_sim_time": window + initial_longest + sum(row["service_sec"] for row in arrivals)},
    }
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output path already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "scene"
        staging.mkdir()
        write_csv(staging / FILES["nodes"], NODE_FIELDS, nodes)
        write_csv(staging / FILES["tasks"], TASK_FIELDS, [*background, *arrivals])
        write_csv(staging / FILES["initial_placement"], ("pod_id", "server_id"), placement)
        with (staging / "scenario.json").open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON or YAML configuration file")
    parser.add_argument("--out", required=True, type=Path, help="New directory for generated files")
    args = parser.parse_args()
    try:
        manifest = generate(read_config(args.config), args.out)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Generated {manifest['node_count']} nodes, {manifest['arrival_tasks']} arrivals, "
          f"{manifest['initially_placed_tasks']} initially placed tasks in {args.out}")


if __name__ == "__main__":
    main()
