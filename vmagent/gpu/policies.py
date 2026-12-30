"""Public policy interface for the unified scheduler."""
import importlib
import importlib.util
import math
import sys
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Move:
    pod_id: str
    source: str
    destination: str
    pause_sec: float
    gpu: float


@dataclass(frozen=True, slots=True)
class Action:
    kind: str
    pod_id: str | None = None
    node: int | None = None
    server_id: str | None = None
    victims: tuple = ()
    victim_losses_gpu_sec: tuple = ()
    moves: tuple = ()
    gpu_cost_sec: float = 0.
    delay_sec: float = 0.
    packing: float = 0.
    tetris: float = 0.
    fragmentation_delta: float = 0.
    youngest_elapsed: float = 0.
    planned_gpu_pause_sec: float = 0.
    two_step: bool = False

    def detail(self):
        row = {"kind": self.kind}
        if self.pod_id is not None:
            row["pod_id"] = self.pod_id
        if self.node is not None:
            row.update(node=self.node, server_id=self.server_id)
        if self.kind == "place":
            row.update(packing=self.packing, tetris=self.tetris,
                       fragmentation_delta=self.fragmentation_delta)
        elif self.kind == "preempt":
            row.update(victims=self.victims, victim_losses_gpu_sec=self.victim_losses_gpu_sec,
                       gpu_cost_sec=self.gpu_cost_sec, youngest_elapsed=self.youngest_elapsed)
        elif self.kind == "migrate":
            row.update(moves=[asdict(move) for move in self.moves], gpu_cost_sec=self.gpu_cost_sec,
                       delay_sec=self.delay_sec, planned_gpu_pause_sec=self.planned_gpu_pause_sec,
                       two_step=self.two_step)
        else:
            row["delay_sec"] = self.delay_sec
        return row


@dataclass(frozen=True, slots=True)
class NodeView:
    server_id: str
    model: str
    gpu_capacity: float
    cpu_capacity: float
    free_gpu: float
    free_cpu: float
    hp: int
    lp: int
    other: int


@dataclass(frozen=True, slots=True)
class RunningView:
    pod_id: str
    server_id: str
    priority: str
    gpu: float
    cpu: float
    elapsed_sec: float
    checkpointed_sec: float
    uncheckpointed_sec: float
    migratable: bool


@dataclass(frozen=True, slots=True)
class Request:
    pod_id: str
    gpu: float
    cpu: float
    allowed_gpu_types: tuple
    submit_time: float
    priority: str


class DecisionContext:
    """Read-only views, materialized only if a policy requests them.

    Use within score() and discard afterwards. Views contain no future arrivals
    or service durations. Candidate order is stable and breaks score ties.
    """

    def __init__(self, time_sec, request, reason, actions, queue_length,
                 next_event_sec, nodes, running, waiting, *, backfill_request=None):
        self.time_sec = time_sec
        self.request = request
        self.backfill_request = backfill_request
        self.reason = reason
        self.actions = actions
        self.queue_length = queue_length
        self.next_event_sec = next_event_sec
        self._nodes, self._running, self._waiting = nodes, running, waiting

    @cached_property
    def nodes(self):
        return self._nodes()

    @cached_property
    def running(self):
        return self._running()

    @cached_property
    def waiting(self):
        return self._waiting()


class SchedulingPolicy(ABC):
    """Return a finite scalar per offered candidate. Lower scores win.

    Implement deterministic, side-effect-free scoring for replay. Policies
    may compose mechanisms by scoring all four action kinds at each decision.
    Set compare_backfill to compare placing a later request against freeing
    resources for a blocked queue head. In these decisions context.request
    is the head, context.backfill_request is the placeable request, and
    action.pod_id identifies the request served by that candidate.
    """
    preemption = True
    reactive_migration = True
    proactive_migration = True
    fragmentation_scoring = True
    compare_backfill = False

    @abstractmethod
    def score(self, context, action):
        raise NotImplementedError

    def scores(self, context):
        return tuple(float(self.score(context, action)) for action in context.actions)


LEGACY_POLICIES = ("first_fit", "best_fit", "worst_fit", "random", "spotgpu")


class FirstFit(SchedulingPolicy):
    preemption = False
    reactive_migration = False
    proactive_migration = False
    fragmentation_scoring = False

    def score(self, context, action):
        return 0. if action.kind == "place" else 1. if action.kind == "wait" else 2.


class FGD(FirstFit):
    fragmentation_scoring = True

    def score(self, context, action):
        if action.kind == "place":
            delta = action.fragmentation_delta
            return delta / (1. + abs(delta))
        return super().score(context, action)


class Tetris(FirstFit):
    def score(self, context, action):
        if action.kind == "place":
            return -action.tetris
        return super().score(context, action)


class YoungestFirst(FirstFit):
    preemption = True

    def score(self, context, action):
        if action.kind == "preempt":
            return -1. - 1. / (1. + action.youngest_elapsed)
        return super().score(context, action)


class MinVictims(FirstFit):
    preemption = True

    def score(self, context, action):
        if action.kind == "preempt":
            return -1. - 1. / len(action.victims)
        return super().score(context, action)


class ProactivePeriodic(FirstFit):
    proactive_migration = True

    def score(self, context, action):
        if action.kind == "migrate" and action.pod_id is None:
            return -1. / (1. + action.gpu_cost_sec)
        return super().score(context, action)


class UnifiedCostAware(FirstFit):
    preemption = True
    reactive_migration = True

    def score(self, context, action):
        if action.kind == "place":
            return 0.
        if action.kind == "wait":
            return 2.
        if action.pod_id is None:
            return 3.
        # Bounded monotone transform preserves the GPU-second ordering and
        # puts reactive interventions ahead of waiting for the next event.
        return 1. + action.gpu_cost_sec / (1. + action.gpu_cost_sec)


BUILTIN_POLICIES = {
    "unified_first_fit": FirstFit, "fgd": FGD, "tetris": Tetris,
    "youngest_first": YoungestFirst, "min_victims": MinVictims,
    "proactive_periodic": ProactivePeriodic, "unified_cost_aware": UnifiedCostAware,
}


def load_policy(policy):
    if isinstance(policy, SchedulingPolicy):
        return policy
    identifier = str(policy).casefold().replace("-", "_")
    if identifier in BUILTIN_POLICIES:
        return BUILTIN_POLICIES[identifier]()
    path = Path(policy).resolve()
    if path.suffix.lower() != ".py" or not path.is_file():
        text = str(policy)
        module_name, separator, class_name = text.partition(":")
        if (separator and class_name.isidentifier()
                and all(part.isidentifier() for part in module_name.split("."))):
            module = importlib.import_module(module_name)
            return _policy_instance(getattr(module, class_name, None), text)
        raise ValueError(f"Unknown policy: {policy}. Use a built-in name, module:Class or local .py file")
    spec = importlib.util.spec_from_file_location("vmagent_user_policy", path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        # Evolution can replace a policy with another of the same byte size in
        # the same second. Timestamp-based bytecode caches then return stale code.
        code = compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
        exec(code, module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous
    return _policy_instance(getattr(module, "Policy", None), f"{path.name}:Policy")


def _policy_instance(policy_class, label):
    if not isinstance(policy_class, type) or not issubclass(policy_class, SchedulingPolicy):
        raise ValueError(f"{label} must refer to a subclass of SchedulingPolicy")
    return policy_class()


def choose(policy, context):
    scores = tuple(policy.scores(context))
    if len(scores) != len(context.actions) or any(not math.isfinite(score) for score in scores):
        raise ValueError("Policy must return one finite score per candidate")
    return min(range(len(scores)), key=scores.__getitem__), scores
