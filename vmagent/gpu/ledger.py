"""Per-node GPU/CPU reservation ledger: what fits, what is taken, and the invariant.

This is the module the collaborator's defragmentation engine has to land on (M10).
Her `engine.py` recomputes occupancy from scratch at every event (`st.check()` walks
all pods of all hosts); this ledger keeps incremental per-node totals and asserts
them against the free vectors instead. Consolidating allocate/release here is also
M4's first item: the same five- and seven-line blocks used to be written out three
times, in `_place`, in `_process_due` and in `_evict`.

Priority bookkeeping (which HP/LP tasks sit on a node, which are preemptible spot
tasks) deliberately stays with the caller: it is SpotGPU state, not ledger state,
and a migration policy must not have to know about it.
"""
from collections import Counter
from bisect import bisect_left
from functools import lru_cache

from .contract import EPS


class LedgerMixin:
    def _reset_ledger_totals(self):
        self.capacity_by_model = {
            model: (sum(self.nodes[j].gpu_capacity for j in indices),
                    sum(self.nodes[j].cpu_capacity for j in indices))
            for model, indices in self.model_nodes.items()}
        self.free_profiles = {model: Counter((self.free_gpu[j], self.free_cpu[j]) for j in indices)
                              for model, indices in self.model_nodes.items()}
        self._indexed_gpu, self._indexed_cpu = self.free_gpu, self.free_cpu
        self._free_frontiers = {}
        self.model_reserved_gpu = dict.fromkeys(self.model_nodes, 0.)
        self.model_reserved_cpu = dict.fromkeys(self.model_nodes, 0.)
        self.reserved_gpu = self.reserved_cpu = self.stranded_gpus = 0.
        self.partial_nodes = 0
        self.protected_slots = sum(self._protected_slot(j, g, self.free_cpu[j])
                                   for j, g in enumerate(self.free_gpu))
        self.resource_generation = 0
        self._dirty_nodes = set()
        self._empty_pool_fit = lru_cache(maxsize=8192)(self._compute_empty_pool_fit)
        self._model_indices = lru_cache(maxsize=128)(self._compute_model_indices)

    def _compute_model_indices(self, models):
        return tuple(sorted({j for model in models for j in self.model_nodes.get(model, ())}))

    def _eligible_indices(self, task):
        return range(len(self.nodes)) if task.gpu == 0 else self._model_indices(task.allowed_gpu_types)

    def _compute_empty_pool_fit(self, gpu, cpu, models):
        indices = range(len(self.nodes)) if gpu == 0 else self._model_indices(models)
        return any(self.nodes[j].gpu_capacity+EPS >= gpu
                   and self.nodes[j].cpu_capacity*(1-self.background)+EPS >= cpu for j in indices)

    def _fits_empty_pool(self, task):
        return self._empty_pool_fit(task.gpu, task.cpu, task.allowed_gpu_types)

    def _indexed_free_capacity(self):
        return self.free_gpu is self._indexed_gpu and self.free_cpu is self._indexed_cpu

    def _fits_profiles(self, gpu, cpu, models):
        for model in models:
            if model not in self.free_profiles:
                continue
            frontier = self._free_frontiers.get(model)
            if frontier is None:
                at_gpu = {}
                for g, c in self.free_profiles[model]:
                    if c > at_gpu.get(g, -1.):
                        at_gpu[g] = c
                levels = sorted(at_gpu)
                highest = -1.
                cpu_max = [0.] * len(levels)
                for j in range(len(levels)-1, -1, -1):
                    highest = max(highest, at_gpu[levels[j]])
                    cpu_max[j] = highest
                frontier = self._free_frontiers[model] = levels, cpu_max
            levels, cpu_max = frontier
            at = bisect_left(levels, gpu-EPS)
            if at < len(levels) and cpu_max[at]+EPS >= cpu:
                return True
        return False

    def _update_reservations(self, index, old_gpu, old_cpu):
        node = self.nodes[index]
        model = node.gpu_type
        gpu, cpu = self.free_gpu[index], self.free_cpu[index]
        gpu_delta, cpu_delta = old_gpu-gpu, old_cpu-cpu
        self.reserved_gpu += gpu_delta
        self.reserved_cpu += cpu_delta
        self.model_reserved_gpu[model] += gpu_delta
        self.model_reserved_cpu[model] += cpu_delta
        previous = EPS < node.gpu_capacity-old_gpu < node.gpu_capacity-EPS
        current = EPS < node.gpu_capacity-gpu < node.gpu_capacity-EPS
        self.partial_nodes += int(current)-int(previous)
        self.stranded_gpus += (gpu if current else 0.)-(old_gpu if previous else 0.)
        self.protected_slots += (int(self._protected_slot(index, gpu, cpu))
                                 - int(self._protected_slot(index, old_gpu, old_cpu)))
        if self._indexed_free_capacity():
            counts = self.free_profiles[model]
            counts[old_gpu, old_cpu] -= 1
            if not counts[old_gpu, old_cpu]:
                del counts[old_gpu, old_cpu]
            counts[gpu, cpu] += 1
            self._free_frontiers.pop(model, None)
        self._dirty_nodes.add(index)
        self.resource_generation += 1

    def _fits(self, task, index, empty=False):
        node = self.nodes[index]
        gpu = node.gpu_capacity if empty else self.free_gpu[index]
        cpu = node.cpu_capacity*(1-self.background) if empty else self.free_cpu[index]
        return ((task.gpu == 0 or node.gpu_type in task.allowed_gpu_types)
                and task.gpu <= gpu+EPS and task.cpu <= cpu+EPS)

    def _any_fits(self, task, max_free_cpu=None):
        if task.gpu == 0:
            if max_free_cpu is None:
                max_free_cpu = max(self.free_cpu)
            return task.cpu <= max_free_cpu+EPS
        if self._indexed_free_capacity():
            return self._fits_profiles(task.gpu, task.cpu, task.allowed_gpu_types)
        return any(self._fits(task, j) for model in task.allowed_gpu_types
                   for j in self.model_nodes.get(model, ()))

    def allocate(self, pid, index):
        """Reserve a task's request on a node. Order of operations is preserved so
        that float results match the pre-split engine exactly."""
        self._reserve(pid, index)
        self.node_running_count[index] += 1

    def _reserve(self, pid, index):
        task = self.by_id[pid]
        old_gpu, old_cpu = self.free_gpu[index], self.free_cpu[index]
        self.free_gpu[index] -= task.gpu
        self.free_cpu[index] -= task.cpu
        self.node_gpu_used[index] += task.gpu
        self.node_cpu_used[index] += task.cpu
        self._update_reservations(index, old_gpu, old_cpu)

    def release(self, pid, index):
        """Return a task's request to a node, clamped to capacity.

        The clamp is not dead code: a double release (releasing a task that was
        already released) would otherwise silently inflate free capacity past the
        node's total and be caught only by the invariant below.
        """
        task = self.by_id[pid]
        node = self.nodes[index]
        old_gpu, old_cpu = self.free_gpu[index], self.free_cpu[index]
        self.free_gpu[index] += task.gpu
        self.free_cpu[index] += task.cpu
        self.free_gpu[index] = min(node.gpu_capacity, self.free_gpu[index])
        self.free_cpu[index] = min(node.cpu_capacity*(1-self.background), self.free_cpu[index])
        self.node_gpu_used[index] -= task.gpu
        self.node_cpu_used[index] -= task.cpu
        self.node_running_count[index] -= 1
        self._update_reservations(index, old_gpu, old_cpu)

    def _check_resources(self):
        # Incremental ledgers are updated at placement and completion; compare
        # them against the free-resource vectors (both accumulated in the same
        # event order, so float drift stays far below EPS).
        for j in self._dirty_nodes:
            node = self.nodes[j]
            expected_gpu = node.gpu_capacity - self.node_gpu_used[j]
            expected_cpu = node.cpu_capacity*(1-self.background) - self.node_cpu_used[j]
            if (abs(expected_gpu-self.free_gpu[j]) > 1e-7 or abs(expected_cpu-self.free_cpu[j]) > 1e-7
                    or expected_gpu < -EPS or expected_cpu < -EPS):
                raise RuntimeError("Resource ledger violated on " + node.server_id)
        self._dirty_nodes.clear()

    def _rejection_reason(self, task):
        compatible = [n for n in self.nodes if task.gpu == 0 or n.gpu_type in task.allowed_gpu_types]
        if not compatible:
            return "gpu_model_unavailable"
        if all(task.gpu > n.gpu_capacity+EPS for n in compatible):
            return "gpu_request_exceeds_single_node"
        if all(task.cpu > n.cpu_capacity*(1-self.background)+EPS for n in compatible):
            return "cpu_request_exceeds_single_node_after_background"
        return "joint_request_never_fits_one_node"
