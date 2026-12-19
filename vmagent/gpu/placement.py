"""Placement policies: rank the nodes that a pending task already fits on.

Every policy here is a pure ranking over `_fits`-valid candidates, so a new policy is
one function plus one name in the `--policy` choices (`run.py`, `matrix.py`) — it cannot
change what is feasible, only which feasible node is chosen. That boundary is where
M20 (FGD-style fragmentation-aware placement) and M24 (entropy / topology aware) attach.

WHERE EACH POLICY SITS, BY WHAT IT DOES ABOUT FRAGMENTATION
----------------------------------------------------------
The five `--policy` names are not five peers. Grouped by function:

  1. Proactive anti-fragmentation (pack at placement time)
       `best_fit`   normalised GPU+CPU leftover, summed  -> `_packing_sum`
       `spotgpu`    criterion 1 "task packing" = absolute idle GPU, which OSDI'26
                    §4.2.1 states is "to limit fragmentation"; criteria 2/3
                    (co_locate, history) are a second, orthogonal anti-fragmentation
                    device: concentrate LP so preemption stays local.
  2. Controls that do NOT optimise fragmentation
       `first_fit`  node order, no optimisation
       `random`     seeded uniform; the lower bound a clever policy must beat
       `worst_fit`  `_packing_sum` negated — deliberately spreads load and *creates*
                    fragmentation. Measured on 01_02 (100 homogeneous H20): stranded
                    GPU time 6.858% vs best_fit 2.662%, i.e. 2.58x. It is the negative
                    control that makes group 1's claim falsifiable, not a candidate.
  3. Reactive repair (after fragmentation exists) — NOT in this module
       `migration.py`, triggered by `_classify_block == "fragmentation"`.
  4. Preemption — orthogonal to fragmentation, in `preemption.py`.
  5. Not implemented: M20 FGD-style "smallest fragmentation *increment*" placement.
       That is a different objective from "least leftover": least leftover can pick a
       node whose CPU is nearly exhausted and strand its free GPUs. See the worked
       example in 准备工作/仓库结构与调度策略说明.md.

PROVENANCE — do not conflate these
----------------------------------
Only `spotgpu`'s three ranking criteria come from the Alibaba paper (OSDI'26 §4.2.1),
and they are a from-scratch implementation of its prose: the official release ships
data and figure scripts, no scheduler code. `best_fit`/`worst_fit`/`first_fit`/`random`
are classical heuristics with no paper provenance. The paper's own §4.1 fragmentation
mechanisms — IPC (iterative partitioned consolidation) and topology-aware allocation —
are NOT implemented here (M23 / M24). `migration.py` is a port of the collaborator's
independently designed reactive engine, not a variant of IPC; it differs on trigger,
objective, search depth, partitioning, iteration, downtime and locked-task constraints.

`spotgpu` is also a *knob space*, not a single policy: its placement ranking lives here,
its preemption half in preemption.py, wired together only by `GpuSchedEnv.run("spotgpu")`
setting `preempt_enabled`. The defaults reproduce the paper's §4.2 victim ranking and its
§4.2.1 placement terms, but not the paper letter for letter: `joint` is this engine's
historical prefix rule where §4.2 reads GPU-only, and §4.2 specifies no global queue
discipline, so `hp_first_queue` is a local choice. Changing a knob moves away from the
paper. In particular `best_fit` is NOT the default `spotgpu`: the two rank nodes on
different quantities (normalised GPU+CPU leftover versus idle GPU first), and measured on
four real scenario slices they differ on 3,825-3,999 of 4,000 placement decisions.
`best_fit` equals `spotgpu` only at {preemption: off, placement_terms: ("packing",),
placement_cpu_aware: "sum"}, verified decision-for-decision on 32,000 decisions.
"""


class PlacementMixin:
    def _packing_sum(self, j, task):
        """Normalised GPU leftover + normalised CPU leftover; lower means tighter.

        One implementation, three callers: `best_fit`, `worst_fit` (negated) and
        SpotGPU's `placement_cpu_aware="sum"`. The sum used to be spelled out twice,
        and the two copies were measured identical on 32,000 real-scenario placement
        decisions - but two copies of a scoring rule drift, which is the same class of
        duplicate M4 removed from allocate/release.

        The operation order is load-bearing for bit-identical floats: GPU term first,
        CPU term second, then add. Do not "simplify" it into a single fraction.
        """
        return ((self.free_gpu[j]-task.gpu)/self.nodes[j].gpu_capacity
                + (self.free_cpu[j]-task.cpu)/self.nodes[j].cpu_capacity)

    def choose_action(self, policy="first_fit"):
        task = self.by_id.get(self.pending_id)
        if task is None:
            raise RuntimeError("No placement decision is ready")
        eligible = (j for j in self._eligible_indices(task) if self._fits(task, j))
        if policy == "first_fit":
            picked = next(eligible, None)
            if picked is None:
                raise RuntimeError("No placement decision is ready")
            return picked
        valid = list(eligible)
        if not valid:
            raise RuntimeError("No placement decision is ready")
        if policy == "random":
            return self.rng.choice(valid)
        if policy == "best_fit":
            return min(valid, key=lambda j: (self._packing_sum(j, task), j))
        if policy == "worst_fit":
            return min(valid, key=lambda j: (-self._packing_sum(j, task), j))
        raise ValueError("Unknown placement policy: " + str(policy))

    def _spotgpu_choose_action(self):
        """Non-preemptive placement ranking: task packing, homogeneous
        co-location, then eviction history (SpotGPU paper criteria 1-3).

        The terms are applied as a prefix, so `placement_terms=("packing",)` is the
        paper's own ablation baseline and `("packing","co_locate")` removes only the
        eviction-history preference.
        """
        task = self.by_id[self.pending_id]
        priority = self.task_priority.get(self.pending_id, "Other")
        valid = [j for j in range(len(self.nodes)) if self._fits(task, j)]
        if not valid:
            raise RuntimeError("SpotGPU: pending task does not fit any node")

        def packing(j):
            # The historical term is an absolute GPU count, and it stays that way when
            # CPU is not consulted: normalising it would be a silent ordering change on
            # any pool whose nodes differ in GPU capacity. Normalisation only appears
            # once CPU enters the score, because a GPU count and a core count cannot be
            # added without putting them on a common scale first.
            leftover_gpu = self.free_gpu[j]-task.gpu
            if self.placement_cpu_aware == "none":
                return [leftover_gpu]
            if self.placement_cpu_aware == "lexicographic":
                # GPU leftover decides first; CPU only breaks a GPU tie. This is the
                # defragmentation benchmark's best_fit, transplanted here so the two
                # definitions can be compared inside one policy.
                return [leftover_gpu/self.nodes[j].gpu_capacity,
                        (self.free_cpu[j]-task.cpu)/self.nodes[j].cpu_capacity]
            # Same scoring rule as the `best_fit` policy, now literally the same code.
            return [self._packing_sum(j, task)]

        def rank(j):
            key = packing(j) if "packing" in self.placement_terms else [0.]
            if "co_locate" in self.placement_terms:
                resident = self.node_hp_running if priority == "HP" else self.node_lp_running
                key.append(0 if resident[j] > 0 else 1)
            if "history" in self.placement_terms:
                key.append(-self.node_evictions[j] if priority == "HP" else self.node_evictions[j])
            return tuple(key) + (j,)
        return min(valid, key=rank)
