"""Candidate construction and execution for named and custom unified policies."""
import itertools
import json
import tempfile
from collections import Counter
from dataclasses import asdict, replace

from .contract import EPS, TaskSpec, number
from .policies import (BUILTIN_POLICIES, Action, DecisionContext, FGD, Move, NodeView,
                       ProactivePeriodic, Request, RunningView, Tetris, choose, load_policy)
from .preemption import checkpointed_service


class SchedulingMixin:
    def start_policy(self, policy, *, record_decisions=False):
        """Start a unified run. Decisions can then be inspected and applied manually."""
        if record_decisions and self.clock != "fast":
            raise ValueError("Decision replay requires the deterministic fast clock")
        strategy = load_policy(policy)
        with self.lock:
            self._close_decision_log()
            self._decision_log = (tempfile.TemporaryFile(mode="w+", encoding="utf-8", newline="\n")
                                  if record_decisions else None)
            self._strategy = strategy
            capable = strategy.proactive_migration or strategy.reactive_migration
            self.migration_mode = (self._configured_migration or "cheap_multi") if capable else "none"
            self.proactive_period_sec = self._default_proactive_period
            if (self.proactive_period_sec is None and self.proactive_fragmentation_threshold is None
                    and isinstance(strategy, ProactivePeriodic)):
                self.proactive_period_sec = 300.
            self.preempt_enabled = False  # the legacy clock never evicts on this path
        self.reset(unified=True)

    def _close_decision_log(self):
        if self._decision_log is not None:
            self._decision_log.close()
            self._decision_log = None

    def _reset_decisions(self):
        self.decision_count = 0
        self._decision = None
        self._next_period = self.proactive_period_sec
        self._maintenance_checked = None
        self._migration_generation = None
        self._migration_plan_cache = {}
        self._migration_running_by_node = None
        self._victim_generation = None
        self._victim_capacity = {}
        self._victim_progress = {}
        self._wait_until = None
        self._reduce_placement_candidates = False

    @staticmethod
    def _request(task):
        return Request(task.pod_id, task.gpu, task.cpu, task.allowed_gpu_types,
                       task.submit_time, task.priority)

    def _node_views(self):
        other = Counter(j for pid, j in self.running.items() if self.by_id[pid].priority not in ("HP", "LP"))
        return tuple(NodeView(
            n.server_id, n.gpu_type, n.gpu_capacity, n.cpu_capacity*(1-self.background),
            self.free_gpu[j], self.free_cpu[j], self.node_hp_running[j], self.node_lp_running[j],
            other[j])
            for j, n in enumerate(self.nodes))

    def _running_views(self):
        busy = self.migration_current["pod_id"] if self.migration_current else None
        rows = []
        for pid, j in self.running.items():
            task = self.by_id[pid]
            elapsed = self._elapsed_service(pid)
            saved = checkpointed_service(elapsed, self.checkpoint_interval, self.current_time)
            rows.append(RunningView(pid, self.server_ids[j], task.priority, task.gpu, task.cpu,
                                    elapsed, self.preserved_progress.get(pid, 0.)+saved,
                                    max(0., elapsed-saved), pid != busy and self._migratable(pid)))
        return tuple(rows)

    def _context(self, pid, reason, actions, *, backfill=None):
        event_time = self._next_policy_event()
        if event_time is not None and event_time > self.current_time:
            actions.append(Action("wait", pod_id=pid, delay_sec=event_time-self.current_time))
        if not actions:
            return None
        return DecisionContext(self.current_time, self._request(self.by_id[pid]) if pid else None,
                               reason, tuple(actions), len(self.waiting), event_time,
                               self._node_views, self._running_views,
                               lambda: tuple(self._request(self.by_id[p]) for p in self.waiting),
                               backfill_request=self._request(self.by_id[backfill]) if backfill else None)

    def _placement_actions(self, pid):
        task = self.by_id[pid]
        # FGD's demand distribution is a fixed-card-width proxy, conditioned
        # on this request's CPU/GPU ratio. Nothing reads test-trace futures.
        widths = (1., 2., 4., 8.)
        ratio = task.cpu/task.gpu if task.gpu else 0.
        residual_cost = {}
        actions = []
        reduced = self._reduce_placement_candidates
        policy_type = type(self._strategy)
        best = None
        for j in self._eligible_indices(task):
            n = self.nodes[j]
            g, c = self.free_gpu[j], self.free_cpu[j]
            if task.gpu > g+EPS or task.cpu > c+EPS:
                continue
            if reduced and policy_type not in (FGD, Tetris):
                return [Action("place", pid, j, n.server_id)]
            cap_cpu = n.cpu_capacity*(1-self.background)
            g2, c2 = max(0., g-task.gpu), max(0., c-task.cpu)
            delta = 0.
            if task.gpu and self._strategy.fragmentation_scoring:
                for gr, cr in ((g, c), (g2, c2)):
                    key = n.gpu_capacity, gr, cr
                    if key not in residual_cost:
                        valid = [width for width in widths if width <= n.gpu_capacity]
                        residual_cost[key] = (gr*sum(gr+EPS < w or cr+EPS < w*ratio for w in valid)
                                              / len(valid) if valid else 0.)
                delta = residual_cost[n.gpu_capacity, g2, c2]-residual_cost[n.gpu_capacity, g, c]
            dot = (g*task.gpu/(n.gpu_capacity*n.gpu_capacity)
                   + (c*task.cpu/(cap_cpu*cap_cpu) if cap_cpu else 0.))
            packing = g2/n.gpu_capacity + (c2/cap_cpu if cap_cpu else 0.)
            if reduced:
                rank = delta if policy_type is FGD else -dot
                if best is None or rank < best:
                    best = rank
                    actions[:] = [Action("place", pid, j, n.server_id, packing=packing,
                                         tetris=dot, fragmentation_delta=delta)]
            else:
                actions.append(Action("place", pid, j, n.server_id, packing=packing,
                                      tetris=dot, fragmentation_delta=delta))
        return actions

    def _preemption_actions(self, pid):
        task = self.by_id[pid]
        if task.priority != "HP" or task.gpu <= 0:
            return []
        moving = self.migration_current["pod_id"] if self.migration_current else None
        generation = self.resource_generation, self.current_time, moving
        if self._victim_generation != generation:
            self._victim_generation = generation
            self._victim_capacity.clear()
            self._victim_progress.clear()
        actions = []
        for j in self._eligible_indices(task):
            if not self.node_spot_pids[j] or not self._fits(task, j, empty=True):
                continue
            need_g = task.gpu-self.free_gpu[j]-EPS
            need_c = task.cpu-self.free_cpu[j]-EPS
            if need_g <= 0. and need_c <= 0.:
                continue
            if j not in self._victim_capacity:
                victims = sorted(p for p in self.node_spot_pids[j] if p != moving)
                self._victim_capacity[j] = (victims, sum(self.by_id[p].gpu for p in victims),
                                             sum(self.by_id[p].cpu for p in victims))
            victims, reclaim_g, reclaim_c = self._victim_capacity[j]
            if reclaim_g < need_g or reclaim_c < need_c:
                continue
            if j not in self._victim_progress:
                age = {p: self._elapsed_service(p) for p in victims}
                cost = {p: self._spotgpu_victim_cost(p) for p in victims}
                self._victim_progress[j] = (age, cost, sorted(victims, key=lambda p: (cost[p], p)),
                                             sorted(victims, key=lambda p: (age[p], p)))
            age, cost, by_cost, by_age = self._victim_progress[j]

            def prefix(order):
                g = c = 0.
                for end, p in enumerate(order, 1):
                    g += self.by_id[p].gpu
                    c += self.by_id[p].cpu
                    if g >= need_g and c >= need_c:
                        return tuple(sorted(order[:end]))

            cheap = prefix(by_cost)
            young = prefix(by_age)
            # Search only up to the smallest known feasible prefix. Both
            # resource dimensions are checked even when only one is deficient.
            small = self._fewest_victims(victims, need_g, need_c, cost,
                                         min(len(cheap), len(young)))
            for group in dict.fromkeys((cheap, young, small)):
                losses = tuple(cost[p] for p in group)
                actions.append(Action("preempt", pid, j, self.server_ids[j], group,
                                      losses, gpu_cost_sec=sum(losses),
                                      youngest_elapsed=max(age[p] for p in group)))
        return actions

    def _fewest_victims(self, victims, need_g, need_c, costs, upper):
        # Cap progress at the deficit and merge identical (GPU, CPU) states.
        # The first field in the value is the tie-break among equal-size sets.
        need_g, need_c = max(0., need_g), max(0., need_c)
        states = [{} for _ in range(upper+1)]
        states[0][0., 0.] = (0., ())
        for p in victims:
            task = self.by_id[p]
            for count in range(upper, 0, -1):
                for (g, c), (loss, group) in states[count-1].items():
                    totals = min(need_g, g+task.gpu), min(need_c, c+task.cpu)
                    value = loss+costs[p], (*group, p)
                    if totals not in states[count] or value < states[count][totals]:
                        states[count][totals] = value
                if (need_g, need_c) in states[count]:
                    upper = min(upper, count)
        return states[upper][need_g, need_c][1]

    def _migration_limit(self):
        if self.migration_mode == "none" or self.migration_operation is not None:
            return 0
        per_plan = 1 if self.migration_mode == "one_move" else self.migration_max_plan_moves
        return min(per_plan, self.migration_max_total_moves-self.migration_moves_done)

    def _migration_action(self, pid, plan, target=None):
        moves = tuple(Move(**move) for move in plan["moves"])
        sid = target or plan.get("target_id") or moves[-1].source
        return Action("migrate", pid, self.server_index[sid], sid, moves=moves,
                      gpu_cost_sec=plan["gpu_pause_sec"] if self.pause_service else 0.,
                      delay_sec=sum(move.pause_sec for move in moves),
                      planned_gpu_pause_sec=plan["gpu_pause_sec"],
                      two_step=plan.get("two_step_chain", False))

    def _reactive_migrations(self, pid, *, residents=None):
        limit = self._migration_limit()
        if not limit:
            return []
        task = self.by_id[pid]
        plans = self._evacuation_plans(task, limit, self.migration_mode == "first_multi",
                                       best_per_target=True, residents=residents)
        if self.migration_two_step_chain and limit >= 2:
            direct = min(plans, key=self._score_migration_plan, default=None)
            best = self._two_step_migration_plan(task, direct)
            if best is not None and best is not direct:
                plans.append(best)
        return [self._migration_action(pid, plan) for plan in plans]

    def _maintenance_actions(self):
        limit = self._migration_limit()
        if not limit:
            return []
        occupied = {self.running[p] for p in self.running if self.by_id[p].gpu > 0}
        partial = [j for j in sorted(occupied) if self.free_gpu[j] > EPS]
        actions = []
        residents = self._migration_residents()
        destinations = sorted(occupied)
        # Every target in this single maintenance pass sees the same ledger
        # and receiver pool. A move's trial reservations stay local to its plan.
        receivers = {}
        for j in partial:
            node = self.nodes[j]
            # Evacuate one GPU host into other already occupied GPU hosts.
            # This increases completely free GPU capacity by one host.
            request = TaskSpec("", node.gpu_capacity, 0., (node.gpu_type,), 0., 0.)
            plans = self._evacuation_plans(request, limit, False, targets=(j,),
                                           destinations=destinations, best_per_target=True,
                                           residents=residents, receivers=receivers)
            actions.extend(self._migration_action(None, p, node.server_id) for p in plans)
        return actions

    def _next_policy_event(self):
        if not self.heap:
            return None
        if (self.running and self._strategy.proactive_migration
                and self.proactive_period_sec and self._migration_limit()):
            return min(self.heap[0][0], self._next_period, self.max_sim_time)
        return min(self.heap[0][0], self.max_sim_time)

    def _ready_context(self, ready, maintenance):
        self.first_block_class.setdefault(ready, "direct")
        placements = self._placement_actions(ready)
        if self._strategy.compare_backfill and self.queue_policy == "backfill":
            head = next(iter(self.waiting))
            if head != ready and not self._any_fits(self.by_id[head]):
                reason = self._classify_block(self.by_id[head])
                self.first_block_class.setdefault(head, reason)
                interventions = self._preemption_actions(head) if self._strategy.preemption else []
                if (reason == "fragmentation" and self._strategy.reactive_migration
                        and self._migration_limit()):
                    interventions.extend(self._reactive_migrations(head))
                if interventions:
                    return self._context(head, reason, placements+interventions+maintenance,
                                         backfill=ready)
        return self._context(ready, "direct", placements+maintenance)

    def _find_decision(self):
        if self.blocked_by_migration():
            return None
        periodic = self.proactive_period_sec and self.current_time+EPS >= self._next_period
        threshold = (self.proactive_fragmentation_threshold is not None
                     and self.partial_nodes / len(self.nodes) >= self.proactive_fragmentation_threshold)
        maintenance = []
        if (self._strategy.proactive_migration and (periodic or threshold)
                and self._maintenance_checked != self.current_time):
            self._maintenance_checked = self.current_time
            maintenance = self._maintenance_actions()
        if periodic:
            intervals = int(self.current_time // self.proactive_period_sec) + 1
            self._next_period = intervals*self.proactive_period_sec
            if self._next_period <= self.current_time+EPS:
                self._next_period += self.proactive_period_sec
        ready = self._next_ready()
        if ready is not None:
            return self._ready_context(ready, maintenance)
        head = next(iter(self.waiting), None)
        if head is not None:
            can_preempt = self._strategy.preemption and any(self.node_spot_pids)
            can_migrate = self._strategy.reactive_migration and self._migration_limit()
            if not (can_preempt or can_migrate):
                self._note_block(head)
                return self._context(head, self._classify_block(self.by_id[head]), maintenance)
            if self.queue_policy == "fcfs":
                blocked = (head,)
            else:
                # One representative per identical waiting demand and priority
                # suffices for a feasibility search, but never hide the FIFO head.
                hp = (pid for _, pid in self._hp_candidates())
                gpu = (pid for _, pid in self._gpu_heads()) if can_migrate else ()
                blocked = dict.fromkeys(itertools.chain(hp, (head,), gpu))
            migration_probes = 0
            for pid in blocked:
                task = self.by_id[pid]
                reason = self._classify_block(task)
                self.first_block_class.setdefault(pid, reason)
                actions = self._preemption_actions(pid) if can_preempt else []
                if can_migrate and reason == "fragmentation":
                    generation = (self.resource_generation, None if self.pause_service else self.current_time)
                    if generation != self._migration_generation:
                        self._migration_generation = generation
                        self._migration_plan_cache.clear()
                        self._migration_running_by_node = self._migration_residents()
                    demand = task.gpu, task.cpu, task.allowed_gpu_types
                    if demand not in self._migration_plan_cache and migration_probes < 2:
                        migration_probes += 1
                        self._migration_plan_cache[demand] = self._reactive_migrations(
                            pid, residents=self._migration_running_by_node)
                    actions.extend(a if a.pod_id == pid else replace(a, pod_id=pid)
                                   for a in self._migration_plan_cache.get(demand, ()))
                if actions:
                    return self._context(pid, reason, actions+maintenance)
            return self._context(head, self.first_block_class[head], maintenance)
        if maintenance:
            return self._context(None, "proactive", maintenance)
        return None

    def next_decision(self, *, until=None):
        """Advance to the next choice or stop at a requested simulated time."""
        if self._strategy is None:
            raise RuntimeError("Call start_policy() first")
        if until is not None:
            until = number(until, "until")
            if self.clock != "fast" or until < self.current_time-EPS:
                raise ValueError("until requires fast clock and a time at or after the current time")
        while True:
            if self._wait_until is not None:
                stop_at = self._wait_until if until is None else min(self._wait_until, until)
                self._move_to(stop_at)
                if self.current_time+EPS >= self._wait_until:
                    self._wait_until = None
                elif not self.stop_requested.is_set():
                    return None
            with self.lock:
                if self.stop_requested.is_set():
                    self._finish("cancelled")
                if self.done:
                    return None
                if self._decision is not None:
                    return self._decision
                self.pending_id = None
                self._process_due()
                if self.current_time >= self.max_sim_time:
                    self._finish("drained" if not self.heap and not self.waiting and not self.running
                                 else "max_sim_time")
                    return None
                self._decision = self._find_decision()
                if self._decision is not None:
                    req = self._decision.request
                    self.pending_id = req.pod_id if req is not None else None
                    return self._decision
                target = self._next_policy_event()
                if target is None:
                    self._finish("drained" if not self.waiting and not self.running else "blocked")
                    return None
                if until is not None and self.current_time >= until:
                    return None
            self._move_to(target if until is None else min(until, target))

    def apply_decision(self, index=None):
        """Apply a candidate by index, or let the active policy choose."""
        with self.lock:
            context = self._decision
            if context is None:
                raise RuntimeError("No pending decision")
            if index is not None and (type(index) is not int or not 0 <= index < len(context.actions)):
                raise ValueError("Candidate index is out of range")
            scores = None
            if index is None or self._decision_log is not None:
                chosen, scores = choose(self._strategy, context)
                if index is None:
                    index = chosen
            action = context.actions[index]
            if self._decision_log is not None:
                row = {"decision_id": self.decision_count, "time_sec": context.time_sec,
                       "pod_id": context.request.pod_id if context.request else None,
                       "reason": context.reason, "selected": index, "scores": scores,
                       "candidates": [candidate.detail() for candidate in context.actions]}
                if context.backfill_request is not None:
                    row["backfill_request"] = asdict(context.backfill_request)
                self._decision_log.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
            self.decision_count += 1
            self._decision = None
            self.pending_id = None
            if action.kind == "preempt":
                self._evict(action.victims, action.node)
            if action.kind in ("place", "preempt"):
                self._place(action.pod_id, action.node)
            elif action.kind == "migrate":
                self._start_migration_plan(action.pod_id, {
                    "moves": [asdict(move) for move in action.moves],
                    "gpu_pause_sec": action.planned_gpu_pause_sec, "two_step_chain": action.two_step,
                })
            else:
                self._wait_until = context.next_event_sec
            return action

    def finish_policy(self):
        # Direct placement scores for these exact built-in classes are
        # independent of other placement candidates. Preserve the winning
        # node and avoid allocating every candidate object in unlogged batch
        # runs. Interactive decisions and custom policies still see them all.
        self._reduce_placement_candidates = (self._decision_log is None
                                             and type(self._strategy) in BUILTIN_POLICIES.values())
        try:
            while self.next_decision() is not None:
                self.apply_decision()
            return self.summary()
        finally:
            self._reduce_placement_candidates = False
