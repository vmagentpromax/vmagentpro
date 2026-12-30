"""Reactive defragmentation: evacuate a node so a blocked task can start.

This is the collaborator's benchmark engine's core mechanism, ported into the main
engine so that the two stop being two. Her `engine.py` keeps its own occupancy model
and recomputes everything at every event; here the same policy runs on the main
engine's incremental ledger, its heap, its queue index and its metrics.

Semantics preserved from her engine, because the acceptance test is reproducing her
archived `baseline_results.csv` and not the semantics means failing M10:

- trigger: the earliest waiting task whose blocking reason is `fragmentation`
  (not capacity shortage, not model unavailability) - the classifier in queues.py
  supplies exactly that four-way split;
- plan: choose a target node, try subsets of its migratable pods (bounded by
  `max_plan_moves` and by 12 pods on the target), greedily assign each evacuated pod
  to the best-fit destination, and score a plan by total GPU-seconds paused;
- execution is serial, one move in flight, and admission is frozen for the whole
  plan;
- a move reserves the destination immediately while the source stays occupied, so the
  pod is double-booked for the pause. That is make-before-break with the cost paid in
  capacity, and it is what `destination_reserved_before_source_release` means.

The four switches below are M11. Their defaults are her engine's behaviour, so the
default configuration is the configuration her results were produced with.

    migration_mode                     "none" by default: nothing here runs unless
                                        a caller asks for it
    reserve_destination       True     destination is booked at move start
    release_source_when       "end"    source is freed only when the move lands
    pause_service             True     the pause extends the task's finish time
    block_admission_during_plan True   no admissions while a plan is executing
"""
import itertools
from collections import defaultdict

from .contract import EPS


class MigrationMixin:
    def blocked_by_migration(self):
        """Freeze admissions when the plan or an unreserved chain requires it."""
        return (self.migration_mode != "none" and self.migration_operation is not None
                and (self.block_admission_during_plan
                     or (not self.reserve_destination
                         and (self._strategy is not None
                              or self.migration_operation.get("two_step_chain", False)))))

    def try_defragment(self):
        if self.migration_mode == "none":
            return False
        # One plan at a time. Without this guard the decision loop re-enters here on
        # every iteration while the plan is still executing, and each entry builds a
        # fresh plan and starts another move for the same pod, overwriting the
        # reservation and double-releasing the source. Her engine has the same rule:
        # the plan block sits inside `if operation is None`.
        if self.migration_operation is not None:
            return False
        return self._try_defragment()

    def _migratable(self, pid):
        task = self.by_id[pid]
        value = task.metadata.get("migratable", True)
        if isinstance(value, str):
            # CSV has no booleans: "False" is a non-empty string and therefore
            # truthy, so a naive bool() would make every pod migratable.
            return value.strip().lower() not in ("", "false", "0", "no", "nan", "none")
        return bool(value)

    def _move_pause(self, task):
        return (self.migration_base_sec + self.migration_per_gpu_sec*task.gpu
                + self.migration_per_cpu_core_sec*task.cpu)

    def _can_land_move(self, pid, landing):
        # With live service, completing before (or exactly at) landing
        # would leave no running task to transfer to the new host.
        return self.pause_service or self.finish_at[pid] > landing + EPS

    def _within_migration_budget(self, gpu_pause_sec):
        budget = self.migration_gpu_pause_budget
        return budget is None or self.migration_gpu_pause_sec+gpu_pause_sec <= budget+EPS

    def _protected_slot(self, node, gpu, cpu):
        model = self.migration_protected_gpu_type
        return (gpu+EPS >= self.migration_protected_gpu and cpu+EPS >= self.migration_protected_cpu
                and (model is None or self.nodes[node].gpu_type == model))

    def _protected_slot_delta(self, node, gpu, cpu):
        return (int(self._protected_slot(node, gpu, cpu))
                - int(self._protected_slot(node, self.free_gpu[node], self.free_cpu[node])))

    def _migration_residents(self):
        if self.running_by_node is not None:
            byhost = {}
            for j, pids in enumerate(self.running_by_node):
                if not pids:
                    continue
                residents = []
                for pid in pids:
                    if not self._migratable(pid):
                        continue
                    if not self.pause_service and not self._can_land_move(
                            pid, self.current_time + self._move_pause(self.by_id[pid])):
                        continue
                    residents.append(pid)
                    if len(residents) > 12:
                        # This host is outside the direct subset search.
                        break
                if residents:
                    byhost[j] = residents
            return byhost
        byhost = defaultdict(list)
        for pid, j in self.running.items():
            if not self._migratable(pid):
                continue
            byhost[j].append(pid)
        return byhost

    def _evacuation_plans(self, req, limit, first_only, *, targets=None,
                          destinations=None, best_per_target=False, residents=None, receivers=None):
        """Port of her plans(): online, computed from current resources only.

        Uses no future arrivals and no frozen witness, and failure to find a plan is
        not proof that none exists - the subset search is bounded twice over.
        """
        byhost = self._migration_residents() if residents is None else residents
        server_of = self.server_ids
        protect_slots = self.migration_mode == "cheap_multi" and self.migration_slot_weight > 0
        candidates = []
        if receivers is None:
            receivers = {}

        def eligible_receivers(pid):
            task = self.by_id[pid]
            demand = task.gpu, task.cpu, task.allowed_gpu_types
            if demand not in receivers:
                pool = self._eligible_indices(task) if destinations is None else destinations
                receivers[demand] = tuple(sorted(
                    (j for j in pool if self._fits(task, j)),
                    key=lambda j: (self.free_gpu[j]-task.gpu, self.free_cpu[j]-task.cpu, server_of[j])))
            return receivers[demand]

        for target in range(len(self.nodes)) if targets is None else targets:
            if not self._fits(req, target, empty=True):
                continue
            free_g, free_c = self.free_gpu[target], self.free_cpu[target]
            resident = sorted(byhost.get(target, ()),
                              key=lambda pid: (-self.by_id[pid].gpu, pid))
            if len(resident) > 12:
                continue
            resident = [pid for pid in resident if any(j != target for j in eligible_receivers(pid))]
            if (free_g+sum(self.by_id[p].gpu for p in resident)+EPS < req.gpu
                    or free_c+sum(self.by_id[p].cpu for p in resident)+EPS < req.cpu):
                continue
            pauses = {pid: self._move_pause(self.by_id[pid]) for pid in resident}
            best = None
            for size in range(1, min(limit, len(resident))+1):
                for subset in itertools.combinations(resident, size):
                    if free_g+sum(self.by_id[pid].gpu for pid in subset)+EPS < req.gpu:
                        continue
                    if free_c+sum(self.by_id[pid].cpu for pid in subset)+EPS < req.cpu:
                        continue
                    gpu_pause = sum(pauses[pid]*self.by_id[pid].gpu for pid in subset)
                    if not self._within_migration_budget(gpu_pause):
                        continue
                    duration = sum(pauses[pid] for pid in subset) if best_per_target else 0.
                    if (best is not None and not protect_slots
                            and (self._migration_plan_score(gpu_pause, duration), gpu_pause, size) > best[0][:3]):
                        continue
                    residual = {}
                    moves = []
                    landing = self.current_time
                    for pid in subset:
                        task = self.by_id[pid]
                        if not self.pause_service:
                            landing += pauses[pid]
                            if not self._can_land_move(pid, landing):
                                break

                        def remaining(j):
                            return residual.get(j, (self.free_gpu[j], self.free_cpu[j]))

                        # Unchanged receivers retain the initial order. Only
                        # the few receivers used earlier in this trial need
                        # their new residual space to be scored again.
                        first_unchanged = next((j for j in eligible_receivers(pid)
                                                if j != target and j not in residual), None)
                        options = [j for j, (g, c) in residual.items()
                                   if (g+EPS >= task.gpu and c+EPS >= task.cpu
                                       and (task.gpu == 0 or self.nodes[j].gpu_type in task.allowed_gpu_types))]
                        if first_unchanged is not None:
                            options.append(first_unchanged)
                        j = min(options, key=lambda k: (remaining(k)[0]-task.gpu,
                                                       remaining(k)[1]-task.cpu,
                                                       server_of[k]), default=None)
                        if j is None:
                            break
                        g, c = remaining(j)
                        residual[j] = (g-task.gpu, c-task.cpu)
                        moves.append({"pod_id": pid, "source": server_of[target],
                                      "destination": server_of[j],
                                      "pause_sec": pauses[pid], "gpu": task.gpu})
                    if len(moves) != size:
                        continue
                    plan = {"target": target, "target_id": server_of[target],
                            "moves": moves, "gpu_pause_sec": gpu_pause}
                    if protect_slots:
                        # Account for admitting the blocked request on the node we just freed.
                        target_g, target_c = free_g, free_c
                        for pid in subset:
                            target_g += self.by_id[pid].gpu
                            target_c += self.by_id[pid].cpu
                        slot_delta = self._protected_slot_delta(target, target_g-req.gpu,
                                                                target_c-req.cpu)
                        plan["protected_slot_delta"] = slot_delta + sum(
                            self._protected_slot_delta(j, *residual[j]) for j in sorted(residual))
                    if first_only:
                        # Her first_multi returns the first plan the enumeration
                        # reaches, not the cheapest: same search, no ordering. That
                        # is a different policy, not a faster version of the same one.
                        return [plan]
                    if best_per_target:
                        order = (self._migration_plan_score(gpu_pause, duration,
                                                            plan.get("protected_slot_delta", 0)), gpu_pause, size)
                        if best is None or order <= best[0][:3]:
                            key = (*order, str(moves))
                            if best is None or key < best[0]:
                                best = key, plan
                    else:
                        candidates.append(plan)
            if best is not None:
                candidates.append(best[1])
        return sorted(candidates, key=lambda c: (c["gpu_pause_sec"], len(c["moves"]),
                                                 c["target_id"], str(c["moves"])))

    def _migration_plan_score(self, gpu_pause_sec, duration_sec, slot_delta=0):
        return (gpu_pause_sec + self.migration_plan_time_weight * duration_sec
                - self.migration_slot_weight * slot_delta)

    def _score_migration_plan(self, plan):
        return self._migration_plan_score(plan["gpu_pause_sec"],
                                          sum(move["pause_sec"] for move in plan["moves"]),
                                          plan.get("protected_slot_delta", 0))

    def _choose_migration_plan(self, plans):
        if self.migration_mode != "cheap_multi" or not (self.migration_plan_time_weight
                                                        or self.migration_slot_weight):
            return plans[0]
        # Moves execute serially. Ties keep the original plan order.
        return min(plans, key=self._score_migration_plan)

    def _two_step_migration_plan(self, req, direct_plan):
        """Find a cheaper plan that makes room on the destination of one move."""
        residents = defaultdict(list)
        for pid, host in self.running.items():
            if self._migratable(pid):
                residents[host].append(pid)
        node_ids = [node.server_id for node in self.nodes]
        best_score = float("inf") if direct_plan is None else self._score_migration_plan(direct_plan)
        protect_slots = self.migration_slot_weight > 0
        # Only the target and intermediate nodes can gain a slot.
        max_slot_gain = 2
        best = direct_plan
        receivers = {}

        for target in sorted(residents):
            if not self._fits(req, target, empty=True):
                continue
            for outgoing in residents[target]:
                task = self.by_id[outgoing]
                if (self.free_gpu[target]+task.gpu+EPS < req.gpu
                        or self.free_cpu[target]+task.cpu+EPS < req.cpu):
                    continue
                task_pause = self._move_pause(task)
                task_cost = task_pause*task.gpu
                if (not self._within_migration_budget(task_cost)
                        or self._migration_plan_score(task_cost, task_pause, max_slot_gain) >= best_score):
                    continue
                for intermediate, blockers in residents.items():
                    if (intermediate == target or not self._fits(task, intermediate, empty=True)
                            or self._fits(task, intermediate)):
                        continue
                    for blocker in blockers:
                        displaced = self.by_id[blocker]
                        if (self.free_gpu[intermediate]+displaced.gpu+EPS < task.gpu
                                or self.free_cpu[intermediate]+displaced.cpu+EPS < task.cpu):
                            continue
                        displaced_pause = self._move_pause(displaced)
                        first_landing = self.current_time + displaced_pause
                        if (not self._can_land_move(blocker, first_landing)
                                or not self._can_land_move(outgoing, first_landing + task_pause)):
                            continue
                        gpu_pause = displaced_pause*displaced.gpu + task_cost
                        if not self._within_migration_budget(gpu_pause):
                            continue
                        slot_delta = 0
                        if protect_slots:
                            slot_delta = self._protected_slot_delta(
                                target, self.free_gpu[target]+task.gpu-req.gpu,
                                self.free_cpu[target]+task.cpu-req.cpu)
                            slot_delta += self._protected_slot_delta(
                                intermediate, self.free_gpu[intermediate]+displaced.gpu-task.gpu,
                                self.free_cpu[intermediate]+displaced.cpu-task.cpu)
                        duration = displaced_pause+task_pause
                        if self._migration_plan_score(gpu_pause, duration, slot_delta) >= best_score:
                            continue
                        demand = (displaced.gpu, displaced.cpu, displaced.allowed_gpu_types)
                        if demand not in receivers:
                            receivers[demand] = sorted(
                                (node for node in range(len(self.nodes)) if self._fits(displaced, node)),
                                key=lambda node: (self.free_gpu[node]-displaced.gpu,
                                                  self.free_cpu[node]-displaced.cpu, node_ids[node]))
                        choices = (node for node in receivers[demand] if node not in (target, intermediate))
                        destination = next(choices, None)
                        if destination is None:
                            continue
                        if protect_slots:
                            # A receiver either keeps or loses its slot. Keep the
                            # existing packing order among equally good receivers.
                            for node in itertools.chain((destination,), choices):
                                if self._protected_slot_delta(node, self.free_gpu[node]-displaced.gpu,
                                                              self.free_cpu[node]-displaced.cpu) == 0:
                                    destination = node
                                    break
                            slot_delta += self._protected_slot_delta(
                                destination, self.free_gpu[destination]-displaced.gpu,
                                self.free_cpu[destination]-displaced.cpu)
                        score = self._migration_plan_score(gpu_pause, duration, slot_delta)
                        if score >= best_score:
                            continue
                        best_score = score
                        best = {
                            "two_step_chain": True,
                            "gpu_pause_sec": gpu_pause,
                            "protected_slot_delta": slot_delta,
                            "moves": [
                                {"pod_id": blocker, "source": node_ids[intermediate],
                                 "destination": node_ids[destination], "pause_sec": displaced_pause,
                                 "gpu": displaced.gpu},
                                {"pod_id": outgoing, "source": node_ids[target],
                                 "destination": node_ids[intermediate], "pause_sec": task_pause,
                                 "gpu": task.gpu},
                            ],
                        }
        return best

    def _select_evacuation_plan(self, task, limit):
        plans = self._evacuation_plans(task, limit, self.migration_mode == "first_multi")
        best = self._choose_migration_plan(plans) if plans else None
        if self.migration_mode == "cheap_multi" and self.migration_two_step_chain and limit >= 2:
            return self._two_step_migration_plan(task, best)
        return best

    def _start_migration_plan(self, pid, plan):
        if not self._within_migration_budget(plan["gpu_pause_sec"]):
            return
        self.migration_plans_considered += 1
        self.migration_operation = {"pod_id": pid, "moves": list(plan["moves"])}
        if plan.get("two_step_chain"):
            self.migration_operation["two_step_chain"] = True
        self._begin_next_move()

    def _try_defragment(self):
        """Start the cheapest evacuation plan for the earliest fragmented request."""
        if self.migration_moves_done >= self.migration_max_total_moves:
            return False
        checked = set()
        for pid in self.waiting:
            task = self.by_id[pid]
            demand = task.gpu, task.cpu, task.allowed_gpu_types
            if demand in checked:
                continue
            checked.add(demand)
            if self._classify_block(task) != "fragmentation":
                continue
            # one_move caps a plan at a single evacuation; first_multi stops the
            # search at the first plan found. Both are her engine's rules.
            limit = 1 if self.migration_mode == "one_move" else self.migration_max_plan_moves
            plan = self._select_evacuation_plan(
                task, min(limit, self.migration_max_total_moves-self.migration_moves_done))
            if plan is not None:
                self._start_migration_plan(pid, plan)
                return self.migration_operation is not None
        return False

    def _begin_next_move(self):
        """Launch the next move of the plan, skipping pods that finished meanwhile."""
        while self.migration_operation["moves"]:
            move = self.migration_operation["moves"].pop(0)
            pid = move["pod_id"]
            if pid not in self.running:
                self._record("planned_move_skipped_completed", pid)
                continue
            task = self.by_id[pid]
            source = self.running[pid]
            destination = self.server_index[move["destination"]]
            pause = self._move_pause(task)
            if not self._within_migration_budget(pause*task.gpu):
                break
            if self.migration_operation.get("two_step_chain") or self._strategy is not None or not self.pause_service:
                # An intervening admission may occupy the intermediate node.
                if (self.nodes[source].server_id != move["source"]
                        or not self._fits(task, destination)
                        or not self._can_land_move(pid, self.current_time + pause)):
                    self._record("migration_chain_invalidated", pid)
                    break
            if self.reserve_destination:
                # Double-book: the destination is held while the source is still
                # occupied, so no other task can be admitted into either slot.
                self._reserve(pid, destination)
                self.migration_reserved = (pid, destination)
            if self.release_source_when == "start":
                # Break before make: the source is given up at the start of the move,
                # so for the duration of the pause the pod occupies nothing at all and
                # its work is stalled. Kept as an option because it is the other half
                # of the question M11 asks, not because it is the default.
                self.release(pid, source)
                self.running[pid] = destination
                # The per-node priority and spot books have to follow `running` the
                # moment it changes, which for this mode is *here* rather than at
                # landing. Deferring both modes to `_complete_migration` left a window
                # exactly one pause long in which `node_lp_running` named the source
                # while `running` named the destination.
                self._transfer_node_membership(pid, source, destination)
            self.migration_current = {"pod_id": pid, "source": source,
                                      "destination": destination, "pause_sec": pause,
                                      "start_sec": self.current_time}
            self.migration_moves_done += 1
            self.migration_gpu_units_moved += task.gpu
            self.migration_gpu_pause_sec += pause*task.gpu
            if self.measure_start <= self.current_time < self.measure_end:
                self.defrag_committed_pause_gpu_seconds += pause*task.gpu
            self._push(self.current_time+pause, 0, "migration_complete", pid)
            if self.pause_service:
                # Extend the task's *current* finish, not its original one. A pod
                # moved twice must pay two pauses: recomputing from
                # running_start + service - preserved silently drops the first,
                # which is what made three pods in S1/cheap_multi finish exactly one
                # pause earlier than the benchmark engine had them.
                finish = self.finish_at[pid]
                self.finish_at[pid] = finish + pause
                self.completion_counter[pid] = self._push(finish+pause, 0, "complete", pid)
            self._record("migration_start", pid)
            self._check_resources()
            return
        self.migration_operation = None

    def _transfer_node_membership(self, pid, source, destination):
        """Move the per-node priority and spot bookkeeping along with the pod.

        `_place` and the completion branch both maintain `node_hp_running`,
        `node_lp_running` and `node_spot_pids`, and until now nothing did on a move.
        The drift is permanent and it is not cosmetic. Measured mid-run with three LP
        pods and one move completed (`tests -k spot_membership`), the truth is
        `node_lp_running == [0, 2, 1]` while the counter reads `[1, 1, 1]`, and
        `node_spot_pids` still lists the moved pod on the node it left; measured after
        everything drains, the counters do not return to zero at all. So SpotGPU's
        `co_locate` and `history` placement terms rank on figures that are wrong for
        every cell combining migration with LP/HP pods, and a later eviction of the
        phantom entry would `release(pid, source)` capacity the pod no longer holds
        there. (That last step is the reachable consequence, not a measured crash -
        nothing in the suite gets there, which is itself covered by `_evict` reading
        `self.running[pid]` instead of the caller's node.)
        """
        if source == destination:
            return
        if self.running_by_node is not None:
            self.running_by_node[source].discard(pid)
            self.running_by_node[destination].add(pid)
        priority = self.task_priority.get(pid)
        if priority == "HP":
            self.node_hp_running[source] -= 1
            self.node_hp_running[destination] += 1
        elif priority == "LP":
            self.node_lp_running[source] -= 1
            self.node_lp_running[destination] += 1
        if self.by_id[pid].gpu > 0 and priority == "LP":
            self.node_spot_pids[source].discard(pid)
            self.node_spot_pids[destination].add(pid)
            # Spot membership changed, so a previously impossible eviction may now be
            # possible; without this the generation guard suppresses the retry.
            self._preempt_generation += 1

    def _complete_migration(self, pid, ev_counter):
        """Land an in-flight move; return False when the event no longer refers to it.

        The caller must not record the event in that case. A queued move event
        survives the move it was created for whenever the pod is re-planned first, so
        recording it anyway puts a `migration_complete` in the trace at a moment when
        nothing completed - a phantom event, and precisely the kind that makes a
        metric derived from the event log disagree with one derived from the state.
        """
        if self.migration_current is None or self.migration_current["pod_id"] != pid:
            return False
        move = self.migration_current
        task = self.by_id[pid]
        destination = move["destination"]
        source = move["source"]
        if self.reserve_destination:
            # The reservation simply becomes the occupancy: the destination was
            # charged at move start, so charging it again here would double-count it
            # and leave the node's ledger one release short when the task finishes.
            # Her engine writes this as `used[dest] -= request` immediately followed
            # by `add(pod, dest)`, which nets to the same thing.
            self.migration_reserved = None
            self.node_running_count[destination] += 1
        else:
            self.allocate(pid, destination)
        if self.release_source_when == "end":
            self.running.pop(pid, None)
            self.release(pid, source)
        self.running[pid] = destination
        if self.release_source_when == "end":
            # Only for make-before-break: `running` moved here, so the per-node books
            # move here too. Under "start" they already followed it in
            # `_begin_next_move`, and transferring twice would push one extra count
            # onto the destination and take one off a node the pod left long ago.
            self._transfer_node_membership(pid, source, destination)
        self.records[pid]["server_id"] = self.nodes[destination].server_id
        if self._strategy is not None and self.pause_service and move["pause_sec"] > 0:
            self._segment_pauses.setdefault(pid, []).append((move["start_sec"], self.current_time))
        self.migration_completed_moves += 1
        self.migration_current = None
        # No _record here: this event came out of the heap, and _process_due records
        # every event it pops. Recording in both places put two migration_complete
        # rows in the trace for one move.
        self._check_resources()
        if self.migration_operation is not None:
            self._begin_next_move()
        return True

    def _migration_metrics(self):
        """Numbers defined on her engine, kept name-for-name so results line up."""
        result = {"mode": self.migration_mode,
                "count": self.migration_moves_done,
                "completed_count": self.migration_completed_moves,
                "gpu_units_moved": self.migration_gpu_units_moved,
                "gpu_pause_sec": self.migration_gpu_pause_sec,
            "gpu_pause_accrued_sec": self.migration_pause_accrued,
                "plans_started": self.migration_plans_considered,
                "inflight_at_horizon": self.migration_current is not None,
                "reserve_destination": self.reserve_destination,
                "release_source_when": self.release_source_when,
                "pause_service": self.pause_service,
                "block_admission_during_plan": self.block_admission_during_plan}
        if self.migration_gpu_pause_budget is not None:
            result["gpu_pause_budget_sec"] = self.migration_gpu_pause_budget
        return result
