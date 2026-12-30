"""Metrics: time-integrated areas, the event trace, and the run summary.

Everything reported about a run is produced here. Two families of numbers, and they
answer different questions:

- **reserved_*_ratio** integrates what the ledger actually held over time, using the
  measurement window and, for incomplete runs, only the covered part as denominator.
- **offered_*_ratio** integrates what the workload *asked for* assuming every task ran
  the moment it submitted. It can exceed 100% and is not a utilisation figure.

Neither is GPU SM utilisation nor CPU execution utilisation: the engine models
reservation, not execution. That caveat is repeated inside `summary()` under an
explicit key because the distinction is the single most misread thing about this
project's output.

The third family, `main_metrics()`, is not part of `summary()`: it reports *per-cohort
task outcomes* over the measurement window, which is what a preemption experiment is
actually judged on. Keeping it out of `summary()` costs nothing (it is derived on demand
from the same event trace) and buys two things: `snapshot()` polls `summary()` while a run
is in flight, so the event scan below does not run per poll, and the archived
`summary.json` files that `tools/verify_golden_runs.py` diffs field by field stay valid.

`_integrate_to` is called from the clock on every advance, and `_record` from every
state transition; both must stay cheap, so the per-node loops here are the reason
the ledger is incremental rather than recomputed.
"""
import math
import time
from collections import Counter
from copy import copy

from .contract import EPS
from .preemption import checkpointed_service

START_DEADLINE_SEC = 300.
NEW_GPU_WORK_SEC = 3600.
WAIT_REASONS = ("fragmentation", "gpu_capacity_shortage", "cpu_capacity_shortage",
                "model_unavailable", "direct")
TASK_GROUPS = ("all", "cpu_only", "gpu", "hp_gpu", "lp_gpu", "large_gpu", "high_cpu_8_gpu")


def task_groups(task):
    groups = ["all", "gpu" if task.gpu > 0 else "cpu_only"]
    if task.gpu > 0 and task.priority in ("HP", "LP"):
        groups.append(f"{task.priority.lower()}_gpu")
    if task.gpu >= 4:
        groups.append("large_gpu")
    if task.gpu == 8 and task.cpu >= 184:
        groups.append("high_cpu_8_gpu")
    return groups


def interval_overlap(start_a, end_a, start_b, end_b):
    """Length of the intersection of two half-open intervals, never negative."""
    return max(0., min(end_a, end_b) - max(start_a, start_b))


def run_segments(events, start_kind="start", end_kinds=("complete", "preempt"), *, horizon=None):
    """Rebuild each pod's occupied intervals from the event log, preemption-aware.

    A task that is preempted and restarted occupies two disjoint intervals, and a
    migration moves it between them. Anything derived from *when a pod held
    resources* therefore has to come from here rather than from `records[pid]`,
    whose `server_id` and `start_time_sec` are overwritten by exactly those events.
    The engine integrates its own ledger incrementally and so does not need this;
    external re-derivations do, and `tools/audit_metric_derivations.py` measures how
    badly the shortcut fails without it.

    Open intervals end at the last event unless a later observation time is given.
    A checkpoint can fall between two events, including during a migration.
    """
    segments = {}
    open_at = {}
    if not events:
        return segments
    if horizon is None:
        horizon = events[-1]["time_sec"]
    for event in events:
        pid, kind, when = event["pod_id"], event["event"], event["time_sec"]
        if pid is None:
            continue
        if kind == start_kind:
            open_at[pid] = when
        elif kind in end_kinds and pid in open_at:
            segments.setdefault(pid, []).append((open_at.pop(pid), when, kind))
    for pid, when in open_at.items():
        segments.setdefault(pid, []).append((when, horizon, "open"))
    return segments


def integrate_events(events, field, window=None):
    """Area under one event-carried aggregate counter, in unit-seconds.

    `_record` snapshots the whole ledger at every state transition, so the column is
    a step function that holds from one event's timestamp to the next. This is the
    cheap, correct way to turn it back into GPU-seconds or core-seconds: the value was
    read when it was true, so rewriting per-task state afterwards cannot corrupt it.
    The final event contributes nothing, matching the engine, which stops integrating
    at the last transition.

    With `window=(start, end)` only the covered part counts, which is what
    `env.gpu_area` and `env.cpu_area` hold; without it the whole episode is covered,
    which is what `env.gpu_area_full` holds. Comparing one against the other produced
    a spurious 0.5% CPU gap on a scenario F slice whose window ended well before the
    run drained, so pick the basis that matches and not whichever is nearer to hand.
    """
    area = 0.
    for index in range(len(events)-1):
        left, right = events[index]["time_sec"], events[index+1]["time_sec"]
        if window is not None:
            left = max(left, window[0])
            right = min(right, window[1])
        if right > left:
            area += events[index][field]*(right-left)
    return area


def eviction_losses(events, gpu_by_pid, checkpoint_interval):
    """Every discarded work interval an eviction caused, rebuilt from the event trace.

    `_evict` preserves whole checkpoints and throws the tail away, so evicting a task
    that ran from `start` to `end` loses `[ck, end)` where
    `ck = start + floor((end-start)/interval) * interval`. `gpu_by_pid` maps a pod to the
    GPUs it holds. Yields `(pod_id, gpu, ck, end)` in event order.

    This has to come from the events rather than from `records[pid]["wasted_sec"]`
    because the record only holds the episode total: a loss that is to be clipped to a
    measurement window needs the interval itself. The unclipped sum is pinned against
    `wasted_gpu_sec` by `SpotGpuMainMetricTests` in `tests/test_gpu_environment.py`.
    """
    open_at = {}
    for event in events:
        pid, kind, when = event["pod_id"], event["event"], event["time_sec"]
        if pid is None:
            continue
        if kind == "start":
            open_at[pid] = when
        elif kind == "preempt" and pid in open_at:
            start = open_at.pop(pid)
            elapsed = when - start
            saved = checkpointed_service(elapsed, checkpoint_interval, when)
            ck = when if saved == elapsed else start + saved
            yield pid, gpu_by_pid[pid], ck, when
        elif kind == "complete":
            open_at.pop(pid, None)


def percentile_nearest_rank(ordered, fraction):
    """The p95 this project reports by default.

    `ordered` must already be sorted; the index is the classic lower nearest-rank
    rule, so p95 of [1, 2, 3] is 3, not an interpolated value. Used by the engine's
    summary and by the archived preemption experiment suite.
    """
    if not ordered:
        return 0.
    return ordered[max(0, math.ceil(fraction*len(ordered))-1)]


def percentile_linear(values, fraction):
    """numpy.quantile(..., method='linear'), reimplemented so nothing here needs numpy.

    This is *not* the same number as percentile_nearest_rank and the two must never
    be mixed in one table: it interpolates between neighbours, so p95 of [1, 2, 3]
    is 2.9. It exists because the defragmentation benchmark's engine calls
    numpy.quantile, and reproducing its p95 requires reproducing its definition.
    """
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    position = (len(ordered)-1)*fraction
    low = int(position)
    high = min(low+1, len(ordered)-1)
    return ordered[low] + (ordered[high]-ordered[low])*(position-low)


class MetricsMixin:
    def _reset_defragmentation_evaluation(self):
        self.defrag_gpu_cohort = {
            task.pod_id: task for task in self.tasks
            if task.gpu > 0 and task.pod_id not in self.initial_placement
            and self.measure_start <= task.submit_time < self.measure_end
        }
        self.defrag_first_starts = {}
        self.defrag_wait_demands = Counter()
        self.defrag_running_gpus = 0.
        self.defrag_wait_seconds = Counter()
        self.defrag_high_cpu_wait_seconds = Counter()
        self.defrag_new_work_end = min(self.measure_end, self.measure_start+NEW_GPU_WORK_SEC)
        self.defrag_new_work_gpu_seconds = 0.
        self.defrag_committed_pause_gpu_seconds = 0.
        self.defrag_elapsed_pause_gpu_seconds = 0.
        self.defrag_slot_node_seconds = 0.
        self.defrag_last_measured_slots = None

    def _record_defragmentation_transition(self, pid, previous, current):
        task = self.defrag_gpu_cohort.get(pid)
        if task is None:
            return
        demand = (task.gpu, task.cpu, task.allowed_gpu_types)
        if previous == "waiting":
            self.defrag_wait_demands[demand] -= 1
            if self.defrag_wait_demands[demand] == 0:
                del self.defrag_wait_demands[demand]
        if current == "waiting":
            self.defrag_wait_demands[demand] += 1
        if previous == "running":
            self.defrag_running_gpus -= task.gpu
        if current == "running":
            self.defrag_running_gpus += task.gpu
            self.defrag_first_starts.setdefault(pid, self.current_time)

    def _integrate_defragmentation_evaluation(self, target, overlap, migrating_id, migrating_gpu, slots):
        if overlap <= 0.:
            return
        work_span = interval_overlap(self.current_time, target, self.measure_start, self.defrag_new_work_end)
        paused_new_gpus = (migrating_gpu if migrating_id in self.defrag_gpu_cohort
                           and migrating_id in self.running else 0.)
        self.defrag_new_work_gpu_seconds += max(0., self.defrag_running_gpus-paused_new_gpus)*work_span
        self.defrag_elapsed_pause_gpu_seconds += migrating_gpu*overlap
        self.defrag_slot_node_seconds += slots*overlap
        self.defrag_last_measured_slots = slots
        for demand, count in self.defrag_wait_demands.items():
            reason = self._classify_demand(*demand)
            seconds = count*overlap
            self.defrag_wait_seconds[reason] += seconds
            if demand[0] == 8 and demand[1] >= 184:
                self.defrag_high_cpu_wait_seconds[reason] += seconds

    def _defragmentation_evaluation(self):
        def tally(records):
            stats = {key: sum(row[i] for row in records) for i, key in enumerate((
                "arrived_tasks", "arrived_gpus", "started_within_300_tasks", "started_within_300_gpus",
                "deadline_censored_tasks", "deadline_censored_gpus"))}
            gpus = stats["arrived_gpus"]
            stats["a_gpu_300"] = stats["started_within_300_gpus"]/gpus if gpus else None
            return stats

        all_requests, high_cpu = [], []
        by_size = {}
        for pid, task in self.defrag_gpu_cohort.items():
            status = self.records[pid]["status"]
            if status == "not_arrived":
                continue
            started = self.defrag_first_starts.get(pid)
            deadline = task.submit_time+START_DEADLINE_SEC
            on_time = started is not None and started <= deadline+EPS
            censored = started is None and status != "rejected" and self.current_time+EPS < deadline
            row = (1, task.gpu, int(on_time), task.gpu*on_time, int(censored), task.gpu*censored)
            all_requests.append(row)
            by_size.setdefault(task.gpu, []).append(row)
            if task.gpu == 8 and task.cpu >= 184:
                high_cpu.append(row)
        observed_sec = interval_overlap(self.measure_start, self.current_time,
                                        self.measure_start, self.measure_end)
        work_end = min(self.defrag_new_work_end, max(self.current_time, self.measure_start))
        return {
            "start_deadline_sec": START_DEADLINE_SEC,
            "gpu_start": tally(all_requests),
            "gpu_start_by_request_gpus": {f"{size:g}": tally(rows) for size, rows in sorted(by_size.items())},
            "high_cpu_8_gpu_start": tally(high_cpu),
            "w_new_gpu_seconds": self.defrag_new_work_gpu_seconds,
            "w_new_window_sec": [self.measure_start, self.defrag_new_work_end],
            "w_new_observed_sec": work_end-self.measure_start,
            "c_pause_gpu_seconds": self.defrag_committed_pause_gpu_seconds,
            "pause_elapsed_gpu_seconds": self.defrag_elapsed_pause_gpu_seconds,
            "gpu_wait_task_seconds": {reason: self.defrag_wait_seconds[reason] for reason in WAIT_REASONS},
            "high_cpu_8_gpu_wait_task_seconds": {
                reason: self.defrag_high_cpu_wait_seconds[reason] for reason in WAIT_REASONS
            },
            "protected_capacity": {
                "request_gpu": self.migration_protected_gpu,
                "request_cpu": self.migration_protected_cpu,
                "gpu_type": self.migration_protected_gpu_type,
                "node_seconds": self.defrag_slot_node_seconds,
                "mean_available_nodes": self.defrag_slot_node_seconds/observed_sec if observed_sec else None,
                "available_nodes_last_measured_interval": self.defrag_last_measured_slots,
            },
            "observed_measurement_sec": observed_sec,
        }

    def _completion_evaluation(self):
        """Separate the arrival cohort from completions taking place in the window."""
        start, end = self.measure_start, self.measure_end
        window_complete = self.current_time >= end or self.end_reason == "drained"
        observed_seconds = interval_overlap(start, self.current_time, start, end)
        groups = TASK_GROUPS
        counts = {group: Counter() for group in groups}
        jcts = {group: [] for group in groups}
        for task in self.tasks:
            record = self.records[task.pod_id]
            status = record["status"]
            finish = record["finish_time_sec"] if status == "completed" else None
            in_arrival_cohort = (start <= task.submit_time < end
                                 and status != "not_arrived" and task.pod_id not in self.initial_placement)
            finished_in_window = finish is not None and start <= finish < end
            if not in_arrival_cohort and not finished_in_window:
                continue

            for group in task_groups(task):
                counter = counts[group]
                if finished_in_window:
                    counter["window_completion_events"] += 1
                if in_arrival_cohort:
                    counter["arrived_tasks"] += 1
                    if finish is not None:
                        jcts[group].append(finish-task.submit_time)
                        if finish <= end:
                            counter["window_end_completed_tasks"] += 1
                    elif status == "rejected":
                        counter["rejected_tasks"] += 1

        result = {}
        for group in groups:
            counter, values = counts[group], sorted(jcts[group])
            arrivals = counter["arrived_tasks"]
            window_done = counter["window_end_completed_tasks"]
            completion_events = counter["window_completion_events"]
            result[group] = {
                "arrived_tasks": arrivals,
                "jct_completed_tasks": len(values),
                "jct_unfinished_tasks": arrivals-len(values)-counter["rejected_tasks"],
                "rejected_tasks": counter["rejected_tasks"],
                "p95_jct_sec": percentile_nearest_rank(values, .95) if values else None,
                "window_end_completed_tasks": window_done if window_complete else None,
                "window_end_completion_rate": window_done/arrivals if window_complete and arrivals else None,
                "window_completion_events": completion_events,
                "completion_throughput_tasks_per_hour": (3600.*completion_events/(end-start)
                                                          if window_complete else None),
            }
        return {"measurement_window_sec": [start, end],
                "window_observed_seconds": observed_seconds,
                "measurement_window_complete": window_complete,
                "jct_followup_until_sec": self.current_time,
                "by_cohort": result}

    def _integrate_to(self, target):
        if target < self.current_time-EPS:
            raise RuntimeError("Clock moved backwards")
        overlap = max(0., min(target, self.measure_end)-max(self.current_time, self.measure_start))
        reserved = self.reserved_gpu
        # Effective allocation discounts a pod that is mid-migration: her benchmark
        # defines A_GPU as "computing allocated GPU", and a pod whose service is
        # paused produces nothing. Discount it by however many times the ledger is
        # currently counting it - two under make-before-break, where the source is
        # still held and the destination is reserved, zero under a full
        # break-before-make. Subtracting one copy, which this did first, leaves the
        # pod counted once throughout its pause and reads A_GPU too high by exactly
        # the migrated GPU-seconds.
        paused = in_flight_gpu = 0.
        migrating_id = None
        if self.migration_current is not None:
            migrating_id = self.migration_current["pod_id"]
            in_flight_gpu = self.by_id[migrating_id].gpu
            counted = (1 if self.reserve_destination else 0) \
                + (1 if self.release_source_when == "end" else 0)
            paused = in_flight_gpu*counted
            # Time-integrated, unlike gpu_pause_sec which is the planned figure booked
            # at move start. They agree for every completed move and differ only when
            # a move is still in flight at the horizon, which is the case her
            # benchmark reports separately and a reader comparing the two engines
            # needs to be able to see.
            self.migration_pause_accrued += in_flight_gpu*max(0., target-self.current_time)
        self.gpu_area += reserved*overlap
        self.effective_gpu_area += max(0., reserved-paused)*overlap
        # The benchmark also reports the same integral over the whole horizon rather
        # than over its allocation window, so keep an unclipped pair as well.
        span = max(0., target-self.current_time)
        self.gpu_area_full += reserved*span
        self.effective_gpu_area_full += max(0., reserved-paused)*span
        self.cpu_area += self.reserved_cpu*overlap
        for model in self.model_nodes:
            self.model_gpu_area[model] += self.model_reserved_gpu[model]*overlap
            self.model_cpu_area[model] += self.model_reserved_cpu[model]*overlap
        self.queue_area += len(self.waiting)*overlap
        self.partial_node_time += self.partial_nodes*overlap
        self.stranded_gpu_time += self.stranded_gpus*overlap
        self._integrate_defragmentation_evaluation(target, overlap, migrating_id,
                                                  in_flight_gpu, self.protected_slots)
        self.current_time = target

    def _record(self, kind, pod_id=None):
        if pod_id is not None:
            previous = self.last_recorded_status[pod_id]
            current = self.records[pod_id]["status"]
            if current != previous:
                self.status_counts[previous] -= 1
                self.status_counts[current] += 1
                self.last_recorded_status[pod_id] = current
                self._record_defragmentation_transition(pod_id, previous, current)
        gpu = self.reserved_gpu
        foreground_cpu = self.reserved_cpu
        self.peak_gpu = max(self.peak_gpu, gpu)
        self.peak_cpu = max(self.peak_cpu, foreground_cpu+self.total_cpu*self.background)
        self.peak_queue = max(self.peak_queue, len(self.waiting))
        counts = self._counts()
        event = {"time_sec": self.current_time, "event": kind, "pod_id": pod_id,
                 "gpu_reserved": max(0., gpu), "cpu_reserved_cores": max(0., foreground_cpu)+self.total_cpu*self.background,
                 "waiting": len(self.waiting), "running": len(self.running), "completed": counts["completed"],
                 "rejected": counts["rejected"]}
        self.events.append(event)

    def _counts(self):
        return dict(self.status_counts)

    def _fragmentation_metrics(self):
        """Stranded-capacity observation: how much node-time sits partially used.

        A node counts as partially occupied when at least one GPU is in use but the
        node is not saturated. Fully idle nodes are excluded: they are idle capacity,
        not fragmentation. This is the quantity IPC is reported against ("reduces the
        number of not-fully-occupied nodes by 20.2%"), so it is recorded even when no
        defragmentation policy is active.
        """
        idle = partial = full = 0
        for j, node in enumerate(self.nodes):
            used = node.gpu_capacity-self.free_gpu[j]
            if used <= EPS:
                idle += 1
            elif used >= node.gpu_capacity-EPS:
                full += 1
            else:
                partial += 1
        return {"node_count": len(self.nodes), "nodes_idle_end": idle,
                "nodes_partially_occupied_end": partial, "nodes_fully_occupied_end": full,
                "partial_node_time_sec": self.partial_node_time,
                "stranded_gpu_time_sec": self.stranded_gpu_time}

    def _topology_metrics(self):
        """GPU entropy of workload placement over ASW domains (observational only).

        Entropy is a property of a group: in the ASI trace one multi-node job appears
        as several pods sharing a workload_id, and a single pod always lives in one
        node hence one ASW. So this metric is only meaningful when the input carries
        workload_id on tasks and asw_id on nodes; coverage counts are reported so the
        reader can see how much of the load the number actually covers.

        Placement means the final assigned server per pod. It is not a simultaneous
        co-residency measure, and it does not claim the pods ran at the same instant.
        Logarithm base is natural (nats); the field name states it explicitly.
        """
        index_of = {node.server_id: j for j, node in enumerate(self.nodes)}
        groups = {}
        for pid, task in self.by_id.items():
            if not task.workload_id:
                continue
            sid = self.records[pid]["server_id"]
            if sid is None:
                continue
            j = index_of.get(sid)
            if j is None:
                continue
            groups.setdefault(task.workload_id, []).append((self.nodes[j].asw_id, task.gpu))
        spanned, entropies, multi_asw_gpu, group_gpu = {}, [], 0., 0.
        unknown_asw_gpu = 0.
        for workload, placements in groups.items():
            by_asw = {}
            for asw, gpu in placements:
                # CPU-only members add no GPU mass to the workload's ASW distribution.
                if gpu <= 0:
                    continue
                if asw:
                    by_asw[asw] = by_asw.get(asw, 0.)+gpu
                else:
                    unknown_asw_gpu += gpu
            if not by_asw:
                continue
            known = sum(by_asw.values())
            n_asw = len(by_asw)
            spanned[n_asw] = spanned.get(n_asw, 0)+1
            if n_asw > 1:
                multi_asw_gpu += known
            group_gpu += known
            entropies.append(-sum((gpu/known)*math.log(gpu/known) for gpu in by_asw.values()))
        entropies.sort()
        labeled = sum(1 for task in self.tasks if task.workload_id)
        return {"nodes_with_asw": sum(1 for node in self.nodes if node.asw_id),
                "tasks_with_workload_id": labeled, "task_count": len(self.tasks),
                "workloads_placed": len(groups), "workloads_with_known_gpu_total": len(entropies),
                "asw_span_histogram": {str(k): v for k, v in sorted(spanned.items())},
                "workload_gpu_sec_in_multi_asw_workloads": multi_asw_gpu,
                "workload_gpu_in_measurable_groups": group_gpu,
                "gpu_on_nodes_without_asw": unknown_asw_gpu,
                "gpu_entropy_nats_mean": (sum(entropies)/len(entropies)) if entropies else 0.,
                "gpu_entropy_nats_p95": percentile_nearest_rank(entropies, .95),
                "gpu_entropy_nats_max": entropies[-1] if entropies else 0.,
                "topology_metrics_are_final_placement_not_coresidency": True}

    def _block_classification(self):
        """Aggregate of the first observed blocking reason per task that reached a
        decision point. Tasks never reached (still waiting at the horizon, or
        permanently rejected before any decision) are reported as uncovered rather
        than silently omitted."""
        counts = {}
        for reason in self.first_block_class.values():
            counts[reason] = counts.get(reason, 0)+1
        for reason in ("direct", "model_unavailable", "gpu_capacity_shortage",
                       "cpu_capacity_shortage", "fragmentation"):
            counts.setdefault(reason, 0)
        classified = len(self.first_block_class)
        return {"first_attempt_classes": counts, "tasks_classified": classified,
                "task_count": len(self.tasks),
                # Two different reasons a task carries no classification, and lumping
                # them together makes the coverage look worse than it is: a pod that came
                # in through `initial_placement` was placed by the *input*, so it never
                # had a decision to reach, while one still queued at the horizon was
                # denied one by the scheduler. `tasks_never_reaching_a_decision` counts
                # both; subtract this to get the second alone.
                "tasks_placed_by_input": len(self.initial_placement),
                "tasks_never_reaching_a_decision": len(self.tasks)-classified,
                "fragmentation_share_of_classified": (counts["fragmentation"]/classified
                                                      if classified else 0.),
                "classification_is_instant_state_not_permanence": True}

    def main_metrics(self, slo_sec=300., *, observed_until=None):
        """The numbers the SpotGPU preemption table reports, over the measurement window.

        Three headline columns, because a preemption policy has three effects a reader
        has to weigh and nothing else: it lets HP work start, it delays LP work to do
        so, and it throws LP work away.

        - `hp_gpu_start_rate_within_slo` - did most HP GPU work get going in time? Its
          denominator is the *mature* cohort: formal HP GPU arrivals given their full
          `slo_sec` observation before the run stopped being able to show it. A task that
          arrived ten seconds before the horizon has been denied nothing yet, so counting
          it as a miss would charge the policy for the length of the experiment instead of
          its behaviour; on a run cut short the horizon is the stop instant, not the window
          end, or a five-second run reports 0%. The threshold is an experiment choice, not
          a paper claim.
        - `lp_gpu_mean_jct_sec` - what did LP work pay, from formal arrival to final
          completion, so it includes first queueing, re-queueing after an eviction and
          redoing the lost tail. The cohort is tracked to drain rather than cut at the
          window, which makes the mean sensitive to truncation, so
          `lp_gpu_completion_rate_at_cutoff` is reported beside it: it says how much of
          the cohort a run that stopped early had not yet let finish.
        - `preemption_loss_gpu_sec_window` - how much work was discarded, in GPU·seconds
          inside the window. It counts every eviction the window contains, including
          evictions of `initial_placement` background pods: their lost work is a real
          cost of the policy even though those pods are not part of the HP/LP cohorts.
          The unclipped episode total stays available as `..._full`.

        All three are re-derived from the event trace instead of read off `records`,
        because `records[pid]["start_time_sec"]` is overwritten by every restart and
        `wasted_sec` is an episode total; see `run_segments` and `eviction_losses`.

        The archived suite computes the same shapes in
        `experiments/preemption_20261107/harness.py`, and `tests/test_gpu_environment.py`
        checks the two agree field for field - on an all-GPU cohort over a fully observed
        window, which is what that test builds and what the preemption scenarios are.
        Two deliberate differences mean the equality does not extend to any sample: the
        harness `groups["HP"]`/`groups["LP"]` cohorts are priority-only and therefore
        include CPU-only pods, and it judges maturity against the window end rather than
        the stop instant. On a mixed workload the two can disagree by a wide margin.
        """
        window = (self.measure_start, self.measure_end)
        first = {pid: min(start for start, _, _ in runs)
                 for pid, runs in run_segments(self.events).items()}
        # Formal arrivals only: a pod that came in through `initial_placement` was
        # placed by the input, so how long it waited is not this policy's decision.
        formal = [task for task in self.tasks if task.pod_id not in self.initial_placement
                  and window[0] <= task.submit_time < window[1]]

        def response_p95(tasks):
            waited = sorted(first[task.pod_id]-task.submit_time for task in tasks
                            if task.pod_id in first)
            return (percentile_nearest_rank(waited, .95) if waited else None), len(waited)

        hp_gpu = [task for task in formal if task.gpu > 0 and task.priority == "HP"]
        lp_gpu = [task for task in formal if task.gpu > 0 and task.priority == "LP"]
        # `drained` means the event heap is empty, so every task has already reached a
        # final state and the whole cohort is judgeable. Any other end reason is a cut:
        # the simulation stopped at `current_time`, and a task that had not arrived by
        # then, or had seconds rather than the full SLO left, has been denied its
        # observation rather than failed it. Judging maturity against the window instead
        # of against the horizon is how a five-second run reported a 0% start rate.
        if observed_until is None:
            observed_until = self.current_time
        horizon = window[1] if self.end_reason == "drained" else min(window[1], observed_until)
        mature = [task for task in hp_gpu if task.submit_time+slo_sec <= horizon
                  and self.records[task.pod_id]["status"] != "not_arrived"]
        on_time = sum(1 for task in mature if task.pod_id in first
                      and first[task.pod_id]-task.submit_time <= slo_sec)
        completed = [task for task in lp_gpu
                     if self.records[task.pod_id]["status"] == "completed"]
        jct = [self.records[task.pod_id]["finish_time_sec"]-task.submit_time
               for task in completed]
        at_cutoff = sum(1 for task in completed
                        if self.records[task.pod_id]["finish_time_sec"] <= window[1])
        losses = self._eviction_spans()
        # The last element of each tuple is the instant the eviction happened, which is
        # what places it inside or outside the window. `summary()["preemptions"]` stays
        # the episode total, so a tail drained after the window is visible there and not
        # here; the two are named differently on purpose.
        in_window = [entry for entry in losses if window[0] <= entry[3] < window[1]]
        window_loss = sum(gpu*interval_overlap(start, end, *window)
                          for _, gpu, spans, _ in losses for start, end in spans)
        evicted = {}
        for pid, _, _, _ in in_window:
            evicted[pid] = evicted.get(pid, 0)+1
        hp_p95, hp_started = response_p95(hp_gpu)
        cpu_p95, _ = response_p95([task for task in formal if task.gpu == 0])
        gpu_p95, _ = response_p95([task for task in formal if task.gpu > 0])
        return {"slo_sec": slo_sec, "formal_task_count": len(formal),
                "observation_horizon_sec": horizon,
                # `None` where the window contains no sample to judge, which a reader
                # must not be able to misread as a rate of zero.
                "hp_gpu_start_rate_within_slo": on_time/len(mature) if mature else None,
                "hp_gpu_cohort": len(hp_gpu),
                "hp_gpu_slo_cohort": len(mature), "hp_gpu_slo_missed": len(mature)-on_time,
                "hp_gpu_started": hp_started,
                "lp_gpu_mean_jct_sec": sum(jct)/len(jct) if jct else None,
                "lp_gpu_cohort": len(lp_gpu), "lp_gpu_completed": len(completed),
                # On a cut run the cohort can hold pods that never even arrived, so the
                # completion rate below is not only "started but did not finish".
                "lp_gpu_not_arrived": sum(1 for task in lp_gpu
                                          if self.records[task.pod_id]["status"] == "not_arrived"),
                "lp_gpu_completion_rate_at_cutoff": (at_cutoff/len(lp_gpu) if lp_gpu else None),
                "preemption_loss_gpu_sec_window": window_loss,
                "preemption_loss_gpu_hours_window": window_loss/3600.,
                "preemption_loss_gpu_sec_full": sum(gpu*(end-start)
                                                    for _, gpu, spans, _ in losses for start, end in spans),
                "evictions": len(in_window),
                "lossy_evictions": sum(1 for _, _, spans, _ in in_window
                                       if sum(end-start for start, end in spans) > EPS),
                "evicted_task_count": len(evicted),
                "repeatedly_evicted_task_count": sum(1 for count in evicted.values() if count > 1),
                "background_evictions": sum(1 for pid, _, _, _ in in_window
                                            if pid in self.initial_placement),
                "evictions_are_window_not_episode": True,
                "hp_gpu_response_p95_sec": hp_p95, "gpu_response_p95_sec": gpu_p95,
                "cpu_only_response_p95_sec": cpu_p95,
                "run_drained": self.end_reason == "drained",
                "cohorts_exclude_initial_placement_pods": True,
                "preemption_loss_includes_background_pods": True}

    def _offered_load(self):
        if self._fixed_offered_load is None:
            gpu = cpu = 0.
            models = dict.fromkeys(self.model_nodes, 0.)
            for task in self.tasks:
                span = max(0., min(self.measure_end, task.submit_time+task.service_time)
                           -max(self.measure_start, task.submit_time))
                gpu += task.gpu*span
                cpu += task.cpu*span
                if task.gpu > 0 and len(task.allowed_gpu_types) == 1:
                    model = task.allowed_gpu_types[0]
                    if model in models:
                        models[model] += task.gpu*span
            self._fixed_offered_load = gpu, cpu, models
        return self._fixed_offered_load

    def _eviction_spans(self):
        if self._strategy is None:
            return [(pid, gpu, [(ckpt, at)], at) for pid, gpu, ckpt, at in eviction_losses(
                self.events, {task.pod_id: task.gpu for task in self.tasks}, self.checkpoint_interval)]
        return self._eviction_work

    def _task_group_metrics(self, summary, slo_sec):
        """Attribute task-based measures to a subset, retaining the full cluster denominator."""
        window = self.measure_start, self.measure_end
        duration = window[1] - window[0]
        observed = summary["measurement_denominator_sec"]
        completion = summary["completion_evaluation"]
        snapshot_time = summary["sim_time_sec"]
        horizon = window[1] if self.end_reason == "drained" else min(window[1], snapshot_time)
        segments = run_segments(self.events, horizon=snapshot_time)
        migrations = run_segments(self.events, start_kind="migration_start", end_kinds=("migration_complete",),
                                  horizon=snapshot_time)
        migration_copies = int(self.reserve_destination) + int(self.release_source_when == "end")
        loss_in_window, evictions_in_window, lossy_evictions_in_window = Counter(), Counter(), Counter()
        for pid, gpu, spans, at in self._eviction_spans():
            loss_in_window[pid] += gpu * sum(interval_overlap(start, end, *window) for start, end in spans)
            if window[0] <= at < window[1]:
                evictions_in_window[pid] += 1
                lossy_evictions_in_window[pid] += sum(end - start for start, end in spans) > EPS
        grouped = {group: [] for group in TASK_GROUPS if group != "all"}
        for task in self.tasks:
            for group in task_groups(task)[1:]:
                grouped[group].append(task)

        def ratio(numerator, denominator):
            return numerator / denominator if denominator else None

        def completion_rate(tasks):
            arrived = [task for task in tasks if self.records[task.pod_id]["status"] != "not_arrived"]
            if not completion["measurement_window_complete"] or not arrived:
                return None
            completed = sum(self.records[task.pod_id]["finish_time_sec"] is not None
                            and self.records[task.pod_id]["finish_time_sec"] <= window[1] for task in arrived)
            return completed / len(arrived)

        result = {}
        for group, tasks in grouped.items():
            offered_gpu = offered_cpu = reserved_gpu = reserved_cpu = effective_gpu = 0.
            gpu_pause = migrated_gpu = wasted_gpu = preemption_window_loss = 0.
            window_gpu_pause = window_migrated_gpu = 0.
            counts, costs = Counter(), Counter()
            waits = []
            fragment_blocked = 0
            for task in tasks:
                pid = task.pod_id
                record = self.records[pid]
                counts[record["status"]] += 1
                offered = interval_overlap(task.submit_time, task.submit_time + task.service_time, *window)
                offered_gpu += task.gpu * offered
                offered_cpu += task.cpu * offered
                occupied = sum(interval_overlap(start, end, *window) for start, end, _ in segments.get(pid, ()))
                moves = migrations.get(pid, ())
                paused = sum(interval_overlap(start, end, *window) for start, end, _ in moves)
                held = occupied + (migration_copies - 1) * paused
                reserved_gpu += task.gpu * held
                reserved_cpu += task.cpu * held
                effective_gpu += task.gpu * max(0., occupied - paused)
                fragment_blocked += self.first_block_class.get(pid) == "fragmentation"
                if record["wait_sec"] is not None:
                    waits.append(record["wait_sec"])
                costs["preemptions"] += record["preemption_count"]
                costs["preemptions_with_loss"] += record["costly_preemptions"]
                costs["completed_migrations"] += sum(kind == "migration_complete" for _, _, kind in moves)
                costs["window_preemptions"] += evictions_in_window[pid]
                costs["window_preemptions_with_loss"] += lossy_evictions_in_window[pid]
                costs["window_completed_migrations"] += sum(kind == "migration_complete" and window[0] <= end < window[1]
                                                             for _, end, kind in moves)
                migrated_gpu += task.gpu * len(moves)
                window_migrated_gpu += task.gpu * sum(window[0] <= start < window[1] for start, _, _ in moves)
                gpu_pause += task.gpu * sum(end - start for start, end, _ in moves)
                window_gpu_pause += task.gpu * paused
                wasted_gpu += task.gpu * record["wasted_sec"]
                preemption_window_loss += loss_in_window[pid]

            formal = [task for task in tasks if task.pod_id not in self.initial_placement
                      and window[0] <= task.submit_time < window[1]]
            hp = [task for task in formal if task.gpu > 0 and task.priority == "HP"]
            lp = [task for task in formal if task.gpu > 0 and task.priority == "LP"]
            hp_waits = sorted(segments[task.pod_id][0][0] - task.submit_time for task in hp
                              if task.pod_id in segments)
            mature = [task for task in hp if task.submit_time + slo_sec <= horizon
                      and self.records[task.pod_id]["status"] != "not_arrived"]
            timely = sum(task.pod_id in segments and segments[task.pod_id][0][0] - task.submit_time <= slo_sec
                         for task in mature)
            lp_jcts = [self.records[task.pod_id]["finish_time_sec"] - task.submit_time for task in lp
                       if self.records[task.pod_id]["status"] == "completed"]
            gpu_arrivals = [task for task in formal if task.gpu > 0
                            and self.records[task.pod_id]["status"] != "not_arrived"]
            gpu_timely = sum(task.gpu for task in gpu_arrivals if
                             self.defrag_first_starts.get(task.pod_id, math.inf) <= task.submit_time + START_DEADLINE_SEC + EPS)
            waits.sort()
            result[group] = {
                "resource_efficiency": {
                    "offered_gpu_ratio": ratio(offered_gpu, self.total_gpu * duration),
                    "offered_cpu_ratio": ratio(offered_cpu, self.total_cpu * duration),
                    "reserved_gpu_ratio": ratio(reserved_gpu, self.total_gpu * observed),
                    "reserved_cpu_ratio": ratio(reserved_cpu, self.total_cpu * observed),
                    "effective_gpu_ratio": ratio(effective_gpu, self.total_gpu * observed),
                    "fragmentation_blocked_tasks": fragment_blocked,
                },
                "service_quality": {
                    "task_count": len(tasks), "completed": counts["completed"], "rejected": counts["rejected"],
                    "unfinished": len(tasks) - counts["completed"] - counts["rejected"],
                    "completion_rates": {
                        "all": completion["by_cohort"][group]["window_end_completion_rate"],
                        "hp_gpu": completion_rate(hp), "lp_gpu": completion_rate(lp),
                    },
                    "mean_wait_sec_started": ratio(sum(waits), len(waits)),
                    "p95_wait_sec_started": percentile_nearest_rank(waits, .95) if waits else None,
                    "hp_gpu_response_p95_sec": percentile_nearest_rank(hp_waits, .95) if hp_waits else None,
                    "hp_gpu_start_rate_within_slo": ratio(timely, len(mature)),
                    "hp_gpu_slo_cohort": len(mature) if hp else None, "slo_sec": slo_sec,
                    "gpu_start_within_300_sec": {"a_gpu_300": ratio(gpu_timely, sum(task.gpu for task in gpu_arrivals))},
                    "lp_gpu_mean_jct_sec": ratio(sum(lp_jcts), len(lp_jcts)),
                },
                "scheduling_cost": {
                    "preemptions": costs["preemptions"], "preemptions_with_loss": costs["preemptions_with_loss"],
                    "preemption_loss_gpu_sec_window": preemption_window_loss, "wasted_gpu_sec": wasted_gpu,
                    "migration": {"completed_count": costs["completed_migrations"], "gpu_units_moved": migrated_gpu,
                                  "gpu_pause_accrued_sec": gpu_pause},
                    "window": {
                        "preemptions": costs["window_preemptions"],
                        "preemptions_with_loss": costs["window_preemptions_with_loss"],
                        "wasted_gpu_sec": preemption_window_loss,
                        "migration": {"completed_count": costs["window_completed_migrations"],
                                      "gpu_units_moved": window_migrated_gpu,
                                      "gpu_pause_accrued_sec": window_gpu_pause},
                    },
                },
            }
        return result

    def grouped_metrics(self, summary=None):
        """Versioned, shared output for all strategies, including legacy runs."""
        with self.lock:
            summary = self.summary() if summary is None else summary
            main = self.main_metrics(observed_until=summary["sim_time_sec"])
            groups = self._task_group_metrics(summary, main["slo_sec"])
            # CPU-only and GPU tasks partition every task, including the opening placement.
            window_migration = {
                key: sum(groups[group]["scheduling_cost"]["window"]["migration"][key]
                         for group in ("cpu_only", "gpu"))
                for key in ("completed_count", "gpu_units_moved", "gpu_pause_accrued_sec")
            }
            return {
                "schema_version": 1,
                "measurement_window_sec": summary["measurement_window_sec"],
                "resource_efficiency": {key: summary[key] for key in (
                    "offered_gpu_ratio", "offered_cpu_ratio", "reserved_gpu_ratio",
                    "reserved_cpu_ratio", "effective_gpu_ratio", "fragmentation", "per_model")},
                "service_quality": {
                    **{key: summary[key] for key in ("completed", "rejected", "unfinished",
                                                     "mean_wait_sec_started", "p95_wait_sec_started",
                                                     "completion_evaluation")},
                    **{key: main[key] for key in ("slo_sec", "hp_gpu_start_rate_within_slo",
                                                 "hp_gpu_slo_cohort", "lp_gpu_completion_rate_at_cutoff",
                                                 "lp_gpu_mean_jct_sec", "hp_gpu_response_p95_sec")},
                    "gpu_start_within_300_sec": summary["defragmentation_evaluation"]["gpu_start"],
                },
                "scheduling_cost": {
                    **{key: summary[key] for key in ("preemptions", "preemptions_with_loss",
                                                     "wasted_gpu_sec", "migration")},
                    "preemption_loss_gpu_sec_window": main["preemption_loss_gpu_sec_window"],
                    "window": {
                        "preemptions": main["evictions"],
                        "preemptions_with_loss": main["lossy_evictions"],
                        "wasted_gpu_sec": main["preemption_loss_gpu_sec_window"],
                        "migration": window_migration,
                    },
                },
                "by_task_group": groups,
            }

    def _snapshot_view(self, wall_now):
        """Project the live ledger to one observation time without advancing the engine."""
        if self.clock != "realtime" or self.done:
            return self
        end = min(self.max_sim_time, (wall_now-self.wall_start)*self.speed)
        if end <= self.current_time:
            return self
        # Reuse the clock's integration rules, including migration and window clipping.
        # Only the accumulators and demand cache touched in place need private copies.
        view = copy(self)
        view.model_gpu_area = self.model_gpu_area.copy()
        view.model_cpu_area = self.model_cpu_area.copy()
        view.defrag_wait_seconds = self.defrag_wait_seconds.copy()
        view.defrag_high_cpu_wait_seconds = self.defrag_high_cpu_wait_seconds.copy()
        view._free_frontiers = self._free_frontiers.copy()
        view._integrate_to(end)
        return view

    def summary(self):
        with self.lock:
            wall_now = self.wall_end if self.wall_end is not None else time.monotonic()
            view = self._snapshot_view(wall_now)
            duration = self.measure_end-self.measure_start
            counts = self._counts()
            waits = sorted(r["wait_sec"] for r in self.records.values() if r["wait_sec"] is not None)
            offered_gpu, offered_cpu, offered_models = self._offered_load()
            end = view.current_time
            measurement_covered = max(0., min(end, self.measure_end)-self.measure_start)
            # Completed runs have zero foreground after draining; incomplete runs are partial.
            denominator_sec = duration if self.end_reason == "drained" else measurement_covered
            per_model = {}
            for model, (cap_g, cap_c) in self.capacity_by_model.items():
                per_model[model] = {
                    "gpu_capacity": cap_g, "cpu_capacity_cores": cap_c,
                    "offered_gpu_ratio": offered_models[model]/(cap_g*duration) if cap_g else 0.,
                    "reserved_gpu_ratio": (view.model_gpu_area.get(model, 0.)/(cap_g*denominator_sec)
                                           if cap_g*denominator_sec else 0.),
                    "reserved_cpu_ratio": (view.model_cpu_area.get(model, 0.)/(cap_c*denominator_sec)+self.background
                                           if cap_c*denominator_sec else 0.)}
            return {"task_count": len(self.tasks), "node_count": len(self.nodes), "gpu_capacity": self.total_gpu,
                    "cpu_capacity_cores": self.total_cpu, **counts,
                    "unfinished": counts["not_arrived"]+counts["waiting"]+counts["running"],
                    "sim_time_sec": end, "wall_time_sec": wall_now-self.wall_start,
                    "clock": self.clock, "speed": self.speed, "end_reason": self.end_reason,
                    "measurement_window_sec": [self.measure_start, self.measure_end],
                    "measurement_denominator_sec": denominator_sec,
                    "offered_gpu_ratio": offered_gpu/(self.total_gpu*duration),
                    "offered_cpu_ratio": offered_cpu/(self.total_cpu*duration)+self.background,
                    "reserved_gpu_ratio": view.gpu_area/(self.total_gpu*denominator_sec) if denominator_sec else 0.,
                    "reserved_cpu_ratio": view.cpu_area/(self.total_cpu*denominator_sec)+self.background if denominator_sec else 0.,
                    # Her benchmark's A_GPU: allocated GPU with a mid-migration pod
                    # discounted, because its service is paused while it holds two
                    # slots. `paused(t)` is zero except while a move is in flight, but
                    # the reported field is an integral, so one completed move is enough
                    # to make the two ratios differ - the identity to hold is
                    # gpu_area - effective_gpu_area == Σ pause × GPUs × times-counted
                    # (112 GPU·s for one 4-GPU make-before-break move of 14 s, asserted
                    # in tools/verify_metric_formulas.py), not "equal when nothing is
                    # migrating".
                    "effective_gpu_ratio": (view.effective_gpu_area
                                            / (self.total_gpu*denominator_sec) if denominator_sec else 0.),
                    # Full-horizon, not full-episode: her denominator is the horizon
                    # itself, so a run that drains early still divides by the whole
                    # horizon. Dividing by the last simulated instant instead inflates
                    # this ratio, which is how the first version of this field came out
                    # 0.11 too high on a 10,800 s benchmark instance.
                    "effective_gpu_ratio_full_horizon": (view.effective_gpu_area_full
                                                         / (self.total_gpu*self.max_sim_time)
                                                         if self.total_gpu else 0.),
                    "per_model": per_model,
                    "preemptions": sum(r["preemption_count"] for r in self.records.values()),
                    # See preemption.py: an eviction that cost the victim nothing still
                    # counts above. This one does not, and on scenario F the two differ by
                    # an order of magnitude (244 vs 22 under FCFS).
                    "preemptions_with_loss": sum(r["costly_preemptions"] for r in self.records.values()),
                    "preempted_task_count": sum(1 for r in self.records.values() if r["preemption_count"] > 0),
                    "disturbed_task_count": sum(1 for r in self.records.values() if r["costly_preemptions"] > 0),
                    "wasted_gpu_sec": sum(r["wasted_sec"]*t.gpu for r, t in zip(self.records.values(), self.tasks)),
                    "mean_wait_sec_started": sum(waits)/len(waits) if waits else 0.,
                    "p95_wait_sec_started": percentile_nearest_rank(waits, .95),
                    "peak_queue_length": int(self.peak_queue),
                    "peak_gpu_reserved": self.peak_gpu, "peak_cpu_reserved_cores": self.peak_cpu,
                    "cpu_background_fraction": self.background,
                    "fragmentation": dict(view._fragmentation_metrics(),
                        partial_node_time_ratio=(view.partial_node_time/(len(self.nodes)*denominator_sec)
                                                 if denominator_sec else 0.),
                        stranded_gpu_time_ratio=(view.stranded_gpu_time/(self.total_gpu*denominator_sec)
                                                 if self.total_gpu and denominator_sec else 0.)),
                    "topology": self._topology_metrics(),
                    "block_classification": self._block_classification(),
                    "migration": view._migration_metrics(),
                    "defragmentation_evaluation": view._defragmentation_evaluation(),
                    "completion_evaluation": view._completion_evaluation(),
                    "reservation_metrics_are_not_SM_or_CPU_execution_utilization": True}
