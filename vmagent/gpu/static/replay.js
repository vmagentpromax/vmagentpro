"use strict";

(() => {
  const actions = {place:"放置", preempt:"抢占", migrate:"迁移", wait:"等待"};
  const reasons = {direct:"可直接放置", fragmentation:"碎片阻塞", gpu_capacity_shortage:"GPU 总量不足",
    cpu_capacity_shortage:"CPU 总量不足", model_unavailable:"缺少匹配机型", proactive:"主动整理"};
  const eventTypes = [
    ["fragmentation", "碎片阻塞", row => row.reason === "fragmentation"],
    ["preempt", "抢占", row => row.action === "preempt"],
    ["migrate", "迁移", row => row.action === "migrate"]
  ];
  let runId = null, ready = false, frames = null, index = 0, checkpoint = null, pendingIndex = null;
  let loadVersion = 0, seekVersion = 0, branchVersion = 0;
  let manifestPolicy = null;
  let playing = false, playTimer, compare = null, branching = false;
  let branchCursors = [];
  let resourceTrack = null, resourceTimer = null, resourcePointer = null;
  const resourceSvg = $("resource-history-chart"), resourceSlider = $("resource-slider");
  const resourceTooltip = $("resource-history-tooltip");

  function updateCandidateButtons() {
    $("replay-candidates").querySelectorAll("button").forEach(button => {
      button.disabled = playing || pendingIndex !== null || branching;
    });
  }

  function togglePlayback(active) {
    const wasPlaying = playing;
    playing = active;
    clearTimeout(playTimer);
    $("replay-play").textContent = active ? "暂停" : "播放";
    $("replay-play").setAttribute("aria-pressed", String(active));
    if (!active && wasPlaying && pendingIndex !== null) {
      // A response from the in-flight playback step must not change the paused frame.
      seekVersion++;
      pendingIndex = null;
      if (checkpoint) renderPosition();
    }
    if (checkpoint && (active || wasPlaying)) $("replay-status").textContent = active ? "播放中" : "已暂停";
    updateCandidateButtons();
  }

  function showView(view) {
    for (const name of ["run", "replay", "comparison"]) {
      const active = name === view;
      $(`${name}-view`).hidden = !active;
      $(`show-${name}`).classList.toggle("selected", active);
      $(`show-${name}`).setAttribute("aria-pressed", active);
    }
    if (view === "replay") refresh(lastState);
    else {
      togglePlayback(false);
      pauseResourcePlayback();
      resourcePointer = null;
      resourceTooltip.hidden = true;
    }
    document.dispatchEvent(new CustomEvent("experiment-view", {detail:view}));
  }

  function refresh(state) {
    if (!state) return;
    const nextId = state.run_id ?? null;
    if (runId !== nextId) {
      runId = nextId;
      ready = false;
      manifestPolicy = null;
      frames = checkpoint = compare = null;
      branchCursors = [];
      resourceTrack = resourcePointer = null;
      pauseResourcePlayback();
      index = 0;
      pendingIndex = null;
      branching = false;
      loadVersion++;
      seekVersion++;
      branchVersion++;
      togglePlayback(false);
      $("replay-play").disabled = $("replay-prev").disabled = $("replay-next").disabled = true;
      $("replay-position").textContent = "";
      $("replay-fork-status").textContent = "";
      for (const id of ["replay-controls", "replay-state", "replay-demand", "replay-decision", "replay-comparison"]) $(id).hidden = true;
    }
    if ($("replay-view").hidden) return;
    refreshResourceHistory(state);
    if (state.replay_available) {
      if (!ready) {
        ready = true;
        loadTimeline(runId, ++loadVersion);
      }
    } else {
      $("replay-status").textContent = ["starting", "running", "stopping"].includes(state.status)
        ? "实验结束后可打开已记录的决策。"
        : "请选择统一接口策略，勾选「记录决策以启用回放与分叉」，再开始实验。";
    }
  }

  function refreshResourceHistory({summary, history = [], status, run_id: id}) {
    const available = Boolean(summary && history.length);
    $("resource-empty").hidden = available;
    $("resource-content").hidden = !available;
    if (!available) return;
    resourceTrack ??= {id, position:null, follow:true};
    const track = resourceTrack;
    if (track.finished && track.status === status) return;
    track.summary = summary;
    track.rows = history;
    track.status = status;
    track.finished = ["completed", "cancelled", "failed"].includes(status);
    if (["completed", "cancelled"].includes(status) && (history[0].time_sec > 0 || history.length >= 2000)) {
      void loadCompleteResourceHistory(track);
    }
    drawResourceHistory();
  }

  function readResourceEvents(text) {
    const data = text.replace(/^\uFEFF/, "");
    const rows = [];
    let columns, fields = [], field = "", quoted = false;
    for (let i = 0; i <= data.length; i++) {
      const char = data[i] ?? "\n";
      if (char === '"') {
        if (quoted && data[i + 1] === '"') { field += char; i++; }
        else quoted = !quoted;
      } else if (!quoted && (char === "," || char === "\n" || char === "\r")) {
        fields.push(field);
        field = "";
        if (char === ",") continue;
        if (char === "\r" && data[i + 1] === "\n") i++;
        if (!columns) {
          columns = ["time_sec", "gpu_reserved", "cpu_reserved_cores"].map(name => fields.indexOf(name));
          if (columns.some(index => index < 0)) throw new Error("事件文件缺少资源字段");
        } else if (fields.length > 1) {
          const [time_sec, gpu_reserved, cpu_reserved_cores] = columns.map(index => Number(fields[index]));
          if (![time_sec, gpu_reserved, cpu_reserved_cores].every(Number.isFinite)) throw new Error("事件文件包含无效坐标");
          rows.push({time_sec, gpu_reserved, cpu_reserved_cores});
        }
        fields = [];
      } else {
        field += char;
      }
    }
    if (!rows.length || quoted) throw new Error("事件文件不完整");
    return rows;
  }

  async function loadCompleteResourceHistory(track) {
    track.loading = true;
    try {
      const response = await fetch(`/api/download/${encodeURIComponent(track.id)}/events.csv`);
      if (!response.ok) throw new Error("完整事件文件不可用");
      const rows = readResourceEvents(await response.text());
      if (resourceTrack !== track) return;
      track.rows = rows;
      track.complete = true;
    } catch (error) {
      track.error = error.message;
    } finally {
      track.loading = false;
      if (resourceTrack === track) drawResourceHistory();
    }
  }

  function resourceEndIndex(rows, time, limit = rows.length, inclusive = true) {
    let low = 0, high = limit;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (rows[mid].time_sec < time || (inclusive && rows[mid].time_sec === time)) low = mid + 1;
      else high = mid;
    }
    return low;
  }

  function resourcePathRows(rows, count) {
    if (count <= 2400) return rows.slice(0, count);
    // Keep extremes within each group of events so brief spikes remain visible.
    const stride = Math.ceil(count / 400), result = [];
    for (let start = 0; start < count; start += stride) {
      const end = Math.min(start + stride, count) - 1;
      let gpuLow = start, gpuHigh = start, cpuLow = start, cpuHigh = start;
      for (let i = start + 1; i <= end; i++) {
        if (rows[i].gpu_reserved < rows[gpuLow].gpu_reserved) gpuLow = i;
        if (rows[i].gpu_reserved > rows[gpuHigh].gpu_reserved) gpuHigh = i;
        if (rows[i].cpu_reserved_cores < rows[cpuLow].cpu_reserved_cores) cpuLow = i;
        if (rows[i].cpu_reserved_cores > rows[cpuHigh].cpu_reserved_cores) cpuHigh = i;
      }
      for (const i of [...new Set([start, gpuLow, gpuHigh, cpuLow, cpuHigh, end])].sort((a, b) => a - b)) result.push(rows[i]);
    }
    return result;
  }

  function resourceReadout(row, series) {
    const share = series.capacity ? `${fmt(series.value(row), 2)}%` : "—";
    return `${share} · ${fmt(row[series.field])} / ${fmt(series.capacity)} ${series.unit}`;
  }

  function drawResourceHistory() {
    const track = resourceTrack;
    if (!track) return;
    const {summary, rows} = track;
    const decisionTime = checkpoint?.decision?.time_sec;
    const decisionEvent = checkpoint?.state.history?.at(-1);
    const following = track.follow && decisionTime != null && decisionEvent;
    const count = following ? resourceEndIndex(rows, decisionTime, rows.length, false) : (track.position ?? rows.length - 1) + 1;
    const visible = resourcePathRows(rows, count);
    const latest = following ? {...decisionEvent, time_sec:decisionTime} : rows[count - 1];
    if (following) visible.push(latest);
    const now = following || track.position !== null ? latest.time_sec : Math.max(latest.time_sec, summary.sim_time_sec);
    const series = [
      ["gpu", "gpu_reserved", summary.gpu_capacity, "张", "#2563eb"],
      ["cpu", "cpu_reserved_cores", summary.cpu_capacity_cores, "核", "#0f766e"]
    ].map(([kind, field, capacity, unit, color]) => {
      const item = {kind, field, capacity, unit, color, fill:true, value:row => resourcePercent(row[field], capacity)};
      $(`resource-${kind}-latest`).textContent = resourceReadout(latest, item);
      return item;
    });
    const start = Math.min(rows[0].time_sec, latest.time_sec);
    const geometry = chart("resource-history-chart", visible, series, 100, "占用率（%）", summary.sim_time_sec, "模拟时间（秒）", false, start, now);
    resourceSvg.insertAdjacentHTML("beforeend", `<line class="resource-history-crosshair" y1="${geometry.top}" y2="${geometry.bottom}" visibility="hidden"/>`);
    track.plot = {geometry, count, latest, now, series, cursor:resourceSvg.lastElementChild};

    const controls = track.finished && !track.loading && decisionTime == null;
    $("resource-history-controls").hidden = !controls;
    $("resource-history-mode").hidden = decisionTime == null;
    $("resource-history-mode").textContent = following ? "查看完整走势" : "跟随决策时间轴";
    if (controls) {
      resourceSlider.max = rows.length - 1;
      resourceSlider.value = count - 1;
      resourceSlider.setAttribute("aria-valuetext", `模拟时间 ${fmt(now)} 秒`);
      $("resource-prev").disabled = count <= 1;
      $("resource-next").disabled = count >= rows.length;
      $("resource-play").disabled = resourceSlider.disabled = rows.length < 2;
    }
    const position = following ? "跟随决策时间轴 · " : controls ? `事件 ${fmt(count, 0)} / ${fmt(rows.length, 0)} · ` : "";
    $("resource-history-position").textContent = `${position}模拟 ${fmt(now)} s`;
    const note = $("resource-history-note");
    const recent = !track.complete && (rows[0].time_sec > 0 || rows.length >= 2000);
    note.textContent = track.loading ? "正在读取从 0 秒开始的完整事件记录…" : recent
      ? `${track.error ? `${track.error}。` : ""}当前显示最近 ${fmt(rows.length, 0)} 条事件，从模拟 ${fmt(rows[0].time_sec)} s 开始。`
      : "";
    note.hidden = !note.textContent;
    showResourceCoordinates();
  }

  function showResourceCoordinates() {
    const track = resourceTrack;
    if (!track?.plot) { resourceTooltip.hidden = true; return; }
    const {geometry, count, latest, now, series, cursor} = track.plot;
    resourceTooltip.hidden = true;
    cursor.setAttribute("visibility", "hidden");
    const transform = resourcePointer && resourceSvg.getScreenCTM();
    if (!transform) return;
    const point = resourcePointer.matrixTransform(transform.inverse());
    if (point.y < geometry.top || point.y > geometry.bottom || point.x < geometry.left - 4 || point.x > geometry.x(now) + 4) return;
    const time = Math.min(now, geometry.timeAt(Math.max(geometry.left, point.x)));
    const row = time >= latest.time_sec ? latest : track.rows[resourceEndIndex(track.rows, time, count) - 1];
    if (!row) return;
    const x = geometry.x(time);
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
    cursor.setAttribute("visibility", "visible");
    $("resource-tooltip-time").textContent = `模拟时间 ${fmt(time, 3)} s`;
    for (const item of series) $(`resource-tooltip-${item.kind}`).textContent = `${item.kind.toUpperCase()} ${resourceReadout(row, item)}`;
    const bounds = resourceSvg.parentElement.getBoundingClientRect();
    resourceTooltip.hidden = false;
    const offset = resourcePointer.x - bounds.left;
    const width = resourceTooltip.offsetWidth;
    resourceTooltip.style.left = `${Math.max(4, Math.min(offset + 12, bounds.width - width - 4))}px`;
  }

  function pauseResourcePlayback() {
    clearInterval(resourceTimer);
    resourceTimer = null;
    $("resource-play").textContent = "播放走势";
    $("resource-play").setAttribute("aria-pressed", "false");
  }

  function seekResourceEvent(target) {
    const track = resourceTrack;
    if (!track) return;
    track.position = Math.max(0, Math.min(target, track.rows.length - 1));
    drawResourceHistory();
  }

  async function loadTimeline(id, version) {
    $("replay-status").textContent = "正在读取决策时间轴…";
    try {
      const result = await api(`/api/replay/timeline?run_id=${encodeURIComponent(id)}`);
      if (version !== loadVersion) return;
      frames = result.frames;
      if (!frames.length) {
        $("replay-status").textContent = "这次实验没有可回放的调度决策。";
        return;
      }
      $("replay-slider").max = frames.length - 1;
      $("key-events").innerHTML = eventTypes.map(([type, label, match]) => {
        const count = frames.filter(match).length;
        return `<button class="btn ghost" type="button" data-event="${type}" ${count ? "" : "disabled"}>${label}（${count}）</button>`;
      }).join("");
      $("replay-controls").hidden = false;
      await seek(0);
    } catch (error) {
      if (version !== loadVersion) return;
      $("replay-status").textContent = "时间轴读取失败：" + error.message;
    }
  }

  function resourceMeter(kind, used, total, partial = false) {
    const fill = Math.max(0, Math.min(100, 100 * used / total));
    const segmented = kind === "gpu" && Number.isInteger(total) && total <= 32;
    const classes = `node-meter ${kind}-meter${partial ? " partial" : ""}${segmented ? " segmented" : ""}`;
    const cellWidth = segmented ? `;--cell-width:${100 / total}%` : "";
    return `<div class="node-usage"><span class="${classes}" style="--fill:${fill}%${cellWidth}" aria-hidden="true"></span>
      <span class="node-usage-value">${fmt(used)} / ${fmt(total)}</span></div>`;
  }

  function placementStatus(node, request, eps) {
    if (!request) return ["—", "neutral"];
    if (request.gpu > 0 && !request.allowed_gpu_types.includes(node.gpu_type)) return ["机型不匹配", "neutral"];
    const gpuShort = node.free_gpu + eps < request.gpu;
    const cpuShort = node.free_cpu_cores + eps < request.cpu;
    if (gpuShort && cpuShort) return ["GPU、CPU 均不足", "danger"];
    if (gpuShort) return ["GPU 不足", "warn"];
    if (cpuShort) return ["CPU 不足", "warn"];
    return ["可以放置", "success"];
  }

  function renderTaskDemand({decision, state, request}) {
    const task = $("replay-demand-task");
    task.hidden = !request;
    $("replay-demand-chart").hidden = !request;
    $("replay-demand-empty").hidden = Boolean(request);
    if (!request) return;

    task.textContent = task.title = decision.pod_id;
    const eligible = state.nodes.filter(node => request.gpu === 0 || request.allowed_gpu_types.includes(node.gpu_type));
    for (const [kind, capacity, unit] of [["gpu", "gpu_capacity", "张"], ["cpu", "cpu_capacity_cores", "核"]]) {
      const value = request[kind];
      const max = eligible.reduce((largest, node) => Math.max(largest, node[capacity]), Math.max(1, value));
      $(`replay-demand-${kind}-value`).textContent = `${fmt(value)} ${unit}`;
      $(`replay-demand-${kind}-max`).textContent = `${fmt(max)} ${unit}`;
      $(`replay-demand-${kind}-bar`).style.width = `${resourcePercent(value, max)}%`;
    }
  }

  function renderCheckpoint(result) {
    const {decision, state, request} = result;
    const eps = 1e-9;
    let idle = 0, partial = 0, full = 0, partialFree = 0;
    $("replay-nodes").innerHTML = state.nodes.map(n => {
      const usedGpu = n.gpu_capacity - n.free_gpu;
      const usedCpu = n.cpu_capacity_cores - n.free_cpu_cores;
      const isPartial = usedGpu > eps && n.free_gpu > eps;
      if (usedGpu <= eps) idle++;
      else if (n.free_gpu <= eps) full++;
      else { partial++; partialFree += n.free_gpu; }
      const layout = isPartial ? `部分占用 · 余 ${fmt(n.free_gpu)}` : usedGpu <= eps ? "空闲" : "满卡";
      const [match, tone] = placementStatus(n, request, eps);
      const name = esc(`${n.server_id} · ${n.gpu_type}`);
      const cpuTitle = n.cpu_background_cores ? ` title="含 ${fmt(n.cpu_background_cores)} 核固定 CPU 背景预留"` : "";
      return `<tr><td><span class="node-name" title="${name}">${name}</span></td>
        <td>${resourceMeter("gpu", usedGpu, n.gpu_capacity, isPartial)}</td>
        <td${cpuTitle}>${resourceMeter("cpu", usedCpu, n.cpu_capacity_cores)}</td>
        <td><span class="node-layout${isPartial ? " partial" : ""}" title="${layout}">${layout}</span></td>
        <td><span class="node-fit ${tone}">${match}</span></td></tr>`;
    }).join("");
    $("replay-idle-nodes").textContent = `${fmt(idle, 0)} 台`;
    $("replay-partial-nodes").textContent = `${fmt(partial, 0)} 台`;
    $("replay-full-nodes").textContent = `${fmt(full, 0)} 台`;
    $("replay-partial-free").textContent = `${fmt(partialFree)} 张`;
    $("replay-state").hidden = false;
    $("replay-decision").hidden = false;
    $("replay-request").textContent = decision.pod_id
      ? `${decision.pod_id} · ${fmt(request.gpu)} GPU / ${fmt(request.cpu)} 核` : "主动整理";
    const policy = result.policy;
    $("replay-policy").textContent = policy
      ? `本轮实验使用的策略：${policyLabels[policy] || policy}`
      : "本轮实验的策略未提供";
    const rule = scoreRule(policy);
    $("replay-score-rule").textContent = `${rule}分数越低越优先，同分按候选顺序决定。`;
    if (!branching && !compare) {
      $("replay-fork-status").textContent = decision.candidates.length === 1 ? "本步无其他候选。" : "";
    }
    $("replay-candidates").innerHTML = decision.candidates.map((action, i) => {
      const selected = i === decision.selected;
      const score = decision.scores[i];
      const calculation = scoreCalculation(policy, action);
      return `<tr${selected ? ' class="selected-action"' : ""}><td>${esc(actions[action.kind])}</td>
        <td class="candidate-detail">${describeAction(action)}</td>
        <td class="candidate-score" title="${score}">${fmt(score, 6)}${calculation}</td>
        <td>${actionCost(action)}</td>
        <td>${selected ? '<span class="pill success">原动作</span>' :
          `<button class="btn ghost" type="button" data-candidate="${i}" ${branching || playing || pendingIndex !== null ? "disabled" : ""}>改选并对比</button>`}</td></tr>`;
    }).join("");
  }

  function scoreRule(policy) {
    if (policy === "unified_first_fit") return "放置得 0 分，等待得 1 分。";
    if (policy === "unified_cost_aware") {
      return "放置得 0 分，等待得 2 分。为当前任务执行抢占或迁移时，评分为 1 + 代价 ÷ (1 + 代价)，代价按 GPU·s 的数值计算。";
    }
    return "";
  }

  function scoreCalculation(policy, action) {
    if (policy !== "unified_cost_aware" || !action.pod_id
        || !["preempt", "migrate"].includes(action.kind) || !Number.isFinite(action.gpu_cost_sec)) return "";
    const cost = action.gpu_cost_sec;
    return `<small class="candidate-score-calculation">1 + ${fmt(cost, 6)} ÷ ${fmt(1 + cost, 6)}</small>`;
  }

  function describeAction(action) {
    const target = esc(action.server_id ?? "");
    if (action.kind === "preempt") {
      const victims = action.victims.map((pod, i) => `${esc(pod)}（${fmt(action.victim_losses_gpu_sec[i])} GPU·s）`);
      return `${target}<br>被抢占任务 ${victims.join("、")}`;
    }
    if (action.kind === "migrate") {
      const moves = action.moves.map(move => `${esc(move.pod_id)}：${esc(move.source)} → ${esc(move.destination)}（${fmt(move.pause_sec)} s）`);
      return moves.join("<br>");
    }
    return action.kind === "wait" ? "等到下一调度事件" : target;
  }

  function actionCost(action) {
    if (action.kind === "preempt") return `重算 ${fmt(action.gpu_cost_sec)} GPU·s`;
    if (action.kind === "migrate") return `暂停 ${fmt(action.planned_gpu_pause_sec)} GPU·s`;
    if (action.kind === "wait") return `等待 ${fmt(action.delay_sec)} s`;
    return "—";
  }

  function branchAction(action) {
    const cost = actionCost(action);
    return `<strong>${esc(actions[action.kind])}</strong> · ${describeAction(action)}${cost === "—" ? "" : `<br>${cost}`}`;
  }

  function renderPosition() {
    const frame = frames[index];
    $("replay-slider").value = index;
    $("replay-prev").disabled = index === 0;
    $("replay-next").disabled = index >= frames.length - 1;
    $("replay-position").textContent =
      `第 ${index + 1} / ${fmt(frames.length, 0)} 步 · 模拟 ${fmt(frame.time_sec)} s · ${reasons[frame.reason] || frame.reason}`;
  }

  async function seek(target) {
    if (!frames?.length) return;
    clearTimeout(playTimer);
    const targetIndex = Math.max(0, Math.min(target, frames.length - 1));
    const frame = frames[targetIndex];
    const version = ++seekVersion;
    pendingIndex = targetIndex;
    if (!playing) $("replay-status").textContent = "正在恢复决策前状态…";
    updateCandidateButtons();
    try {
      const query = new URLSearchParams({run_id:runId, decision_id:frame.id});
      const result = await api(`/api/replay?${query}`);
      if (version !== seekVersion) return;
      if (!result.policy) {
        manifestPolicy ??= api(`/api/download/${encodeURIComponent(runId)}/run_manifest.json`)
          .then(manifest => manifest.policy)
          .catch(() => null);
        result.policy = await manifestPolicy;
        if (version !== seekVersion) return;
      }
      pendingIndex = null;
      index = targetIndex;
      checkpoint = result;
      renderPosition();
      if (resourceTrack) {
        pauseResourcePlayback();
        resourceTrack.follow = true;
        resourceTrack.position = null;
        drawResourceHistory();
      }
      renderCheckpoint(result);
      renderTaskDemand(result);
      $("replay-demand").hidden = false;
      $("replay-play").disabled = false;
      if (playing && index < frames.length - 1) {
        playTimer = setTimeout(() => { if (playing) seek(index + 1); }, 350);
      } else {
        togglePlayback(false);
        $("replay-status").textContent = "已暂停";
      }
    } catch (error) {
      if (version !== seekVersion) return;
      pendingIndex = null;
      togglePlayback(false);
      if (checkpoint) renderPosition();
      $("replay-status").textContent = "状态恢复失败：" + error.message;
    }
  }

  async function createBranch(candidate) {
    if (!checkpoint || branching || pendingIndex !== null || playing) return;
    togglePlayback(false);
    const version = ++branchVersion;
    const origin = checkpoint.decision;
    const step = fmt(origin.decision_id + 1, 0);
    branching = true;
    compare = null;
    branchCursors = [];
    updateCandidateButtons();
    $("replay-comparison").hidden = false;
    $("branch-results").hidden = true;
    $("replay-fork-status").textContent = $("branch-status").textContent = `正在从第 ${step} 步决策前状态分叉…`;
    try {
      const forked = await api("/api/fork", {run_id:runId, decision_id:origin.decision_id, candidate_index:candidate});
      const query = new URLSearchParams({run_id:forked.run_id});
      while (version === branchVersion) {
        const result = await api(`/api/branch?${query}`);
        if (version !== branchVersion) return;
        if (result.status === "failed") throw new Error(result.error);
        if (result.status === "completed") {
          compare = result.comparison;
          $("replay-fork-status").textContent = `第 ${step} 步分叉完成，结果见下方。`;
          $("branch-status").textContent = `第 ${step} 步 · 模拟 ${fmt(origin.time_sec)} s · 两条分支共用决策前的集群状态。`;
          $("branch-original-action").innerHTML = branchAction(origin.candidates[origin.selected]);
          $("branch-alternative-action").innerHTML = branchAction(origin.candidates[candidate]);
          renderBranchSummary(compare.original_summary, result.summary);
          for (const key of ["original", "alternative"]) {
            const rows = compare[`${key}_events`];
            $(`branch-${key}-events`).innerHTML = rows?.length
              ? rows.map(row => `<li>${fmt(row.time_sec)} s · ${esc(eventNames[row.event] || row.event)} · ${esc(row.pod_id || "—")}</li>`).join("")
              : "<li>没有可列出的不同事件</li>";
          }
          $("branch-slider").max = compare.time_sec.length - 1;
          $("branch-slider").value = 0;
          $("branch-results").hidden = false;
          renderComparison();
          return;
        }
        await new Promise(resolve => setTimeout(resolve, 500));
      }
    } catch (error) {
      if (version === branchVersion) {
        $("replay-fork-status").textContent = `第 ${step} 步分叉失败，原因见下方。`;
        $("branch-status").textContent = "分叉失败：" + error.message;
      }
    } finally {
      if (version === branchVersion) {
        branching = false;
        updateCandidateButtons();
      }
    }
  }

  function renderBranchSummary(original, alternative) {
    const metrics = [
      ["完成任务数", s => s.completed, 0],
      ["未完成任务数", s => s.unfinished, 0],
      ["抢占次数", s => s.preemptions, 0],
      ["完成迁移次数", s => s.migration.completed_count, 0],
      ["重算损失（GPU·s）", s => s.wasted_gpu_sec, 3],
      ["模拟结束时间（s）", s => s.sim_time_sec, 3]
    ];
    $("branch-summary-rows").innerHTML = metrics.map(([label, value, digits]) => {
      const before = value(original), after = value(alternative);
      const delta = (after - before).toLocaleString("zh-CN", {maximumFractionDigits:digits, signDisplay:"exceptZero"});
      return `<tr><th scope="row">${label}</th><td>${fmt(before, digits)}</td><td>${fmt(after, digits)}</td><td>${delta}</td></tr>`;
    }).join("");
  }

  function renderComparison() {
    const metric = $("branch-metric").value;
    const capacity = {gpu_reserved:compare.original_summary.gpu_capacity,
      cpu_reserved_cores:compare.original_summary.cpu_capacity_cores}[metric];
    const value = row => capacity ? row[metric] / capacity * 100 : row[metric];
    const label = $("branch-metric").selectedOptions[0].textContent + (capacity ? "（%）" : "");
    const sharedMax = capacity ? 100 : Math.max(1, ...compare.original.map(value), ...compare.alternative.map(value));
    const start = compare.time_sec[0], end = compare.time_sec.at(-1);
    branchCursors = [["original", "#2563eb"], ["alternative", "#0f9f8f"]].map(([key, color]) => {
      const rows = compare[key].map((row, i) => ({...row, time_sec:compare.time_sec[i]-start}));
      return chart(`branch-${key}-chart`, rows, [{color, value}], sharedMax, label, end-start, "分叉后经过时间（秒）", true);
    });
    renderBranchValues();
  }

  function renderBranchValues() {
    const i = Number($("branch-slider").value), metric = $("branch-metric").value;
    const capacity = {gpu_reserved:compare.original_summary.gpu_capacity,
      cpu_reserved_cores:compare.original_summary.cpu_capacity_cores}[metric];
    const format = row => capacity ? fmt(row[metric] / capacity * 100, 1) + "%" : fmt(row[metric], 0);
    branchCursors.forEach(move => move(i));
    $("branch-values").textContent = `模拟 ${fmt(compare.time_sec[i])} s · 原动作 ${format(compare.original[i])} · 改选 ${format(compare.alternative[i])}`;
  }

  for (const view of ["run", "replay", "comparison"]) $(`show-${view}`).onclick = () => showView(view);
  $("replay-prev").onclick = () => { togglePlayback(false); seek((pendingIndex ?? index) - 1); };
  $("replay-next").onclick = () => { togglePlayback(false); seek((pendingIndex ?? index) + 1); };
  $("replay-play").onclick = () => {
    togglePlayback(!playing);
    if (playing) seek(index >= frames.length - 1 ? 0 : index + 1);
  };
  $("replay-slider").oninput = event => {
    const target = event.target.value;
    togglePlayback(false);
    event.target.value = target;
  };
  $("replay-slider").onchange = event => { togglePlayback(false); seek(Number(event.target.value)); };
  $("key-events").onclick = event => {
    const key = event.target.closest("[data-event]")?.dataset.event;
    const match = eventTypes.find(([type]) => type === key)?.[2];
    if (!match) return;
    const next = frames.findIndex((row, i) => i > index && match(row));
    togglePlayback(false);
    seek(next < 0 ? frames.findIndex(match) : next);
  };
  $("replay-candidates").onclick = event => {
    const button = event.target.closest("[data-candidate]");
    if (button) createBranch(Number(button.dataset.candidate));
  };
  $("branch-metric").onchange = renderComparison;
  $("branch-slider").oninput = renderBranchValues;
  resourceSvg.onpointermove = event => {
    resourcePointer = new DOMPoint(event.clientX, event.clientY);
    showResourceCoordinates();
  };
  resourceSvg.onpointerleave = () => {
    resourcePointer = null;
    showResourceCoordinates();
  };
  resourceSlider.oninput = () => { pauseResourcePlayback(); seekResourceEvent(resourceSlider.valueAsNumber); };
  $("resource-prev").onclick = () => { pauseResourcePlayback(); seekResourceEvent(resourceSlider.valueAsNumber - 1); };
  $("resource-next").onclick = () => { pauseResourcePlayback(); seekResourceEvent(resourceSlider.valueAsNumber + 1); };
  $("resource-play").onclick = () => {
    if (resourceTimer !== null) { pauseResourcePlayback(); return; }
    const track = resourceTrack;
    if (!track || track.rows.length < 2) return;
    if (track.position == null || track.position === track.rows.length - 1) seekResourceEvent(0);
    $("resource-play").textContent = "暂停走势";
    $("resource-play").setAttribute("aria-pressed", "true");
    resourceTimer = setInterval(() => {
      seekResourceEvent(track.position + 1);
      if (track.position >= track.rows.length - 1) pauseResourcePlayback();
    }, 120);
  };
  $("resource-history-mode").onclick = () => {
    if (!resourceTrack) return;
    resourceTrack.follow = !resourceTrack.follow;
    resourceTrack.position = null;
    drawResourceHistory();
  };
  document.addEventListener("dashboard-state", event => refresh(event.detail));
})();
