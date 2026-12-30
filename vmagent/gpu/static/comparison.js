"use strict";

(() => {
  const scene = $("comparison-scene"), left = $("comparison-left"), right = $("comparison-right");
  const status = $("comparison-status"), results = $("comparison-results");
  const play = $("comparison-play"), slider = $("comparison-slider");
  const nodePanel = $("comparison-nodes"), nodeModel = $("comparison-node-model");
  const sideNames = ["A", "B"];
  const sideColors = ["#1d4ed8", "#b45309"];
  const dateFormat = new Intl.DateTimeFormat("zh-CN", {dateStyle:"short", timeStyle:"medium"});
  const policyName = run => policyLabels[run.policy] || run.policy;
  const runLabel = run => `${policyName(run)} · ${dateFormat.format(new Date(run.finished_at))} · ${run.id.slice(0, 6)}`;
  const groups = new Map();
  let catalogVersion = 0, loadVersion = 0, data = null, index = 0, timer = null, cursors = [];
  let nodeData = null, nodesLoading = false, nodePage = 0;

  function options(select, entries, preferred) {
    select.replaceChildren(...entries.map(([label, value]) => new Option(label, value)));
    if (entries.some(([, value]) => value === preferred)) select.value = preferred;
    select.disabled = entries.length === 0;
  }

  function refreshRunOptions(preferredLeft = left.value, preferredRight = right.value) {
    const runs = groups.get(scene.value) || [];
    options(left, runs.map(run => [runLabel(run), run.id]), preferredLeft);
    const policy = runs.find(run => run.id === left.value)?.policy;
    options(right, runs.filter(run => run.policy !== policy).map(run => [runLabel(run), run.id]), preferredRight);
    $("comparison-load").disabled = !left.value || !right.value;
  }

  function pause() {
    clearInterval(timer);
    timer = null;
    play.textContent = "播放";
    play.setAttribute("aria-pressed", "false");
  }

  function clearResults() {
    loadVersion++;
    pause();
    data = nodeData = null;
    nodesLoading = false;
    nodePanel.open = false;
    $("comparison-node-content").hidden = true;
    results.hidden = true;
  }

  async function refreshCatalog() {
    const version = ++catalogVersion;
    const previousPair = [left.value, right.value];
    $("comparison-refresh").disabled = true;
    scene.disabled = left.disabled = right.disabled = $("comparison-load").disabled = true;
    status.textContent = "正在读取历史运行记录…";
    try {
      const runs = await api("/api/comparison/runs");
      if (version !== catalogVersion) return;
      const selectedScene = scene.value;
      groups.clear();
      for (const run of runs) {
        if (!groups.has(run.scenario)) groups.set(run.scenario, []);
        groups.get(run.scenario).push(run);
      }
      const entries = [];
      for (const [key, members] of groups) {
        if (new Set(members.map(run => run.policy)).size < 2) continue;
        const run = members[0];
        entries.push([`${run.label} · ${fmt(run.task_count, 0)} 个任务 · ${key.slice(0, 6)}`, key]);
      }
      options(scene, entries, selectedScene);
      refreshRunOptions();
      if (previousPair[0] !== left.value || previousPair[1] !== right.value) clearResults();
      status.textContent = entries.length ? "选择同一场景下两种策略的运行记录。"
        : "还没有可对比的记录。请用两种策略分别完成同一场景的实验，然后刷新记录。";
    } catch (error) {
      if (version === catalogVersion) {
        refreshRunOptions();
        scene.disabled = scene.options.length === 0;
        status.textContent = `运行记录读取失败：${error.message}`;
      }
    } finally {
      if (version === catalogVersion) $("comparison-refresh").disabled = false;
    }
  }

  function drawCurves() {
    const rows = data.time_sec.map((time_sec, i) => ({time_sec, values:data.tracks.map(track => track[i])}));
    cursors = [["gpu", "gpu_reserved", "gpu_capacity"], ["cpu", "cpu_reserved_cores", "cpu_capacity_cores"]]
      .map(([kind, value, capacity]) => {
        const series = data.runs.map((run, side) => ({color:sideColors[side], dash:side ? "6 4" : null,
          value:row => resourcePercent(row.values[side][value], run[capacity])}));
        return chart(`comparison-${kind}`, rows, series, 100, "占用率（%）", rows.at(-1).time_sec, "模拟时间（秒）", true, 0);
      });
  }

  function renderFrame(nextIndex) {
    if (!data) return;
    index = nextIndex;
    const time = data.time_sec[index], last = data.time_sec.length - 1;
    slider.value = index;
    slider.setAttribute("aria-valuetext", `模拟时间 ${fmt(time)} 秒`);
    $("comparison-prev").disabled = index === 0;
    $("comparison-next").disabled = index === last;
    $("comparison-time").textContent = `模拟 ${fmt(time)} s`;
    $("comparison-frame-info").textContent = `第 ${index + 1} / ${last + 1} 帧${data.sampled ? " · 按模拟时间取样" : " · 按事件时间对齐"}`;
    $("comparison-current").innerHTML = data.runs.map((run, side) => {
      const row = data.tracks[side][index];
      const values = [
        ["GPU 占用", `${fmt(resourcePercent(row.gpu_reserved, run.gpu_capacity), 1)}%`],
        ["CPU 占用", `${fmt(resourcePercent(row.cpu_reserved_cores, run.cpu_capacity_cores), 1)}%`],
        ["等待中", fmt(row.waiting, 0)], ["已完成", fmt(row.completed, 0)]
      ];
      const ended = time >= run.end_sec ? `<small>已结束于 ${fmt(run.end_sec)} s</small>` : "";
      return `<article class="comparison-current-card comparison-side-${side}">
        <h3>${sideNames[side]} · ${esc(policyName(run))}</h3>${ended}
        <dl>${values.map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join("")}</dl>
      </article>`;
    }).join("");
    cursors.forEach(move => move(index));
    if (nodeData && nodePanel.open) renderNodes();
  }

  async function loadComparison() {
    clearResults();
    const version = loadVersion;
    const params = new URLSearchParams({left:left.value, right:right.value});
    $("comparison-load").disabled = true;
    status.textContent = "正在将两次运行对齐到同一条模拟时间轴…";
    try {
      const result = await api(`/api/comparison?${params}`);
      if (version !== loadVersion) return;
      data = result;
      slider.max = data.time_sec.length - 1;
      play.disabled = slider.disabled = data.time_sec.length < 2;
      $("comparison-node-status").textContent = data.runs.every(run => run.node_replay)
        ? "展开后恢复两次运行在各时间点的服务器占用。"
        : "逐服务器回放需要两次运行都勾选「记录决策以启用回放与分叉」。";
      drawCurves();
      renderFrame(0);
      results.hidden = false;
      status.textContent = "两次运行使用同一模拟时间。提前结束的运行保留终态。";
    } catch (error) {
      if (version === loadVersion) status.textContent = `载入失败：${error.message}`;
    } finally {
      if (version === loadVersion) $("comparison-load").disabled = !left.value || !right.value;
    }
  }

  function nodeCell(kind, free, capacity) {
    const used = Math.max(0, capacity - free);
    const percent = resourcePercent(used, capacity);
    return `<td><div class="comparison-node-cell resource-${kind}" title="${fmt(used)} / ${fmt(capacity)}">
      <div aria-hidden="true"><i style="width:${percent}%"></i></div><span>${capacity ? `${fmt(percent, 1)}%` : "—"}</span>
    </div></td>`;
  }

  function renderNodes() {
    const {tracks, servers} = nodeData;
    const matching = nodeModel.value ? servers.filter(({node}) => node.gpu_type === nodeModel.value) : servers;
    const pageSize = 24;
    const start = nodePage * pageSize, end = Math.min(start + pageSize, matching.length);
    $("comparison-node-rows").innerHTML = matching.slice(start, end).map(({node, a, b}) => {
      const values = [tracks[0].frames[index][a], tracks[1].frames[index][b]];
      const name = esc(`${node.server_id} · ${node.gpu_type}`);
      return `<tr><td><span class="node-name" title="${name}">${name}</span></td>
        ${values.map(([gpu, cpu]) => nodeCell("gpu", gpu, node.gpu_capacity) + nodeCell("cpu", cpu, node.cpu_capacity_cores)).join("")}</tr>`;
    }).join("");
    $("comparison-node-prev").disabled = nodePage === 0;
    $("comparison-node-next").disabled = end >= matching.length;
    $("comparison-node-count").textContent = matching.length ? `第 ${fmt(start + 1, 0)}–${fmt(end, 0)} 台 / 共 ${fmt(matching.length, 0)} 台` : "无服务器";
  }

  async function loadNodes() {
    if (!data || nodesLoading || !data.runs.every(run => run.node_replay)) return;
    if (nodeData) { renderNodes(); return; }
    const version = loadVersion, params = new URLSearchParams({left:data.runs[0].id, right:data.runs[1].id});
    const message = $("comparison-node-status");
    nodesLoading = true;
    message.textContent = "正在恢复两次运行的服务器资源…";
    try {
      const {tracks, time_sec} = await api(`/api/comparison/nodes?${params}`);
      if (version !== loadVersion) return;
      if (time_sec.length !== data.time_sec.length || time_sec.some((time, i) => time !== data.time_sec[i])) {
        throw new Error("运行记录已更新，请重新载入对比");
      }
      const matching = new Map(tracks[1].nodes.map((node, i) => [node.server_id, i]));
      const servers = tracks[0].nodes.map((node, a) => ({node, a, b:matching.get(node.server_id)}))
        .filter(({b}) => b !== undefined);
      nodeData = {tracks, servers};
      nodePage = 0;
      const models = [...new Set(servers.map(({node}) => node.gpu_type))].sort();
      options(nodeModel, [["全部", ""], ...models.map(model => [model, model])], "");
      renderNodes();
      $("comparison-node-content").hidden = false;
      message.textContent = "每一行对照同一台服务器在当前帧的 GPU 和 CPU 占用。";
    } catch (error) {
      if (version === loadVersion) message.textContent = `服务器回放读取失败：${error.message}`;
    } finally {
      if (version === loadVersion) nodesLoading = false;
    }
  }

  function selectRuns() {
    clearResults();
    refreshRunOptions();
    status.textContent = "载入所选记录即可开始对比。";
  }

  $("comparison-refresh").onclick = refreshCatalog;
  $("comparison-load").onclick = loadComparison;
  scene.onchange = left.onchange = right.onchange = selectRuns;
  slider.oninput = () => { pause(); renderFrame(slider.valueAsNumber); };
  $("comparison-prev").onclick = () => { pause(); renderFrame(index - 1); };
  $("comparison-next").onclick = () => { pause(); renderFrame(index + 1); };
  play.onclick = () => {
    if (timer !== null) { pause(); return; }
    if (index === data.time_sec.length - 1) renderFrame(0);
    play.textContent = "暂停";
    play.setAttribute("aria-pressed", "true");
    timer = setInterval(() => {
      renderFrame(index + 1);
      if (index === data.time_sec.length - 1) pause();
    }, 250);
  };
  nodePanel.ontoggle = () => { if (nodePanel.open) void loadNodes(); };
  nodeModel.onchange = () => { nodePage = 0; renderNodes(); };
  $("comparison-node-prev").onclick = () => { nodePage--; renderNodes(); };
  $("comparison-node-next").onclick = () => { nodePage++; renderNodes(); };
  document.addEventListener("experiment-view", event => {
    if (event.detail === "comparison") void refreshCatalog();
    else pause();
  });
  $("show-comparison").hidden = false;
  if (location.hash === "#comparison") $("show-comparison").click();
})();
