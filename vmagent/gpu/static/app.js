"use strict";

const $ = id => document.getElementById(id);
const esc = text => String(text ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt = (x, digits = 3) => x === null || x === undefined ? "—" : Number(x).toLocaleString("zh-CN", {maximumFractionDigits: digits});

const statusNames = {idle:"尚未运行", starting:"正在准备", running:"运行中", stopping:"正在停止", completed:"实验结束", cancelled:"已停止", failed:"运行失败"};
const statusTone = {idle:"neutral", starting:"info", running:"active", stopping:"warn", completed:"success", cancelled:"warn", failed:"danger"};
const eventNames = {reset:"初始化", arrival:"任务到达", start:"开始运行", complete:"完成释放", reject:"拒绝", drained:"全部处理结束", cancelled:"停止", max_sim_time:"达到时间上限", blocked:"无法继续", preempt:"抢占驱逐", migration_start:"开始迁移", migration_complete:"完成迁移"};
let nodesUpload = null, tasksUpload = null, lastState = null, busy = false;
let metricsRenderKey = null;
let costScope = "window";
const syntheticPresets = new Map();
const unifiedPolicies = new Set();
const policyLabels = {
  unified_first_fit:"First Fit（统一接口）", fgd:"FGD", tetris:"Tetris",
  youngest_first:"Youngest-First", min_victims:"Min-Victims",
  proactive_periodic:"Proactive-Periodic", unified_cost_aware:"Unified Cost-Aware"
};
let tracePolicy = null;
let parameterInputId = 0;
let activeFieldHelp = null;
const fieldHelpPanel = document.createElement("p");
fieldHelpPanel.id = "scene-parameter-help";
fieldHelpPanel.className = "field-help-copy";
fieldHelpPanel.setAttribute("role", "tooltip");
fieldHelpPanel.hidden = true;
$("synthetic-form").append(fieldHelpPanel);
const syntheticFields = [
  ["node_count", "服务器数量", "填正整数，例如 30。生成器按机型权重分配这 30 台服务器。", 1, 1],
  ["gpu_load", "GPU 负载", "新任务的总卡秒 ÷ 测量窗口能提供的总卡秒。填 0.8 表示需求占容量的 80%，可填 1.04 表示需求超出容量。第 0 秒已经占了多少卡，由「初始 GPU 占用」另设。", 0, "any"],
  ["cpu_load", "CPU 负载", "新任务的总核秒 ÷ 测量窗口能提供的总核秒。填 0.8 表示需求占容量的 80%，可超过 1。这个值描述整段时间的新 CPU 需求；「初始 GPU 占用」只管第 0 秒已分配的 GPU 卡。", 0, "any"],
  ["high_priority_fraction", "高优先级比例", "可填 0 到 1，按新任务个数计算。填 0.2 表示约两成新任务为高优先级，剩下的新任务和开局任务为低优先级。", 0, "any", 1],
  ["initial_gpu_occupancy", "初始 GPU 占用", "可填 0 到 1。填 0.5 表示第 0 秒约一半的 GPU 已被开局任务占用，填 0 从空集群开始。GPU/CPU 负载另外统计测量窗口内新任务的需求。", 0, "any", 1],
  ["initial_fragmentation", "初始碎片程度",
    "可填 0 到 1，决定开局已占用的卡分布在多少台机器上。0 最集中，1 最分散。\n\n"
    + "例子：8 台服务器，每台 8 张卡。初始 GPU 占用填 0.5，64 张卡里要占 32 张。\n"
    + "最集中用 4 台（每台 8 张），最分散用 8 台（每台 4 张）。碎片程度填 0.5，就取 4 和 8 的中间，选 6 台。\n"
    + "先给这 6 台各占 5 张，共 30 张。剩下 2 张给前两台各加 1 张。最后是 6、6、5、5、5、5 张，另外两台空着。",
    0, "any", 1],
  ["window_seconds", "测量窗口（秒）", "填 600 表示用第 0–600 秒统计负载和资源预留。窗口结束后，未完成的任务还可以继续运行。", 2, 1],
  ["service_seconds_min", "新任务最短时长（秒）", "和最长时长一起设置新任务的服务时长范围，例如 30 到 90 秒。排队时间另计。两个值相同就生成固定时长。", 1, 1],
  ["service_seconds_max", "新任务最长时长（秒）", "不能小于最短时长，也要短于测量窗口。生成器会按每个任务的实际时长计算 GPU 和 CPU 需求。", 1, 1],
  ["initial_service_seconds_min", "初始任务最短剩余（秒）", "设置第 0 秒已在运行的任务至少还要运行多久。例如想让它们还需运行 90 到 180 秒，这里填 90。", 1, 1],
  ["initial_service_seconds_max", "初始任务最长剩余（秒）", "例如填 180，开局任务的剩余时长最多为 180 秒。两端填相同值时，开局任务的剩余时长相同。", 1, 1],
  ["seed", "场景生成种子", "填非负整数，例如 42。配置和种子相同，就能生成同样的任务、到达时间和优先级。", 0, 1]
];
const nodeFields = [
  ["model", "GPU 机型", "填一个机型名称，例如 H20。生成的 GPU 任务会按机型匹配服务器。"],
  ["weight", "机型权重", "服务器按相对权重分配。例如 30 台、两种机型分别填 2 和 1，就分成 20 台和 10 台。至少一组权重大于 0。", 0, "any"],
  ["gpu_count", "单机 GPU 卡数", "填这一组每台服务器的 GPU 张数，例如 8。填正整数。", 1, 1],
  ["cpu_cores", "单机 CPU 核数", "填这一组每台服务器可分配的 CPU 核数，例如 128。填正整数。", 1, 1]
];
const burstFields = [
  ["start_seconds", "开始（秒）", "填这波任务从仿真第几秒开始到达，例如 60。", 0, "any"],
  ["duration_seconds", "时长（秒）", "开始填 60、时长填 20，任务就在第 60–80 秒到达。填 0 表示同时到达。波次结束后到测量窗口结束，需留足最长的新任务时长。", 0, "any"],
  ["weight", "波次权重", "填正数。平时到达的权重是 1；只有一波且也填 1 时，平时和这一波各分到约一半的新任务需求。波次只改变到达时间。", 0, "any"]
];
const durationKeys = ["service_seconds", "initial_service_seconds"];

// Keys the /api/builtin response uses to fill the form, mapped to element ids.
const configFields = {policy: "policy", clock: "clock", queue_policy: "queue-policy", seed: "seed",
  measurement_start_seconds: "measurement-start", measurement_seconds: "measurement",
  max_sim_time: "max-time", cpu_background_fraction: "background", checkpoint_interval: "checkpoint-interval", migration: "migration"};

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "请求失败");
  return result;
}

function message(text, error = false) {
  const el = $("message");
  el.textContent = text;
  el.className = "message" + (error ? " error" : "");
}

function fieldMarkup([key, label, help, min, step, max], value) {
  const id = `scene-param-${++parameterInputId}`;
  const format = min === undefined ? 'type="text"' :
    `type="number" min="${min}" step="${step}"${max === undefined ? "" : ` max="${max}"`}`;
  return `<div class="field parameter-field">
    <div class="parameter-caption">
      <label for="${id}">${esc(label)}</label>
      <span class="field-help-anchor">
        <button type="button" class="field-help" aria-label="${esc(label)}说明" data-help="${esc(help)}">?</button>
      </span>
    </div>
    <input id="${id}" name="${key}" ${format} value="${esc(value)}" required>
  </div>`;
}

function closeFieldHelp() {
  if (!activeFieldHelp) return;
  activeFieldHelp.removeAttribute("aria-describedby");
  fieldHelpPanel.hidden = true;
  $("synthetic-form").append(fieldHelpPanel);
  activeFieldHelp = null;
}

function showFieldHelp(button) {
  if (!button || button === activeFieldHelp) return;
  closeFieldHelp();
  fieldHelpPanel.textContent = button.dataset.help;
  button.after(fieldHelpPanel);
  fieldHelpPanel.hidden = false;
  button.setAttribute("aria-describedby", fieldHelpPanel.id);
  activeFieldHelp = button;
}

$("synthetic-form").addEventListener("pointerover", event => {
  const button = event.target.closest(".field-help");
  if (button && !button.contains(event.relatedTarget)) showFieldHelp(button);
});

$("synthetic-form").addEventListener("pointerout", event => {
  const anchor = activeFieldHelp?.parentElement;
  if (anchor?.contains(event.target) && !anchor.contains(event.relatedTarget)
      && !activeFieldHelp.matches(":focus-visible")) closeFieldHelp();
});

$("synthetic-form").addEventListener("focusin", event => {
  showFieldHelp(event.target.closest(".field-help"));
});

$("synthetic-form").addEventListener("focusout", event => {
  if (event.target === activeFieldHelp && !activeFieldHelp.parentElement.matches(":hover")) closeFieldHelp();
});

document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || !activeFieldHelp) return;
  closeFieldHelp();
});

function addParameterRow(containerId, name, fields, values) {
  const row = document.createElement("fieldset");
  row.className = "parameter-row";
  row.innerHTML = `<legend>${name}</legend><div class="parameter-grid">${fields.map(f => fieldMarkup(f, values[f[0]])).join("")}</div>
    <button type="button" class="btn ghost">移除${name}</button>`;
  row.lastElementChild.onclick = () => {
    if (row.contains(activeFieldHelp)) closeFieldHelp();
    row.remove();
  };
  $(containerId).append(row);
}

function selectSynthetic() {
  closeFieldHelp();
  const preset = syntheticPresets.get($("synthetic-preset").value);
  $("synthetic-form").hidden = !preset;
  $("file-inputs").hidden = Boolean(preset);
  $("trace-run-settings").hidden = Boolean(preset);
  if (!preset) {
    if (tracePolicy !== null) {
      $("policy").value = tracePolicy;
      tracePolicy = null;
    }
    updateRecordOption();
    return;
  }
  if (tracePolicy === null) tracePolicy = $("policy").value;
  $("trace-run-settings").open = false;
  const config = {...preset.config};
  for (const key of durationKeys) {
    const bounds = Array.isArray(config[key]) ? config[key] : [config[key], config[key]];
    [config[key + "_min"], config[key + "_max"]] = bounds;
  }
  $("synthetic-fields").innerHTML = syntheticFields.map(f => fieldMarkup(f, config[f[0]])).join("");
  $("node-type-fields").replaceChildren();
  $("burst-fields").replaceChildren();
  config.node_types.forEach(values => addParameterRow("node-type-fields", "机型", nodeFields, values));
  config.bursts.forEach(values => addParameterRow("burst-fields", "波次", burstFields, values));
  $("policy").value = preset.policy;
  $("record-decisions").checked = config.node_count <= 30;
  syncDurationBounds();
  updateRecordOption();
  message("已加载预设。可以修改参数，然后开始实验。");
}

function syncDurationBounds() {
  const form = $("synthetic-form");
  for (const key of durationKeys) {
    form.elements[key + "_max"].min = form.elements[key + "_min"].value || 1;
  }
  const limit = form.elements.window_seconds.valueAsNumber - 1;
  form.elements.service_seconds_min.max = form.elements.service_seconds_max.max = limit;
}

function readFields(container) {
  return Object.fromEntries([...container.querySelectorAll("input")].map(input =>
    [input.name, input.type === "number" ? input.valueAsNumber : input.value.trim()]));
}

$("synthetic-preset").onchange = selectSynthetic;
$("synthetic-fields").oninput = syncDurationBounds;
$("synthetic-form").onsubmit = event => {
  event.preventDefault();
  $("run").click();
};
$("add-node-type").onclick = () => addParameterRow("node-type-fields", "机型", nodeFields,
  {model:"", weight:1, gpu_count:4, cpu_cores:64});
$("add-burst").onclick = () => addParameterRow("burst-fields", "波次", burstFields,
  {start_seconds:60, duration_seconds:20, weight:0.5});

async function upload(kind) {
  const file = $(kind + "-file").files[0];
  if (!file) return;
  busy = true;
  $("run").disabled = true;
  message("正在导入并校验 " + file.name + "…");
  try {
    if (file.size > 64 * 1024 * 1024) throw new Error("文件不能超过 64 MiB");
    const content = await file.text();
    const result = await api("/api/upload", {kind, filename:file.name, content});
    if (kind === "nodes") nodesUpload = result.upload_id; else tasksUpload = result.upload_id;
    if (kind === "tasks") {
      const data = file.name.toLowerCase().endsWith(".json") ? JSON.parse(content.replace(/^\uFEFF/, "")) : {};
      const window = data.measurement_window_sec || [0, 120];
      $("measurement-start").value = window[0];
      $("measurement").value = window[1] - window[0];
    }
    $(kind + "-source").textContent = (kind === "nodes" ? "服务器：" : "任务：") + file.name + " · " + result.record_count + " 条记录";
    clearDatasetSelection();
    message("导入成功。点击“开始实验”使用这份数据。");
  } catch (error) {
    message("导入失败：" + error.message, true);
  } finally {
    busy = false;
    render(lastState || {status:"idle"});
  }
}

$("nodes-file").addEventListener("change", () => upload("nodes"));
$("tasks-file").addEventListener("change", () => upload("tasks"));
$("policy").addEventListener("change", updateRecordOption);

function updateRecordOption() {
  $("record-option").hidden = !unifiedPolicies.has($("policy").value);
}

function clearDatasetSelection() {
  document.querySelectorAll("#builtin-datasets .btn.selected").forEach(b => b.classList.remove("selected"));
}

function renderDatasets(datasets) {
  const box = $("builtin-datasets");
  if (!box) return;
  box.innerHTML = (datasets || []).map(d => `<button type="button" class="btn ghost wide" data-dataset="${esc(d.id)}"${d.available ? "" : " disabled"}>
      <span class="ds-label">${esc(d.label)}</span>
      <span class="ds-note">${esc(d.available ? d.note : "仓库内缺少文件：" + (d.missing_files || []).join("、"))}</span>
    </button>`).join("");
  box.querySelectorAll("button[data-dataset]").forEach(b => b.onclick = () => selectDataset(b));
}

async function selectDataset(button) {
  busy = true;
  $("run").disabled = true;
  message("正在从仓库导入数据集，请稍候…");
  try {
    const result = await api("/api/builtin", {dataset: button.dataset.dataset});
    nodesUpload = result.nodes_upload_id;
    tasksUpload = result.tasks_upload_id;
    $("nodes-file").value = $("tasks-file").value = "";
    const originalPolicy = result.config.policy;
    const legacyPreset = originalPolicy && !unifiedPolicies.has(originalPolicy);
    const preferredPolicy = originalPolicy === "spotgpu" ? "unified_cost_aware" : "unified_first_fit";
    const replacementPolicy = unifiedPolicies.has(preferredPolicy) ? preferredPolicy : $("policy").value;
    for (const [key, id] of Object.entries(configFields)) {
      if (result.config[key] === undefined) continue;
      const field = $(id);
      if (field) field.value = key === "policy" && legacyPreset ? replacementPolicy : result.config[key];
    }
    updateRecordOption();
    clearDatasetSelection();
    button.classList.add("selected");
    $("nodes-source").textContent = "仓库内置服务器表：" + result.nodes_filename + " · " + result.node_count + " 条";
    $("tasks-source").textContent = "仓库内置任务表：" + result.tasks_filename + " · " + result.task_count + " 条";
    message("已加载“" + result.label + "”。" + (legacyPreset
      ? "旧版策略已切换为 " + (policyLabels[replacementPolicy] || replacementPolicy) + "；如需原版结果，请使用命令行复跑。"
      : "参数按该场景 README 的复跑命令设好。点击“开始实验”即可。"));
  } catch (error) {
    message("内置数据导入失败：" + error.message, true);
  } finally {
    busy = false;
    render(lastState || {status: "idle"});
  }
}

$("run").onclick = async () => {
  const preset = $("synthetic-preset").value;
  if (preset && !$("synthetic-form").reportValidity()) return;
  busy = true;
  $("run").disabled = true;
  message("正在启动…");
  try {
    const payload = {policy:$("policy").value};
    if (preset) {
      payload.synthetic_preset = preset;
      const fields = readFields($("synthetic-fields"));
      for (const key of durationKeys) {
        const lower = fields[key + "_min"];
        const upper = fields[key + "_max"];
        fields[key] = lower === upper ? lower : [lower, upper];
        delete fields[key + "_min"];
        delete fields[key + "_max"];
      }
      payload.synthetic_config = {
        ...fields,
        node_types:[...$("node-type-fields").children].map(readFields),
        bursts:[...$("burst-fields").children].map(readFields)
      };
    } else {
      Object.assign(payload, {
        nodes_upload_id:nodesUpload,
        tasks_upload_id:tasksUpload,
        clock:$("clock").value,
        queue_policy:$("queue-policy").value,
        seed:Number($("seed").value),
        measurement_start_seconds:Number($("measurement-start").value),
        measurement_seconds:Number($("measurement").value),
        max_sim_time:Number($("max-time").value),
        cpu_background_fraction:Number($("background").value),
        checkpoint_interval:Number($("checkpoint-interval").value),
        migration:$("migration").value
      });
    }
    if (unifiedPolicies.has(payload.policy) && $("record-decisions").checked) {
      payload.record_decisions = true;
      payload.clock = "fast";
    }
    await api("/api/run", payload);
    $("show-run").click();
    message("实验已启动。资源状态每 0.5 秒刷新。");
    await poll();
    if (window.matchMedia("(max-width: 900px)").matches) {
      document.querySelector("main").scrollIntoView({behavior:"smooth", block:"start"});
    }
  } catch (error) {
    message("启动失败：" + error.message, true);
  } finally {
    busy = false;
    render(lastState || {status:"idle"});
  }
};

$("stop").onclick = async () => {
  try {
    await api("/api/stop", {});
    message("已请求停止，将保留未完成任务状态。");
    await poll();
  } catch (error) {
    message(error.message, true);
  }
};


function chart(id, history, series, yMax, yLabel, currentTime, xLabel = "模拟时间（秒）", showCursor = false, historyStart = null, drawnUntil = null) {
  const width = 640, height = 220, left = 54, right = 18, top = 18, bottom = 38;
  const xMin = historyStart ?? 0;
  const xMax = Math.max(xMin + 1, currentTime || 0, history.at(-1)?.time_sec ?? 0);
  const x = t => left + (width - left - right) * (t - xMin) / (xMax - xMin);
  const y = v => height - bottom - (height - top - bottom) * Math.min(v, yMax) / yMax;
  const plotEnd = x(drawnUntil ?? xMax);
  let content = "";
  for (let i = 0; i <= 4; i++) {
    const value = yMax * i / 4;
    const yy = y(value);
    content += `<line x1="${left}" y1="${yy}" x2="${width - right}" y2="${yy}" stroke="#e2e8f0" stroke-dasharray="4 5"/>`;
    content += `<text x="${left - 10}" y="${yy + 4}" text-anchor="end">${fmt(value, value < 10 ? 1 : 0)}</text>`;
    const tick = xMin + (xMax - xMin) * i / 4;
    content += `<text x="${x(tick)}" y="${height - bottom + 20}" text-anchor="middle">${fmt(tick, tick < 10 ? 2 : 1)}</text>`;
  }
  content += `<text x="${left}" y="12">${esc(yLabel)}</text>`;
  content += `<text x="${width / 2}" y="${height - 4}" text-anchor="middle">${esc(xLabel)}</text>`;
  for (const item of series) {
    if (!history.length) continue;
    const startValue = historyStart === null ? 0 : item.value(history[0]);
    let d = `M ${x(xMin)} ${y(startValue)}`;
    for (const row of history) d += ` H ${x(row.time_sec)} V ${y(item.value(row))}`;
    d += ` H ${plotEnd}`;
    if (item.fill) content += `<path d="${d} L ${plotEnd} ${y(0)} L ${x(xMin)} ${y(0)} Z" fill="${item.color}" opacity=".07"/>`;
    const dash = item.dash ? ` stroke-dasharray="${item.dash}"` : "";
    content += `<path d="${d}" fill="none" stroke="${item.color}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"${dash}/>`;
    const last = item.value(history[history.length - 1]);
    content += `<circle cx="${x(history[history.length - 1].time_sec)}" cy="${y(last)}" r="3.2" fill="${item.color}"/>`;
  }
  const svg = $(id);
  if (showCursor) {
    content += `<g class="chart-cursor" aria-hidden="true">
      <line y1="${top}" y2="${height - bottom}" stroke="#64748b" stroke-dasharray="4 4"/>
      <circle r="4.5" fill="${series[0].color}" stroke="white" stroke-width="1.5"/>
    </g>`;
  }
  svg.innerHTML = content;
  if (showCursor) {
    const line = svg.querySelector(".chart-cursor line"), point = svg.querySelector(".chart-cursor circle");
    return index => {
      const row = history[index];
      const xx = x(row.time_sec);
      line.setAttribute("x1", xx);
      line.setAttribute("x2", xx);
      point.setAttribute("cx", xx);
      point.setAttribute("cy", y(series[0].value(row)));
    };
  }
  return {left, right:width - right, top, bottom:height - bottom, x, y,
    timeAt:px => xMin + (px - left) * (xMax - xMin) / (width - left - right)};
}

const resourcePercent = (used, total) => total > 0 ? Math.max(0, Math.min(100, used / total * 100)) : 0;

function renderUnifiedMetrics(metrics, summary, active) {
  const win = metrics?.measurement_window_sec;
  $("result-window").textContent = win
    ? `测量窗 ${fmt(win[0])}–${fmt(win[1])} s` : active ? "实验进行中" : "等待实验";
  if (!metrics) {
    $("result-cohort").disabled = true;
    $("result-metrics").textContent = "实验结束后显示资源效率、服务质量和调度代价。";
    return;
  }
  const cohorts = {all:"全部", cpu_only:"仅 CPU 任务", gpu:"GPU 任务", hp_gpu:"高优先级 GPU",
    lp_gpu:"低优先级 GPU", large_gpu:"4 卡及以上", high_cpu_8_gpu:"8 卡且至少 184 核"};
  const completion = metrics.service_quality?.completion_evaluation?.by_cohort || {};
  const selector = $("result-cohort");
  const previousGroup = selector.value;
  const options = Object.keys(completion);
  selector.replaceChildren(...(options.length ? options : ["all"]).map(key => new Option(cohorts[key] || key, key)));
  selector.value = options.includes(previousGroup) ? previousGroup : "all";
  selector.disabled = false;
  const group = selector.value;
  const isAll = group === "all";
  const selected = isAll ? metrics : metrics.by_task_group?.[group] || {};
  const r = selected.resource_efficiency || {};
  const q = selected.service_quality || {};
  const allCosts = selected.scheduling_cost || {};
  const withinCostWindow = costScope === "window";
  const c = withinCostWindow ? allCosts.window || {wasted_gpu_sec:allCosts.preemption_loss_gpu_sec_window} : allCosts;
  const costPeriod = withinCostWindow ? "测量窗口内" : "整个仿真期间";
  const completionRates = isAll ? {
    all:completion.all?.window_end_completion_rate, hp_gpu:completion.hp_gpu?.window_end_completion_rate,
    lp_gpu:completion.lp_gpu?.window_end_completion_rate,
  } : q.completion_rates || {all:completion[group]?.window_end_completion_rate};
  const taskCount = isAll ? summary?.task_count : q.task_count;
  const cohort = completion[group];
  const percent = x => x == null ? "—" : fmt(x * 100, 2) + "%";
  const unit = (x, suffix) => x == null ? "—" : fmt(x) + " " + suffix;
  const windowLength = "测量窗口长度";
  const reservationLength = "有效统计时长（正常跑完取完整测量窗口，提前停止取已观测部分）";
  const allCapacity = "分母均为整个集群容量，按任务组筛选时只统计该组的资源贡献。";
  const p95 = "将样本从小到大排序，取第 ⌈0.95 × 样本数⌉ 个值。";
  const taskWait = "任务最近一次启动时间 − 提交时间 − 此前累计运行时间，最小为 0 秒。";
  const arrivalCohort = "测量窗内正式到达、已被观察到的任务，不含开局已放置任务。";
  const slo = q.slo_sec ?? 300;
  const sections = [
    {
      key:"resource", title:"资源效率", groups:[
        ["负载与分配", [
          ["GPU 提供负载", percent(r.offered_gpu_ratio),
            "假设任务提交后立刻开始运行时的理论 GPU 需求。包含开局任务，可能超过 100%。",
            `Σ（请求卡数 × 理想执行区间与测量窗的重叠秒数）÷（GPU 总卡数 × ${windowLength}）。${allCapacity}`],
          ["CPU 提供负载", percent(r.offered_cpu_ratio),
            "假设任务到达后立刻运行时的理论 CPU 核数需求。",
            `Σ（请求 CPU 核数 × 理想执行区间与测量窗的重叠秒数）÷（CPU 总核数 × ${windowLength}）；全部任务时另计固定 CPU 背景。${allCapacity}`],
          ["GPU 预留率", percent(r.reserved_gpu_ratio),
            "测量窗内实际分配出去的 GPU 占比；迁移期间若源和目标同时预留会分别计入。",
            `实际预留 GPU 卡秒 ÷（GPU 总卡数 × ${reservationLength}）。${allCapacity}`],
          ["CPU 预留率", percent(r.reserved_cpu_ratio),
            "测量窗内实际分配出去的 CPU 核数占比。",
            `实际预留 CPU 核秒 ÷（CPU 总核数 × ${reservationLength}）；全部任务时另计固定 CPU 背景。${allCapacity}`],
          ["GPU 有效预留率", percent(r.effective_gpu_ratio),
            "从实际预留中扣除迁移过程中占用的 GPU 卡时；无迁移时与 GPU 预留率相等。",
            `（预留 GPU 卡秒 − 迁移期间实际预留的 GPU 卡秒）÷（GPU 总卡数 × ${reservationLength}）。${allCapacity}`],
        ]],
        ["碎片", [
          ["碎片卡时占比", percent(r.fragmentation?.stranded_gpu_time_ratio),
            "统计部分占用的服务器上剩余 GPU 的空闲卡时。",
            `Σ（部分占用节点的剩余 GPU 卡数 × 持续秒数）÷（全体 GPU 卡数 × ${reservationLength}）。这是集群级指标。`],
          ["部分占用节点时长占比", percent(r.fragmentation?.partial_node_time_ratio),
            "衡量服务器长期处于 GPU 部分占用状态的程度。",
            `Σ（每台服务器处于部分占用状态的秒数）÷（服务器总台数 × ${reservationLength}）。这是集群级指标。`],
          ["首次判为碎片阻塞", fmt(isAll ? summary?.block_classification?.first_attempt_classes?.fragmentation : r.fragmentation_blocked_tasks, 0),
            "调度器首次观察到某任务受碎片限制的任务数，通常表现为匹配资源总量够，但没有一台节点能直接容纳它。",
            "按首次阻塞分类为 fragmentation 的任务计数，每个任务最多记一次。"],
        ]]
      ]
    },
    {
      key:"cost", title:"调度代价", groups:[
        ["抢占", [
          ["抢占次数", fmt(c.preemptions, 0),
            `低优先级任务在${costPeriod}被驱逐的总次数；同一任务可被多次抢占。`,
            "统计选定范围内的抢占事件；按被驱逐任务归属统计。"],
          ["有损抢占次数", fmt(c.preemptions_with_loss, 0),
            `在${costPeriod}发生且丢失了部分未保存工作进度的抢占次数。`,
            "统计选定范围内发生的抢占事件中丢失的服务时间大于 0 的次数。"],
          ["抢占重算损失", unit(c.wasted_gpu_sec, "GPU·s"),
            withinCostWindow ? "因抢占而丢失、需要重做的 GPU 工作量中，落在测量窗口内的部分。" : "仿真全程抢占导致的累计重算工作量。",
            withinCostWindow ? "Σ（被抢占任务请求卡数 × 丢失工作时间段与测量窗的重叠秒数）。" :
              "Σ（被抢占任务请求卡数 × 每次抢占丢失的服务秒数）。"],
        ]],
        ["迁移与运行", [
          ["完成迁移次数", fmt(c.migration?.completed_count, 0),
            `在${costPeriod}从源服务器移动到目标服务器的任务迁移次数。`,
            "统计选定范围内实际完成的迁移事件数；同一任务多次迁移分别计数。"],
          ["迁移涉及卡数", fmt(c.migration?.gpu_units_moved, 0),
            `在${costPeriod}启动迁移操作涉及的 GPU 卡数；同一任务多次迁移分别计数。`,
            "Σ（选定范围内每次启动迁移的任务所请求的 GPU 卡数）。"],
          ["迁移暂停成本", unit(c.migration?.gpu_pause_accrued_sec, "GPU·s"),
            `迁移过程中实际经历的累计 GPU 暂停卡时，统计${costPeriod}的部分。`,
            withinCostWindow ? "Σ（迁移任务的 GPU 卡数 × 实际迁移时间段与测量窗的重叠秒数）。" :
              "Σ（迁移任务的 GPU 卡数 × 实际经历的迁移秒数），含结束时尚未完成的迁移部分。"],
          ["仿真运行耗时 · 整局", unit(isAll ? summary?.wall_time_sec : null, "s"),
            "运行整个仿真消耗的实际墙钟时间，单位秒。",
            "仿真停止时刻 − 仿真启动时刻；这是整局指标，无法归到某个任务组。"],
        ]]
      ]
    },
    {
      key:"quality", title:"服务质量", groups:[
        ["窗内", [
          ["窗内完成事件", fmt(cohort?.window_completion_events, 0),
            "测量窗口内实际结束运行的任务数，包含开局之前已在运行的任务。",
            "统计完成时刻处于 [测量开始，测量结束) 内的任务。"],
          ["窗内完成吞吐", unit(cohort?.completion_throughput_tasks_per_hour, "任务/小时"),
            "测量窗口中平均每小时完成的任务数量。",
            "窗内完成事件数 ÷ 测量窗口秒数 × 3,600；窗口未完整观测时显示 —。"],
          [`${slo} 秒内启动 · 高优 GPU`, percent(q.hp_gpu_start_rate_within_slo),
            `窗内到达且在观测截止前有足够观察时间的高优先级 GPU 任务，在提交后 ${slo} 秒之内首次启动的比例。`,
            `${slo} 秒内首次启动的高优 GPU 任务数 ÷ 纳入启动时限统计的高优 GPU 任务数。`],
          ["纳入启动时限统计 · 高优 GPU", fmt(q.hp_gpu_slo_cohort, 0),
            "用于计算高优 GPU 启动时限达标率的样本量。",
            `统计提交时间 + ${slo} 秒仍不晚于观察截止时刻的高优 GPU 正式到达任务。正常跑完取窗末，提前停止取窗末与停止时刻的较早值。`],
        ]],
        ["窗末", [
          ["窗末完成率 · 当前任务组", percent(completionRates.all),
            "这批窗内到达任务在测量窗口结束前完成的比例。",
            `窗末已完成任务数 ÷ 窗内到达任务数。${arrivalCohort}窗口未完整观测或分母为 0 时无结果。`],
          ["窗末已完成 / 窗内到达", cohort ? `${fmt(cohort.window_end_completed_tasks, 0)} / ${fmt(cohort.arrived_tasks, 0)}` : "—",
            "完成率对应的分子与分母，能看到统计样本量。",
            `前者统计完成时刻不晚于窗末的到达任务，后者是整个到达任务集合的数量。${arrivalCohort}`],
          ["窗末完成率 · 高优 GPU", percent(completionRates.hp_gpu),
            "当前任务组中高优先级且有 GPU 请求的任务，在窗末以前完成的比例。",
            "该子组窗末已完成任务数 ÷ 窗内到达的该子组任务数；无样本或窗口未完整观测时显示 —。"],
          ["窗末完成率 · 低优 GPU", percent(completionRates.lp_gpu),
            "当前任务组中低优先级且有 GPU 请求的任务，在窗末以前完成的比例。",
            "该子组窗末已完成任务数 ÷ 窗内到达的该子组任务数；无样本或窗口未完整观测时显示 —。"],
        ]],
        ["当前任务组（含开局任务）", [
          ["整局已完成", taskCount == null ? "—" : `${fmt(q.completed, 0)} / ${fmt(taskCount, 0)}`,
            "整个仿真中的已完成任务数和输入的任务总数，包含开局任务。",
            "完成状态的任务计数 / 输入任务总数。"],
          ["整局拒绝 / 未完成", q.rejected == null || q.unfinished == null ? "—" : `${fmt(q.rejected, 0)} / ${fmt(q.unfinished, 0)}`,
            "被永久拒绝的任务数，以及仿真结束时尚未完成的任务数。",
            "分别统计拒绝状态任务，以及未到达、等待中、运行中三种状态的任务总数。"],
          ["平均等待 · 已启动任务", unit(q.mean_wait_sec_started, "s"),
            "整局中当前任务组内所有已启动任务的平均累计等待时间，包含开局任务。",
            `${taskWait} 再将这些等待秒数求和并除以已启动任务数。`],
          ["等待 P95 · 已启动任务", unit(q.p95_wait_sec_started, "s"),
            "整局中当前任务组内约 95% 的已启动任务累计等待时间不超过这个值，包含开局任务。",
            `${taskWait} ${p95}`],
        ]],
        ["窗内到达任务（跟踪至整局结束）", [
          ["最终完成 / 未完成 / 拒绝", cohort ? `${fmt(cohort.jct_completed_tasks, 0)} / ${fmt(cohort.jct_unfinished_tasks, 0)} / ${fmt(cohort.rejected_tasks, 0)}` : "—",
            "窗内到达的任务追踪到整局停止时的三类最终结果，包含窗末之后的完成。",
            "分别统计已完成、未完成且未拒绝、永久无法满足请求的任务数量。三者相加等于窗内到达数。"],
          ["首次等待 P95 · 已启动高优 GPU", unit(q.hp_gpu_response_p95_sec, "s"),
            "窗内到达且截至整局结束已经启动的高优先级 GPU 任务，从提交至首次启动的等待时间 P95。",
            `首次启动时间 − 提交时间。${p95}`],
          ["平均周转 · 已完成低优 GPU", unit(q.lp_gpu_mean_jct_sec, "s"),
            "窗内到达且最终完成的低优先级 GPU 任务，从提交到完成的平均时间，包含等待和抢占后重做。",
            "Σ（完成时间 − 提交时间）÷ 已完成的低优 GPU 任务数。"],
          ["周转 P95 · 已完成任务", unit(cohort?.p95_jct_sec, "s"),
            "当前任务组中窗内到达且最终完成的任务，从提交到完成的周转时间 P95。",
            `完成时间 − 提交时间。${p95}`],
          ["300 秒内启动 · GPU 卡量占比", percent(q.gpu_start_within_300_sec?.a_gpu_300),
            "按窗内到达任务请求的 GPU 卡数衡量有多少在提交后 300 秒内首次启动；观察持续至整局结束。",
            "Σ（300 秒内首次启动的窗内到达任务请求卡数）÷ Σ（所有已观察到的窗内到达 GPU 任务请求卡数）。"],
        ]]
      ]
    }
  ];
  function renderSubgroup(key, [heading, rows], groupIndex, level = "h4") {
    return `<section class="metric-subgroup"><${level}>${esc(heading)}</${level}><dl>
        ${rows.map(([name, value, meaning, formula], rowIndex) => {
          const id = `metric-help-${key}-${groupIndex}-${rowIndex}`;
          return `<div class="metric-row"><dt>${esc(name)}<button type="button" class="metric-help" aria-label="${esc(name)}说明" aria-expanded="false" aria-controls="${id}"></button></dt>
            <dd class="metric-value">${esc(value)}</dd>
            <dd class="metric-explanation" id="${id}" hidden><p><strong>含义</strong> ${esc(meaning)}</p><p><strong>计算</strong> ${esc(formula)}</p></dd></div>`;
        }).join("")}</dl></section>`;
  }
  function renderMetricGroups(key, groups) {
    if (key === "quality") {
      return groups.slice(0, 2).map((group, index) => renderSubgroup(key, group, index)).join("") +
        `<section class="quality-episode"><h4>整局</h4><div class="quality-episode-columns">
          ${groups.slice(2).map((group, index) => renderSubgroup(key, group, index + 2, "h5")).join("")}
        </div></section>`;
    }
    return groups.map((group, index) => renderSubgroup(key, group, index)).join("");
  }
  $("result-metrics").innerHTML = sections.map(({key, title, groups}) =>
    `<article class="result-group result-group-${key}">${key === "cost" ? `<div class="cost-title"><h3>${esc(title)}</h3>
      <label class="cost-scope">统计范围 <select id="cost-scope"><option value="window"${withinCostWindow ? " selected" : ""}>窗内</option><option value="episode"${withinCostWindow ? "" : " selected"}>整局</option></select></label></div>` : `<h3>${esc(title)}</h3>`}<div class="metric-groups">
      ${renderMetricGroups(key, groups)}
      </div></article>`).join("");
}

$("result-cohort").onchange = () => renderUnifiedMetrics(lastState?.metrics, lastState?.summary, false);
$("result-metrics").addEventListener("change", event => {
  if (event.target.id !== "cost-scope") return;
  costScope = event.target.value;
  renderUnifiedMetrics(lastState?.metrics, lastState?.summary, false);
  $("cost-scope")?.focus();
});

function closeMetricHelp() {
  const open = $("result-metrics").querySelector(".metric-help[aria-expanded='true']");
  if (!open) return;
  open.setAttribute("aria-expanded", "false");
  open.removeAttribute("aria-describedby");
  const panel = $(open.getAttribute("aria-controls"));
  panel.hidden = true;
  panel.classList.remove("above");
}

function showMetricHelp(button) {
  if (!button || button.getAttribute("aria-expanded") === "true") return;
  closeMetricHelp();
  const panel = $(button.getAttribute("aria-controls"));
  panel.hidden = false;
  button.setAttribute("aria-expanded", "true");
  button.setAttribute("aria-describedby", panel.id);
  if (panel.getBoundingClientRect().bottom > innerHeight && button.getBoundingClientRect().top > panel.offsetHeight) {
    panel.classList.add("above");
  }
}

$("result-metrics").addEventListener("pointerover", event => {
  const button = event.target.closest(".metric-help");
  if (button && !button.contains(event.relatedTarget)) showMetricHelp(button);
});

$("result-metrics").addEventListener("pointerout", event => {
  const button = event.target.closest(".metric-help");
  if (button && button.getAttribute("aria-expanded") === "true" && !button.contains(event.relatedTarget)
      && !button.matches(":focus-visible")) closeMetricHelp();
});

$("result-metrics").addEventListener("focusin", event => {
  showMetricHelp(event.target.closest(".metric-help"));
});

$("result-metrics").addEventListener("focusout", event => {
  const button = event.target.closest(".metric-help");
  if (button && !button.matches(":hover")) closeMetricHelp();
});

$("result-metrics").addEventListener("click", event => {
  showMetricHelp(event.target.closest(".metric-help"));
});

document.addEventListener("click", event => {
  if (!event.target.closest(".metric-help")) closeMetricHelp();
});

document.addEventListener("keydown", event => {
  if (event.key === "Escape") closeMetricHelp();
});

function render(state) {
  const previousStatus = lastState?.status;
  const inputFiles = state.generated_input_files || [];
  if (lastState?.run_id !== state.run_id ||
      (lastState?.generated_input_files || []).join(",") !== inputFiles.join(",")) {
    $("generated-input-files").innerHTML = inputFiles.map(name => {
      const url = `/api/generated-input/${encodeURIComponent(state.run_id)}/${encodeURIComponent(name)}`;
      return `<li><code>${esc(name)}</code>
        <a href="${url}" target="_blank" rel="noopener" aria-label="查看 ${esc(name)}">查看</a>
        <a href="${url}?download=1" download aria-label="下载 ${esc(name)}">下载</a></li>`;
    }).join("");
  }
  $("generated-inputs").hidden = inputFiles.length === 0;
  if (lastState?.run_id !== state.run_id) costScope = "window";
  lastState = state;
  document.dispatchEvent(new CustomEvent("dashboard-state", {detail:state}));
  const active = ["starting", "running", "stopping"].includes(state.status);
  $("run").disabled = active || busy || !$("policy").value;
  $("synthetic-preset").disabled = busy || !syntheticPresets.size;
  $("stop").disabled = !active;
  $("status").textContent = statusNames[state.status] || state.status;
  $("status").className = "status " + (statusTone[state.status] || "neutral");
  document.body.dataset.status = state.status;

  if (state.error) message("运行失败：" + state.error, true);
  if (["completed", "cancelled"].includes(state.status) && ["starting", "running", "stopping"].includes(previousStatus)) {
    message(state.status === "completed" ? "实验已结束，结果已保存，可在下方下载。" : "实验已停止，未完成任务状态已保存。");
  }

  $("live-metrics").hidden = !active || !state.summary;
  const key = state.metrics ? `${state.run_id}:${state.status}` : active ? "active" : "idle";
  if (key !== metricsRenderKey) {
    metricsRenderKey = key;
    renderUnifiedMetrics(state.metrics, state.summary, active);
  }
  if (!state.summary) {
    ["completed", "running", "waiting", "rejected"].forEach(id => {
      if ($(id)) $(id).textContent = "—";
    });
    $("progress-fill").style.width = "0%";
    $("progress-text").textContent = "等待实验启动";
    $("per-model").innerHTML = '<tr><td colspan="7" class="empty-cell">启动后显示每种机型的容量与负载。</td></tr>';
    $("downloads").hidden = true;
    return;
  }

  const s = state.summary;
  const donePct = s.task_count ? Math.round(s.completed / s.task_count * 100) : 0;
  $("completed").textContent = `${fmt(s.completed, 0)} / ${fmt(s.task_count, 0)}`;
  $("running").textContent = fmt(s.running, 0);
  $("waiting").textContent = fmt(s.waiting, 0);
  $("rejected").textContent = fmt(s.rejected, 0);
  $("progress-fill").style.width = donePct + "%";
  $("progress-text").textContent = `${donePct}% 完成 · 未完成 ${fmt(s.unfinished, 0)}`;

  const perModel = s.per_model || {};
  const perModelEl = $("per-model");
  const modelCounts = new Map();
  for (const node of state.nodes || []) {
    modelCounts.set(node.gpu_type, (modelCounts.get(node.gpu_type) || 0) + 1);
  }
  const asPercent = ratio => ratio == null ? "—" : fmt(ratio * 100, 2) + "%";
  const modelRows = Object.entries(perModel).map(([model, m]) =>
    `<tr><td><span class="model-tag">${esc(model)}</span></td><td>${fmt(modelCounts.get(model), 0)}</td>
      <td>${fmt(m.gpu_capacity, 0)}</td><td>${fmt(m.cpu_capacity_cores, 0)}</td>
      <td>${asPercent(m.offered_gpu_ratio)}</td><td>${asPercent(m.reserved_gpu_ratio)}</td>
      <td>${asPercent(m.reserved_cpu_ratio)}</td></tr>`).join("");
  perModelEl.innerHTML = modelRows || '<tr><td colspan="7" class="empty-cell">—</td></tr>';
  $("run-label").textContent = `${s.node_count} 台服务器 · ${fmt(s.gpu_capacity)} 张 GPU · ${fmt(s.cpu_capacity_cores)} 核 CPU · ${s.clock === "realtime" ? "真实时间节奏" : "快速模式"}${s.end_reason ? " · " + (eventNames[s.end_reason] || s.end_reason) : ""}`;
  $("clock-label").textContent = `模拟 ${fmt(s.sim_time_sec, 2)} s / 墙钟 ${fmt(s.wall_time_sec, 2)} s`;

  const downloadable = state.metrics && ["completed", "cancelled"].includes(state.status);
  $("downloads").hidden = !downloadable;
  if (downloadable) {
    $("download-metrics").href = `/api/download/${state.run_id}/metrics.json`;
  }
}

async function poll() {
  try {
    render(await api("/api/state"));
  } catch (error) {
    $("status").textContent = "连接中断：请检查启动终端";
    $("status").className = "status danger";
  }
}

api("/api/config").then(async c => {
  const policies = c.unified_policies;
  for (const name of c.unified_policies) unifiedPolicies.add(name);
  $("policy").replaceChildren(...policies.map(name => new Option(policyLabels[name] || name, name)));
  if (unifiedPolicies.has("unified_first_fit")) $("policy").value = "unified_first_fit";
  $("policy").disabled = !policies.length;
  updateRecordOption();
  for (const preset of c.synthetic_presets) {
    syntheticPresets.set(preset.id, preset);
    $("synthetic-preset").add(new Option(preset.label, preset.id));
  }
  renderDatasets(c.builtin_datasets);
  if (syntheticPresets.has("small_30")) {
    $("synthetic-preset").value = "small_30";
    selectSynthetic();
    render(lastState || {status:"idle"});
    return;
  }
  const defaultButton = [...document.querySelectorAll("#builtin-datasets button")].find(
    button => button.dataset.dataset === c.default_scene_id && !button.disabled);
  if (defaultButton && !busy && !nodesUpload && !tasksUpload) await selectDataset(defaultButton);
  if (!c.defaults_available) message("内置数据不存在，请分别上传服务器表与任务表。", true);
  render(lastState || {status:"idle"});
}).catch(() => message("无法连接本地服务。", true));

poll();
setInterval(poll, 500);
