"use strict";

const GROUPS = {
  geometry: ["几何", {
    n_bores: "孔数", spacing_mm: "孔间距 mm", bore_diameter_mm: "孔径 mm（逗号分隔可逐孔）",
    section_gap_mm: "孔内前后截面间距 mm", ld_offset_mm: "LD 距首截面 mm",
    psd_half_range_mm: "PSD 半量程 mm", reference_diameter_mm: "重力参考孔径 mm",
  }],
  truth: ["不对中真值（随机生成）", {
    random_offset_um: "孔心偏移幅值 μm", random_slope_mm_per_m: "轴线斜率幅值 mm/m",
  }],
  beam: ["A6 LD 静态偏置", { position_um: "出射偏置 x,y μm", pointing_urad: "出射偏角 x,y μrad" }],
  protocol: ["测量方案", {
    name: "采样协议", azimuths_deg: "全方位 deg", sparse_azimuths_deg: "P4 中间孔方位 deg",
    step_time_s: "每次换位 s", move_time_s: "换截面 s",
  }],
};

const ERROR_GROUPS = [
  ["A 发射端", {
    drift_rate_um_per_min: "平漂速率 x,y μm/min", drift_angle_rate_urad_per_min: "角漂速率 x,y μrad/min",
    drift_walk_um_per_sqrt_min: "平漂随机游走 μm/√min", drift_angle_walk_urad_per_sqrt_min: "角漂随机游走 μrad/√min",
    drift_periodic_um: "周期漂移幅值 μm", drift_period_min: "周期 min",
    beam_radius_mm: "光斑半径 mm", beam_divergence_mrad: "发散角 mrad",
  }],
  ["B 接收端·夹具", {
    eccentricity_mm: "B4 固定偏心 x,y mm", ecc_change_sigma_um: "B5 偏心变化 σ μm",
    visit_offset_sigma_um: "B1 访问落座偏移 σ μm", reseat_sigma_um: "B14 逐方位扰动 σ μm",
    gravity_bend_um: "B2 切向悬臂弯曲 δB μm", gravity_radial_um: "B2 径向变形 δC μm",
    gravity_const_um: "B2 常量下垂 A μm", axial_sigma_mm: "B8 轴向定位 σ mm",
    indexing_bias_deg: "B6 换位系统误差 deg", indexing_sigma_deg: "B6 换位随机误差 deg",
    psd_azimuth_zero_deg: "PSD 轴固定转角 φ0 deg",
  }],
  ["B 接收端·PSD 与倾角仪", {
    background_ratio: "背景光比值 ρ", psd_gain_error: "增益误差 x,y", psd_crosstalk: "串扰",
    psd_noise_um: "PSD 噪声 σ μm", psd_quant_um: "PSD 量化 μm",
    incl_bias_deg: "倾角仪零偏 deg", incl_noise_deg: "倾角仪噪声 deg", incl_quant_deg: "倾角仪量化 deg",
  }],
  ["C 工件与异常", {
    roundness_k3_um: "三棱圆 σ μm", roundness_k5_um: "五棱圆 σ μm",
    outlier_fraction: "异常贴壁比例", outlier_um: "异常贴壁幅值 μm",
  }],
];

const COLORS = ["#7b8794", "#3e7cb1", "#9c6ade", "#2f9e72", "#e8913a", "#d64545"];
const EMBED = window.BORE_EMBED || null;  // 单文件导出版内嵌的预计算结果
const state = { defaults: null, config: null, data: null };
const $ = (id) => document.getElementById(id);

function fmt(v, d = 2) { return v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d); }

function inputFor(path, value) {
  const el = document.createElement(typeof value === "boolean" ? "input" : (path === "protocol.name" ? "select" : "input"));
  el.dataset.path = path;
  if (path === "protocol.name") {
    for (const [k, desc] of Object.entries(state.defaults.protocols)) {
      const o = document.createElement("option");
      o.value = k; o.textContent = `${k} ${desc}`; el.appendChild(o);
    }
    el.value = value;
  } else if (typeof value === "boolean") {
    el.type = "checkbox"; el.checked = value;
  } else if (Array.isArray(value)) {
    el.type = "text"; el.value = value.join(", "); el.dataset.kind = "list";
  } else {
    el.type = "number"; el.step = "any"; el.value = value;
  }
  return el;
}

function addField(container, label, path, value) {
  const row = document.createElement("label");
  row.className = "field";
  const span = document.createElement("span");
  span.textContent = label;
  row.append(span, inputFor(path, value));
  container.appendChild(row);
}

function buildForm(cfg) {
  const form = $("form");
  form.innerHTML = "";
  for (const [section, [title, fields]] of Object.entries(GROUPS)) {
    const h = document.createElement("h3"); h.textContent = title; form.appendChild(h);
    for (const [key, label] of Object.entries(fields)) addField(form, label, `${section}.${key}`, cfg[section][key]);
  }
  const h = document.createElement("h3"); h.textContent = "误差注入"; form.appendChild(h);
  addField(form, "启用误差（关闭即纯理想工况）", "errors.enabled", cfg.errors.enabled);
  for (const [title, fields] of ERROR_GROUPS) {
    const h4 = document.createElement("h4"); h4.textContent = title; form.appendChild(h4);
    for (const [key, label] of Object.entries(fields)) addField(form, label, `errors.${key}`, cfg.errors[key]);
  }
  $("seed").value = cfg.seed;
}

function readConfig() {
  const cfg = structuredClone(state.config);
  for (const el of document.querySelectorAll("#form [data-path]")) {
    const [section, key] = el.dataset.path.split(".");
    let v;
    if (el.type === "checkbox") v = el.checked;
    else if (el.tagName === "SELECT") v = el.value;
    else if (el.dataset.kind === "list") v = el.value.split(/[,，\s]+/).filter(Boolean).map(Number);
    else v = Number(el.value);
    if (key === "bore_diameter_mm" && Array.isArray(v) && v.length === 1) v = v[0];
    cfg[section][key] = v;
  }
  cfg.seed = Number($("seed").value);
  return cfg;
}

function isDemo() { return document.querySelector("input[name=mode]:checked").value === "demo"; }
function selectedSolvers() { return [...document.querySelectorAll("#solvers input:checked")].map((e) => e.value); }

async function post(url, body) {
  const resp = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || resp.statusText);
  return data;
}

function showMeta(m, extra) {
  $("status").textContent = `读数 ${m.n_readings}（有效 ${m.n_valid}） · 换位 ${m.n_indexing} 次 · 整轮 ${(m.total_time_s / 60).toFixed(1)} min${extra}`;
}

function renderSummary(cfg) {
  const rows = [];
  const add = (label, v) => rows.push(`<tr><td>${label}</td><td>${Array.isArray(v) ? v.join(", ") : v}</td></tr>`);
  for (const [section, [title, fields]] of Object.entries(GROUPS)) {
    rows.push(`<tr><th colspan="2">${title}</th></tr>`);
    for (const [key, label] of Object.entries(fields)) if (cfg[section][key] !== null) add(label, cfg[section][key]);
  }
  rows.push(`<tr><th colspan="2">误差注入（${cfg.errors.enabled ? "启用" : "关闭"}，仅列非零项）</th></tr>`);
  if (cfg.errors.enabled) {
    for (const [, fields] of ERROR_GROUPS) {
      for (const [key, label] of Object.entries(fields)) {
        const v = cfg.errors[key];
        if (Array.isArray(v) ? v.some((x) => x !== 0) : v !== 0) add(label, v);
      }
    }
  }
  $("summary").innerHTML = `<table class="summary">${rows.join("")}</table>`;
}

async function runSimulation() {
  if (EMBED) {
    const name = $("scenario").value;
    state.data = EMBED.runs[name];
    showMeta(state.data.meta, " · 单文件预计算结果");
    renderSummary(state.data.config);
    renderAll();
    if (EMBED.mc[name]) renderMC(EMBED.mc[name]);
    else { $("mc-table").innerHTML = "<p class=\"note\">该工况未预先计算 Monte Carlo。</p>"; Plotly.purge("plot-mc"); }
    return;
  }
  const btn = $("run");
  btn.disabled = true;
  $("status").textContent = "计算中…";
  const t0 = performance.now();
  try {
    state.config = readConfig();
    state.data = await post("/api/run", { config: state.config, demo: isDemo(), solvers: selectedSolvers() });
    showMeta(state.data.meta, ` · ${(performance.now() - t0).toFixed(0)} ms`);
    renderAll();
  } catch (err) {
    $("status").textContent = `出错：${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderAll() {
  render3D();
  renderReadings();
  if (!isDemo()) renderResults();
}

// ---------- 三维视图 ----------
const LAYERS = { bores: "孔筒", axes: "真实轴线", beam: "光束", seats: "落座中心", spots: "光斑", arms: "测头朝向" };

function lateral(v, s) { return v * 1e-3 * s; }

function line3d(name, zs, xs, ys, color, dash, width = 3, opacity = 1, extra = {}) {
  return { type: "scatter3d", mode: "lines", name, x: zs, y: xs, z: ys, opacity,
    line: { color, width, dash }, hoverinfo: "name", ...extra };
}

function render3D() {
  const d = state.data;
  if (!d) return;
  const s = Number($("scale").value);
  const mode = $("view-mode").value;
  const on = (k) => $(`layer-${k}`).checked;
  const g = d.geometry;
  const traces = [];
  const zEnd = Math.max(...g.section_z) + 100;
  traces.push(line3d("名义轴线", [g.ld_z, zEnd], [0, 0], [0, 0], "#9aa5b1", "dash", 2));

  g.bore_z.forEach((zc, i) => {
    const p = d.truth.p_um[i], q = d.truth.q[i];
    const half = (g.section_z[2 * i + 1] - g.section_z[2 * i]) / 2 + 25;
    const zs = [zc - half, zc + half];
    const cx = zs.map((z) => lateral(p[0] + q[0] * (z - zc), s));
    const cy = zs.map((z) => lateral(p[1] + q[1] * (z - zc), s));
    if (on("bores")) {
      const R = g.diameters[i] / 2, n = 40;
      const X = [], Y = [], Z = [];
      for (let j = 0; j < 2; j++) {
        const row = [[], [], []];
        for (let k = 0; k <= n; k++) {
          const a = (2 * Math.PI * k) / n;
          row[0].push(zs[j]); row[1].push(cx[j] + R * Math.cos(a)); row[2].push(cy[j] + R * Math.sin(a));
        }
        X.push(row[0]); Y.push(row[1]); Z.push(row[2]);
      }
      traces.push({ type: "surface", x: X, y: Y, z: Z, opacity: 0.18, showscale: false, name: `孔 ${i + 1}`,
        colorscale: [[0, "#8aa4c8"], [1, "#8aa4c8"]], hoverinfo: "name", showlegend: false });
    }
    if (on("axes")) traces.push(line3d(i === 0 ? "真实轴线" : `轴线${i + 1}`, zs, cx, cy, "#2f9e72", "solid", 6, 1,
      { legendgroup: "axes", showlegend: i === 0 }));
  });

  const variants = [];
  if (mode !== "errored") variants.push(["理想", d.ideal, "#3e7cb1", "dash"]);
  if (mode !== "ideal") variants.push(["含误差", d.errored, "#e8613a", "solid"]);
  for (const [label, sc, color, dash] of variants) {
    if (on("beam")) {
      sc.beams.forEach((b, j) => {
        traces.push(line3d(j === 0 ? `${label}光束` : `${label}光束 t=${(b.t_s / 60).toFixed(1)}min`, b.z,
          b.lateral_um.map((v) => lateral(v[0], s)), b.lateral_um.map((v) => lateral(v[1], s)), color, dash, 3,
          0.35 + 0.65 * (j + 1) / sc.beams.length, { legendgroup: `${label}beam`, showlegend: j === 0,
            hovertext: `${label}光束 t=${(b.t_s / 60).toFixed(1)} min`, hoverinfo: "text" }));
      });
    }
    const hover = sc.z.map((z, k) => `${label} 读数${k} 孔${d.readings.bore[k] + 1} 方位${fmt(sc.theta_deg[k], 1)}°`);
    if (on("seats")) traces.push({ type: "scatter3d", mode: "markers", name: `${label}落座中心`, x: sc.z,
      y: sc.seat_um.map((v) => lateral(v[0], s)), z: sc.seat_um.map((v) => lateral(v[1], s)),
      marker: { size: 3, color, symbol: label === "理想" ? "circle-open" : "circle" }, hovertext: hover, hoverinfo: "text" });
    if (on("spots")) traces.push({ type: "scatter3d", mode: "markers", name: `${label}光斑`, x: sc.z,
      y: sc.spot_um.map((v) => lateral(v[0], s)), z: sc.spot_um.map((v) => lateral(v[1], s)),
      marker: { size: 3, color, symbol: "x" }, hovertext: hover, hoverinfo: "text" });
    if (on("arms")) {
      const xs = [], ys = [], zs = [];
      sc.z.forEach((z, k) => {
        const R = 0.85 * g.diameters[d.readings.bore[k]] / 2, a = (sc.theta_deg[k] * Math.PI) / 180;
        const x0 = lateral(sc.seat_um[k][0], s), y0 = lateral(sc.seat_um[k][1], s);
        xs.push(x0, x0 + R * Math.cos(a), null); ys.push(y0, y0 + R * Math.sin(a), null); zs.push(z, z, null);
      });
      traces.push({ type: "scatter3d", mode: "lines", name: `${label}测头朝向`, x: zs, y: xs, z: ys,
        line: { color, width: 2, dash }, opacity: 0.5, hoverinfo: "name" });
    }
  }
  const layout = {
    uirevision: "keep", margin: { l: 0, r: 0, t: 10, b: 0 }, legend: { x: 0, y: 1, font: { size: 11 } },
    scene: {
      xaxis: { title: { text: "z 轴向 / mm" } }, yaxis: { title: { text: `x 横向 / mm（偏移×${s}）` } },
      zaxis: { title: { text: `y 竖向 / mm（偏移×${s}）` } }, aspectmode: "manual", aspectratio: { x: 3, y: 1, z: 1 },
      camera: { eye: { x: -1.6, y: -1.6, z: 0.9 } },
    },
  };
  Plotly.react("plot3d", traces, layout, { responsive: true, displaylogo: false });
}

// ---------- 读数对比 ----------
function renderReadings() {
  const r = state.data.readings;
  const idx = r.t_s.map((_, i) => i);
  const text = idx.map((i) => `读数${i} 访问${r.visit[i]} 孔${r.bore[i] + 1} 截面${r.section[i]} 方位${r.az_deg[i]}° t=${(r.t_s[i] / 60).toFixed(1)}min`);
  const traces = [];
  ["x（径向）", "y（切向）"].forEach((axis, c) => {
    const ya = c === 0 ? "y" : "y2";
    traces.push({ x: idx, y: r.m_ideal_um.map((v) => v[c]), name: `理想 m${axis}`, mode: "lines+markers",
      line: { color: "#3e7cb1", dash: "dash" }, marker: { size: 4 }, yaxis: ya, text, hoverinfo: "text+y" });
    traces.push({ x: idx, y: r.m_err_um.map((v) => v[c]), name: `含误差 m${axis}`, mode: "lines+markers",
      line: { color: "#e8613a" }, marker: { size: 4 }, yaxis: ya, text, hoverinfo: "text+y" });
    traces.push({ x: idx, y: r.m_err_um.map((v, i) => v[c] - r.m_ideal_um[i][c]), name: `差值 ${axis}`,
      mode: "lines+markers", marker: { size: 4 }, line: { color: c === 0 ? "#9c6ade" : "#2f9e72" },
      yaxis: "y3", text, hoverinfo: "text+y" });
  });
  const bad = idx.filter((i) => !r.valid[i]);
  const out = idx.filter((i) => r.outlier[i]);
  traces.push({ x: bad, y: bad.map((i) => r.m_err_um[i][0]), mode: "markers", name: "截断无效",
    marker: { symbol: "x", size: 10, color: "#7b8794" }, yaxis: "y" });
  traces.push({ x: out, y: out.map((i) => r.m_err_um[i][0] - r.m_ideal_um[i][0]), mode: "markers", name: "异常贴壁",
    marker: { symbol: "circle-open", size: 12, color: "#000" }, yaxis: "y3" });
  const layout = {
    margin: { l: 60, r: 20, t: 20, b: 40 }, legend: { orientation: "h", y: -0.08 },
    grid: { rows: 3, columns: 1, pattern: "independent" },
    yaxis: { title: { text: "局部 x / μm" }, domain: [0.68, 1] }, yaxis2: { title: { text: "局部 y / μm" }, domain: [0.36, 0.64] },
    yaxis3: { title: { text: "含误差 − 理想 / μm" }, domain: [0, 0.32] }, xaxis: { title: { text: "读数序号（按时间）" }, anchor: "y3" },
  };
  Plotly.react("plot-readings", traces, layout, { responsive: true, displaylogo: false });
}

// ---------- 解算结果 ----------
function renderResults() {
  const d = state.data;
  const datum = $("datum").value;
  const bores = d.geometry.bore_z.map((_, i) => `孔${i + 1}`);
  const traces = [];
  [0, 1].forEach((c) => {
    const axis = c === 0 ? "x" : "y";
    traces.push({ type: "bar", name: "真值", x: bores, y: d.truth.datums[datum].pos_um.map((v) => v[c]),
      marker: { color: "#1f2933" }, xaxis: c ? "x2" : "x", yaxis: c ? "y2" : "y", legendgroup: "truth", showlegend: c === 0 });
    d.results.forEach((res, j) => {
      if (!res.valid) return;
      const r = res.datums[datum];
      traces.push({ type: "bar", name: res.name, x: bores, y: r.pos_um.map((v) => v[c]),
        error_y: r.std_pos_um ? { type: "data", array: r.std_pos_um.map((v) => 2 * v[c]), visible: true, thickness: 1 } : undefined,
        marker: { color: COLORS[j % COLORS.length] }, xaxis: c ? "x2" : "x", yaxis: c ? "y2" : "y",
        legendgroup: res.key, showlegend: c === 0, hovertemplate: `${res.name} ${axis}: %{y:.2f} μm<extra></extra>` });
    });
  });
  const layout = {
    barmode: "group", margin: { l: 60, r: 20, t: 30, b: 40 }, legend: { orientation: "h", y: -0.15 },
    grid: { rows: 1, columns: 2, pattern: "independent" },
    yaxis: { title: { text: "x 偏差 / μm" } }, yaxis2: { title: { text: "y 偏差 / μm" } },
    annotations: [{ text: `${datum} 基准下各孔位置偏差（误差棒为 ±2σ 后验）`, showarrow: false, x: 0.5, y: 1.08, xref: "paper", yref: "paper" }],
  };
  Plotly.react("plot-results", traces, layout, { responsive: true, displaylogo: false });

  const valid = d.results.filter((r) => r.valid);
  const best = Math.min(...valid.map((r) => r.datums[datum].max_err_um));
  let html = "<table><tr><th>求解器</th><th>最大位置误差 μm</th><th>RMS μm</th><th>最大斜率误差 mm/m</th><th>等效噪声 σ μm</th><th>重力 δB 估计 μm</th><th>降权读数</th><th>备注</th></tr>";
  for (const r of d.results) {
    if (!r.valid) { html += `<tr><td>${r.name}</td><td colspan="7">无效：${r.message}</td></tr>`; continue; }
    const x = r.datums[datum], g = r.diagnostics;
    html += `<tr><td>${r.name}</td><td class="${x.max_err_um === best ? "best" : ""}">${fmt(x.max_err_um)}</td><td>${fmt(x.rms_err_um)}</td>
      <td>${fmt(x.max_slope_err, 4)}</td><td>${fmt(g.sigma_eff_um)}</td><td>${fmt(g.gravity_bend_um)}</td>
      <td>${g.downweighted_readings ? g.downweighted_readings.join(", ") || "—" : "—"}</td><td>${r.message || ""}</td></tr>`;
  }
  html += "</table>";
  const trueOut = d.readings.outlier.map((v, i) => (v ? i : null)).filter((v) => v !== null);
  html += `<p class="note">本次注入异常贴壁的读数：${trueOut.join(", ") || "无"}。真值仅用于对照评价，求解器只读取 PSD 与倾角仪读数及名义几何。</p>`;
  $("result-table").innerHTML = html;
  $("diag").innerHTML = "<h4>求解诊断</h4><pre>" + JSON.stringify(Object.fromEntries(d.results.map((r) => [r.name, r.diagnostics])), null, 1) + "</pre>";
}

// ---------- Monte Carlo ----------
async function runMonteCarlo() {
  const btn = $("mc-run");
  btn.disabled = true;
  $("status").textContent = "Monte Carlo 计算中…";
  const t0 = performance.now();
  try {
    const data = await post("/api/montecarlo", { config: readConfig(), solvers: selectedSolvers(),
      runs: Number($("mc-runs").value), datum: $("mc-datum").value });
    renderMC(data);
    $("status").textContent = `Monte Carlo ${data.runs} 次完成 · ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  } catch (err) {
    $("status").textContent = `出错：${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderMC(data) {
    const keys = Object.keys(data.results);
    const traces = keys.map((k, j) => ({ type: "box", name: data.results[k].name, y: data.results[k].samples,
      marker: { color: COLORS[Object.keys(state.defaults.solvers).indexOf(k) % COLORS.length] }, boxmean: true }));
    Plotly.react("plot-mc", traces, { margin: { l: 60, r: 20, t: 30, b: 60 }, showlegend: false,
      yaxis: { title: { text: `${data.datum} 各孔最大位置误差 / μm` }, rangemode: "tozero" } }, { responsive: true, displaylogo: false });
    const best = Math.min(...keys.map((k) => data.results[k].rms_max_um));
    let html = "<table><tr><th>求解器</th><th>跨种子 RMS μm</th><th>95% 分位 μm</th><th>平均逐孔 RMS μm</th><th>有效率</th></tr>";
    for (const k of keys) {
      const r = data.results[k];
      html += `<tr><td>${r.name}</td><td class="${r.rms_max_um === best ? "best" : ""}">${fmt(r.rms_max_um)}</td><td>${fmt(r.p95_max_um)}</td><td>${fmt(r.mean_rms_um)}</td><td>${fmt(r.valid_rate * 100, 0)}%</td></tr>`;
    }
    $("mc-table").innerHTML = html + `</table><p class="note">${data.runs} 次抽样，${data.datum} 基准。</p>`;
}

// ---------- 初始化 ----------
function applyMode() {
  document.body.classList.toggle("demo", isDemo());
  if (isDemo() && document.querySelector(".tabs .active.research-only")) switchTab("tab-3d");
}

function switchTab(id) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === id));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === id));
  window.dispatchEvent(new Event("resize"));
}

function setupStatic() {
  document.body.classList.add("static");
  $("scenario").innerHTML = "";
  for (const name of Object.keys(EMBED.runs)) {
    const o = document.createElement("option"); o.value = name; o.textContent = name; $("scenario").appendChild(o);
  }
  $("scenario").value = Object.keys(EMBED.runs).includes("默认综合") ? "默认综合" : Object.keys(EMBED.runs)[0];
  if (!EMBED.research) {
    document.querySelector("input[name=mode][value=demo]").checked = true;
    document.querySelector(".mode").style.display = "none";
  }
}

async function init() {
  state.defaults = EMBED ? EMBED.defaults : await (await fetch("/api/defaults")).json();
  state.config = structuredClone(state.defaults.config);
  buildForm(state.config);
  for (const [k, name] of Object.entries(state.defaults.solvers)) {
    const l = document.createElement("label");
    l.innerHTML = `<input type="checkbox" value="${k}" checked> ${name}`;
    $("solvers").appendChild(l);
  }
  for (const name of Object.keys(state.defaults.scenarios)) {
    const o = document.createElement("option"); o.value = name; o.textContent = name; $("scenario").appendChild(o);
  }
  for (const sel of [$("datum"), $("mc-datum")]) {
    for (const d of state.defaults.datums) { const o = document.createElement("option"); o.value = d; o.textContent = d; sel.appendChild(o); }
  }
  for (const [k, label] of Object.entries(LAYERS)) {
    const l = document.createElement("label");
    l.innerHTML = `<input type="checkbox" id="layer-${k}" ${k === "arms" ? "" : "checked"}> ${label}`;
    l.style.marginRight = "8px";
    $("layers").appendChild(l);
    l.querySelector("input").addEventListener("change", render3D);
  }
  if (EMBED) setupStatic();
  $("scenario").addEventListener("change", (e) => {
    if (EMBED) return runSimulation();
    const cfg = e.target.value ? state.defaults.scenarios[e.target.value] : state.defaults.config;
    state.config = structuredClone(cfg);
    buildForm(state.config);
    runSimulation();
  });
  $("run").addEventListener("click", runSimulation);
  $("reset").addEventListener("click", () => { $("scenario").value = ""; state.config = structuredClone(state.defaults.config); buildForm(state.config); runSimulation(); });
  $("mc-run").addEventListener("click", runMonteCarlo);
  $("scale").addEventListener("change", render3D);
  $("view-mode").addEventListener("change", render3D);
  $("datum").addEventListener("change", renderResults);
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  document.querySelectorAll("input[name=mode]").forEach((r) => r.addEventListener("change", () => { applyMode(); runSimulation(); }));
  applyMode();
  runSimulation();
}

init();
