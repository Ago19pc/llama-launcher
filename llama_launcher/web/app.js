/* Llama Launcher front end. Talks to Python through window.pywebview.api. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const api = () => window.pywebview.api;

let S = null;                 // state from get_state()
let selectedModelId = null;
let activeConfig = null;      // name of the loaded configuration
let configDirty = false;
let editingConfig = null;     // configuration open in the dialog
let editingModel = null;      // model open in the dialog
let logOffset = 0;
let lastState = null;
const imageCache = new Map();

const NUMBER_FIELDS = ["ctx", "fit_target", "fit_ctx", "parallel", "temp", "top_p", "top_k", "min_p", "port", "draft_n_max", "draft_p_min"];
const BOOL_FIELDS = ["no_kv_offload", "jinja", "use_assistant", "use_vision", "mmproj_offload"];
const TEXT_FIELDS = ["fit", "ngl", "ngld", "cache_type_k", "cache_type_v", "flash_attn", "host", "alias", "extra_args"];
const SETTING_FIELDS = [...NUMBER_FIELDS, ...BOOL_FIELDS, ...TEXT_FIELDS];

/* ================================================================= theme */
window.applyTheme = function (t) {
  const root = document.documentElement;
  if (t && t.dark === true) root.dataset.theme = "dark";
  else if (t && t.dark === false) root.dataset.theme = "light";
  else delete root.dataset.theme;
  const accent = (t && t.accent) || "#3584e4";
  root.style.setProperty("--accent", accent);
  root.style.setProperty("--accent-fg", luminance(accent) > 0.55 ? "#1d1d22" : "#ffffff");
};

function luminance(hex) {
  const n = parseInt(hex.slice(1), 16);
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map(v => {
    v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/* =============================================================== helpers */
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function toast(msg, isError = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.toggle("error", isError);
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), isError ? 6000 : 2600);
}

function fmtSize(bytes) {
  if (!bytes) return "";
  const gb = bytes / 1024 ** 3;
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.round(bytes / 1024 ** 2)} MB`;
}

function hashHue(str) {
  let h = 0;
  for (const c of String(str)) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return h % 360;
}

function initials(name) {
  const words = String(name).replace(/[^\p{L}\p{N} ]/gu, " ").split(/\s+/).filter(Boolean);
  if (!words.length) return "?";
  return (words[0][0] + (words[1] ? words[1][0] : "")).toUpperCase();
}

function placeholderBg(name) {
  const h = hashHue(name);
  return `radial-gradient(circle at 20% 15%, hsl(${(h + 40) % 360} 85% 72% / .9), transparent 55%),
          linear-gradient(135deg, hsl(${h} 70% 58%), hsl(${(h + 50) % 360} 65% 45%))`;
}

async function paintCover(el, model, withInitials = true) {
  el.style.backgroundImage = placeholderBg(model.name);
  el.innerHTML = withInitials ? `<span class="initials">${esc(initials(model.name))}</span>` + (el.dataset.badges || "") : "";
  if (!model.image_path) return;
  let url = imageCache.get(model.image_path);
  if (url === undefined) {
    url = await api().get_image(model.image_path);
    imageCache.set(model.image_path, url);
  }
  if (url) {
    el.style.backgroundImage = `url("${url}")`;
    const ini = el.querySelector(".initials");
    if (ini) ini.remove();
  }
}

function fmtCtx(n) {
  if (!n) return null;
  return n >= 1024 ? `${Math.round(n / 1024)}K` : String(n);
}

/** "gemma4 · 11.9B · UD-Q4_K_XL · 256K ctx" */
function metaLine(m, withArch = true) {
  const x = m && m.meta;
  if (!x) return "";
  return [withArch ? x.arch : null, x.params_label, x.quant,
          x.context_length ? `${fmtCtx(x.context_length)} ctx` : null,
          x.experts ? `MoE ${x.experts_used || "?"}/${x.experts}` : null]
    .filter(Boolean).join(" · ");
}

function models() { return (S && S.models.models) || []; }
function mainModels() { return models().filter(m => m.role !== "assistant"); }
function assistantModels() { return models().filter(m => m.role === "assistant"); }
function modelById(id) { return models().find(m => m.id === id); }

// Apple Silicon: the GPU shares the Mac's RAM ("unified memory"), there is no VRAM
function unified() { return !!(S && S.gpu && S.gpu.unified); }

function fitInfo(size) {
  if (!S.vram_mib || !size) return null;
  const ratio = size / (S.vram_mib * 1024 * 1024);
  if (ratio <= 0.8) return { cls: "fit-ok", text: unified() ? "Fits in GPU memory" : "Fits in VRAM" };
  if (ratio <= 1.0) return { cls: "fit-tight", text: "Tight fit" };
  return { cls: "fit-over", text: "Partial offload" };
}

/* ================================================================== init */
async function init() {
  S = await api().get_state();
  applyTheme(S.theme);
  if (window.applySideWidth) applySideWidth((S.ui || {})["side-width"]);
  if (S.setup_needed) return showSetup();
  showApp();
  const last = S.last || {};
  const cfg = S.configs.find(c => c.name === last.config);
  if (cfg && modelById(cfg.model)) applyConfig(cfg, false);
  else if (last.model && modelById(last.model)) selectModel(last.model, false);
  else if (mainModels().length) selectModel(mainModels()[0].id, false);
  else updatePanelHeader();
  poll();
  setInterval(poll, 1000);
  pollMetrics();
  setInterval(pollMetrics, 1000);
  setTimeout(checkUpdates, 3000);
  setInterval(checkUpdates, 6 * 3600 * 1000);
}

async function refresh() {
  S = await api().get_state();
  renderAll();
  if (selectedModelId && !modelById(selectedModelId)) selectedModelId = null;
  fillAssistantSelect();
  updatePanelHeader();
  updatePreview();
}

/* ================================================================= setup */
let reconfiguring = false;   // the setup screen was reopened from Tools, the app is already running

function showSetup(current = null) {
  reconfiguring = !!current;
  const v = current || S.guess;
  $("#app").hidden = true;
  $("#setup").hidden = false;
  $("#setup-error").hidden = true;
  $("#setup-title").textContent = reconfiguring ? "Folders" : "Welcome to Llama Launcher";
  $("#setup-intro").textContent = reconfiguring
    ? "Change where llama.cpp and your models live. Your models and configurations are kept."
    : "Tell me where llama.cpp and your models live. You can change this later from 🧰 Tools.";
  $("#btn-setup-done").textContent = reconfiguring ? "Save" : "Let's go";
  $("#btn-setup-cancel").hidden = !reconfiguring;
  $("#setup-llama").value = v.llama_cpp_dir;
  $("#setup-binary").value = v.server_binary;
  $("#setup-models").value = v.models_dir;
  loadSetupBuilds();
}

// after the setup screen: first run starts the loops, a reconfigure just reloads
async function leaveSetup() {
  if (reconfiguring) {
    reconfiguring = false;
    showApp();
    await refresh();
    return;
  }
  S = await api().get_state();
  showApp();
  poll();
  setInterval(poll, 1000);
  pollMetrics();
  setInterval(pollMetrics, 1000);
}

$("#btn-setup-done").addEventListener("click", async () => {
  const r = await api().complete_setup($("#setup-llama").value, $("#setup-binary").value, $("#setup-models").value);
  if (!r.ok) { $("#setup-error").textContent = r.error; $("#setup-error").hidden = false; return; }
  const wasReconfiguring = reconfiguring;
  await leaveSetup();
  if (wasReconfiguring) toast("Folders saved");
});

$("#btn-setup-cancel").addEventListener("click", () => { reconfiguring = false; showApp(); });

$("#btn-reconfigure").addEventListener("click", () => {
  $("#dlg-tools").close();
  const m = S.models;
  showSetup({ llama_cpp_dir: m.llama_cpp_dir || S.guess.llama_cpp_dir,
              server_binary: m.server_binary || S.guess.server_binary,
              models_dir: m.models_dir || S.guess.models_dir });
});

$$("[data-browse]").forEach(b => b.addEventListener("click", async () => {
  const input = document.getElementById(b.dataset.browse);
  const p = await api().browse(b.dataset.kind, input.value);
  if (p) input.value = p;
}));

/* =================================================================== app */
function showApp() {
  $("#setup").hidden = true;
  $("#app").hidden = false;
  renderAll();
  fillAssistantSelect();
}

function renderAll() {
  renderBanner();
  renderConfigs();
  renderModels();
  $("#btn-opencode").hidden = !S.opencode;
  $("#vram-hint").textContent = gpuHint();
  applyPlatformFields();
}

function gpuHint() {
  const g = S.gpu;
  if (!g) return S.vram_mib ? `GPU memory: ${(S.vram_mib / 1024).toFixed(1)} GB` : "";
  if (g.unified)
    return `${g.name} · ${Math.round(g.ram_mib / 1024)} GB unified memory, about ${(g.mem_mib / 1024).toFixed(0)} GB usable by the GPU`;
  return `${g.name} · ${(g.mem_mib / 1024).toFixed(1)} GB VRAM`;
}

function applyPlatformFields() {
  const mac = unified();
  $("#unified-note").hidden = !mac;
  $("#nkvo-row").hidden = mac;
  $("#fit-target-label").title = mac ? "Memory to leave free for macOS and your other apps, in MiB"
                                     : "VRAM to leave free per GPU, in MiB";
  if (mac) renderMacLimit();
}

/* Apple Silicon: macOS lets the GPU wire only about 2/3 of the RAM (3/4 above 36 GB).
   "sudo sysctl iogpu.wired_limit_mb=N" raises it; the app runs it with the system password prompt. */
const gb = mib => Math.round(mib / 1024);
function renderMacLimit() {
  const g = S.gpu;
  const text = g.custom_limit
    ? `The GPU may use ${gb(g.mem_mib)} of your ${gb(g.ram_mib)} GB (raised from the macOS default of about ${gb(g.default_mib)} GB${g.limit_persisted ? ", kept after restarts" : ", until the next restart"}).`
    : `By default macOS lets the GPU use only about ${gb(g.default_mib)} of your ${gb(g.ram_mib)} GB (two thirds; three quarters above 36 GB). `
      + (g.suggest_mib > g.default_mib
        ? `You can raise it so bigger models or longer contexts fit: about ${gb(g.suggest_mib)} GB leaves enough for macOS and a few apps.`
        : `With this much RAM there's little room to raise it: macOS needs the rest, so the default is the safe choice.`);
  $("#mac-limit-text").textContent = text;
  $("#mac-limit-box").hidden = !g.limit_supported;
  if (!g.limit_supported) {
    $("#mac-limit-text").textContent += " Changing it needs macOS 14 Sonoma or later.";
    return;
  }
  const input = $("#mac-limit");
  input.max = gb(g.max_mib);
  if (!input.value) input.value = gb(g.custom_limit ? g.mem_mib : g.suggest_mib);
  if (!$("#mac-limit-persist").dataset.touched) $("#mac-limit-persist").checked = g.limit_persisted;
  $("#btn-mac-limit-reset").hidden = !g.custom_limit;
  updateMacLimitCmd();
}
function updateMacLimitCmd() {
  $("#mac-limit-cmd").textContent = `sudo sysctl iogpu.wired_limit_mb=${(Number($("#mac-limit").value) || 0) * 1024}`;
}
async function applyMacLimit(mib) {
  const r = await api().set_gpu_limit(mib, $("#mac-limit-persist").checked);
  if (!r.ok) return toast(r.error, true);
  S.gpu = r.gpu; S.vram_mib = r.gpu.mem_mib;
  $("#mac-limit").value = "";
  renderAll();
  updateNglTip();
  const running = lastState && !["stopped", "crashed"].includes(lastState.state);
  toast(mib ? `The GPU may now use ${gb(r.gpu.mem_mib)} GB.${running ? " Restart the model to use it." : ""}`
            : "Back to the macOS default.");
}
// these controls change the Mac, not the configuration: keep them out of the form's change tracking
$("#mac-limit-box").addEventListener("input", e => {
  e.stopPropagation();
  if (e.target.id === "mac-limit-persist") e.target.dataset.touched = "1";
  updateMacLimitCmd();
});
$("#btn-mac-limit").addEventListener("click", () => {
  const v = Number($("#mac-limit").value);
  if (!v) return toast("Enter how many GB the GPU may use", true);
  applyMacLimit(v * 1024);
});
$("#btn-mac-limit-reset").addEventListener("click", () => applyMacLimit(0));

function renderBanner() {
  const problems = [];
  if (S.models.error) problems.push(`⚠ ${S.models.error}  (${S.models.path})`);
  else if (!S.models.server_found) problems.push(`⚠ llama-server not found at ${S.models.server_path}. Check "llama_cpp_dir" and "server_binary" in models.json.`);
  if (S.configs_error) problems.push(`⚠ ${S.configs_error}`);
  $("#banner").textContent = problems.join("\n");
  $("#banner").hidden = !problems.length;
}

/* -------------------------------------------------------- configurations */
function renderConfigs() {
  const box = $("#configs");
  box.innerHTML = "";
  for (const c of S.configs) {
    const m = modelById(c.model);
    const a = c.assistant && modelById(c.assistant);
    const sub = c.description || (m ? m.name + (a ? " + assistant" : "") : `missing model "${c.model}"`);
    const el = document.createElement("div");
    el.className = "config-chip" + (c.name === activeConfig ? " active" : "");
    el.style.setProperty("--c", `hsl(${hashHue(c.name)} 70% 55%)`);
    el.innerHTML = `<span class="c-name">${esc(c.name)}</span><span class="c-sub">${esc(sub)}</span>
                    <button class="c-edit" title="Edit">✎</button>`;
    el.addEventListener("click", () => applyConfig(c));
    el.querySelector(".c-edit").addEventListener("click", e => {
      e.stopPropagation();
      applyConfig(c);
      openConfigDialog(true);
    });
    box.appendChild(el);
  }
  const add = document.createElement("button");
  add.className = "config-chip add";
  add.textContent = "＋ New configuration";
  add.addEventListener("click", () => openConfigDialog(false, true));
  box.appendChild(add);
}

function applyConfig(c, remember = true) {
  const m = modelById(c.model);
  if (!m) return toast(`Model "${c.model}" of this configuration is not in models.json`, true);
  selectedModelId = m.id;
  activeConfig = c.name;
  configDirty = false;
  fillForm({ ...S.defaults, ...(m.defaults || {}), ...(c.settings || {}) });
  fillAssistantSelect(c.assistant || m.assistant);
  setField("use_assistant", !!c.assistant);
  afterSelectionChange(remember);
}

/* ---------------------------------------------------------------- models */
function renderModels() {
  const grid = $("#models");
  grid.innerHTML = "";
  for (const m of mainModels()) {
    const fit = fitInfo(m.size);
    const el = document.createElement("div");
    el.className = "model-card" + (m.id === selectedModelId ? " selected" : "") + (m.problems.length ? " broken" : "");
    el.dataset.id = m.id;
    el.style.setProperty("--c", `hsl(${hashHue(m.name)} 70% 55%)`);
    const badges = `<div class="badges">${m.size ? `<span class="badge">${fmtSize(m.size)}</span>` : ""}
      ${fit ? `<span class="badge ${fit.cls}">${fit.text}</span>` : ""}
      ${m.assistant ? `<span class="badge">＋ assistant</span>` : ""}
      ${m.mmproj_path ? `<span class="badge">👁 vision</span>` : ""}</div>`;
    el.innerHTML = `<div class="cover"></div>
      <button class="m-edit" title="Edit model">✎</button>
      <div class="body">
        <div class="m-name">${esc(m.name)}</div>
        ${m.description ? `<div class="m-desc">${esc(m.description)}</div>` : ""}
        <div class="m-meta" title="${esc(m.file || "")}">${esc(metaLine(m) || m.file || "")}</div>
        ${m.problems.map(p => `<div class="m-problem">⚠ ${esc(p)}</div>`).join("")}
      </div>`;
    const cover = el.querySelector(".cover");
    cover.dataset.badges = badges;
    paintCover(cover, m);
    el.addEventListener("click", () => selectModel(m.id));
    el.querySelector(".m-edit").addEventListener("click", e => { e.stopPropagation(); openModelDialog(m); });
    grid.appendChild(el);
  }
  const add = document.createElement("button");
  add.className = "model-card add";
  add.innerHTML = `<span class="plus">＋</span><span>Add model</span>`;
  add.addEventListener("click", () => openModelDialog(null));
  grid.appendChild(add);

  // assistant models, as small tags under the grid
  const assistants = assistantModels();
  let strip = $("#assistant-strip");
  if (strip) strip.remove();
  if (assistants.length) {
    strip = document.createElement("div");
    strip.id = "assistant-strip";
    strip.className = "assistant-strip";
    strip.innerHTML = `<h3>Assistant models</h3><div class="assistant-list"></div>`;
    for (const a of assistants) {
      const t = document.createElement("span");
      t.className = "assistant-tag";
      t.title = a.problems.join("\n") || a.path;
      t.innerHTML = `⚡ ${esc(a.name)} <span class="muted">${fmtSize(a.size)}</span>${a.problems.length ? ' <span class="warn">⚠</span>' : ""} ✎`;
      t.addEventListener("click", () => openModelDialog(a));
      strip.querySelector(".assistant-list").appendChild(t);
    }
    grid.after(strip);
  }
}

function selectModel(id, remember = true) {
  const m = modelById(id);
  if (!m) return;
  selectedModelId = id;
  activeConfig = null;
  configDirty = false;
  fillForm({ ...S.defaults, ...(m.defaults || {}) });
  fillAssistantSelect(m.assistant);
  setField("use_assistant", !!m.assistant);
  afterSelectionChange(remember);
}

function afterSelectionChange(remember) {
  $$(".model-card").forEach(c => c.classList.toggle("selected", c.dataset.id === selectedModelId));
  renderConfigs();
  updatePanelHeader();
  updateAssistantGroup();
  updateVisionGroup();
  updateCtxWarning();
  updatePreview();
  if (remember) api().remember({ model: selectedModelId, config: activeConfig });
}

function updatePanelHeader() {
  const m = modelById(selectedModelId);
  $("#sel-name").textContent = m ? m.name : (mainModels().length ? "Pick a model" : "Add your first model");
  $("#sel-meta").textContent = m ? metaLine(m, false) : "";
  $("#sel-config").textContent = activeConfig ? activeConfig + (configDirty ? " · modified" : "") : "Custom settings";
  const cover = $("#sel-cover");
  if (m) { cover.dataset.badges = ""; paintCover(cover, m); cover.querySelector(".initials")?.removeAttribute("class"); }
  else { cover.style.backgroundImage = ""; cover.textContent = "🦙"; }
}

/* ------------------------------------------------------------------ form */
const form = $("#settings");

function setField(name, value) {
  const el = form.elements[name];
  if (!el) return;
  if (el.type === "checkbox") el.checked = !!value;
  else {
    if (el.tagName === "SELECT" && value != null && ![...el.options].some(o => o.value === String(value))) {
      const o = document.createElement("option");
      o.value = o.textContent = String(value);
      el.appendChild(o);
    }
    el.value = value ?? "";
  }
}

function fillForm(settings) {
  for (const k of SETTING_FIELDS) setField(k, settings[k]);
}

function readSettings() {
  const s = {};
  for (const k of NUMBER_FIELDS) { const v = form.elements[k].value; if (v !== "") s[k] = Number(v); }
  for (const k of BOOL_FIELDS) s[k] = form.elements[k].checked;
  for (const k of TEXT_FIELDS) s[k] = form.elements[k].value.trim();
  return s;
}

function fillAssistantSelect(preferred) {
  const sel = form.elements.assistant_id;
  const current = preferred ?? sel.value;
  sel.innerHTML = assistantModels().map(a => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
  if (current && assistantModels().some(a => a.id === current)) sel.value = current;
  updateAssistantGroup();
}

function updateFitFields() {
  const on = form.elements.fit.value === "on";
  form.elements.fit_target.disabled = !on;
  form.elements.fit_ctx.disabled = !on || Number(form.elements.ctx.value) !== 0;
}

function updateNglTip() {
  const m = modelById(selectedModelId);
  const a = form.elements.use_assistant.checked ? modelById(form.elements.assistant_id.value) : null;
  const ngl = form.elements.ngl.value.trim().toLowerCase();
  // Weights are not all: the projector, compute buffers and CUDA graphs need room too,
  // and so does the KV cache unless it stays in RAM. Leave Auto alone when it's close.
  const vision = m && m.mmproj_size && form.elements.use_vision.checked && form.elements.mmproj_offload.checked;
  const need = m ? (m.size || 0) + (a ? a.size || 0 : 0) + (vision ? m.mmproj_size : 0) : 0;
  const reserve = 1536 + (Number(form.elements.fit_target.value) || 0);   // MiB
  const fits = S.vram_mib && need && need <= (S.vram_mib - reserve) * 2 ** 20;
  // On a Mac, Auto already puts every layer on the GPU when they fit
  $("#ngl-tip").hidden = unified() || !(m && a && fits && form.elements.no_kv_offload.checked
                                       && (ngl === "auto" || ngl === ""));
}
$("#btn-ngl-all").addEventListener("click", () => {
  setField("ngl", "all");
  form.dispatchEvent(new Event("input"));
  toast("GPU layers set to all. Save the configuration to keep it.");
});

let restartPending = false;   // a Llama Launcher update is installed and waits for a restart
let toastedUpdates = "";
async function checkUpdates() {
  const u = await api().check_updates();
  const items = [u.launcher && `Llama Launcher ${u.launcher}`, u.llama && `llama.cpp ${u.llama}`,
    u.opencode && `OpenCode ${u.opencode}`, u.whisper && `whisper.cpp ${u.whisper}`,
    u.kokoro && `Kokoro ${u.kokoro}`].filter(Boolean);
  const btn = $("#btn-tools");
  const show = items.length > 0 || restartPending;
  btn.classList.toggle("has-update", show);
  btn.title = restartPending ? "Restart Llama Launcher to finish the update"
    : items.length ? `Updates available: ${items.join(", ")}` : "Tools: update Llama Launcher, llama.cpp and OpenCode";
  const key = items.join();
  if (items.length && !restartPending && key !== toastedUpdates) {
    toastedUpdates = key;
    toast(`Update available: ${items.join(" and ")}. Open 🧰 Tools to install.`);
  }
}

const KIND_NOTE = {
  appimage: "AppImage", exe: "Windows app", macapp: "Mac app", deb: "installed package (.deb)",
  git: "git copy", source: "source copy",
};
let launcherInfo = null;
async function renderLauncher() {
  const st = $("#tool-app-status"), note = $("#tool-app-note"), up = $("#btn-app-update"), notes = $("#btn-app-notes");
  const i = launcherInfo = await api().launcher_info();
  const where = KIND_NOTE[i.kind] || i.kind;
  st.textContent = `Version ${i.current} · ${where}`;
  st.title = `Settings: ${i.config_dir}\nDownloads: ${i.data_dir}`;
  note.hidden = true;
  up.hidden = false;
  notes.hidden = !(i.ok && i.latest);
  up.disabled = false;
  up.className = "btn primary";
  if (restartPending) {
    up.textContent = "Restart to finish";
    note.textContent = "The new version is installed. Restarting stops a running model.";
    note.hidden = false;
    return;
  }
  if (!i.ok) {
    up.hidden = true;
    note.textContent = `⚠ Couldn't check for updates: ${i.error}`;
    note.hidden = false;
    return;
  }
  if (!i.newer) {
    up.textContent = "Up to date";
    up.disabled = true;
    up.className = "btn ghost";
    return;
  }
  st.textContent += ` · ${i.latest} is available`;
  if (i.can_update) {
    up.textContent = i.kind === "git" ? `Update to ${i.latest} (git pull)` : `Update to ${i.latest}`;
    if (i.asset) { note.textContent = `Downloads ${fmtSize(i.asset.size)}, replaces this copy, then asks to restart.`; note.hidden = false; }
  } else {
    up.textContent = "Open download page";
    note.textContent = i.kind === "source"
      ? "This copy was downloaded as a ZIP; get the new version from GitHub."
      : "This copy can't replace itself (its folder isn't writable); get the new version from GitHub.";
    note.hidden = false;
  }
}

$("#btn-app-notes").addEventListener("click", () => launcherInfo && api().open_url(launcherInfo.page));

$("#btn-app-update").addEventListener("click", async () => {
  const i = launcherInfo;
  if (restartPending) return restartApp();
  if (!i) return;
  if (!i.can_update) return api().open_url(i.page);
  const r = await api().update_launcher();
  if (!r.ok) return toast(r.error, true);
  if (r.done) {   // git pull finished right away
    restartPending = true;
    renderLauncher();
    checkUpdates();
    return;
  }
  $("#dlg-tools").close();
  showView("models");
  toast(`Downloading Llama Launcher ${i.latest}…`);
});

async function restartApp() {
  const running = lastState && !["stopped", "crashed"].includes(lastState.state);
  if (running && !confirm("Restarting stops the running model. Restart now?")) return;
  const r = await api().restart_app();
  if (!r.ok) toast(r.error, true);
}

function updateCtxWarning() {
  updateFitFields();
  updateNglTip();
  const m = modelById(selectedModelId);
  const max = m && m.meta && m.meta.context_length;
  const ctx = Number(form.elements.ctx.value);
  const w = $("#ctx-warn");
  if (max && ctx > max) {
    w.textContent = `⚠ This model was trained for up to ${fmtCtx(max)} tokens; ${fmtCtx(ctx)} may give poor results.`;
    w.hidden = false;
  } else w.hidden = true;
}

function updateVisionGroup() {
  const m = modelById(selectedModelId);
  const has = !!(m && m.mmproj_path);
  $("#vision-group").hidden = !has;
  $("#vision-offload").hidden = !form.elements.use_vision.checked || unified();
}

function updateAssistantGroup() {
  const g = $("#assistant-group");
  const has = assistantModels().length > 0;
  const sw = form.elements.use_assistant;
  sw.disabled = !has;
  if (!has) sw.checked = false;
  g.classList.toggle("unavailable", !has);
  g.classList.toggle("off", !sw.checked);
  g.querySelector("small").textContent = has
    ? "Faster generation with a draft/MTP model"
    : "Add a model with type “Assistant” to enable this";
}

function currentAssistantId() {
  return form.elements.use_assistant.checked ? form.elements.assistant_id.value || null : null;
}

let previewTimer = null;
function updatePreview() {
  updateMemory();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    if (!selectedModelId) { $("#cmd-preview").textContent = "Pick a model to see the command."; return; }
    const r = await api().preview_command(selectedModelId, currentAssistantId(), readSettings());
    $("#cmd-preview").textContent = r.ok ? r.command : "⚠ " + r.error;
  }, 120);
}

/* ================================================ memory bars (RAM / VRAM) */
const MEM_COLORS = { model: "#3b6fd8", context: "#2a9d8f", compute: "#8d99ae", mmproj: "#9b5de5", assistant: "#e9883a", runtime: "#c9a227", server: "#3b6fd8" };
let memEstimate = null;       // last estimate for the form's settings
let memTimer = null;
let memSeq = 0;

function serverRunning() { return !!(lastState && !["stopped", "crashed"].includes(lastState.state)); }

function updateMemory() {
  clearTimeout(memTimer);
  memTimer = setTimeout(async () => {
    if (!selectedModelId) { memEstimate = null; renderMemory(); return; }
    // while a model runs, llama.cpp's fitting would see the memory it already uses:
    // show the measured numbers instead and estimate again once it stops
    if (serverRunning()) { renderMemory(); return; }
    const seq = ++memSeq;
    $("#mem-src").textContent = "estimating…";
    const r = await api().memory_estimate(selectedModelId, currentAssistantId(), readSettings());
    if (seq !== memSeq) return;
    memEstimate = r.ok ? r : { error: r.error };
    renderMemory();
  }, 350);
}

function gib(mib) { return mib >= 1024 ? `${(mib / 1024).toFixed(1)} GB` : `${Math.round(mib)} MB`; }

// which bar a component is on, and how to move it (form field changes)
const MOVABLE = {
  model: { gpu: () => setField("ngl", "all"), ram: () => setField("ngl", "0"),
           title: "GPU layers: all on the GPU, or none (CPU only, much slower)" },
  context: { gpu: () => setField("no_kv_offload", false), ram: () => setField("no_kv_offload", true),
             title: "Where the KV cache lives (-nkvo keeps it in RAM)" },
  mmproj: { gpu: () => setField("mmproj_offload", true), ram: () => setField("mmproj_offload", false),
            title: "Run the vision projector on the GPU or the CPU" },
  assistant: { gpu: () => setField("ngld", "all"), ram: () => setField("ngld", "0"),
               title: "Assistant model layers on the GPU or the CPU" },
};

function memTotals(m) {
  const gpu = (m && m.gpus || [])[0];
  const unif = unified();
  const ramTotal = m && m.mem ? m.mem.total / 2 ** 20 : (S.gpu && S.gpu.ram_mib) || 0;
  const ramUsed = m && m.mem ? m.mem.used / 2 ** 20 : 0;
  const vramTotal = unif ? 0 : (gpu && gpu.mem_total) || S.vram_mib || 0;
  const vramUsed = unif ? 0 : (gpu && gpu.mem_used) || 0;
  return { unif, ramTotal, ramUsed, vramTotal, vramUsed, hasVram: !unif && vramTotal > 0 };
}

// "6.2 GB VRAM + 540 MB RAM (approx.)" -> pieces that only wrap between each other
const sizeParts = t => esc(t).split(/ (?=\+ |\(approx)/).map(p => `<span>${p}</span>`).join(" ");

function renderMemory() {
  const panel = $("#mem-panel");
  if (!panel) return;
  const m = lastMetrics;
  if (!selectedModelId || !m || !m.mem) { panel.hidden = true; return; }
  panel.hidden = false;
  const t = memTotals(m);
  const running = serverRunning();
  const proc = m.process || null;
  const bars = { vram: [], ram: [] };
  let legend = [];
  let src = "";

  if (running && proc) {
    // measured: what llama-server uses now, and everything else
    const vr = proc.vram_mib || 0, rr = proc.rss / 2 ** 20;
    const name = (lastState.model || "llama-server") + " (measured)";
    if (t.hasVram && vr) bars.vram.push({ id: "server", mib: vr, label: name });
    bars.ram.push({ id: "server", mib: rr, label: name });
    legend.push({ id: "server", label: name, size: [t.hasVram && vr ? `${gib(vr)} VRAM` : "", `${gib(rr)} RAM`].filter(Boolean).join(" + ") });
    src = "live";
    var otherV = Math.max(0, t.vramUsed - vr), otherR = Math.max(0, t.ramUsed - rr);
  } else {
    if (!memEstimate) { $("#mem-src").textContent = "estimating…"; }
    if (memEstimate && memEstimate.error) {
      $("#mem-bars").innerHTML = ""; $("#mem-legend").innerHTML = "";
      $("#mem-src").textContent = "";
      $("#mem-warn").textContent = "⚠ " + memEstimate.error; $("#mem-warn").hidden = false;
      return;
    }
    const segs = memEstimate ? memEstimate.segments : [];
    const byId = {};
    for (const sg of segs) {
      const where = t.hasVram ? sg.where : "ram";
      bars[where].push({ id: sg.id, mib: sg.mib, label: sg.label });
      const e = byId[sg.id] || (byId[sg.id] = { id: sg.id, label: sg.label, parts: {}, approx: sg.how !== "llama.cpp" });
      e.parts[where] = (e.parts[where] || 0) + sg.mib;
    }
    legend = Object.values(byId).map(e => ({
      ...e, size: Object.entries(e.parts).map(([w, v]) => `${gib(v)}${t.hasVram ? " " + (w === "vram" ? "VRAM" : "RAM") : ""}`).join(" + ")
        + (e.approx ? " (approx.)" : ""),
    }));
    src = memEstimate ? (memEstimate.source === "llama.cpp" ? "estimate from llama.cpp" : "rough estimate") : "";
    var otherV = t.vramUsed, otherR = t.ramUsed;
  }

  const row = (key, label, total, other, items, marker) => {
    const sum = other + items.reduce((a, b) => a + b.mib, 0);
    const over = total > 0 && sum > total;
    const scale = Math.max(total, sum) || 1;
    const segsHtml = [`<span class="other" style="width:${100 * other / scale}%" title="Other apps and the system: ${gib(other)}"></span>`]
      .concat(items.map(it => `<span style="width:${100 * it.mib / scale}%;background:${MEM_COLORS[it.id] || "#888"}" title="${esc(it.label)}: ${gib(it.mib)}"></span>`))
      .join("");
    const mark = marker ? `<i style="left:${100 * marker.at / scale}%" title="${esc(marker.title)}"></i>` : "";
    return { over, sum, html: `<div class="mbar-wrap"><div class="bar-label"><span>${label}</span>
      <span>${gib(sum)} of ${gib(total)}${over ? " · doesn't fit" : ""}</span></div>
      <div class="mbar${over ? " over" : ""}" role="img" aria-label="${label}: ${gib(sum)} of ${gib(total)}">${segsHtml}${mark}</div></div>` };
  };

  const out = [];
  let warn = "";
  if (t.hasVram) {
    const v = row("vram", "VRAM", t.vramTotal, otherV, bars.vram);
    out.push(v.html);
    if (v.over && !running) {
      warn += `VRAM is ${gib(v.sum - t.vramTotal)} short. ` + (memEstimate && memEstimate.fit
        ? "Auto-fit will move layers to RAM (slower). " : "The start may fail. ")
        + "Try: KV cache in RAM, a smaller context, or the vision projector on the CPU.";
    }
  }
  const budget = t.unif && S.gpu ? { at: S.gpu.mem_mib, title: `GPU limit: ${gib(S.gpu.mem_mib)}` } : null;
  const r = row("ram", t.unif ? "Memory (shared by CPU and GPU)" : "RAM", t.ramTotal, otherR, bars.ram, budget);
  out.push(r.html);
  if (r.over && !running) warn += (warn ? " " : "") + `RAM is ${gib(r.sum - t.ramTotal)} short: the system will swap or the start may fail.`;

  $("#mem-bars").innerHTML = out.join("");
  const canMove = t.hasVram && !running;
  $("#mem-legend").innerHTML = [{ id: "other", label: "Other apps and the system", size: [t.hasVram ? `${gib(otherV)} VRAM` : "", `${gib(otherR)} RAM`].filter(Boolean).join(" + ") }]
    .concat(legend).map(e => {
      const mv = canMove && MOVABLE[e.id];
      let place = "";
      if (mv) {
        // "mostly on the GPU" counts as GPU: the token embeddings always stay in RAM
        const v = (e.parts && e.parts.vram) || 0, r = (e.parts && e.parts.ram) || 0;
        const onG = v > 0 && v >= 0.8 * (v + r), onR = v === 0 && r > 0;
        place = `<span class="place" title="${esc(mv.title)}"><button type="button" data-mv="${e.id}" data-to="gpu" class="${onG ? "on" : ""}">GPU</button><button type="button" data-mv="${e.id}" data-to="ram" class="${onR ? "on" : ""}">RAM</button></span>`;
      }
      return `<li><span class="dot ${e.id === "other" ? "other" : ""}" style="${e.id === "other" ? "" : `background:${MEM_COLORS[e.id] || "#888"}`}"></span>
        <span class="name" title="${esc(e.label)}">${esc(e.label)}</span><span class="size">${sizeParts(e.size)}</span>${place}</li>`;
    }).join("");
  $("#mem-src").textContent = running ? "measured now · stop to estimate new settings" : src;
  const note = !running && memEstimate && memEstimate.note ? memEstimate.note : "";
  $("#mem-warn").textContent = warn || note;
  $("#mem-warn").hidden = !(warn || note);
}

$("#mem-legend").addEventListener("click", e => {
  const b = e.target.closest("button[data-mv]");
  if (!b) return;
  MOVABLE[b.dataset.mv][b.dataset.to]();
  form.dispatchEvent(new Event("input"));
});

form.addEventListener("input", () => {
  updateAssistantGroup();
  updateVisionGroup();
  updateCtxWarning();
  if (activeConfig && !configDirty) { configDirty = true; updatePanelHeader(); }
  updatePreview();
});
form.addEventListener("change", () => form.dispatchEvent(new Event("input")));

/* ======================================================= config dialog */
function openConfigDialog(editing, fresh = false) {
  if (!selectedModelId) return toast("Pick a model first", true);
  const dlg = $("#dlg-config");
  const f = $("#form-config");
  const cfg = editing ? S.configs.find(c => c.name === activeConfig) : (fresh ? null : S.configs.find(c => c.name === activeConfig));
  editingConfig = cfg || null;
  f.name.value = cfg ? cfg.name : "";
  f.description.value = cfg ? (cfg.description || "") : "";
  $("#dlg-config-title").textContent = cfg ? "Edit configuration" : "New configuration";
  $("#btn-config-delete").hidden = !cfg;
  const m = modelById(selectedModelId);
  const a = modelById(currentAssistantId());
  const s = readSettings();
  $("#dlg-config-summary").textContent =
    `Saves the current settings: ${m.name}${a ? " + " + a.name : ""}, ${s.ctx ? Math.round(s.ctx / 1024) + "K" : "auto"} context, port ${s.port}.`;
  $("#dlg-config-error").hidden = true;
  dlg.showModal();
  f.name.focus();
}

$("#btn-save-config").addEventListener("click", () => openConfigDialog(false));

$("#form-config").addEventListener("submit", async e => {
  e.preventDefault();
  const f = e.target;
  const cfg = {
    name: f.name.value.trim(),
    description: f.description.value.trim(),
    model: selectedModelId,
    assistant: currentAssistantId(),
    settings: diffFromModelDefaults(readSettings()),
  };
  const r = await api().save_config(cfg, editingConfig ? editingConfig.name : null);
  if (!r.ok) { $("#dlg-config-error").textContent = r.error; $("#dlg-config-error").hidden = false; return; }
  $("#dlg-config").close();
  activeConfig = cfg.name;
  configDirty = false;
  await refresh();
  api().remember({ model: selectedModelId, config: activeConfig });
  toast(`Saved “${cfg.name}”`);
});

$("#btn-config-delete").addEventListener("click", async () => {
  if (!editingConfig || !confirm(`Delete configuration “${editingConfig.name}”?`)) return;
  const r = await api().delete_config(editingConfig.name);
  if (!r.ok) return toast(r.error, true);
  $("#dlg-config").close();
  activeConfig = null;
  await refresh();
  toast("Configuration deleted");
});

/** Settings that differ from the generic defaults (keeps the JSON short and readable). */
function diffFromModelDefaults(s) {
  const out = {};
  for (const [k, v] of Object.entries(s)) {
    if (k === "use_assistant") continue;
    if (String(S.defaults[k]) !== String(v)) out[k] = v;
  }
  return out;
}

/* ======================================================== model dialog */
function openModelDialog(m) {
  editingModel = m;
  const f = $("#form-model");
  f.reset();
  $("#dlg-model-title").textContent = m ? "Edit model" : "Add model";
  $("#btn-model-delete").hidden = !m;
  f.path.value = m ? m.path : "";
  f.name.value = m ? m.name : "";
  f.role.value = m ? m.role : "model";
  f.description.value = m ? m.description : "";
  f.image.value = m ? m.image_path : "";
  f.mmproj.value = m ? (m.mmproj_path || "") : "";
  f.spec_type.value = m ? (m.spec_type || "") : "";
  f.assistant.innerHTML = `<option value="">None</option>` +
    assistantModels().filter(a => !m || a.id !== m.id).map(a => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
  f.assistant.value = m && m.assistant ? m.assistant : "";
  $("#model-defaults-label").querySelector("input").checked = false;
  $("#model-defaults-label").lastChild.textContent = selectedModelId
    ? " Save the current run settings as this model's defaults" : " Save the current run settings as defaults";
  updateModelDialog();
  showGgufInfo(m ? m.path : "", false);
  $("#dlg-model-error").hidden = true;
  $("#dlg-model").showModal();
}

function updateModelDialog() {
  const f = $("#form-model");
  const isAssistant = f.role.value === "assistant";
  f.assistant.closest("label").hidden = isAssistant;
  f.spec_type.closest("label").hidden = !isAssistant;
  $("#model-mmproj-label").hidden = isAssistant;
  $("#model-defaults-label").hidden = isAssistant;
}
$("#form-model").role.addEventListener("change", updateModelDialog);
$("#form-model").path.addEventListener("change", async e => {
  const f = $("#form-model"), p = e.target.value.trim();
  await showGgufInfo(p, true);
  if (p && !f.mmproj.value) {
    const mm = await api().find_mmproj(p);
    if (mm && mm !== p) f.mmproj.value = mm;
  }
});

$("#btn-pick-gguf").addEventListener("click", async () => {
  const f = $("#form-model");
  const p = await api().browse("gguf", f.path.value || S.models.models_dir);
  if (!p) return;
  f.path.value = p;
  await showGgufInfo(p, true);
  if (!f.mmproj.value) {
    const mm = await api().find_mmproj(p);
    if (mm && mm !== p) f.mmproj.value = mm;
  }
});

async function showGgufInfo(path, fill) {
  const f = $("#form-model");
  const box = $("#dlg-model-info");
  if (!path) { box.hidden = true; return; }
  const r = await api().gguf_info(path);
  if (!r.ok) { box.hidden = false; box.className = "gguf-info bad"; box.textContent = "⚠ " + r.error; return; }
  const x = r.meta;
  box.className = "gguf-info";
  box.hidden = false;
  box.innerHTML = [
    ["Architecture", x.arch], ["Parameters", x.params_label || x.size_label], ["Quantization", x.quant],
    ["Max context", x.context_length ? fmtNum(x.context_length) + " tokens" : null], ["Layers", x.layers],
    ["Experts", x.experts ? `${x.experts_used} of ${x.experts}` : null],
    ["Chat template", x.chat_template ? "included" : "missing (use --chat-template)"],
    ["Quantized by", x.quantized_by], ["License", x.license],
  ].filter(([, v]) => v != null).map(([k, v]) => `<span class="k">${esc(k)}</span><span class="v">${esc(v)}</span>`).join("");
  if (r.projector) {
    box.className = "gguf-info bad";
    box.innerHTML = "⚠ This file is a vision projector (mmproj), not a model. Put it in the “Vision projector” field of its model.";
    return;
  }
  if (fill) {
    if (!f.name.value) f.name.value = r.name;
    if (!editingModel) { f.role.value = r.role; updateModelDialog(); }
  }
}

$("#btn-pick-mmproj").addEventListener("click", async () => {
  const f = $("#form-model");
  const p = await api().browse("gguf", f.mmproj.value || f.path.value || S.models.models_dir);
  if (p) f.mmproj.value = p;
});

$("#btn-pick-image").addEventListener("click", async () => {
  const f = $("#form-model");
  const p = await api().browse("image", f.image.value || f.path.value || S.models.models_dir);
  if (p) f.image.value = p;
});

$("#form-model").addEventListener("submit", async e => {
  e.preventDefault();
  const f = e.target;
  const isAssistant = f.role.value === "assistant";
  const entry = {
    id: editingModel ? editingModel.id : "",
    name: f.name.value.trim(),
    description: f.description.value.trim(),
    path: f.path.value.trim(),
    image: f.image.value.trim(),
    mmproj: isAssistant ? "" : f.mmproj.value.trim(),
    role: f.role.value,
    assistant: isAssistant ? "" : f.assistant.value,
    spec_type: isAssistant ? f.spec_type.value : "",
    defaults: editingModel ? (editingModel.defaults || {}) : {},
  };
  if (!isAssistant && f.save_defaults.checked) entry.defaults = diffFromModelDefaults(readSettings());
  const r = await api().save_model(entry, editingModel ? editingModel.id : null);
  if (!r.ok) { $("#dlg-model-error").textContent = r.error; $("#dlg-model-error").hidden = false; return; }
  $("#dlg-model").close();
  imageCache.clear();
  await refresh();
  if (!editingModel && !isAssistant) selectModel(r.id);
  toast(editingModel ? "Model updated" : "Model added");
});

$("#btn-model-delete").addEventListener("click", async () => {
  if (!editingModel) return;
  if (!confirm(`Remove “${editingModel.name}” from the list?\n\nThe .gguf file on disk is not deleted.`)) return;
  const r = await api().delete_model(editingModel.id);
  if (!r.ok) return toast(r.error, true);
  $("#dlg-model").close();
  if (selectedModelId === editingModel.id) selectedModelId = null;
  await refresh();
  toast("Model removed from the list");
});

$$("[data-close]").forEach(b => b.addEventListener("click", () => b.closest("dialog").close()));

/* ================================================================ server */
$("#btn-start").addEventListener("click", async () => {
  const btn = $("#btn-start");
  btn.disabled = true;
  try {
    if (lastState && lastState.state !== "stopped" && lastState.state !== "crashed") {
      const r = await api().stop();
      if (!r.ok) toast(r.error, true);
    } else {
      if (!selectedModelId) return toast("Pick a model first", true);
      $("#log").textContent = "";
      logOffset = 0;
      const r = await api().start(selectedModelId, currentAssistantId(), readSettings(), activeConfig);
      if (!r.ok) return toast(r.error, true);
      openLog(true);
    }
    await poll();
  } finally {
    btn.disabled = false;
  }
});

async function poll() {
  if (poll.busy) return;
  poll.busy = true;
  try {
    const r = await api().poll(logOffset);
    if (r.offset < logOffset) $("#log").textContent = "";  // new run
    logOffset = r.offset;
    if (r.log) appendLog(r.log);
    renderStatus(r.status);
    renderDownloads(r.downloads);
    if (currentView === "chat") renderChatHeader();
  } catch (e) { /* window closing */ }
  finally { poll.busy = false; }
}

function appendLog(text) {
  const el = $("#log");
  const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  el.textContent += text;
  if (el.textContent.length > 400000) el.textContent = el.textContent.slice(-300000);
  if (atBottom) el.scrollTop = el.scrollHeight;
}

const STATE_TEXT = {
  stopped: () => "Stopped",
  starting: () => "Starting…",
  loading: () => "Loading model…",
  ready: s => `Ready · ${s.model}${s.assistant ? " + assistant" : ""} · :${s.port}`,
  crashed: s => `Stopped with an error (code ${s.exit_code})`,
  error: () => "Server error",
  unknown: () => "Running",
};

function renderStatus(s) {
  const changed = !lastState || lastState.state !== s.state;
  lastState = s;
  if (changed) updateMemory();
  $("#status-pill").dataset.state = s.state;
  $("#status-text").textContent = (STATE_TEXT[s.state] || STATE_TEXT.unknown)(s);
  const running = !["stopped", "crashed"].includes(s.state);
  const btn = $("#btn-start");
  btn.textContent = running ? "■ Stop" : "▶ Start";
  btn.classList.toggle("primary", !running);
  btn.classList.toggle("stop", running);
  $("#btn-opencode").disabled = s.state !== "ready";
  $("#log-sub").textContent = running ? `${s.model}${s.config ? " · " + s.config : ""}` : "";
  if (changed && s.state === "ready") toast("Server is ready 🦙");
  if (changed && s.state === "crashed") { openLog(true); toast("The server stopped with an error, see the log", true); }
}

/* =================================================================== log */
function openLog(open) {
  const d = $("#log-drawer");
  d.classList.toggle("collapsed", !open);
  $("#btn-log-toggle").textContent = (open ? "▾" : "▸") + " Server log";
  if (open) { const el = $("#log"); el.scrollTop = el.scrollHeight; }
}
$("#btn-log-toggle").addEventListener("click", () => openLog($("#log-drawer").classList.contains("collapsed")));
$("#btn-log-clear").addEventListener("click", () => ($("#log").textContent = ""));
$("#btn-log-popout").addEventListener("click", async () => {
  const r = await api().pop_out_log();
  if (!r.ok) toast(r.error, true);
});

/* ============================================================== opencode */
let ocMode = "terminal";
let ocCheck = null;
function setOcMode(mode) {
  ocMode = mode;
  $$("#oc-mode button").forEach(b => {
    const avail = b.dataset.mode === "desktop" ? ocCheck.desktop : !!ocCheck.path;
    b.disabled = !avail;
    b.title = avail ? "" : "Not installed: get it from 🧰 Tools";
    b.classList.toggle("on", b.dataset.mode === mode);
  });
  $("#oc-mode-note").textContent = mode === "desktop"
    ? "Opens the OpenCode app, with no terminal. If it doesn't open the folder you pick, switch project inside the app."
    : "Opens OpenCode in a terminal window, inside the folder you pick.";
  $("#btn-oc-app").hidden = mode !== "desktop";
}
$$("#oc-mode button").forEach(b => b.addEventListener("click", () => setOcMode(b.dataset.mode)));
$("#btn-oc-app").addEventListener("click", () => launchOpencode(null));

$("#btn-opencode").addEventListener("click", async () => {
  const check = await api().opencode_check();
  ocCheck = check;
  setOcMode(check.mode);
  const warn = $("#oc-warning");
  if (check.config_matches !== true && lastState) {
    const alias = lastState.alias || "local";
    warn.innerHTML = `${check.config_matches === null ? "No OpenCode config found." : `Your OpenCode config doesn't seem to point at port ${check.port}.`}
      Add this to <code>~/.config/opencode/opencode.json</code> so OpenCode uses this server:
      <pre>${esc(JSON.stringify({
        $schema: "https://opencode.ai/config.json",
        provider: { local: { npm: "@ai-sdk/openai-compatible", name: "llama.cpp",
          options: { baseURL: `http://localhost:${check.port}/v1`, apiKey: "sk-local" },
          models: { [alias]: { name: alias } } } },
        model: `local/${alias}`,
      }, null, 2))}</pre>`;
    warn.hidden = false;
  } else warn.hidden = true;

  const list = $("#oc-recent");
  list.innerHTML = S.recent_folders.length ? "" : `<div class="empty">No recent folders yet. Choose a project folder.</div>`;
  for (const folder of S.recent_folders) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "recent-item";
    const name = folder.split(/[\\/]/).filter(Boolean).pop() || folder;
    b.innerHTML = `📂 <span><div class="r-name">${esc(name)}</div><div class="r-path">${esc(folder)}</div></span>`;
    b.addEventListener("click", () => launchOpencode(folder));
    list.appendChild(b);
  }
  $("#dlg-opencode").showModal();
});

$("#btn-oc-browse").addEventListener("click", async () => {
  const p = await api().browse("folder", S.recent_folders[0] || "");
  if (p) launchOpencode(p);
});

async function launchOpencode(folder) {
  const r = await api().launch_opencode(folder, ocMode);
  if (!r.ok) return toast(r.error, true);
  $("#dlg-opencode").close();
  if (folder) S.recent_folders = [folder, ...S.recent_folders.filter(f => f !== folder)].slice(0, 8);
  toast(ocMode === "desktop" ? "OpenCode app opening…" : "OpenCode launched");
}

/* ================================================================ topbar */
$("#btn-reload").addEventListener("click", async () => { imageCache.clear(); await refresh(); toast("Reloaded"); });
$("#btn-config-folder").addEventListener("click", () => api().open_config_folder());
$("#btn-models-folder").addEventListener("click", () => api().open_models_folder());

/* ========================================================= hugging face */
let hfRepo = null;

function fmtCount(n) {
  if (n == null) return "";
  return n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "K" : String(n);
}

function hfShow(view) {
  $("#hf-search-view").hidden = view !== "search";
  $("#hf-files-view").hidden = view !== "files";
  $("#hf-back").hidden = view !== "files";
  if (view === "search") $("#hf-title").textContent = "Download from Hugging Face";
}

$("#btn-hf").addEventListener("click", () => {
  hfShow("search");
  $("#dlg-hf").showModal();
  $("#hf-query").focus();
  if (!$("#hf-results").children.length) hfSearch("gguf");
});
$("#hf-back").addEventListener("click", () => hfShow("search"));
$("#hf-go").addEventListener("click", () => hfSearch($("#hf-query").value));
$("#hf-query").addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); hfSearch(e.target.value); } });

async function hfSearch(q) {
  q = (q || "").trim();
  if (!q) return;
  const box = $("#hf-results");
  box.innerHTML = `<div class="hf-loading">Searching…</div>`;
  // a full repo id goes straight to its files
  if (/^[\w.-]+\/[\w.-]+$/.test(q) && q !== "gguf") {
    const r = await api().hf_files(q);
    if (r.ok) return hfOpenRepo(q, r);
  }
  const r = await api().hf_search(q === "gguf" ? "" : q);
  if (!r.ok) { box.innerHTML = `<div class="hf-loading">⚠ ${esc(r.error)}</div>`; return; }
  if (!r.results.length) { box.innerHTML = `<div class="hf-loading">No GGUF models found.</div>`; return; }
  box.innerHTML = "";
  for (const m of r.results) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "hf-item";
    const [owner, name] = m.id.split("/");
    b.innerHTML = `<span><div class="t">${esc(name)}</div><div class="s">${esc(owner)}${m.pipeline ? " · " + esc(m.pipeline) : ""}</div></span>
      <span class="r"><span class="chip">⬇ ${fmtCount(m.downloads)}</span><span class="chip">♥ ${fmtCount(m.likes)}</span></span>`;
    b.addEventListener("click", () => hfOpenRepo(m.id));
    box.appendChild(b);
  }
}

async function hfOpenRepo(repo, preloaded) {
  hfRepo = repo;
  hfShow("files");
  $("#hf-title").textContent = repo;
  const box = $("#hf-files");
  box.innerHTML = `<div class="hf-loading">Loading files…</div>`;
  const r = preloaded || await api().hf_files(repo);
  if (!r.ok) { box.innerHTML = `<div class="hf-loading">⚠ ${esc(r.error)}</div>`; return; }

  const proj = $("#hf-proj");
  proj.innerHTML = `<option value="">None</option>` + r.projectors.map(p =>
    `<option value="${esc(p.path)}">${esc(p.name)} · ${fmtSize(p.size)}</option>`).join("");
  if (r.projectors.length) proj.value = r.projectors[0].path;
  $("#hf-proj-label").hidden = !r.projectors.length;

  const assistants = r.models.filter(g => g.assistant);
  const mains = r.models.filter(g => !g.assistant);
  const asst = $("#hf-asst");
  asst.innerHTML = `<option value="">None</option>` + assistants.map(g =>
    `<option value="${esc(g.key)}">${esc(g.name)} · ${fmtSize(g.size)}</option>`).join("");
  const q8 = assistants.find(g => g.quant === "Q8_0");
  asst.value = q8 ? q8.key : "";
  $("#hf-asst-label").hidden = !assistants.length;
  $("#hf-extras").hidden = !r.projectors.length && !assistants.length;

  box.innerHTML = "";
  const section = (title, groups, isAssistant) => {
    if (!groups.length) return;
    const h = document.createElement("div");
    h.className = "hf-section";
    h.textContent = title;
    box.appendChild(h);
    for (const g of groups) {
      const fit = isAssistant ? null : fitInfo(g.size);
      const row = document.createElement("div");
      row.className = "hf-item hf-file";
      row.innerHTML = `<span class="q">${esc(g.quant || "?")}</span>
        <span><div class="t" title="${esc(g.key)}">${esc(g.name)}</div>
          <div class="s">${fmtSize(g.size)}${g.parts > 1 ? ` · ${g.parts} parts` : ""}</div></span>
        <span class="r">${fit ? `<span class="chip ${fit.cls}">${fit.text}</span>` : ""}
          <button type="button" class="btn small primary">Download</button></span>`;
      row.querySelector("button").addEventListener("click", () => hfDownload(g, isAssistant));
      box.appendChild(row);
    }
  };
  section("Models", mains, false);
  section("Assistant / draft models", assistants, true);
  if (!r.models.length) box.innerHTML = `<div class="hf-loading">This repository has no GGUF files.</div>`;
  hfOpenRepo.data = r;
}

async function hfDownload(g, isAssistant) {
  const data = hfOpenRepo.data;
  const projector = isAssistant ? null : ($("#hf-proj").value || null);
  const asstKey = isAssistant ? "" : $("#hf-asst").value;
  const asstGroup = asstKey ? data.models.find(x => x.key === asstKey) : null;
  const r = await api().hf_download(hfRepo, g.files, projector, asstGroup ? asstGroup.files : [], isAssistant);
  if (!r.ok) return toast(r.error, true);
  $("#dlg-hf").close();
  showView("models");
  toast(`Downloading ${g.name}`);
}

const seenDone = new Set();
function renderDownloads(list) {
  const box = $("#downloads");
  if (!box) return;
  if (!list || !list.length) { box.innerHTML = ""; return; }
  box.innerHTML = "";
  for (const d of list) {
    const pct = d.total ? Math.min(100, 100 * d.done / d.total) : 0;
    const eta = d.speed > 0 ? fmtDuration((d.total - d.done) / d.speed) : "";
    const name = (d.extra && (d.extra.label || d.extra.model_file)) || d.repo;
    const el = document.createElement("div");
    el.className = "dl" + (d.state === "error" ? " error" : "");
    const status = {
      downloading: `${fmtBytes(d.done)} of ${fmtBytes(d.total)} · ${pct.toFixed(0)}%${d.speed ? ` · ${fmtRate(d.speed)}` : ""}${eta ? ` · ${eta} left` : ""}`,
      installing: "Unpacking and setting up…",
      done: d.error ? `⚠ ${d.error}` : ({ llama: "✓ Installed, Llama Launcher now uses it", opencode: "✓ OpenCode installed", launcher: "✓ Installed, restart to use it", voice: "✓ Installed" }[d.extra.kind] || "✓ Done, added to your models"),
      cancelled: `Cancelled at ${pct.toFixed(0)}% (download again to resume)`,
      error: `⚠ ${d.error || "failed"}`,
    }[d.state] || d.state;
    el.innerHTML = `<span><div class="t">⬇ ${esc(name)}</div><div class="s">${esc(status)}</div></span>
      <button class="btn small ghost" ${d.state === "installing" ? "disabled" : ""}>${["downloading", "installing"].includes(d.state) ? "Cancel" : "Dismiss"}</button>
      <div class="bar"><span style="width:${d.state === "done" ? 100 : pct}%"></span></div>`;
    el.querySelector("button").addEventListener("click", async () => {
      if (d.state === "downloading") await api().hf_cancel(d.id);
      else await api().hf_dismiss(d.id);
      poll();
    });
    box.appendChild(el);
    if (d.state === "done" && !seenDone.has(d.id)) {
      seenDone.add(d.id);
      if (d.extra.kind === "launcher" && !d.error) {
        restartPending = true;
        if (confirm(`Llama Launcher ${d.extra.version} is installed. Restart now?`)) restartApp();
      }
      if (["llama", "opencode", "launcher", "voice"].includes(d.extra.kind)) checkUpdates();
      if (d.extra.kind === "voice" && $("#dlg-tools").open) renderVoice();
      refresh().then(() => { if (d.result && d.result.id && !d.extra.is_assistant && (d.extra.kind || "hf") === "hf") selectModel(d.result.id); });
      toast(`${name} is ready`);
    }
  }
}

/* ================================================================== chat */
const chatHistory = [];       // {role, content, images, reasoning, stats}
let chatStream = null;        // {id, el, msg, cOff, rOff}
let chatAttachments = [];     // data: URLs

/** Small, safe Markdown renderer: everything is escaped first; links stay as text. */
function md(text) {
  const blocks = [];
  text = text.replace(/```([\w+-]*)\n?([\s\S]*?)(```|$)/g, (_, lang, code) => {
    blocks.push(`<pre><button class="copy" type="button">Copy</button><code>${esc(code.replace(/\n$/, ""))}</code></pre>`);
    return `\u0000${blocks.length - 1}\u0000`;
  });
  const inline = t => esc(t)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>")
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '$1 <span class="muted">($2)</span>');
  const out = [];
  let list = null, para = [];
  const flushPara = () => { if (para.length) { out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; } };
  const flushList = () => { if (list) { out.push(`<${list.tag}>${list.items.map(i => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`); list = null; } };
  for (const line of text.split("\n")) {
    const blk = line.match(/^\u0000(\d+)\u0000$/);
    const h = line.match(/^(#{1,4})\s+(.*)/);
    const ul = line.match(/^\s*[-*+]\s+(.*)/);
    const ol = line.match(/^\s*\d+[.)]\s+(.*)/);
    const bq = line.match(/^>\s?(.*)/);
    if (blk) { flushPara(); flushList(); out.push(blocks[+blk[1]]); }
    else if (h) { flushPara(); flushList(); out.push(`<h${h[1].length + 1}>${inline(h[2])}</h${h[1].length + 1}>`); }
    else if (ul || ol) {
      flushPara();
      const tag = ul ? "ul" : "ol";
      if (!list || list.tag !== tag) { flushList(); list = { tag, items: [] }; }
      list.items.push((ul || ol)[1]);
    }
    else if (bq) { flushPara(); flushList(); out.push(`<blockquote>${inline(bq[1])}</blockquote>`); }
    else if (!line.trim()) { flushPara(); flushList(); }
    else { flushList(); para.push(line); }
  }
  flushPara(); flushList();
  return out.join("").replace(/\u0000(\d+)\u0000/g, (_, i) => blocks[+i]);
}

$("#chat-messages").addEventListener("click", e => {
  const b = e.target.closest(".copy");
  if (!b) return;
  navigator.clipboard.writeText(b.nextElementSibling.textContent).then(() => {
    b.textContent = "Copied"; setTimeout(() => (b.textContent = "Copy"), 1200);
  });
});

function chatStatsText(t) {
  if (!t) return "";
  const parts = [];
  if (t.predicted_per_second) parts.push(`${t.predicted_per_second.toFixed(1)} tok/s`);
  if (t.predicted_n) parts.push(`${t.predicted_n} tokens`);
  if (t.predicted_ms != null) parts.push(`${((t.predicted_ms + (t.prompt_ms || 0)) / 1000).toFixed(1)} s`);
  if (t.draft_n) parts.push(`assistant accepted ${Math.round(100 * t.draft_n_accepted / t.draft_n)}%`);
  return parts.join(" · ");
}

function renderMsg(m) {
  const el = document.createElement("div");
  el.className = `msg ${m.role}`;
  if (m.role === "user") {
    el.innerHTML = `<div class="bubble">${(m.images || []).map(u => `<img src="${u}" alt="">`).join("")}${esc(m.content)}</div>`;
  } else {
    el.innerHTML = `<details class="thinking" hidden><summary>Thinking…</summary><div class="body"></div></details>
      <div class="bubble md"></div><div class="stats"></div>`;
    fillAssistant(el, m, false);
  }
  return el;
}

function fillAssistant(el, m, streaming) {
  const th = el.querySelector(".thinking");
  if (m.reasoning) {
    th.hidden = false;
    th.querySelector(".body").textContent = m.reasoning;
    th.querySelector("summary").textContent = streaming && !m.content ? "Thinking…" : `Thought for ${m.reasoning.split(/\s+/).length} words`;
    if (streaming && !m.content) th.open = true;
    else if (streaming && th.dataset.auto !== "closed") { th.open = false; th.dataset.auto = "closed"; }
  }
  const bubble = el.querySelector(".bubble");
  bubble.innerHTML = m.content ? md(m.content) : (streaming ? "" : "<span class='muted'>(no answer)</span>");
  bubble.classList.toggle("cursor", streaming);
  bubble.hidden = !m.content && streaming && !!m.reasoning;
  el.querySelector(".stats").innerHTML = m.error ? `<span class="error">⚠ ${esc(m.error)}</span>` : esc(m.stats || "");
}

function chatScroll(force) {
  const box = $("#chat-messages");
  if (force || box.scrollHeight - box.scrollTop - box.clientHeight < 120) box.scrollTop = box.scrollHeight;
}

function renderChatHeader() {
  const running = lastState && lastState.state === "ready";
  $("#chat-model").textContent = running ? `${lastState.model}${lastState.assistant ? " + assistant" : ""}`
    : (lastState && ["loading", "starting"].includes(lastState.state) ? "Loading model…" : "No model running");
  $("#chat-attach").hidden = !(running && lastState.vision);
  if (!chatStream) $("#chat-send").disabled = !running;
}

async function chatSend() {
  if (chatStream) {           // Stop
    await api().chat_stop(chatStream.id);
    return;
  }
  const input = $("#chat-input");
  const text = input.value.trim();
  if (!text && !chatAttachments.length) return;
  const user = { role: "user", content: text, images: chatAttachments };
  chatHistory.push(user);
  chatAttachments = [];
  renderAttachments();
  input.value = "";
  autosize();
  $("#chat-empty").hidden = true;
  $("#chat-messages").appendChild(renderMsg(user));

  const messages = [];
  const sys = $("#chat-system-text").value.trim();
  if (sys) messages.push({ role: "system", content: sys });
  for (const m of chatHistory) {
    if (m.role === "user" && m.images && m.images.length) {
      messages.push({ role: "user", content: [
        ...m.images.map(u => ({ type: "image_url", image_url: { url: u } })),
        ...(m.content ? [{ type: "text", text: m.content }] : []) ] });
    } else if (m.role === "user" || m.content) {
      messages.push({ role: m.role, content: m.content });
    }
  }
  const r = await api().chat_send(messages, {});
  const msg = { role: "assistant", content: "", reasoning: "" };
  const el = renderMsg(msg);
  $("#chat-messages").appendChild(el);
  chatScroll(true);
  if (!r.ok) { msg.error = r.error; fillAssistant(el, msg, false); return; }
  chatHistory.push(msg);
  chatStream = { id: r.id, el, msg, cOff: 0, rOff: 0 };
  $("#chat-send").textContent = "Stop";
  $("#chat-send").classList.add("stop");
  chatTick();
}

async function chatTick() {
  const st = chatStream;
  if (!st) return;
  const p = await api().chat_poll(st.id, st.cOff, st.rOff);
  if (!p) { chatStream = null; return; }
  st.msg.content += p.content; st.msg.reasoning += p.reasoning;
  st.cOff = p.content_len; st.rOff = p.reasoning_len;
  if (p.done) {
    st.msg.stats = chatStatsText(p.timings) + (p.stopped ? " · stopped" : "") +
      (p.finish_reason === "length" ? " · cut off (length limit)" : "");
    st.msg.error = p.error;
    fillAssistant(st.el, st.msg, false);
    chatStream = null;
    $("#chat-send").textContent = "Send";
    $("#chat-send").classList.remove("stop");
    renderChatHeader();
    chatScroll();
    return;
  }
  if (p.content || p.reasoning) { fillAssistant(st.el, st.msg, true); chatScroll(); }
  setTimeout(chatTick, 120);
}

function autosize() {
  const t = $("#chat-input");
  t.style.height = "auto";
  t.style.height = Math.min(180, t.scrollHeight + 2) + "px";
}

function renderAttachments() {
  const box = $("#chat-attachments");
  box.innerHTML = "";
  chatAttachments.forEach((u, i) => {
    const a = document.createElement("div");
    a.className = "att";
    a.style.backgroundImage = `url("${u}")`;
    a.innerHTML = `<button type="button" title="Remove">✕</button>`;
    a.querySelector("button").addEventListener("click", () => { chatAttachments.splice(i, 1); renderAttachments(); });
    box.appendChild(a);
  });
}

$("#chat-send").addEventListener("click", chatSend);
$("#chat-input").addEventListener("input", autosize);
$("#chat-input").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!chatStream) chatSend(); }
});
$("#chat-attach").addEventListener("click", async () => {
  const p = await api().browse("image", "");
  if (!p) return;
  const url = await api().get_image(p);
  if (!url) return toast("Couldn't read that image (max 8 MB)", true);
  chatAttachments.push(url);
  renderAttachments();
});
$("#chat-clear").addEventListener("click", async () => {
  if (chatStream) await api().chat_stop(chatStream.id);
  chatHistory.length = 0;
  $("#chat-messages").innerHTML = "";
  const empty = document.createElement("div");
  empty.className = "chat-empty"; empty.id = "chat-empty";
  empty.innerHTML = `<div class="chat-empty-logo">🦙</div><div>Start a model, then say hi.</div>`;
  $("#chat-messages").appendChild(empty);
});
$("#chat-system-btn").addEventListener("click", () => { $("#chat-system").hidden = !$("#chat-system").hidden; });

/* ================================================================= tools */
let llamaOpts = null;
let selectedBuild = null;

$("#btn-tools").addEventListener("click", openTools);

async function openTools() {
  $("#dlg-tools").showModal();
  $("#tool-llama-status").textContent = "Checking…";
  $("#tool-oc-status").textContent = "Checking…";
  $("#tool-app-status").textContent = "Checking…";
  $("#tool-folders-status").innerHTML = `llama.cpp: ${esc(S.models.llama_cpp_dir || "–")}<br>Models: ${esc(S.models.models_dir || "–")}`;
  renderLauncher();
  renderVoice();
  $("#tool-llama-builds").innerHTML = `<div class="hf-loading">Looking for the latest llama.cpp release…</div>`;
  const [t, o] = await Promise.all([api().tools_state(), api().llama_options()]);
  renderToolsState(t);
  llamaOpts = o.ok ? o : null;
  renderBuilds(o, t);
}

function renderToolsState(t) {
  const L = t.llama;
  $("#tool-llama-status").textContent = !L.found ? "Not installed yet"
    : `${L.managed && L.engine ? `Installed by Llama Launcher: ${L.engine.tag} · ${L.engine.backend}` : "Using your own build"} · version ${L.version || "?"}`;
  $("#tool-llama-status").title = L.path || "";
  const O = t.opencode;
  $("#tool-oc-status").innerHTML = `Terminal: ${O.path ? esc(`${O.version || "installed"} · ${O.path}`) : "not installed"}<br>
    Desktop app: ${O.desktop ? esc(O.desktop) : "not installed"}`;
  $("#btn-install-oc").textContent = O.path ? "Update terminal version" : "Install terminal version";
  $("#btn-install-oc-app").textContent = O.desktop ? "Reinstall desktop app" : "Install desktop app";
  $("#btn-install-oc-app").className = "btn " + (O.desktop ? "ghost" : "primary");
  $("#tool-oc-note").textContent = O.path
    ? "“Connect” adds this app's server to OpenCode's config (a backup is kept), so OpenCode uses your local model."
    : "OpenCode is a coding agent for the terminal. Install it, then use the OpenCode button once a model is running.";
}

function renderBuilds(o, t) {
  const box = $("#tool-llama-builds");
  if (!o.ok) { box.innerHTML = `<div class="hf-loading">⚠ ${esc(o.error)}</div>`; return; }
  box.innerHTML = "";
  const current = t.llama.managed && t.llama.engine ? t.llama.engine : null;
  selectedBuild = (o.options.find(x => current && x.id === current.backend && x.usable) || o.options.find(x => x.recommended) || {}).id;
  for (const b of o.options) {
    const row = document.createElement("label");
    row.className = "hf-item build" + (b.usable ? "" : " disabled") + (b.id === selectedBuild ? " selected" : "");
    row.innerHTML = `<input type="radio" name="build" value="${esc(b.id)}" ${b.id === selectedBuild ? "checked" : ""} ${b.usable ? "" : "disabled"}>
      <span><div class="t">${esc(b.label)}${b.recommended ? ' <span class="chip fit-ok">recommended</span>' : ""}</div>
        <div class="s">${esc(b.note)}</div></span>
      <span class="s">${fmtSize(b.size)}</span>`;
    row.querySelector("input").addEventListener("change", () => {
      selectedBuild = b.id;
      $$(".build").forEach(r => r.classList.toggle("selected", r.querySelector("input").checked));
      updateInstallButton(o, t);
    });
    box.appendChild(row);
  }
  updateInstallButton(o, t);
}

function updateInstallButton(o, t) {
  const btn = $("#btn-install-llama");
  const cur = t.llama.managed && t.llama.engine;
  const same = cur && cur.tag === o.tag && cur.backend === selectedBuild;
  btn.disabled = !selectedBuild || same;
  btn.textContent = same ? "Up to date" : cur ? `Install ${o.tag}` : `Install ${o.tag}`;
  $("#tool-llama-note").textContent = `Latest release: ${o.tag}` + (t.llama.found && !t.llama.managed
    ? " · installing switches the app from your own build to this one" : "");
}

$("#btn-install-llama").addEventListener("click", async () => {
  const r = await api().install_llama(selectedBuild);
  if (!r.ok) return toast(r.error, true);
  $("#dlg-tools").close();
  showView("models");
  toast("Downloading llama.cpp…");
});

$("#btn-install-oc-app").addEventListener("click", async () => {
  const r = await api().install_opencode("desktop");
  if (!r.ok) return toast(r.error, true);
  $("#dlg-tools").close();
  showView("models");
  toast("Downloading the OpenCode desktop app…");
});

$("#btn-install-oc").addEventListener("click", async () => {
  const r = await api().install_opencode("cli");
  if (!r.ok) return toast(r.error, true);
  $("#dlg-tools").close();
  showView("models");
  toast("Downloading OpenCode…");
});

$("#btn-connect-oc").addEventListener("click", async () => {
  const s = readSettings();
  const port = (lastState && lastState.port) || s.port || 8080;
  const alias = (lastState && lastState.alias) || s.alias || "local";
  if (!confirm(`Add a “llama-launcher” provider (localhost:${port}, model “${alias}”) to OpenCode's config?\nA backup of the current file is kept.`)) return;
  const r = await api().connect_opencode(port, alias);
  if (!r.ok) return toast(r.error, true);
  toast(r.message);
});

/* first-run: download llama.cpp instead of pointing at a build */
let setupBuildsFailed = false;
async function loadSetupBuilds() {
  const sel = $("#setup-build"), btn = $("#btn-setup-download"), err = $("#setup-build-error");
  sel.innerHTML = "<option>Checking your hardware…</option>";
  btn.disabled = true;
  btn.textContent = "⬇ Download for me";
  err.hidden = true;
  const o = await api().llama_options();
  setupBuildsFailed = !o.ok || !o.options.length;
  if (setupBuildsFailed) {
    // say why, and let the user try again instead of leaving a grey button
    sel.innerHTML = "<option>Couldn't get the list of builds</option>";
    err.textContent = "⚠ " + (o.ok ? "The latest llama.cpp release has no build for this computer." : o.error);
    err.hidden = false;
    btn.textContent = "↻ Try again";
    btn.disabled = false;
    return;
  }
  sel.innerHTML = o.options.map(b => `<option value="${esc(b.id)}" ${b.usable ? "" : "disabled"} ${b.recommended ? "selected" : ""}>
    ${esc(b.label)} · ${fmtSize(b.size)}${b.recommended ? " (recommended)" : ""}</option>`).join("");
  btn.disabled = false;
}

$("#btn-setup-download").addEventListener("click", async () => {
  if (setupBuildsFailed) return loadSetupBuilds();
  const r = await api().setup_with_download($("#setup-models").value, $("#setup-build").value);
  if (!r.ok) { $("#setup-error").textContent = r.error; $("#setup-error").hidden = false; return; }
  await leaveSetup();
  toast("Downloading llama.cpp… you can add models meanwhile");
});

/* =============================================================== monitor */
const HISTORY = 120;  // seconds kept in the charts
const hist = { tok: [], gpu: [], cpu: [], mem: [], diskR: [], diskW: [], netR: [], netS: [] };
let currentView = "models";
let lastMetrics = null;

function pushHist(key, v) {
  const a = hist[key];
  a.push(v == null || isNaN(v) ? null : v);
  if (a.length > HISTORY) a.shift();
}

function fmtBytes(b, digits = 1) {
  if (b == null) return "–";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return `${b.toFixed(i === 0 ? 0 : digits)} ${u[i]}`;
}
const fmtRate = b => b == null ? "–" : fmtBytes(b) + "/s";
const fmtNum = n => n == null ? "–" : Number(n).toLocaleString();
const pct = n => n == null ? "–" : `${Math.round(n)}%`;
const kv = rows => rows.filter(r => r && r[1] != null && r[1] !== "")
  .map(([k, v]) => `<span class="k">${esc(k)}</span><span class="v">${esc(v)}</span>`).join("");

/** Normalize any CSS color (var(), rgb(), hex) to #rrggbb so alpha can be appended. */
function toHex(color) {
  if (!color) return null;
  const probe = toHex.el || (toHex.el = document.body.appendChild(Object.assign(document.createElement("i"), { hidden: true })));
  probe.style.color = "";
  probe.style.color = color;
  if (!probe.style.color) return null;
  probe.hidden = false;
  const rgb = getComputedStyle(probe).color.match(/\d+(\.\d+)?/g);
  probe.hidden = true;
  if (!rgb) return null;
  return "#" + rgb.slice(0, 3).map(v => Math.round(+v).toString(16).padStart(2, "0")).join("");
}

function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

/** Draw one or two series as smooth area charts. */
function spark(id, series, { max = null, colors = null } = {}) {
  const c = document.getElementById(id);
  if (!c || !c.offsetParent) return;
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== w * dpr || c.height !== h * dpr) { c.width = w * dpr; c.height = h * dpr; }
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const all = series.flat().filter(v => v != null);
  const top = max ?? Math.max(1, ...all) * 1.15;
  const card = c.closest(".metric-card");
  const main = toHex(card ? getComputedStyle(card).getPropertyValue("--c").trim() : "") || toHex(cssVar("--accent"));
  const palette = colors || [main, "#f6d32d"];
  // baseline grid
  g.strokeStyle = cssVar("--border"); g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, h - .5); g.lineTo(w, h - .5); g.stroke();
  series.forEach((data, si) => {
    const step = w / (HISTORY - 1);
    const off = HISTORY - data.length;
    const pts = data.map((v, i) => v == null ? null : [(i + off) * step, h - 2 - (Math.min(v, top) / top) * (h - 6)]);
    const color = palette[si % palette.length];
    let seg = [];
    const flush = () => {
      if (seg.length < 2) { seg = []; return; }
      const grad = g.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, color + "55"); grad.addColorStop(1, color + "00");
      g.beginPath(); g.moveTo(seg[0][0], h);
      seg.forEach(p => g.lineTo(p[0], p[1]));
      g.lineTo(seg[seg.length - 1][0], h); g.closePath();
      g.fillStyle = grad; g.fill();
      g.beginPath(); seg.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]));
      g.strokeStyle = color; g.lineWidth = 2; g.lineJoin = "round"; g.stroke();
      seg = [];
    };
    pts.forEach(p => p ? seg.push(p) : flush());
    flush();
  });
}

function setBar(id, ratio) {
  const el = document.getElementById(id);
  if (!el) return;
  const r = Math.max(0, Math.min(1, ratio || 0));
  el.style.width = `${r * 100}%`;
  el.classList.toggle("warn", r > 0.8 && r <= 0.93);
  el.classList.toggle("bad", r > 0.93);
}

async function pollMetrics() {
  if (pollMetrics.busy) return;
  pollMetrics.busy = true;
  try {
    const m = await api().metrics();
    if (m && m.time && (!lastMetrics || m.time !== lastMetrics.time)) {
      lastMetrics = m;
      recordMetrics(m);
      renderMini(m);
      renderMemory();
      if (currentView === "monitor") renderMonitor(m);
    }
  } catch (e) { /* closing */ }
  finally { pollMetrics.busy = false; }
}

function recordMetrics(m) {
  const gpu = (m.gpus || [])[0];
  const running = lastState && !["stopped", "crashed"].includes(lastState.state);
  pushHist("tok", running ? (m.live ? m.live.gen_tps : 0) : null);
  pushHist("gpu", gpu ? gpu.util : null);
  pushHist("cpu", m.cpu ? m.cpu.percent : null);
  pushHist("mem", m.mem ? m.mem.percent : null);
  pushHist("diskR", m.disk ? m.disk.read_bps : null);
  pushHist("diskW", m.disk ? m.disk.write_bps : null);
  pushHist("netR", m.net ? m.net.recv_bps : null);
  pushHist("netS", m.net ? m.net.sent_bps : null);
}

function tokenHeadline(m) {
  const live = m.live && m.live.busy ? m.live.gen_tps : null;
  const last = m.tokens && m.tokens.last && m.tokens.last.gen_tps;
  if (live) return { value: live, tag: "generating" };
  if (last) return { value: last, tag: "last reply" };
  return { value: null, tag: "" };
}

function renderMini(m) {
  const gpu = (m.gpus || [])[0];
  const t = tokenHeadline(m);
  const items = [];
  if (t.value != null) items.push(`<div class="ms tok"><b>${t.value.toFixed(1)}</b>tok/s</div>`);
  if (m.cpu) items.push(`<div class="ms"><b>${pct(m.cpu.percent)}</b>CPU</div>`);
  if (m.mem) items.push(`<div class="ms"><b>${pct(m.mem.percent)}</b>RAM</div>`);
  if (gpu) {
    items.push(`<div class="ms"><b>${pct(gpu.util)}</b>GPU</div>`);
    if (gpu.mem_total && gpu.mem_used != null) items.push(`<div class="ms"><b>${(gpu.mem_used / 1024).toFixed(1)}/${(gpu.mem_total / 1024).toFixed(0)}G</b>${gpu.unified ? "GPU mem" : "VRAM"}</div>`);
  }
  $("#mini-stats").innerHTML = items.join("");
}

function renderMonitor(m) {
  const T = m.tokens || {};
  const last = T.last || {};
  const running = lastState && !["stopped", "crashed"].includes(lastState.state);

  // tokens
  const head = tokenHeadline(m);
  $("#tok-value").textContent = head.value != null ? head.value.toFixed(1) : "–";
  $("#tok-tag").textContent = head.tag;
  spark("spark-tok", [hist.tok]);
  $("#tok-details").innerHTML = (last.gen_tps || last.prompt_tps) ? kv([
    ["Last reply: generation", last.gen_tps != null ? `${last.gen_tps.toFixed(1)} tok/s · ${fmtNum(last.gen_tokens)} tokens` : null],
    ["Last reply: prompt reading", last.prompt_tps != null ? `${last.prompt_tps.toFixed(0)} tok/s · ${fmtNum(last.prompt_tokens)} tokens` : null],
    ["Last reply: time", last.gen_ms != null ? `${((last.gen_ms + (last.prompt_ms || 0)) / 1000).toFixed(1)} s` : null],
    ["Assistant acceptance", last.draft_rate != null ? `${(last.draft_rate * 100).toFixed(0)}% · ${last.draft_mean_len.toFixed(2)} tokens/step` : null],
  ]) : `<span class="k">${running ? "Send a message to the model to see its speed." : "Start a model to see its speed."}</span><span></span>`;

  // context
  const L = m.live;
  if (L && L.ctx_total) {
    $("#ctx-value").textContent = fmtNum(L.ctx_used);
    $("#ctx-unit").textContent = `/ ${fmtNum(L.ctx_total)} tokens`;
    setBar("ctx-bar", L.ctx_used / L.ctx_total);
    $("#ctx-details").innerHTML = kv([["Used", pct(100 * L.ctx_used / L.ctx_total)], ["Slots busy", `${L.busy} / ${L.slots}`]]);
  } else {
    $("#ctx-value").textContent = "–"; $("#ctx-unit").textContent = ""; setBar("ctx-bar", 0);
    $("#ctx-details").innerHTML = "";
  }

  // gpu
  const gpu = (m.gpus || [])[0];
  $("#m-gpu").hidden = !gpu;
  if (gpu) {
    $("#gpu-title").textContent = gpu.name || "GPU";
    $("#gpu-value").textContent = gpu.util != null ? Math.round(gpu.util) : "–";
    spark("spark-gpu", [hist.gpu], { max: 100 });
    $("#vram-label").textContent = gpu.unified ? "GPU memory (shared with RAM)" : "VRAM";
    $("#vram-text").textContent = gpu.mem_total && gpu.mem_used != null ? `${(gpu.mem_used / 1024).toFixed(2)} / ${(gpu.mem_total / 1024).toFixed(1)} GB` : "";
    setBar("vram-bar", gpu.mem_total && gpu.mem_used != null ? gpu.mem_used / gpu.mem_total : 0);
    $("#gpu-details").innerHTML = kv([
      ["GPU cores", gpu.cores || null],
      ["Unified RAM", gpu.ram_total ? `${(gpu.ram_total / 1024).toFixed(0)} GB` : null],
      ["Temperature", gpu.temp != null ? `${Math.round(gpu.temp)} °C` : null],
      ["Power", gpu.power != null ? `${gpu.power.toFixed(0)} W${gpu.power_limit ? " / " + gpu.power_limit.toFixed(0) + " W" : ""}` : null],
      ["Clock", gpu.clock != null ? `${Math.round(gpu.clock)} MHz` : null],
      ["Fan", gpu.fan != null ? `${Math.round(gpu.fan)}%` : null],
    ]);
  }

  // cpu
  if (m.cpu) {
    $("#cpu-value").textContent = Math.round(m.cpu.percent);
    spark("spark-cpu", [hist.cpu], { max: 100 });
    $("#cpu-cores").innerHTML = m.cpu.per_core.map(v => `<span style="height:${Math.max(4, v)}%" title="${Math.round(v)}%"></span>`).join("");
    $("#cpu-details").innerHTML = kv([
      ["Threads", m.cpu.cores],
      ["Frequency", m.cpu.freq_mhz ? `${(m.cpu.freq_mhz / 1000).toFixed(2)} GHz` : null],
      ["Temperature", m.cpu.temp != null ? `${Math.round(m.cpu.temp)} °C` : null],
      ["Load (1/5/15 min)", m.cpu.load ? m.cpu.load.map(v => v.toFixed(2)).join(" / ") : null],
    ]);
  }

  // memory
  if (m.mem) {
    $("#mem-value").textContent = (m.mem.used / 1024 ** 3).toFixed(1);
    $("#mem-unit").textContent = `/ ${(m.mem.total / 1024 ** 3).toFixed(1)} GB`;
    spark("spark-mem", [hist.mem], { max: 100 });
    setBar("mem-bar", m.mem.percent / 100);
    $("#mem-details").innerHTML = kv([
      ["Used", pct(m.mem.percent)],
      ["Swap", m.mem.swap_total ? `${fmtBytes(m.mem.swap_used)} / ${fmtBytes(m.mem.swap_total, 0)}` : "none"],
    ]);
  }

  // llama-server process
  const P = m.process;
  $("#proc-value").textContent = P ? P.cpu.toFixed(0) : "–";
  $("#proc-details").innerHTML = P ? kv([
    ["RAM", fmtBytes(P.rss)],
    ["Threads", P.threads],
    ["Model", lastState && lastState.model],
    ["Address", lastState && lastState.port ? `${lastState.host}:${lastState.port}` : null],
  ]) : `<span class="k">Not running</span><span></span>`;

  // disk
  if (m.disk) {
    const total = (m.disk.read_bps || 0) + (m.disk.write_bps || 0);
    const [v, u] = fmtRate(total).split(" ");
    $("#disk-value").textContent = v; $("#disk-unit").textContent = u || "";
    spark("spark-disk", [hist.diskR, hist.diskW]);
    $("#disk-details").innerHTML = kv([
      ["Read", fmtRate(m.disk.read_bps)], ["Write", fmtRate(m.disk.write_bps)],
      ["Free (models disk)", m.disk.free != null ? `${fmtBytes(m.disk.free)} of ${fmtBytes(m.disk.total, 0)}` : null],
    ]);
  }

  // network
  if (m.net) {
    const total = (m.net.recv_bps || 0) + (m.net.sent_bps || 0);
    const [v, u] = fmtRate(total).split(" ");
    $("#net-value").textContent = v; $("#net-unit").textContent = u || "";
    spark("spark-net", [hist.netR, hist.netS]);
    $("#net-details").innerHTML = kv([["Download", fmtRate(m.net.recv_bps)], ["Upload", fmtRate(m.net.sent_bps)]]);
  }

  // session
  $("#session-details").innerHTML = kv([
    ["Replies", fmtNum(T.requests)],
    ["Prompt tokens read", fmtNum(T.prompt_tokens)],
    ["Tokens generated", fmtNum(T.gen_tokens)],
    ["Average speed", T.avg_gen_tps ? `${T.avg_gen_tps.toFixed(1)} tok/s` : "–"],
    ["Assistant acceptance", T.draft_rate != null ? `${(T.draft_rate * 100).toFixed(0)}%` : null],
    ["Uptime", lastState && lastState.started && running ? fmtDuration(Date.now() / 1000 - lastState.started) : null],
  ]);

  $("#monitor-hint").textContent = m.psutil ? "Updated every second" : "Install psutil for CPU, memory and disk metrics";
}

function fmtDuration(s) {
  s = Math.floor(s);
  const h = Math.floor(s / 3600), mi = Math.floor((s % 3600) / 60), se = s % 60;
  return h ? `${h}h ${mi}m` : mi ? `${mi}m ${se}s` : `${se}s`;
}

function showView(view) {
  currentView = view;
  $$(".tab").forEach(t => t.classList.toggle("active", t.dataset.view === view));
  for (const v of ["models", "chat", "monitor"]) $(`#view-${v}`).hidden = view !== v;
  if (view === "chat") { renderChatHeader(); $("#chat-input").focus(); }
  if (view === "monitor" && lastMetrics) renderMonitor(lastMetrics);
}
$$(".tab").forEach(t => t.addEventListener("click", () => showView(t.dataset.view)));
$("#mini-stats").addEventListener("click", () => showView("monitor"));
window.addEventListener("resize", () => { if (currentView === "monitor" && lastMetrics) renderMonitor(lastMetrics); });

/* ================================================================= start */
if (window.pywebview && window.pywebview.api) init();
else window.addEventListener("pywebviewready", init);


/* ================================================================ voice */
let voiceSt = null;
async function renderVoice(withBuilds = true) {
  const r = await api().voice_state();
  if (!r.ok) { $("#tool-voice-status").textContent = "⚠ " + r.error; return; }
  voiceSt = r;
  const set = r.settings, m = r.models;
  const ok = t => `<span class="v-ok">✓</span> ${esc(t)}`;
  $("#v-whisper-status").innerHTML = r.whisper ? ok(`${r.whisper.tag} · ${r.whisper.backend}`) : "not installed";
  $("#btn-v-whisper").textContent = r.whisper ? "Reinstall" : "Install";
  $("#v-kokoro-status").innerHTML = r.kokoro ? ok(`version ${r.kokoro.version}`) : r.kokoro_dev ? ok("development copy") : "not installed";
  $("#btn-v-kokoro").textContent = r.kokoro ? "Reinstall" : "Install";
  const wm = $("#v-whisper-model");
  wm.innerHTML = Object.entries(r.whisper_models).map(([id, label]) =>
    `<option value="${esc(id)}" ${id === set.whisper_model ? "selected" : ""}>${esc(label)}${m.whisper[id] ? " ✓" : ""}</option>`).join("");
  const allModels = m.whisper_ready && m.vad && m.kokoro;
  $("#v-models-status").innerHTML = allModels ? ok("Whisper, VAD and Kokoro voices") : "not downloaded";
  $("#btn-v-models").textContent = allModels ? "Downloaded" : "Download";
  $("#btn-v-models").disabled = allModels;
  // languages: English is the base; others are added (Kokoro's voice file already holds them)
  $("#v-langs").innerHTML = Object.entries(r.languages).map(([code, L]) => {
    const on = set.languages.includes(code);
    return `<tr class="${on ? "" : "off"}">
      <td><label><input type="checkbox" data-lang="${code}" ${on ? "checked" : ""} ${code === "en" ? "disabled title='Always installed'" : ""}> ${esc(L.name)}</label></td>
      <td><select data-voice="${code}" ${on ? "" : "disabled"} aria-label="${esc(L.name)} voice">${L.voices.map(v =>
        `<option ${v === set.voices[code] ? "selected" : ""}>${esc(v)}</option>`).join("")}</select></td>
      <td><input type="radio" name="v-lang" value="${code}" ${set.language === code ? "checked" : ""} ${on ? "" : "disabled"} aria-label="I speak ${esc(L.name)}"></td></tr>`;
  }).join("");
  $("#v-device-row").hidden = !(r.whisper && r.whisper.backend.startsWith("cuda"));
  $("#v-stt-device").value = set.stt_device;
  $("#btn-v-test").disabled = !r.ready;
  $("#tool-voice-status").textContent = r.ready ? "Ready" : "Not set up yet";
  if (withBuilds) {
    const o = await api().whisper_options();
    const sel = $("#v-whisper-build");
    if (!o.ok || !o.options.length) {
      sel.innerHTML = "";
      $("#btn-v-whisper").disabled = true;
      $("#v-whisper-status").textContent = o.ok ? o.note : "⚠ " + o.error;
      return;
    }
    $("#btn-v-whisper").disabled = false;
    sel.innerHTML = o.options.map(b => `<option value="${esc(b.id)}" ${b.usable ? "" : "disabled"} ${b.recommended ? "selected" : ""}>${esc(b.label)} · ${fmtSize(b.size)}</option>`).join("");
    if (r.whisper && o.tag !== r.whisper.tag) $("#btn-v-whisper").textContent = `Update to ${o.tag}`;
  }
}

async function voiceInstall(call, what) {
  const r = await call();
  if (!r.ok) return toast(r.error, true);
  if (r.done) { toast(`${what} already downloaded`); return renderVoice(false); }
  $("#dlg-tools").close();
  showView("models");
  toast(`Downloading ${what}…`);
}
$("#btn-v-whisper").addEventListener("click", () => voiceInstall(() => api().install_whisper($("#v-whisper-build").value), "whisper.cpp"));
$("#btn-v-kokoro").addEventListener("click", () => voiceInstall(() => api().install_kokoro(), "the Kokoro voice engine"));
$("#btn-v-models").addEventListener("click", () => voiceInstall(() => api().install_voice_models($("#v-whisper-model").value), "the voice models"));
$("#v-whisper-model").addEventListener("change", async e => {
  await api().voice_settings({ whisper_model: e.target.value });
  renderVoice(false);
});
$("#v-stt-device").addEventListener("change", e => api().voice_settings({ stt_device: e.target.value }));
$("#v-langs").addEventListener("change", async e => {
  const set = voiceSt.settings;
  if (e.target.dataset.lang) {
    const langs = new Set(set.languages);
    e.target.checked ? langs.add(e.target.dataset.lang) : langs.delete(e.target.dataset.lang);
    await api().voice_settings({ languages: [...langs] });
  } else if (e.target.dataset.voice) {
    await api().voice_settings({ voices: { ...set.voices, [e.target.dataset.voice]: e.target.value } });
  } else if (e.target.name === "v-lang") {
    await api().voice_settings({ language: e.target.value });
  }
  renderVoice(false);
});
$("#btn-v-test").addEventListener("click", async () => {
  const btn = $("#btn-v-test"), out = $("#v-test-result");
  btn.disabled = true;
  out.textContent = "Starting Kokoro and whisper.cpp…";
  const r = await api().voice_test(voiceSt.settings.language);
  btn.disabled = false;
  if (!r.ok) { out.textContent = "⚠ " + r.error; return; }
  out.innerHTML = `Heard: “${esc(r.heard)}” · voice ${r.tts_s}s, writing it down ${r.stt_s}s`;
  out.title = `Said: ${r.said}`;
  try { await new Audio(r.wav).play(); } catch (e) { /* no audio output */ }
});


/* ================================================================ voice mode */
const VP_STATES = { stopped: "Off", starting: "Starting…", listening: "Listening", recording: "Recording…", transcribing: "Writing it down…",
  working: "OpenCode is working", speaking: "Speaking", error: "Error" };
let vpTimer = null, vpRunning = false;

async function openVoicePanel() {
  const p = $("#voice-panel");
  p.hidden = false;
  const st = await api().voice_state();
  if (st.ok) {
    const langs = st.settings.languages;
    $("#vp-lang-row").hidden = langs.length < 2;
    $("#vp-lang").innerHTML = langs.map(l => `<option value="${l}" ${l === st.settings.language ? "selected" : ""}>${esc(st.languages[l].name)}</option>`).join("");
    if (!st.ready && !vpRunning) {
      $("#vp-error").hidden = false;
      $("#vp-error").innerHTML = `Voice isn't set up yet. <a href="#" id="vp-setup">Open 🧰 Tools → Voice</a>`;
      $("#vp-setup").onclick = e => { e.preventDefault(); openTools(); };
    }
  }
  if (st.ok) { setVoiceMode(st.settings.mode, false); $("#vp-barge").checked = st.settings.barge_in; }
  const sc = await api().voice_shortcut();
  if (sc.ok) renderShortcut(sc);
  const r = await api().voice_sessions();
  const sel = $("#vp-session"), keep = sel.value;
  sel.innerHTML = `<option value="auto">The OpenCode session I looked at last</option>` + (r.ok ? r.sessions.map(x =>
    `<option value="${esc(x.id)}">${esc(x.title)} · ${esc(x.directory.split(/[\\/]/).pop() || x.directory)}</option>`).join("") : "");
  sel.value = [...sel.options].some(o => o.value === keep) ? keep : "auto";
  if (r.ok && r.note) $("#vp-hint").textContent = r.note;
  vpPoll();
}

function renderVoicePanel(v) {
  vpRunning = v.running;
  const state = v.running ? (v.state || "starting") : (v.error ? "error" : "stopped");
  $("#vp-state").dataset.state = state;
  $("#vp-state").textContent = VP_STATES[state] || state;
  if (v.running && v.session && state === "working") $("#vp-state").textContent = `Working in “${v.session.title}”`;
  const btn = $("#btn-voice");
  btn.classList.toggle("on", v.running);
  btn.dataset.state = state;
  btn.title = v.running ? `Voice: ${VP_STATES[state] || state}` : "Voice: talk to OpenCode";
  $("#vp-toggle").textContent = v.running ? "Stop voice" : "Start voice";
  $("#vp-toggle").classList.toggle("primary", !v.running);
  $("#vp-hush").hidden = state !== "speaking" || vpMode === "ptt";
  if (v.mode && v.mode !== vpMode) setVoiceMode(v.mode, false);
  const ptt = $("#vp-ptt");
  ptt.disabled = !v.running || ["starting", "transcribing", "working"].includes(state);
  ptt.classList.toggle("down", state === "recording");
  ptt.textContent = !v.running ? "Start voice first" : state === "recording" ? "Recording… release to send"
    : state === "speaking" ? "Hold to talk (stops the answer)" : state === "working" ? "OpenCode is working…" : "Hold to talk";
  if (v.running && state === "listening" && vpMode === "ptt") $("#vp-state").textContent = "Ready";
  $("#vp-session").disabled = $("#vp-lang").disabled = v.running;
  $("#vp-talk").hidden = !(v.heard || v.said);
  $("#vp-heard").textContent = v.heard || "–";
  $("#vp-said").textContent = v.said || "–";
  if (v.error) { $("#vp-error").hidden = false; $("#vp-error").textContent = "⚠ " + v.error; }
  else if (v.running) $("#vp-error").hidden = true;
}

async function vpPoll() {
  clearTimeout(vpTimer);
  const v = await api().voice_status();
  if (v.ok) renderVoicePanel(v);
  if (vpRunning || !$("#voice-panel").hidden) vpTimer = setTimeout(vpPoll, vpRunning ? 500 : 2000);
}

$("#btn-voice").addEventListener("click", () => {
  const p = $("#voice-panel");
  if (p.hidden) openVoicePanel(); else p.hidden = true;
});
$("#vp-close").addEventListener("click", () => { $("#voice-panel").hidden = true; });
$("#vp-hush").addEventListener("click", () => api().voice_hush());
$("#vp-toggle").addEventListener("click", async () => {
  const btn = $("#vp-toggle");
  btn.disabled = true;
  $("#vp-error").hidden = true;
  const r = vpRunning ? await api().voice_stop()
    : await api().voice_start($("#vp-session").value, $("#vp-lang-row").hidden ? null : $("#vp-lang").value);
  btn.disabled = false;
  if (!r.ok) { $("#vp-error").hidden = false; $("#vp-error").textContent = "⚠ " + r.error; return; }
  renderVoicePanel(r);
  vpPoll();
});


/* ---------------------------------------------------------- push to talk */
let vpMode = "auto";
function setVoiceMode(mode, save = true) {
  vpMode = mode;
  document.querySelectorAll('input[name="vp-mode"]').forEach(r => { r.checked = r.value === mode; });
  $("#vp-ptt").hidden = $("#vp-keys").hidden = mode !== "ptt";
  $("#vp-hint").hidden = mode === "ptt";
  $("#vp-barge-hint").textContent = mode === "ptt"
    ? "Press while it reads to stop it; while OpenCode works, say “stop” to stop the agent, or anything else to add to its task."
    : "Speak while it reads to stop it; say “stop” while OpenCode works to stop the agent, or anything else to add to its task.";
  $("#vp-hint").textContent = "Speak, then pause: what you said is sent to OpenCode when you stop talking, and the answer is read aloud in short.";
  if (save) api().voice_mode(mode);
}
document.querySelectorAll('input[name="vp-mode"]').forEach(r => r.addEventListener("change", e => setVoiceMode(e.target.value)));

function renderShortcut(sc) {
  $("#vp-cmd").textContent = sc.command;
  $("#vp-cmd-box").hidden = false;
  const btn = $("#vp-shortcut");
  btn.hidden = !sc.gnome;
  if (sc.gnome && sc.shortcut && sc.shortcut.set) {
    $("#vp-keys-where").textContent = "Works in every app (GNOME shortcut).";
    btn.textContent = "Remove the GNOME shortcut";
    btn.dataset.on = "1";
  } else {
    $("#vp-keys-where").textContent = "Works while Llama Launcher is in front.";
    btn.textContent = "Make it work in every app";
    btn.dataset.on = "";
  }
}
$("#vp-shortcut").addEventListener("click", async () => {
  const on = !$("#vp-shortcut").dataset.on;
  const r = await api().voice_gnome_shortcut(on);
  if (!r.ok) return toast(r.error, true);
  toast(on ? "Ctrl+Alt+Space now works in every app" : "GNOME shortcut removed");
  const sc = await api().voice_shortcut();
  if (sc.ok) renderShortcut(sc);
});
$("#vp-cmd-copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("#vp-cmd").textContent); toast("Copied"); } catch (e) { toast("Select it and copy it by hand", true); }
});

// the big button: hold to talk (mouse, touch or pen)
const pttBtn = $("#vp-ptt");
let pttHeld = false;
pttBtn.addEventListener("pointerdown", e => {
  if (pttBtn.disabled) return;
  e.preventDefault();
  pttBtn.setPointerCapture(e.pointerId);
  pttHeld = true;
  pttBtn.classList.add("down");
  api().voice_ptt("down").then(vpPoll);
});
const pttRelease = () => {
  if (!pttHeld) return;
  pttHeld = false;
  pttBtn.classList.remove("down");
  api().voice_ptt("up").then(vpPoll);
};
pttBtn.addEventListener("pointerup", pttRelease);
pttBtn.addEventListener("pointercancel", pttRelease);
pttBtn.addEventListener("lostpointercapture", pttRelease);

// Ctrl+Alt+Space: press to start, again to send (same as the system shortcut)
document.addEventListener("keydown", e => {
  if (!(e.ctrlKey && e.altKey && e.code === "Space") || e.repeat) return;
  e.preventDefault();
  if (!vpRunning) { openVoicePanel(); return; }
  if (vpMode !== "ptt") setVoiceMode("ptt");
  api().voice_ptt("toggle").then(vpPoll);
});

$("#vp-barge").addEventListener("change", e => api().voice_barge(e.target.checked));


/* ============================================================ panel width */
(() => {
  const split = $("#side-split"), layout = $(".layout");
  const KEY = "side-width";
  const clampW = w => Math.max(340, Math.min(w, Math.round(window.innerWidth * 0.6), 900));
  const apply = w => { if (w) layout.style.setProperty("--side-w", clampW(w) + "px"); else layout.style.removeProperty("--side-w"); };
  let saved = 0;
  window.applySideWidth = w => { saved = +w || 0; apply(saved); };   // from state.json, set in init()
  let startX = 0, startW = 0;
  split.addEventListener("pointerdown", e => {
    startX = e.clientX; startW = $(".panel").getBoundingClientRect().width;
    split.setPointerCapture(e.pointerId); split.classList.add("dragging"); document.body.classList.add("resizing");
  });
  split.addEventListener("pointermove", e => {
    if (!split.classList.contains("dragging")) return;
    apply(startW + (startX - e.clientX));
  });
  const end = () => {
    if (!split.classList.contains("dragging")) return;
    split.classList.remove("dragging"); document.body.classList.remove("resizing");
    saved = Math.round($(".panel").getBoundingClientRect().width);
    api().ui_pref(KEY, saved);
    if (currentView === "monitor" && lastMetrics) renderMonitor(lastMetrics);
  };
  split.addEventListener("pointerup", end);
  split.addEventListener("lostpointercapture", end);
  split.addEventListener("dblclick", () => { saved = 0; api().ui_pref(KEY, ""); apply(0); });
  split.addEventListener("keydown", e => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const w = $(".panel").getBoundingClientRect().width + (e.key === "ArrowLeft" ? 24 : -24);
    saved = clampW(w); apply(saved); api().ui_pref(KEY, saved);
  });
  window.addEventListener("resize", () => apply(saved));
})();
