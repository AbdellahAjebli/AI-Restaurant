const el = id => document.getElementById(id);

const esc = s => String(s ?? "")
  .replace(/&/g, "&amp;")
  .replace(/</g, "&lt;")
  .replace(/>/g, "&gt;")
  .replace(/"/g, "&quot;")
  .replace(/'/g, "&#39;");

const formatDuration = sec => {
  const s = Math.max(0, Math.round(sec || 0));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  const r = s % 60;
  return r ? `${m} min ${r} s` : `${m} min`;
};

const plural = (n, one, many = `${one}s`) => `${n} ${n > 1 ? many : one}`;

let savedTables = [];
let editorTables = [];
let draftPoints = [];
let editorImg = null;

function sourceField() {
  const t = el("source").value;
  const v = el("value");
  el("videoSelectLabel").hidden = t !== "video";
  el("valueLabel").hidden = t === "video";
  if (t === "video") return;
  el("valueName").textContent = t === "webcam" ? "Numéro de la webcam" : "Adresse du flux";
  v.value = t === "webcam" ? "0" : "";
  v.placeholder = t === "phone" ? "http://adresse-ip:port/video" : "0";
}

el("source").addEventListener("change", sourceField);

async function loadVideos(selectPath = "") {
  try {
    const r = await fetch("/api/videos");
    const d = await r.json();
    const sel = el("videoSelect");
    const prev = selectPath || sel.value;
    sel.innerHTML = (d.videos || []).map(p => `<option value="${esc(p)}">${esc(p.replace("data/", ""))}</option>`).join("")
      || '<option value="">Aucune vidéo importée</option>';
    if (prev && [...sel.options].some(o => o.value === prev)) {
      sel.value = prev;
    }
  } catch (e) {
    console.log(e);
  }
}

async function loadModels() {
  try {
    const r = await fetch("/api/models");
    const d = await r.json();
    el("modelList").innerHTML = (d.models || []).map(m => `<option value="${esc(m)}"></option>`).join("");
  } catch (e) {
    console.log(e);
  }
}

el("uploadInput").addEventListener("change", async evt => {
  const file = evt.target.files?.[0];
  if (!file) return;
  el("message").textContent = `Import de ${file.name} en cours…`;
  try {
    const r = await fetch("/api/upload", {
      method: "POST",
      headers: { "X-Filename": file.name },
      body: file,
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Échec de l'import.");
    await loadVideos(d.path);
    el("source").value = "video";
    sourceField();
    el("message").textContent = `${file.name} est importée (${(d.size / 1048576).toFixed(1)} Mo). Tu peux lancer l'analyse.`;
  } catch (e) {
    el("message").textContent = `Erreur : ${e.message}`;
  } finally {
    evt.target.value = "";
  }
});

let view = "video";
let streaming = "";

// Le flux n'est ouvert que pour la vue affichée, et refermé dès que l'analyse s'arrête.
function setFeed(on) {
  const wanted = on ? view : "";
  if (wanted === streaming) return;
  streaming = wanted;
  const img = el("feed");
  img.hidden = !on;
  if (on) {
    img.alt = view === "video" ? "Flux vidéo analysé" : "Carte des zones de passage";
    img.src = `${view === "video" ? "/video_feed" : "/heatmap"}?t=${Date.now()}`;
  } else {
    img.removeAttribute("src");
  }
}

function showMessage(text) {
  el("videoMessage").textContent = text;
  el("videoMessage").hidden = !text;
}

async function start() {
  const kind = el("source").value;
  const val = kind === "video" ? el("videoSelect").value : el("value").value;
  if (kind === "video" && !val) {
    el("message").textContent = "Importe d'abord une vidéo, ou choisis la webcam.";
    return;
  }
  el("startBtn").disabled = true;
  el("message").textContent = "Démarrage…";
  setFeed(false);
  showMessage("Connexion à la source et chargement du modèle…");
  try {
    const r = await fetch("/api/source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type: kind, value: val }),
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Impossible de démarrer.");
    el("message").textContent = "";
    refresh();
  } catch (e) {
    el("message").textContent = "Erreur : " + e.message;
    showMessage(e.message);
  } finally {
    el("startBtn").disabled = false;
  }
}

async function stop() {
  try {
    const r = await fetch("/api/stop", { method: "POST" });
    if (!r.ok) throw Error("Impossible d'arrêter l'analyse.");
    el("message").textContent = "Analyse arrêtée, les visites sont enregistrées.";
    refresh();
  } catch (e) {
    el("message").textContent = "Erreur : " + e.message;
  }
}

let timeline = [];

function renderChart() {
  const svg = el("occupancyChart");
  const enough = timeline.length > 1;
  el("chartEmpty").hidden = enough;
  svg.parentElement.hidden = !enough;
  el("tip").hidden = true;
  if (!enough) return;
  const W = svg.clientWidth, H = svg.clientHeight;
  if (!W) return;
  const L = 48, R = 14, T = 12, B = 30;
  const x = i => L + (i / (timeline.length - 1)) * (W - L - R);
  const y = v => T + (1 - Math.max(0, Math.min(100, v || 0)) / 100) * (H - T - B);
  const pts = timeline.map((p, i) => `${x(i).toFixed(1)},${y(p.rate).toFixed(1)}`).join(" ");
  const last = timeline.length - 1;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = [0, 50, 100].map(v => `<path d="M${L} ${y(v)}H${W - R}" stroke="#e3b3a8"/><text x="0" y="${y(v) + 5}" fill="#7a4450">${v} %</text>`).join("")
    + `<polygon points="${L},${y(0)} ${pts} ${W - R},${y(0)}" fill="#c92f1c" opacity=".16"/>
    <polyline points="${pts}" fill="none" stroke="#c92f1c" stroke-width="2.5" stroke-linejoin="round"/>
    <path id="cross" stroke="#470b1b" d=""/>
    <circle id="dot" cx="${x(last)}" cy="${y(timeline[last].rate)}" r="5" fill="#c92f1c" stroke="#f9d9d1" stroke-width="2"/>
    <text x="${L}" y="${H - 6}" fill="#7a4450">${esc(timeline[0].t)}</text><text x="${W - R}" y="${H - 6}" text-anchor="end" fill="#7a4450">${esc(timeline[last].t)}</text>`;
  svg.onpointermove = evt => {
    const i = Math.max(0, Math.min(last, Math.round(((evt.offsetX - L) / (W - L - R)) * last)));
    const tip = el("tip");
    tip.textContent = `${timeline[i].t} : ${timeline[i].rate} %`;
    tip.hidden = false;
    tip.style.left = `${Math.max(70, Math.min(W - 70, x(i)))}px`;
    el("cross").setAttribute("d", `M${x(i)} ${T}V${H - B}`);
    el("dot").setAttribute("cx", x(i));
    el("dot").setAttribute("cy", y(timeline[i].rate));
  };
  svg.onpointerleave = renderChart;
}

const tableName = id => (names[id] || id).replace(/^AUTO-(\d+)$/, "Table auto $1");
let names = {};
let room = { tables: [], idle: true };

function renderSummary(byTable) {
  const box = el("tableSummary");
  if (!byTable.length) {
    box.innerHTML = '<p class="hint">Les tables apparaîtront après la première visite.</p>';
    return;
  }
  const max = Math.max(...byTable.map(x => x.total_duration || 0), 1);
  box.innerHTML = byTable.slice(0, 6).map(r => `<div class="bar">
    <p><b>${esc(tableName(r.table_id))}</b><span>${formatDuration(r.total_duration)}, ${plural(r.visits, "visite")}</span></p>
    <i style="width:${((r.total_duration || 0) / max) * 100}%"></i></div>`).join("");
}

function renderHeadline(s) {
  const total = s.total_tables || 0, busy = s.occupied_tables || 0, dirty = s.dirty_tables || 0;
  let title = "La salle est prête", sub = "Choisis une source, puis lance l'analyse.";
  if (s.error) {
    title = "La salle est hors ligne";
    sub = s.error;
  } else if (s.running && !s.frame_ready) {
    title = "Ouverture de la salle";
    sub = "Le modèle se charge, la première image arrive.";
  } else if (s.running && !total) {
    title = "Aucune table en vue";
    sub = "Vérifie le cadrage de la caméra ou dessine les zones des tables.";
  } else if (s.running) {
    title = busy === total ? "La salle est complète"
      : busy ? `${plural(busy, "table occupée", "tables occupées")} sur ${total}` : "Toutes les tables attendent";
    const pending = s.tables.filter(t => t.state === "pending").length;
    const free = total - busy - dirty - pending;
    sub = [
      free && plural(free, "table libre", "tables libres"),
      pending && `${pending} en cours d'installation`,
      dirty && `${dirty} à nettoyer`,
    ].filter(Boolean).join(", ") || "Plus aucune table libre";
    sub += ".";
  }
  // On n'écrit que si le texte change, pour ne pas perturber les lecteurs d'écran.
  if (el("headline").textContent !== title) el("headline").textContent = title;
  if (el("subline").textContent !== sub) el("subline").textContent = sub;
}

function renderTickets(tables, idle, byTable) {
  const past = Object.fromEntries(byTable.map(r => [r.table_id, r]));
  el("tickets").innerHTML = tables.length ? tables.map(t => {
    const state = idle ? "idle" : t.state;
    const rows = [];
    if (state === "occupied") rows.push(["Depuis", formatDuration(t.duration_seconds)]);
    if (!idle && t.people != null) rows.push(["À table", plural(t.people, "personne")]);
    rows.push(["Visites", past[t.id]?.visits || 0]);
    if (past[t.id]?.avg_duration) rows.push(["Durée moyenne", formatDuration(past[t.id].avg_duration)]);
    return `<li class="ticket" data-s="${esc(state)}"><b>${esc(t.name)}</b>
      <span class="state">${idle ? "En attente" : RoomPlan.LABELS[state] || "Libre"}</span>
      ${rows.map(([k, v]) => `<p><span>${k}</span><span>${esc(v)}</span></p>`).join("")}</li>`;
  }).join("") : `<li class="none">${idle ? "Les tables s'afficheront ici pendant l'analyse." : "Aucune table détectée pour l'instant."}</li>`;
}

const when = iso => {
  const d = new Date(iso);
  return isNaN(d) ? esc(iso) : d.toLocaleString("fr-FR", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", second: "2-digit" });
};

let refreshing = false;

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    const [s, h] = await Promise.all(["/api/stats", "/api/history"].map(async u => (await fetch(u)).json()));
    const byTable = h.by_table || [];
    const live = s.running && s.frame_ready;

    el("status").textContent = s.running ? "En service" : "Hors service";
    el("status").dataset.on = s.running;
    el("stopBtn").hidden = !s.running;
    el("startBtn").textContent = s.running ? "Relancer" : "Lancer l'analyse";
    renderHeadline(s);

    setFeed(live);
    showMessage(live ? "" : s.error || (s.running ? "Chargement de la première image…" : "L'image de la caméra s'affichera ici."));

    el("rate").textContent = live ? `${Math.round(s.occupancy_rate || 0)} %` : "—";
    el("people").textContent = live && s.people != null ? s.people : "—";
    el("visits").textContent = h.daily?.visits || 0;
    el("avg").textContent = formatDuration(h.daily?.avg_duration);
    el("total").textContent = formatDuration(h.daily?.total_duration);
    el("tech").textContent = live
      ? `${Number(s.fps || 0).toFixed(1).replace(".", ",")} images par seconde, ${s.device === "cpu" ? "processeur" : "carte graphique"}. ${s.people == null ? "Ce mode lit l'état des tables, sans compter les clients." : `${plural(s.unique_people || 0, "client différent", "clients différents")} depuis le début.`}${s.staff == null ? "" : ` ${plural(s.staff, "serveur visible", "serveurs visibles")}.`}`
      : "";

    // À l'arrêt, le plan montre les tables dessinées dans l'éditeur.
    const idle = !live;
    const tables = idle ? savedTables.map(t => {
      const xs = t.polygon.map(p => p[0]), ys = t.polygon.map(p => p[1]);
      return { id: t.id, name: t.name, box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] };
    }) : s.tables || [];
    [...savedTables, ...tables].forEach(t => { names[t.id] = t.name; });
    room = { tables, idle };
    RoomPlan.draw(el("plan"), tables, idle);
    renderTickets(tables, idle, byTable);

    timeline = s.timeline || [];
    if (el("tip").hidden) renderChart();
    renderSummary(byTable);
    el("history").innerHTML = h.items?.length
      ? h.items.map(x => `<tr><td>${esc(tableName(x.table_id))}</td><td>${when(x.started_at)}</td><td>${x.ended_at ? when(x.ended_at) : "À table"}</td><td>${x.duration_seconds == null ? "—" : formatDuration(x.duration_seconds)}</td></tr>`).join("")
      : '<tr><td colspan="4">Aucune visite enregistrée pour le moment.</td></tr>';
  } catch (e) {
    console.log(e);
    el("status").textContent = "Serveur injoignable";
    el("status").dataset.on = false;
  } finally {
    refreshing = false;
  }
}

async function clearHistory() {
  if (!confirm("Supprimer tout l'historique des visites ?")) return;
  try {
    const r = await fetch("/api/history", { method: "DELETE" });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Erreur.");
    el("message").textContent = `${plural(d.deleted, "visite supprimée", "visites supprimées")}.`;
    refresh();
  } catch (e) {
    el("message").textContent = "Erreur : " + e.message;
  }
}

/* ---------- Config & Settings ---------- */
async function loadConfig() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    savedTables = cfg.tables || [];
    editorTables = JSON.parse(JSON.stringify(savedTables));
    refresh();
    renderEditorTableList();
    drawEditor();

    el("cfgMode").value = cfg.model_mode || "persons_zones";
    el("cfgModel").value = cfg.model || "yolo11n.pt";
    el("cfgDevice").value = cfg.device || "auto";
    el("cfgConf").value = cfg.confidence ?? 0.35;
    el("cfgImgsz").value = String(cfg.imgsz ?? 640);
    el("cfgAnchor").value = cfg.anchor || "bottom";
    el("cfgMinPresence").value = cfg.min_presence_seconds ?? 2.5;
    el("cfgExitGrace").value = cfg.exit_grace_seconds ?? 2.5;
    el("cfgLostTable").value = cfg.lost_table_seconds ?? 20;
    el("cfgHeatAlpha").value = cfg.heatmap_alpha ?? 0.65;
    el("cfgHeatBlur").value = cfg.heatmap_blur ?? 51;
    el("cfgIgnoreStaff").checked = cfg.ignore_staff !== false;
    el("cfgStaffThreshold").value = cfg.staff_threshold ?? 0.5;
    el("cfgLoop").checked = cfg.loop_video !== false;
  } catch (e) {
    console.log(e);
  }
}

async function saveSettings() {
  el("settingsMsg").textContent = "Application…";
  try {
    const payload = {
      model_mode: el("cfgMode").value,
      model: el("cfgModel").value.trim(),
      device: el("cfgDevice").value,
      confidence: parseFloat(el("cfgConf").value),
      imgsz: parseInt(el("cfgImgsz").value, 10),
      anchor: el("cfgAnchor").value,
      min_presence_seconds: parseFloat(el("cfgMinPresence").value),
      exit_grace_seconds: parseFloat(el("cfgExitGrace").value),
      lost_table_seconds: parseFloat(el("cfgLostTable").value),
      heatmap_alpha: parseFloat(el("cfgHeatAlpha").value),
      heatmap_blur: parseInt(el("cfgHeatBlur").value, 10),
      ignore_staff: el("cfgIgnoreStaff").checked,
      staff_threshold: parseFloat(el("cfgStaffThreshold").value),
      loop_video: el("cfgLoop").checked,
    };
    const r = await fetch("/api/config/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Erreur de sauvegarde.");
    el("settingsMsg").textContent = "Réglages enregistrés et appliqués.";
  } catch (e) {
    el("settingsMsg").textContent = "Erreur : " + e.message;
  }
}

/* ---------- Interactive Zone Editor ---------- */
const canvas = el("zoneCanvas");
const ctx = canvas.getContext("2d");

async function loadEditorFrame() {
  const video = el("source").value === "video" ? el("videoSelect").value : "";
  el("editorMsg").textContent = "Chargement de l'image…";
  const img = new Image();
  img.onload = () => {
    editorImg = img;
    canvas.width = img.naturalWidth || 960;
    canvas.height = img.naturalHeight || 540;
    el("editorEmpty").hidden = true;
    drawEditor();
    el("editorMsg").textContent = "Image chargée. Clique pour ajouter les sommets d'une table.";
  };
  img.onerror = () => {
    el("editorMsg").textContent = "Impossible de charger l'image. Vérifie que la vidéo existe ou lance l'analyse.";
  };
  img.src = `/api/frame?video=${encodeURIComponent(video)}&t=${Date.now()}`;
}

function drawEditor() {
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (editorImg) {
    ctx.drawImage(editorImg, 0, 0, W, H);
  }
  editorTables.forEach((t, idx) => {
    const poly = t.polygon || [];
    if (poly.length < 3) return;
    ctx.beginPath();
    poly.forEach(([x, y], i) => {
      if (i === 0) ctx.moveTo(x * W, y * H);
      else ctx.lineTo(x * W, y * H);
    });
    ctx.closePath();
    ctx.fillStyle = "rgba(226, 61, 40, 0.28)";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = Math.max(2, W / 350);
    ctx.stroke();

    const lx = poly[0][0] * W;
    const ly = Math.max(20, poly[0][1] * H - 6);
    ctx.font = `bold ${Math.max(14, Math.round(W / 55))}px Figtree, sans-serif`;
    ctx.fillStyle = "#470b1b";
    ctx.fillText(t.name || `Table ${idx + 1}`, lx + 2, ly + 2);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(t.name || `Table ${idx + 1}`, lx, ly);
  });

  if (draftPoints.length > 0) {
    ctx.beginPath();
    draftPoints.forEach(([x, y], i) => {
      if (i === 0) ctx.moveTo(x * W, y * H);
      else ctx.lineTo(x * W, y * H);
    });
    ctx.strokeStyle = "#f2b632";
    ctx.lineWidth = Math.max(2, W / 350);
    ctx.stroke();
    draftPoints.forEach(([x, y]) => {
      ctx.beginPath();
      ctx.arc(x * W, y * H, Math.max(5, W / 180), 0, Math.PI * 2);
      ctx.fillStyle = "#f2b632";
      ctx.fill();
    });
  }
  el("draftCount").textContent = draftPoints.length;
}

canvas.addEventListener("click", evt => {
  if (!editorImg) return;
  const rect = canvas.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height));
  draftPoints.push([Number(nx.toFixed(4)), Number(ny.toFixed(4))]);
  drawEditor();
});

function undoEditorPoint() {
  draftPoints.pop();
  drawEditor();
}

function clearDraft() {
  draftPoints = [];
  drawEditor();
}

function nextTableId() {
  let n = 1;
  const used = new Set(editorTables.map(t => t.id));
  while (used.has(`T${n}`)) n++;
  return `T${n}`;
}

function finishDraftTable() {
  if (draftPoints.length < 3) {
    el("editorMsg").textContent = "Place au moins 3 points sur l'image.";
    return;
  }
  const id = nextTableId();
  const customName = el("newTableName").value.trim();
  editorTables.push({
    id,
    name: customName || `Table ${id.slice(1)}`,
    polygon: draftPoints.slice(),
  });
  draftPoints = [];
  el("newTableName").value = "";
  renderEditorTableList();
  drawEditor();
  el("editorMsg").textContent = "Table ajoutée. Clique sur « Enregistrer les zones » pour appliquer.";
}

function removeEditorTable(idx) {
  editorTables.splice(idx, 1);
  renderEditorTableList();
  drawEditor();
}

function renderEditorTableList() {
  const box = el("editorTableList");
  if (!editorTables.length) {
    box.innerHTML = '<li class="hint">Aucune table configurée.</li>';
    return;
  }
  box.innerHTML = editorTables.map((t, i) => `
    <li><b>${esc(t.name)}</b><button type="button" class="line" data-remove="${i}" aria-label="Retirer ${esc(t.name)}">Retirer</button></li>
  `).join("");
}

async function saveTables() {
  el("editorMsg").textContent = "Enregistrement…";
  try {
    const r = await fetch("/api/config/tables", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tables: editorTables }),
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Erreur d'enregistrement.");
    savedTables = d.tables;
    editorTables = JSON.parse(JSON.stringify(d.tables));
    refresh();
    renderEditorTableList();
    drawEditor();
    el("editorMsg").textContent = "Zones enregistrées et appliquées.";
  } catch (e) {
    el("editorMsg").textContent = "Erreur : " + e.message;
  }
}

/* ---------- Boot ---------- */
el("sourceForm").addEventListener("submit", evt => {
  evt.preventDefault();
  start();
});
Object.entries({
  stopBtn: stop,
  clearBtn: clearHistory,
  loadFrameBtn: loadEditorFrame,
  undoBtn: undoEditorPoint,
  clearDraftBtn: clearDraft,
  finishBtn: finishDraftTable,
  saveTablesBtn: saveTables,
  saveSettingsBtn: saveSettings,
  fullBtn: () => (document.fullscreenElement ? document.exitFullscreen() : el("planBox").requestFullscreen()),
}).forEach(([id, action]) => el(id).addEventListener("click", action));
document.addEventListener("fullscreenchange", () => {
  el("fullBtn").textContent = document.fullscreenElement ? "Quitter" : "Plein écran";
});
el("editorTableList").addEventListener("click", evt => {
  const i = evt.target.dataset.remove;
  if (i !== undefined) removeEditorTable(Number(i));
});
document.querySelectorAll("[data-view]").forEach(b => b.addEventListener("click", () => {
  view = b.dataset.view;
  document.querySelectorAll("[data-view]").forEach(o => o.setAttribute("aria-pressed", o === b));
  if (streaming) setFeed(true);
}));
const resizer = new ResizeObserver(() => {
  RoomPlan.draw(el("plan"), room.tables, room.idle);
  renderChart();
});
resizer.observe(el("planBox"));

sourceField();
loadVideos().then(() => el("videoSelect").value && loadEditorFrame());
loadModels();
loadConfig();
setInterval(refresh, 1200);
refresh();
