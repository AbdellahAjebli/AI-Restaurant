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

let editorTables = [];
let draftPoints = [];
let editorImg = null;


const clock = sec => {
  const s = Math.max(0, Math.floor(sec || 0));
  const parts = [Math.floor(s / 60) % 60, s % 60];
  if (s >= 3600) parts.unshift(Math.floor(s / 3600));
  return parts.map(n => String(n).padStart(2, "0")).join(":");
};

/* ---------- Source ---------- */
function sourceField() {
  const t = el("source").value;
  const v = el("value");
  el("videoSelect").hidden = t !== "video";
  v.hidden = t === "video";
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
      || '<option value="">Aucun fichier importé</option>';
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

async function importFile(file) {
  if (!file) return;
  say(`Import de ${file.name} en cours…`);
  try {
    const r = await fetch("/api/upload", {
      method: "POST",
      headers: { "X-Filename": encodeURIComponent(file.name) },
      body: file,
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Échec de l'import.");
    await loadVideos(d.path);
    el("source").value = "video";
    sourceField();
    await start();
  } catch (e) {
    say(`Erreur : ${e.message}`);
  }
}

el("uploadInput").addEventListener("change", async evt => {
  await importFile(evt.target.files?.[0]);
  evt.target.value = "";
});

const show = (key, text) => document.querySelectorAll(`[data-k="${key}"]`).forEach(n => { n.textContent = text; });

function say(text) {
  el("message").textContent = text;
}

/* ---------- Live view ---------- */
let view = "video";
let streaming = "";

// Le flux n'est ouvert que pour la vue affichée, et refermé dès que l'analyse s'arrête.
function setFeed(on, auto) {
  const wanted = !on ? "" : view === "heat" ? "/heatmap" : auto ? "/api/live" : "/video_feed";
  if (wanted === streaming) return;
  streaming = wanted;
  const img = el("feed");
  const live = wanted === "/api/live";
  el("picture").hidden = !live;
  img.hidden = !wanted || live;
  pictures?.abort();
  pictures = null;
  outlines = {};
  if (live) watchPictures();
  if (wanted && !live) {
    img.alt = view === "video" ? "Image de la caméra" : "Carte des zones de passage";
    img.src = `${wanted}?t=${Date.now()}`;
  } else {
    img.removeAttribute("src");
  }
}

let pictures = null;
let outlines = {};

// Chaque image arrive avec la place de ses tables : elles restent collées même si la caméra bouge.
async function watchPictures() {
  const mine = pictures = new AbortController();
  const canvas = el("picture"), ctx = canvas.getContext("2d");
  try {
    const reader = (await fetch("/api/live", { signal: mine.signal })).body.getReader();
    let chunks = [], size = 0;
    const take = async n => {
      while (size < n) {
        const { done, value } = await reader.read();
        if (done) throw Error("fin");
        chunks.push(value);
        size += value.length;
      }
      const all = new Uint8Array(size);
      let at = 0;
      for (const c of chunks) { all.set(c, at); at += c.length; }
      chunks = [all.subarray(n)];
      size -= n;
      return all.subarray(0, n);
    };
    const part = async () => {
      const head = await take(4);
      return take(new DataView(head.buffer, head.byteOffset, 4).getUint32(0));
    };
    while (pictures === mine) {
      const info = JSON.parse(new TextDecoder().decode(await part()));
      const bitmap = await createImageBitmap(new Blob([await part()], { type: "image/jpeg" }));
      if (pictures !== mine) break;
      if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
      }
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();
      const moved = JSON.stringify(info) !== JSON.stringify(outlines);
      outlines = info;
      if (moved) drawTables();
    }
  } catch (e) {
    if (e.name !== "AbortError") console.log(e.message);
  }
  if (pictures === mine) { pictures = null; streaming = ""; }  // refresh() rouvrira le flux
}

let shapedFor = null;

// Le cadre prend les proportions de l'image, pour que les tables tombent juste.
async function shapeScreen(key) {
  if (shapedFor === key) return;
  shapedFor = key;
  const img = new Image();
  img.onload = () => el("screen").style.setProperty("--ratio", img.naturalWidth / img.naturalHeight);
  img.onerror = () => { shapedFor = null; };
  img.src = `/api/frame?t=${Date.now()}`;
}

function tag(t, x, y, k, small) {
  const n = esc(t.name);
  if (t.state !== "occupied") {
    const color = t.state === "dirty" ? "#ffb224" : "#25d08a";
    const short = n.replace(/^Table (\d+)$/, "T$1");
    const word = t.state === "dirty" ? "À NETTOYER" : "LIBRE";
    const text = small ? short : `${short}  ${word}`;
    const w = (text.length * 7.6 + 30) * k, h = 24 * k;
    return `<g transform="translate(${x} ${y})"><rect x="${-w / 2}" y="${-h / 2}" width="${w}" height="${h}" rx="${h / 2}" class="tag"/>
      <circle cx="${-w / 2 + 13 * k}" r="${4 * k}" fill="${color}"/>
      <text x="${8 * k}" y="${4.5 * k}" font-size="${13 * k}" xml:space="preserve">${text}</text></g>`;
  }
  const guests = t.people == null ? "Occupée" : plural(t.people, "client");
  const w = Math.max(guests.length * 9 + 20, n.length * 7 + 20, 78) * k, h = 60 * k;
  return `<g transform="translate(${x} ${y})"><rect x="${-w / 2}" y="${-h / 2}" width="${w}" height="${h}" rx="${7 * k}" class="tag"/>
    <rect x="${-w / 2 + 9 * k}" y="${-h / 2 + 5 * k}" width="${w - 18 * k}" height="${2.5 * k}" rx="${1.2 * k}" fill="#ff5b45"/>
    <text y="${-9 * k}" font-size="${11 * k}" class="soft">${n.toUpperCase()}</text>
    <text y="${7 * k}" font-size="${15 * k}" class="strong">${guests}</text>
    <text y="${23 * k}" font-size="${12.5 * k}" class="time">${clock(t.duration_seconds)}</text></g>`;
}

let live = { tables: [], drawn: false };

function drawTables() {
  const svg = el("overlay");
  const W = svg.clientWidth, H = svg.clientHeight;
  if (!W || !live.drawn) return;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const base = Math.max(0.62, Math.min(1.5, W / 1050));
  const shapes = [], tags = [];
  // Les tables du fond d'abord : les étiquettes proches passent devant.
  live.tables.filter(t => outlines[t.id]).map(t => {
    const xs = outlines[t.id].map(p => p[0]), ys = outlines[t.id].map(p => p[1]);
    return { ...t, polygon: outlines[t.id], box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] };
  }).sort((a, b) => a.box[3] - b.box[3]).forEach(t => {
    const pts = (t.polygon || [[t.box[0], t.box[1]], [t.box[2], t.box[1]], [t.box[2], t.box[3]], [t.box[0], t.box[3]]]).map(([x, y]) => [x * W, y * H]);
    shapes.push(`<polygon points="${pts.map(p => p.map(v => v.toFixed(1)).join()).join(" ")}" data-s="${esc(t.state)}" stroke-width="${2.4 * base}"/>`);
    const width = (t.box[2] - t.box[0]) * W;
    const k = base * Math.max(0.72, Math.min(1, width / (95 * base)));
    const x = pts.reduce((s, p) => s + p[0], 0) / pts.length, y = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    const half = 50 * k;
    tags.push(tag(t, Math.max(half, Math.min(W - half, x)), Math.max(30 * k, Math.min(H - 32 * k, y)), k, width < 120 * base));
  });
  svg.innerHTML = shapes.join("") + tags.join("");
}

async function start() {
  const kind = el("source").value;
  const val = kind === "video" ? el("videoSelect").value : el("value").value;
  if (kind === "video" && !val) {
    say("Importe d'abord une vidéo ou une photo, ou choisis la webcam.");
    return;
  }
  el("startBtn").disabled = true;
  say("Démarrage…");
  setFeed(false);
  try {
    const r = await fetch("/api/source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type: kind, value: val }),
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Impossible de démarrer.");
    say("");
    shapedFor = null;
    editorImg = null;
    refresh();
  } catch (e) {
    say("Erreur : " + e.message);
  } finally {
    el("startBtn").disabled = false;
  }
}

async function stop() {
  try {
    const r = await fetch("/api/stop", { method: "POST" });
    if (!r.ok) throw Error("Impossible d'arrêter l'analyse.");
    say("Analyse arrêtée, les visites sont enregistrées.");
    refresh();
  } catch (e) {
    say("Erreur : " + e.message);
  }
}

async function findAgain() {
  try {
    const r = await fetch("/api/tables/detect", { method: "POST" });
    if (!r.ok) throw Error((await r.json()).detail);
    refresh();
  } catch (e) {
    say("Erreur : " + e.message);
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
  svg.innerHTML = [0, 50, 100].map(v => `<path d="M${L} ${y(v)}H${W - R}" stroke="#ecd9d8"/><text x="0" y="${y(v) + 5}" fill="#75595f">${v} %</text>`).join("")
    + `<polygon points="${L},${y(0)} ${pts} ${W - R},${y(0)}" fill="#7a1230" opacity=".12"/>
    <polyline points="${pts}" fill="none" stroke="#7a1230" stroke-width="3" stroke-linejoin="round"/>
    <path id="cross" stroke="#75595f" d=""/>
    <circle id="dot" cx="${x(last)}" cy="${y(timeline[last].rate)}" r="5" fill="#7a1230" stroke="#fff" stroke-width="2"/>
    <text x="${L}" y="${H - 6}" fill="#75595f">${esc(timeline[0].t)}</text><text x="${W - R}" y="${H - 6}" text-anchor="end" fill="#75595f">${esc(timeline[last].t)}</text>`;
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

const names = {};
const tableName = id => (names[id] || id).replace(/^AUTO-(\d+)$/, "Table auto $1").replace(/^T(\d+)$/, (_, n) => `Table ${n.padStart(2, "0")}`);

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

const STATES = { free: "Libre", occupied: "Occupée", pending: "Installation", dirty: "À nettoyer" };

// Une table vue de dessus : autant de chaises que de places, pleines quand un client y est assis.
function tablePlan(t) {
  const seats = Math.max(1, Math.min(12, t.seats || 4));
  const taken = t.state === "occupied" ? (t.people ?? seats) : 0;
  const top = Math.ceil(seats / 2), low = seats - top;
  const wide = Math.max(56, top * 26 + 8), W = Math.max(112, wide + 8), x0 = (W - wide) / 2;
  const row = (n, y, from) => Array.from({ length: n }, (_, i) =>
    `<rect x="${x0 + (wide / n) * (i + .5) - 9}" y="${y}" width="18" height="13" rx="5" class="${from + i < taken ? "taken" : "seat"}"/>`).join("");
  return `<svg viewBox="0 0 ${W} 84" aria-hidden="true">${row(top, 5, 0)}${row(low, 66, top)}
    <rect x="${x0}" y="21" width="${wide}" height="42" rx="7" class="board"/></svg>`;
}

function renderList(tables, running, exploring) {
  const html = tables.map(t => `<li data-s="${esc(t.state)}">${tablePlan(t)}
    <div><b>${esc(t.name)}</b>
    <span>${t.state === "occupied" ? `${t.people == null ? "Occupée" : plural(t.people, "client")}${t.seats ? ` sur ${plural(t.seats, "place")}` : ""}` : `${STATES[t.state] || "Libre"}${t.seats ? `, ${plural(t.seats, "place")}` : ""}`}</span></div>
    <time>${t.state === "occupied" ? clock(t.duration_seconds) : ""}</time></li>`).join("")
    || `<li class="none">${exploring && running ? "Nouveau plan, recherche des tables…" : running ? "Aucune table repérée sur cette image. Ajoute-la dans « Corriger les tables »." : "Les tables s'afficheront ici dès que la salle sera analysée."}</li>`;
  el("tableList").innerHTML = html;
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
    const s = await (await fetch("/api/stats")).json();
    const on = s.running && s.frame_ready;
    const searching = Boolean(s.search);
    const tables = on && !searching ? s.tables || [] : [];
    const auto = s.model_mode === "auto";
    tables.forEach(t => { names[t.id] = t.name; });

    el("status").textContent = !s.running ? "Hors service" : searching ? "Recherche des tables" : "En direct";
    el("status").dataset.on = s.running;
    el("stopBtn").hidden = !s.running;
    el("startBtn").textContent = s.running ? "Relancer" : "Lancer";

    setFeed(on, auto);
    if (on) shapeScreen(s.source);
    el("drop").hidden = s.running;
    if (!s.running && s.error) say(s.error);
    el("search").hidden = !s.running || (on && !searching);
    if (searching) {
      el("searchText").textContent = s.search[1] === 100 ? `Première lecture de la vidéo, ${s.search[0]} %` : `Recherche des tables, image ${Math.min(s.search[0] + 1, s.search[1])} sur ${s.search[1]}`;
      el("searchBar").style.width = `${(s.search[0] / s.search[1]) * 100}%`;
    } else {
      el("searchText").textContent = "Ouverture de la source…";
      el("searchBar").style.width = "0";
    }

    // Les deux autres modes dessinent eux-mêmes leurs zones dans l'image.
    live = { tables, drawn: auto && view === "video" };
    el("overlay").toggleAttribute("hidden", !(on && live.drawn && tables.length));
    drawTables();
    const ready = on && !searching;
    ["panel", "legend"].forEach(id => { el(id).hidden = !(ready && auto && view === "video"); });
    el("tools").hidden = !ready;
    el("againBtn").hidden = !auto;

    const guests = s.seated ?? 0;
    const fill = s.seats ? Math.round((guests / s.seats) * 100) : 0;
    show("tables", ready ? `${s.occupied_tables || 0}/${s.total_tables || 0}` : "0/0");
    show("guests", !ready ? "0/0" : auto ? `${guests}/${s.seats || 0}` : "–");
    show("staff", ready ? s.staff ?? "–" : 0);
    const rate = !ready ? 0 : auto ? fill : Math.round(s.occupancy_rate || 0);
    show("rate", `${rate} %`);
    document.querySelectorAll('[data-k="bar"]').forEach(b => { b.style.width = `${Math.min(100, rate)}%`; });

    renderList(tables, ready, s.exploring);
    el("tech").textContent = ready
      ? [s.people != null && `${plural(s.people, "client visible", "clients visibles")}`,
         s.staff != null && `${plural(s.staff, "serveur", "serveurs")}`,
         `${Number(s.fps || 0).toFixed(0)} analyses par seconde`].filter(Boolean).join(", ") + "."
      : "";
    timeline = s.timeline || [];
    if (el("tip").hidden) renderChart();
  } catch (e) {
    console.log(e);
    el("status").textContent = "Serveur injoignable";
    el("status").dataset.on = false;
  } finally {
    refreshing = false;
  }
}

async function refreshHistory() {
  try {
    const h = await (await fetch("/api/history")).json();
    el("visits").textContent = h.daily?.visits || 0;
    el("avg").textContent = formatDuration(h.daily?.avg_duration);
    el("total").textContent = formatDuration(h.daily?.total_duration);
    renderSummary(h.by_table || []);
    el("history").innerHTML = h.items?.length
      ? h.items.map(x => `<tr><td>${esc(tableName(x.table_id))}</td><td>${when(x.started_at)}</td><td>${x.ended_at ? when(x.ended_at) : "À table"}</td><td>${x.duration_seconds == null ? "—" : formatDuration(x.duration_seconds)}</td></tr>`).join("")
      : '<tr><td colspan="4">Aucune visite enregistrée pour le moment.</td></tr>';
  } catch (e) {
    console.log(e);
  }
}

async function clearHistory() {
  if (!confirm("Supprimer tout l'historique des visites ?")) return;
  try {
    const r = await fetch("/api/history", { method: "DELETE" });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Erreur.");
    say(`${plural(d.deleted, "visite supprimée", "visites supprimées")}.`);
    refreshHistory();
  } catch (e) {
    say("Erreur : " + e.message);
  }
}

/* ---------- Config & Settings ---------- */
async function loadConfig() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    el("cfgMode").value = cfg.model_mode || "auto";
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
  const cfg = await (await fetch("/api/config")).json();
  editorTables = cfg.tables || [];
  renderEditorTableList();
  const video = el("source").value === "video" ? el("videoSelect").value : "";
  el("editorMsg").textContent = "Chargement de l'image…";
  const img = new Image();
  img.onload = () => {
    editorImg = img;
    canvas.width = img.naturalWidth || 960;
    canvas.height = img.naturalHeight || 540;
    el("editorEmpty").hidden = true;
    drawEditor();
    el("editorMsg").textContent = "Image chargée. Clique sur les coins d'une table pour l'ajouter.";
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
    ctx.fillStyle = "#0b0d0f";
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
    ctx.strokeStyle = "#ffb224";
    ctx.lineWidth = Math.max(2, W / 350);
    ctx.stroke();
    draftPoints.forEach(([x, y]) => {
      ctx.beginPath();
      ctx.arc(x * W, y * H, Math.max(5, W / 180), 0, Math.PI * 2);
      ctx.fillStyle = "#ffb224";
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
    seats: 4,
  });
  draftPoints = [];
  el("newTableName").value = "";
  renderEditorTableList();
  drawEditor();
  el("editorMsg").textContent = "Table ajoutée. Clique sur « Appliquer » pour l'enregistrer.";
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
    <li><b>${esc(t.name)}</b><label>Places <input type="number" min="1" max="30" value="${t.seats || 4}" data-seats="${i}"></label><button type="button" class="quiet" data-remove="${i}" aria-label="Retirer ${esc(t.name)}">Retirer</button></li>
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
    editorTables = JSON.parse(JSON.stringify(d.tables));
    refresh();
    renderEditorTableList();
    drawEditor();
    el("editorMsg").textContent = "Tables mises à jour.";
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
  againBtn: findAgain,
  clearBtn: clearHistory,
  loadFrameBtn: loadEditorFrame,
  undoBtn: undoEditorPoint,
  clearDraftBtn: clearDraft,
  finishBtn: finishDraftTable,
  saveTablesBtn: saveTables,
  saveSettingsBtn: saveSettings,
  heatBtn: () => {
    view = view === "video" ? "heat" : "video";
    el("heatBtn").setAttribute("aria-pressed", view === "heat");
    refresh();
  },
  fullBtn: () => (document.fullscreenElement ? document.exitFullscreen() : el("screen").requestFullscreen()),
}).forEach(([id, action]) => el(id).addEventListener("click", action));
document.addEventListener("fullscreenchange", () => {
  el("fullBtn").textContent = document.fullscreenElement ? "Quitter" : "Plein écran";
});
el("editorTableList").addEventListener("click", evt => {
  const i = evt.target.dataset.remove;
  if (i !== undefined) removeEditorTable(Number(i));
});
el("editorTableList").addEventListener("input", evt => {
  const i = evt.target.dataset.seats;
  if (i !== undefined) editorTables[Number(i)].seats = parseInt(evt.target.value, 10) || 4;
});
// Les quatre pages de l'application, choisies par l'adresse (#salle, #bilan…).
function openPage() {
  const pages = [...document.querySelectorAll(".page")];
  const page = pages.find(p => `#${p.id}` === location.hash) || pages[0];
  pages.forEach(p => { p.hidden = p !== page; });
  document.querySelectorAll(".tabs a").forEach(a => {
    if (a.hash === `#${page.id}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  scrollTo(0, 0);
  if (page.id === "zones") loadEditorFrame();
  if (page.id === "bilan") renderChart();
}
addEventListener("hashchange", openPage);
const screenBox = el("screen");
["dragover", "dragleave", "drop"].forEach(name => screenBox.addEventListener(name, evt => {
  evt.preventDefault();
  screenBox.classList.toggle("over", name === "dragover");
  if (name === "drop") importFile(evt.dataTransfer.files?.[0]);
}));
new ResizeObserver(() => {
  drawTables();
  renderChart();
}).observe(screenBox);

openPage();
sourceField();
loadVideos();
loadModels();
loadConfig();
setInterval(refresh, 600);
setInterval(refreshHistory, 3000);
refresh();
refreshHistory();
