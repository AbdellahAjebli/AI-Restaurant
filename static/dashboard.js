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

let editorTables = [];
let draftPoints = [];
let editorImg = null;

function sourceField() {
  const t = el("source").value;
  const videoLabel = el("videoSelectLabel");
  const valueLabel = el("valueLabel");
  const v = el("value");

  if (t === "video") {
    videoLabel.hidden = false;
    valueLabel.hidden = true;
  } else {
    videoLabel.hidden = true;
    valueLabel.hidden = false;
    valueLabel.childNodes[0].textContent = t === "webcam" ? "Index webcam" : "URL du flux téléphone";
    v.value = t === "webcam" ? "0" : "";
    v.placeholder = t === "phone" ? "http://adresse-ip:port/video" : "0";
  }
}

el("source").addEventListener("change", sourceField);

async function loadVideos(selectPath = "") {
  try {
    const r = await fetch("/api/videos");
    const d = await r.json();
    const sel = el("videoSelect");
    const prev = selectPath || sel.value;
    sel.innerHTML = (d.videos || []).map(p => `<option value="${esc(p)}">${esc(p)}</option>`).join("")
      || '<option value="data/restaurant.mp4">data/restaurant.mp4</option>';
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
  el("uploadStatus").textContent = `Import de ${file.name} en cours…`;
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
    el("uploadStatus").textContent = `Vidéo importée : ${d.path} (${(d.size / 1048576).toFixed(1)} Mo)`;
  } catch (e) {
    el("uploadStatus").textContent = `Erreur : ${e.message}`;
  } finally {
    evt.target.value = "";
  }
});

async function start() {
  const kind = el("source").value;
  const val = kind === "video" ? el("videoSelect").value : el("value").value;
  el("message").textContent = "Démarrage…";
  el("videoMessage").textContent = "Connexion à la source et chargement du modèle…";
  el("videoMessage").hidden = false;
  el("heatMessage").textContent = "Préparation de la heatmap…";
  el("heatMessage").hidden = false;
  try {
    const r = await fetch("/api/source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type: kind, value: val }),
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Impossible de démarrer.");
    el("message").textContent = d.message;
  } catch (e) {
    el("message").textContent = "Erreur : " + e.message;
    el("videoMessage").textContent = e.message;
    el("videoMessage").hidden = false;
  }
}

async function stop() {
  try {
    const r = await fetch("/api/stop", { method: "POST" });
    if (!r.ok) throw Error("Impossible d'arrêter l'analyse.");
    el("message").textContent = "Analyse arrêtée. Sessions enregistrées proprement.";
    refresh();
  } catch (e) {
    el("message").textContent = "Erreur : " + e.message;
  }
}

function renderChart(timeline) {
  const svg = el("occupancyChart");
  const empty = el("chartEmpty");
  if (!timeline || timeline.length < 2) {
    svg.innerHTML = "";
    empty.hidden = false;
    return;
  }
  empty.hidden = true;
  const W = 600, H = 180, padL = 34, padR = 12, padT = 14, padB = 26;
  const iw = W - padL - padR, ih = H - padT - padB;
  const grid = [0, 25, 50, 75, 100].map(v => {
    const y = padT + ih - (v / 100) * ih;
    return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#26364e" stroke-dasharray="4 4"/>
            <text x="4" y="${y + 4}" fill="#9aa9bd" font-size="11">${v}%</text>`;
  }).join("");

  const pts = timeline.map((p, i) => {
    const x = padL + (i / (timeline.length - 1)) * iw;
    const y = padT + ih - (Math.max(0, Math.min(100, p.rate || 0)) / 100) * ih;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const area = `${padL},${padT + ih} ${pts.join(" ")} ${padL + iw},${padT + ih}`;
  const firstT = esc(timeline[0].t || "");
  const lastT = esc(timeline[timeline.length - 1].t || "");

  svg.innerHTML = `
    ${grid}
    <polygon points="${area}" fill="rgba(55, 214, 163, 0.16)" />
    <polyline points="${pts.join(" ")}" fill="none" stroke="#37d6a3" stroke-width="2.5" stroke-linejoin="round" />
    <text x="${padL}" y="${H - 6}" fill="#9aa9bd" font-size="11">${firstT}</text>
    <text x="${W - padR}" y="${H - 6}" text-anchor="end" fill="#9aa9bd" font-size="11">${lastT}</text>
  `;
}

function renderSummary(byTable) {
  const box = el("tableSummary");
  if (!byTable || !byTable.length) {
    box.innerHTML = '<p class="hint">Pas encore de statistiques par table.</p>';
    return;
  }
  const maxDur = Math.max(...byTable.map(x => x.total_duration || 0), 1);
  box.innerHTML = byTable.slice(0, 6).map(row => {
    const pct = Math.round(((row.total_duration || 0) / maxDur) * 100);
    return `<div class="bar-row">
      <div class="bar-head">
        <span><b>${esc(row.table_id)}</b> (${row.visits} visite(s))</span>
        <span>${formatDuration(row.total_duration)} · moy. ${formatDuration(row.avg_duration)}</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
    </div>`;
  }).join("");
}

async function refresh() {
  try {
    const s = await (await fetch("/api/stats")).json();
    const countsPeople = s.model_mode !== "table_states";
    el("people").textContent = countsPeople ? (s.people || 0) : "—";
    el("uniquePeople").textContent = countsPeople ? `IDs uniques : ${s.unique_people || 0}` : "Non compté dans ce mode";
    el("busy").textContent = s.occupied_tables || 0;
    el("totalTables").textContent = `Sur ${s.total_tables || 0} table(s)`;
    el("free").textContent = s.free_tables || 0;
    el("dirtyInfo").textContent = `À nettoyer : ${s.dirty_tables || 0}`;
    el("rate").textContent = `${s.occupancy_rate || 0}%`;
    el("fps").textContent = Number(s.fps || 0).toFixed(1);
    el("deviceInfo").textContent = `Matériel : ${s.device || "cpu"}`;
    el("modeBadge").textContent = s.model_mode === "table_states" ? "États des tables (best.pt)" : "Personnes + Zones";

    const st = el("status");
    st.textContent = s.running ? "● Analyse active" : "● Déconnecté";
    st.style.color = s.running ? "#37d6a3" : "#9aa9bd";

    if (s.error) {
      el("message").textContent = s.error;
      el("videoMessage").textContent = s.error;
      el("videoMessage").hidden = false;
      el("heatMessage").textContent = s.error;
      el("heatMessage").hidden = false;
    } else if (s.running && !s.frame_ready) {
      el("videoMessage").textContent = "Chargement de la première image…";
      el("videoMessage").hidden = false;
      el("heatMessage").hidden = false;
    } else if (s.running && s.frame_ready) {
      el("videoMessage").hidden = true;
      el("heatMessage").hidden = true;
    } else {
      el("videoMessage").textContent = "Analyse arrêtée. Démarre l'analyse pour afficher la vidéo.";
      el("videoMessage").hidden = false;
      el("heatMessage").textContent = "Heatmap disponible pendant l'analyse.";
      el("heatMessage").hidden = false;
    }

    el("tables").innerHTML = (s.tables || []).length
      ? s.tables.map(t => {
          let cls = "free", label = "LIBRE";
          if (t.state === "occupied" || t.occupied) {
            cls = "busy";
            label = `OCCUPÉE (${formatDuration(t.duration_seconds)})`;
          } else if (t.state === "dirty") {
            cls = "warn";
            label = "À NETTOYER";
          } else if (t.state === "pending" || t.pending) {
            cls = "warn";
            label = `CONFIRMATION (${t.duration_seconds || 0}s)`;
          }
          return `<div class="table-card">
            <div><b>${esc(t.name)}</b><br><small>${t.people == null ? "État lu par le modèle" : `${t.people} personne(s)`}</small></div>
            <span class="${cls}">${label}</span>
          </div>`;
        }).join("")
      : '<p class="hint">Aucune table détectée ou configurée.</p>';

    renderChart(s.timeline || []);

    const h = await (await fetch("/api/history")).json();
    el("visits").textContent = h.daily?.visits || 0;
    el("avg").textContent = formatDuration(h.daily?.avg_duration || 0);
    el("total").textContent = formatDuration(h.daily?.total_duration || 0);
    renderSummary(h.by_table || []);

    el("history").innerHTML = h.items?.length
      ? h.items.map(x => `<tr>
          <td>${esc(x.table_id)}</td>
          <td>${esc(x.started_at)}</td>
          <td>${x.ended_at ? esc(x.ended_at) : '<span class="warn">En cours</span>'}</td>
          <td>${x.duration_seconds ?? "—"}</td>
        </tr>`).join("")
      : '<tr><td colspan="4">Aucune donnée.</td></tr>';
  } catch (e) {
    console.log(e);
  }
}

async function clearHistory() {
  if (!confirm("Supprimer tout l'historique des sessions ?")) return;
  try {
    const r = await fetch("/api/history", { method: "DELETE" });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Erreur.");
    el("message").textContent = `${d.deleted} session(s) supprimée(s).`;
    refresh();
  } catch (e) {
    el("message").textContent = "Erreur : " + e.message;
  }
}

/* ---------- Config & Settings ---------- */
async function loadConfig() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    editorTables = JSON.parse(JSON.stringify(cfg.tables || []));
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
      loop_video: el("cfgLoop").checked,
    };
    const r = await fetch("/api/config/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.detail || "Erreur de sauvegarde.");
    el("settingsMsg").textContent = "Paramètres enregistrés et appliqués en direct !";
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
    ctx.fillStyle = "rgba(55, 214, 163, 0.2)";
    ctx.fill();
    ctx.strokeStyle = "#37d6a3";
    ctx.lineWidth = Math.max(2, W / 350);
    ctx.stroke();

    const lx = poly[0][0] * W;
    const ly = Math.max(20, poly[0][1] * H - 6);
    ctx.font = `bold ${Math.max(14, Math.round(W / 55))}px Arial`;
    ctx.fillStyle = "#0b1220";
    ctx.fillText(t.name || `Table ${idx + 1}`, lx + 2, ly + 2);
    ctx.fillStyle = "#37d6a3";
    ctx.fillText(t.name || `Table ${idx + 1}`, lx, ly);
  });

  if (draftPoints.length > 0) {
    ctx.beginPath();
    draftPoints.forEach(([x, y], i) => {
      if (i === 0) ctx.moveTo(x * W, y * H);
      else ctx.lineTo(x * W, y * H);
    });
    ctx.strokeStyle = "#ffbe3b";
    ctx.lineWidth = Math.max(2, W / 350);
    ctx.stroke();
    draftPoints.forEach(([x, y]) => {
      ctx.beginPath();
      ctx.arc(x * W, y * H, Math.max(5, W / 180), 0, Math.PI * 2);
      ctx.fillStyle = "#ffbe3b";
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
    box.innerHTML = '<p class="hint">Aucune table configurée.</p>';
    return;
  }
  box.innerHTML = editorTables.map((t, i) => `
    <div class="editor-item">
      <span><b>${esc(t.name)}</b> <small>(${esc(t.id)} · ${t.polygon.length} pts)</small></span>
      <button class="danger" onclick="removeEditorTable(${i})">Suppr.</button>
    </div>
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
    editorTables = d.tables;
    renderEditorTableList();
    drawEditor();
    el("editorMsg").textContent = "Zones enregistrées dans config.json et appliquées en direct !";
  } catch (e) {
    el("editorMsg").textContent = "Erreur : " + e.message;
  }
}

/* ---------- Boot ---------- */
sourceField();
loadVideos();
loadModels();
loadConfig();
loadEditorFrame();
setInterval(refresh, 1200);
refresh();
