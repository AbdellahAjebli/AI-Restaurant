// Plan de salle illustré, vu du dessus. Chaque table est placée d'après sa position dans l'image.
const RoomPlan = (() => {
  const C = {
    wine: "#470b1b", tileA: "#f4c4b8", tileB: "#eab0a2", linen: "#fffaf4", fold: "#ead9d2",
    tomato: "#e23d28", mustard: "#f2b632", mustardDark: "#cf9217", wood: "#8a3b22", woodDark: "#6b2a18",
    leaf: "#3f7d3a", leafLight: "#69a84f", steel: "#b9a9a8",
  };
  const SHIRTS = ["#2f5d8a", "#f2b632", "#3f7d3a", "#fffaf4", "#7b3f73", "#e88a6a", "#2b2230", "#5aa3a0"];
  const HAIR = ["#2a1712", "#6b3b1f", "#15100f", "#b9803f", "#4a2418", "#8c8580"];
  const LABELS = { free: "Libre", occupied: "Occupée", pending: "Installation", dirty: "À nettoyer", idle: "" };

  const text = s => String(s ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const circle = (x, y, r, fill, extra = "") => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}" fill="${fill}" ${extra}/>`;
  const rect = (x, y, w, h, r, fill, extra = "") => `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="${r.toFixed(1)}" fill="${fill}" ${extra}/>`;

  // Plus grand rayon permettant de ranger n tables en grille.
  function bestGrid(n, W, room, half) {
    let best = { R: 0, cols: 1, rows: n };
    for (let cols = 1; cols <= n; cols++) {
      const rows = Math.ceil(n / cols);
      if (W / cols < half * 2) break;
      const R = Math.min(W / cols / 3.3, (room / rows - 32) / 3.2, 74);
      if (R > best.R) best = { R, cols, rows };
    }
    return best;
  }

  // Répartit les tables dans la pièce en gardant leur disposition, sans chevauchement.
  function layout(tables, W, H) {
    const top = H * 0.15, n = tables.length;
    let half = 88, grid = bestGrid(n, W, H - top, half);
    const long = grid.R >= 30; // assez de place pour écrire l'état sous la table
    if (!long) { half = 46; grid = bestGrid(n, W, H - top, half); }
    const R = Math.max(12, grid.R * (n > 1 ? 0.9 : 1));
    const halfW = Math.max(R * 1.6, half), up = R * 1.6, down = R * 1.6 + 30;
    const area = { x0: halfW, x1: W - halfW, y0: top + up, y1: H - down };
    const centers = tables.map((t, i) => t.box
      ? [(t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2]
      : [((i % 3) + 0.5) / 3, (Math.floor(i / 3) + 0.5) / Math.ceil(n / 3)]);
    const spread = (k, a, b) => {
      const v = centers.map(c => c[k]), lo = Math.min(...v), hi = Math.max(...v);
      return c => a + (hi - lo > 0.12 ? (c[k] - lo) / (hi - lo) : c[k]) * (b - a);
    };
    // Une grande salle peu remplie garde de l'air sur les côtés.
    const inset = n <= 4 ? 0.08 * W : 0;
    const fx = spread(0, area.x0 + inset, area.x1 - inset), fy = spread(1, area.y0, area.y1);
    const pts = centers.map(c => ({ x: fx(c), y: fy(c) }));
    const dx = halfW * 2, dy = up + down;
    let settled = false;
    for (let pass = 0; pass < 200; pass++) {
      let moved = false;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        const a = pts[i], b = pts[j];
        const ox = dx - Math.abs(a.x - b.x), oy = dy - Math.abs(a.y - b.y);
        if (ox <= 0.5 || oy <= 0.5) continue;
        moved = true;
        if (ox / dx < oy / dy) {
          const s = (a.x <= b.x ? -1 : 1) * ox / 2; a.x += s; b.x -= s;
        } else {
          const s = (a.y <= b.y ? -1 : 1) * oy / 2; a.y += s; b.y -= s;
        }
      }
      pts.forEach(p => { p.x = clamp(p.x, area.x0, area.x1); p.y = clamp(p.y, area.y0, area.y1); });
      if (!moved) { settled = true; break; }
    }
    if (!settled) {
      // Salle trop dense pour garder les positions exactes : grille, dans le même ordre de lecture.
      const cw = W / grid.cols, ch = (H - top) / grid.rows;
      const byRow = pts.map((p, i) => i).sort((a, b) => centers[a][1] - centers[b][1]);
      for (let r = 0; r < grid.rows; r++) {
        byRow.slice(r * grid.cols, (r + 1) * grid.cols).sort((a, b) => centers[a][0] - centers[b][0])
          .forEach((i, c) => { pts[i] = { x: (c + 0.5) * cw, y: top + r * ch + up + (ch - up - down) / 2 }; });
      }
    }
    return { R, pts, long };
  }

  function floor(W, H) {
    const s = clamp(W / 14, 34, 64), c = H * 0.115;
    const jars = Array.from({ length: Math.max(1, Math.floor((W - 170) / 78)) }, (_, i) => {
      const x = 46 + i * 78, y = c * 0.46, r = c * 0.26;
      if (i % 3 === 0) return circle(x + 3, y + 4, r, C.woodDark) + circle(x, y, r, C.linen) + circle(x, y, r * 0.66, C.fold) + circle(x, y, r * 0.5, C.linen);
      if (i % 3 === 1) return [0, 1, 2].map(k => circle(x - 14 + k * 14 + 2, y + 3, r * 0.42, C.woodDark) + circle(x - 14 + k * 14, y, r * 0.42, [C.tomato, C.mustard, C.leaf][k]) + circle(x - 15 + k * 14, y - 1, r * 0.17, C.linen)).join("");
      return rect(x - 19, y - r * 0.7 + 4, 40, r * 1.5, 4, C.woodDark) + rect(x - 21, y - r * 0.7, 40, r * 1.5, 4, C.steel) + [0, 1, 2].map(k => circle(x - 12 + k * 12, y, 4, C.wine)).join("");
    }).join("");
    const plant = (x, y, r) => `<g transform="translate(${x} ${y})">${circle(r * 0.2, r * 0.25, r, C.wine, 'opacity=".22"')}${[0, 40, 80, 120, 160, 200, 240, 280, 320].map((a, i) =>
      `<path d="M0 0C${r * 0.5} ${-r * 0.4} ${r} ${-r * 0.3} ${r * 1.15} 0C${r} ${r * 0.3} ${r * 0.5} ${r * 0.4} 0 0" transform="rotate(${a})" fill="${i % 2 ? C.leaf : C.leafLight}"/>`).join("")}${circle(0, 0, r * 0.2, C.leaf)}</g>`;
    return `<defs>
      <pattern id="tiles" width="${s * 2}" height="${s * 2}" patternUnits="userSpaceOnUse" patternTransform="translate(0 ${c}) rotate(45)">
        <rect width="${s * 2}" height="${s * 2}" fill="${C.tileA}"/><rect width="${s}" height="${s}" fill="${C.tileB}"/><rect x="${s}" y="${s}" width="${s}" height="${s}" fill="${C.tileB}"/></pattern>
      <pattern id="gingham" width="16" height="16" patternUnits="userSpaceOnUse"><rect width="16" height="16" fill="${C.linen}"/><rect width="8" height="16" fill="${C.tomato}" opacity=".62"/><rect width="16" height="8" fill="${C.tomato}" opacity=".62"/></pattern>
      <radialGradient id="glow"><stop stop-color="#ffd76a" stop-opacity=".95"/><stop offset="1" stop-color="#ffd76a" stop-opacity="0"/></radialGradient>
      <linearGradient id="counter" x2="0" y2="1"><stop stop-color="#a44c2d"/><stop offset="1" stop-color="${C.wood}"/></linearGradient>
    </defs>
    <rect width="${W}" height="${H}" fill="url(#tiles)"/>
    <path d="M${W * 0.1} ${c}L${W * 0.36} ${c}L${W * 0.72} ${H}L${W * 0.36} ${H}ZM${W * 0.42} ${c}L${W * 0.54} ${c}L${W * 0.94} ${H}L${W * 0.8} ${H}Z" fill="#fff" opacity=".2"/>
    <rect y="${c}" width="${W}" height="${c * 0.22}" fill="${C.wine}" opacity=".22"/>
    <rect width="${W}" height="${c}" fill="url(#counter)"/><rect y="${c - 7}" width="${W}" height="7" fill="${C.woodDark}"/>${jars}
    ${plant(8, H - 8, clamp(W * 0.05, 24, 46))}${plant(W - 6, H - 6, clamp(W * 0.06, 28, 54))}`;
  }

  function chair(R) {
    return rect(-R * 0.3 + 3, -R * 1.5 + 5, R * 0.6, R * 0.62, R * 0.16, C.wine, 'opacity=".24"')
      + rect(-R * 0.3, -R * 1.42, R * 0.6, R * 0.56, R * 0.16, C.wood)
      + rect(-R * 0.34, -R * 1.52, R * 0.68, R * 0.17, R * 0.08, C.woodDark);
  }

  function guest(R, i) {
    const shirt = SHIRTS[i % SHIRTS.length], hair = HAIR[(i * 5 + 1) % HAIR.length];
    return `<ellipse cy="${-R * 1.2}" rx="${R * 0.36}" ry="${R * 0.2}" fill="${shirt}"/>
      <path d="M${-R * 0.3} ${-R * 1.18}L${-R * 0.2} ${-R * 0.9}M${R * 0.3} ${-R * 1.18}L${R * 0.2} ${-R * 0.9}" stroke="${shirt}" stroke-width="${R * 0.13}" stroke-linecap="round"/>
      ${circle(0, -R * 1.2, R * 0.19, hair)}${circle(-R * 0.05, -R * 1.25, R * 0.07, "#fff", 'opacity=".2"')}`;
  }

  const FOODS = [
    r => circle(0, 0, r * 0.72, "#e9a23b") + circle(0, 0, r * 0.58, C.tomato) + circle(-r * 0.2, -r * 0.15, r * 0.16, C.linen) + circle(r * 0.22, r * 0.1, r * 0.16, C.linen) + circle(0, r * 0.28, r * 0.1, C.leaf),
    r => circle(-r * 0.2, 0, r * 0.4, C.leaf) + circle(r * 0.2, -r * 0.15, r * 0.36, C.leafLight) + circle(r * 0.1, r * 0.25, r * 0.2, C.tomato),
    r => circle(0, 0, r * 0.55, C.mustard) + `<path d="M${-r * 0.35} 0q${r * 0.35} ${-r * 0.4} ${r * 0.7} 0M${-r * 0.3} ${r * 0.18}q${r * 0.3} ${-r * 0.3} ${r * 0.6} 0" fill="none" stroke="${C.mustardDark}" stroke-width="${r * 0.12}"/>` + circle(0, -r * 0.05, r * 0.2, C.tomato),
  ];

  function setting(R, state, i) {
    const r = R * 0.235, y = -R * 0.6;
    const cutlery = `<path d="M${-r * 1.4} ${y - r * 0.7}v${r * 1.4}M${r * 1.4} ${y - r * 0.7}v${r * 1.4}" stroke="${C.steel}" stroke-width="${Math.max(1.2, R * 0.035)}" stroke-linecap="round"/>`;
    const plate = circle(1.5, y + 2, r, C.wine, 'opacity=".22"') + circle(0, y, r, "#fff", `stroke="${C.fold}" stroke-width="1"`) + circle(0, y, r * 0.7, "#f7ece6");
    if (state === "occupied") {
      return cutlery + plate + `<g transform="translate(0 ${y})">${FOODS[i % 3](r)}</g>` + circle(r * 1.35, y + r * 1.15, r * 0.36, "#fff", 'opacity=".9"') + circle(r * 1.35, y + r * 1.15, r * 0.25, "#8e1530");
    }
    if (state === "dirty") {
      return `<g transform="rotate(${i % 2 ? 14 : -12} 0 ${y})">${plate}<path d="M${-r * 0.4} ${y + r * 0.1}q${r * 0.3} ${-r * 0.5} ${r * 0.7} ${-r * 0.1}" fill="none" stroke="${i % 2 ? C.tomato : C.wood}" stroke-width="${r * 0.24}" stroke-linecap="round" opacity=".75"/><path d="M${-r * 0.6} ${y + r * 0.7}L${r * 0.7} ${y - r * 0.5}" stroke="${C.steel}" stroke-width="${Math.max(1.4, R * 0.04)}" stroke-linecap="round"/></g>`
        + circle(r * 1.5, y + r * 0.9, R * 0.03, C.wood) + circle(-r * 1.3, y + r * 1.2, R * 0.025, C.wood);
    }
    return cutlery + plate + `<path d="M0 ${y - r * 0.55}L${r * 0.42} ${y + r * 0.42}H${-r * 0.42}Z" fill="${C.tomato}"/>`;
  }

  function centre(R, state) {
    if (state === "occupied") {
      return `<circle class="flame" r="${R * 0.62}" fill="url(#glow)"/>` + circle(0, 0, R * 0.13, "#fff") + circle(0, 0, R * 0.06, C.mustard);
    }
    if (state === "dirty") {
      return `<path d="M${-R * 0.2} ${R * 0.05}L${-R * 0.08} ${-R * 0.17}L${R * 0.1} ${-R * 0.08}L${R * 0.2} ${R * 0.09}L0 ${R * 0.18}Z" fill="#fff"/><path d="M${-R * 0.08} ${-R * 0.17}L0 ${R * 0.18}M${R * 0.1} ${-R * 0.08}L${-R * 0.2} ${R * 0.05}" stroke="${C.fold}" stroke-width="1.5"/>`;
    }
    if (state === "pending") {
      return `<g transform="rotate(-10)">${rect(-R * 0.27, -R * 0.19, R * 0.26, R * 0.38, 1, C.wine)}${rect(R * 0.01, -R * 0.19, R * 0.26, R * 0.38, 1, "#6d1a30")}</g>`;
    }
    return [0, 72, 144, 216, 288].map(a => `<circle cy="${-R * 0.09}" r="${R * 0.075}" fill="${C.mustard}" transform="rotate(${a})"/>`).join("") + circle(0, 0, R * 0.06, C.wood);
  }

  function table(t, R) {
    const state = t.state in LABELS ? t.state : "free";
    const known = Number.isFinite(t.people);
    const guests = known && state !== "idle" ? Math.min(t.people, 8) : 0;
    const seats = Math.max(4, guests);
    const angle = i => (i * 360) / seats;
    const seatsSvg = Array.from({ length: seats }, (_, i) =>
      `<g transform="rotate(${angle(i)})">${chair(R)}${i < guests ? guest(R, i + t.seed) : ""}</g>`).join("");
    const cloth = state === "occupied" ? "url(#gingham)" : state === "dirty" ? C.mustard : C.linen;
    const edge = state === "occupied" ? C.tomato : state === "dirty" ? C.mustardDark : C.fold;
    // Au-delà de quatre convives les assiettes se touchent : on les réduit.
    const k = seats > 6 ? 0.72 : seats > 4 ? 0.85 : 1;
    const plates = Array.from({ length: seats }, (_, i) =>
      `<g transform="rotate(${angle(i)}) translate(0 ${-R * 0.6 * (1 - k)}) scale(${k})">${setting(R, state, i + t.seed)}</g>`).join("");
    return `${seatsSvg}${circle(R * 0.1, R * 0.14, R, C.wine, 'opacity=".28"')}${circle(0, 0, R, cloth, `stroke="${edge}" stroke-width="${Math.max(2, R * 0.05)}"`)}${plates}${centre(R, state)}
      ${state === "pending" ? `<circle class="ring" r="${R * 1.08}" fill="none" stroke="${C.wine}" stroke-width="3" stroke-dasharray="7 7"/>` : ""}`;
  }

  let last = "", placed = null, placedFor = "";
  function draw(svg, tables, idle) {
    const W = svg.clientWidth, H = svg.clientHeight;
    if (!W || !H) return;
    const items = tables.map((t, i) => ({ ...t, seed: i * 2, state: idle ? "idle" : t.state }));
    const key = JSON.stringify([W, H, items.map(t => [t.id, t.name, t.state, t.people])]);
    // La position ne bouge que si la liste des tables change, pas à chaque image.
    const placeKey = JSON.stringify([W, H, items.map(t => t.id), idle]);
    if (key === last) return;
    last = key;
    if (placeKey !== placedFor) { placed = items.length ? layout(items, W, H) : null; placedFor = placeKey; }
    const order = items.map((t, i) => i).sort((a, b) => placed.pts[a].y - placed.pts[b].y);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = floor(W, H) + order.map(i => {
      const t = items[i], p = placed.pts[i], R = placed.R;
      const max = placed.long ? 14 : 10;
      const name = t.name.length > max ? `${t.name.slice(0, max - 1)}…` : t.name;
      const label = placed.long && LABELS[t.state] ? `${name}, ${LABELS[t.state].toLowerCase()}` : name;
      const w = label.length * 6.7 + 18;
      return `<g transform="translate(${p.x.toFixed(1)} ${p.y.toFixed(1)})">${table(t, R)}
        <g transform="translate(0 ${R * 1.6 + 13})">${rect(-w / 2, -13, w, 26, 13, C.wine)}<text text-anchor="middle" y="4.5" fill="#fff" font-size="13" font-weight="600">${text(label)}</text></g></g>`;
    }).join("");
    const count = s => items.filter(t => t.state === s).length;
    svg.setAttribute("aria-label", idle || !items.length ? "Plan de la salle vu du dessus"
      : `Plan de la salle : ${count("occupied")} occupée(s), ${count("free")} libre(s), ${count("dirty")} à nettoyer`);
  }
  return { draw, LABELS };
})();
