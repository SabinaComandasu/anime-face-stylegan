"use strict";

/* ---------------- icons (24 x 24, drawn with the text color) ---------------- */
const ICON_PATHS = {
  dice: '<rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="8.5" cy="8.5" r="1.3" fill="currentColor"/><circle cx="15.5" cy="15.5" r="1.3" fill="currentColor"/><circle cx="15.5" cy="8.5" r="1.3" fill="currentColor"/><circle cx="8.5" cy="15.5" r="1.3" fill="currentColor"/><circle cx="12" cy="12" r="1.3" fill="currentColor"/>',
  chevL: '<path d="M15 5l-7 7 7 7"/>',
  chevR: '<path d="M9 5l7 7-7 7"/>',
  heart: '<path d="M12 20s-7.5-4.6-7.5-10.2A4.3 4.3 0 0 1 12 7.4a4.3 4.3 0 0 1 7.5 2.4C19.5 15.4 12 20 12 20z"/>',
  download: '<path d="M12 4v11m-5-5 5 5 5-5M5 20h14"/>',
  link: '<path d="M10 14a4.5 4.5 0 0 0 6.4 0l3-3a4.5 4.5 0 0 0-6.4-6.4l-1.2 1.2"/><path d="M14 10a4.5 4.5 0 0 0-6.4 0l-3 3a4.5 4.5 0 0 0 6.4 6.4l1.2-1.2"/>',
  target: '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="1" fill="currentColor"/>',
  blend: '<circle cx="9" cy="12" r="6"/><circle cx="15" cy="12" r="6"/>',
  sliders: '<path d="M4 7h9m4 0h3M4 17h3m4 0h9"/><circle cx="15" cy="7" r="2.2"/><circle cx="9" cy="17" r="2.2"/>',
  grid: '<rect x="4" y="4" width="7" height="7" rx="1.5"/><rect x="13" y="4" width="7" height="7" rx="1.5"/><rect x="4" y="13" width="7" height="7" rx="1.5"/><rect x="13" y="13" width="7" height="7" rx="1.5"/>',
  sparkles: '<path d="M10 3l1.8 5.2L17 10l-5.2 1.8L10 17l-1.8-5.2L3 10l5.2-1.8z"/><path d="M18 14l.9 2.1L21 17l-2.1.9L18 20l-.9-2.1L15 17l2.1-.9z"/>',
  film: '<rect x="3" y="5" width="18" height="14" rx="2.5"/><path d="M10 9.2v5.6l4.6-2.8z" fill="currentColor"/>',
  shuffle: '<path d="M4 7h3.5c4 0 5 10 9 10H20m0 0-2.5-2.5M20 17l-2.5 2.5M4 17h3.5c1.4 0 2.4-1.2 3.2-2.8M20 7h-3.5c-1.4 0-2.4 1.2-3.2 2.8M20 7l-2.5-2.5M20 7l-2.5 2.5"/>',
  image: '<rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="9" cy="10" r="1.8"/><path d="M21 16l-5-5-9 9"/>',
  trash: '<path d="M4 7h16M9 7V4.5h6V7M6.5 7l1 13h9l1-13"/>',
  x: '<path d="M6 6l12 12M18 6 6 18"/>',
  user: '<circle cx="12" cy="8.5" r="4"/><path d="M4.5 20.5c.8-4 3.8-6 7.5-6s6.7 2 7.5 6"/>',
  pen: '<path d="M14.5 5.5l4 4L9 19H5v-4z"/><path d="M12.5 7.5l4 4"/>',
};
const icon = (name) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON_PATHS[name] || ""}</svg>`;
function paintIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach((el) => {
    if (!el.firstChild || el.tagName === "I" || el.classList.contains("ic") || el.classList.contains("icon-btn")) {
      if (!el.querySelector("svg")) el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon));
    }
  });
}

/* ---------------- state ---------------- */
const $ = (id) => document.getElementById(id);
const GOOD_SEEDS = [31, 14, 38, 9, 12, 17, 40, 44];
const DEFAULT = { seed: 31, psi: 0.7, seed2: 14, mix: "none", e: [0, 0, 0, 0, 0, 0], v: 0 };
let S = { ...DEFAULT, e: [...DEFAULT.e] };
let DIRS = [];
const rand = () => Math.floor(Math.random() * 100000);
const clampSeed = (n) => Math.max(0, Math.min(99999, Math.round(Number(n) || 0)));

function query(s, extra = {}) {
  const p = new URLSearchParams({
    seed: s.seed, psi: s.psi, seed2: s.seed2, mix: s.mix,
    e: s.e.map((x) => +(+x).toFixed(2)).join(","), var: s.v || 0, ...extra,
  });
  return p.toString();
}
const faceUrl = (s, size = 512) => `/api/face?${query(s, { size })}`;
const plainUrl = (seed, psi, size = 192) => faceUrl({ ...DEFAULT, seed, psi, e: [0, 0, 0, 0, 0, 0] }, size);
const isEdited = (s) => s.e.some((x) => +x !== 0) || s.mix !== "none" || s.v;

function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (!h.has("seed")) return;
  S.seed = clampSeed(h.get("seed"));
  S.psi = Math.max(0, Math.min(1.2, +h.get("psi") || DEFAULT.psi));
  S.seed2 = clampSeed(h.get("b") ?? DEFAULT.seed2);
  S.mix = ["none", "coarse", "middle", "fine"].includes(h.get("mix")) ? h.get("mix") : "none";
  const e = (h.get("e") || "").split(",").map(Number);
  S.e = DEFAULT.e.map((_, i) => (Number.isFinite(e[i]) ? Math.max(-5, Math.min(5, e[i])) : 0));
  S.v = +h.get("v") || 0;
}
function writeHash() {
  const h = new URLSearchParams({ seed: S.seed, psi: S.psi, b: S.seed2, mix: S.mix, e: S.e.join(","), v: S.v || 0 });
  history.replaceState(null, "", "#" + h.toString());
}

/* ---------------- rendering ---------------- */
let renderTimer = null, renderToken = 0;
function render({ remember = true } = {}) {
  syncControls();
  writeHash();
  clearTimeout(renderTimer);
  renderTimer = setTimeout(() => loadMain(remember), 40);
}
function loadMain(remember) {
  const token = ++renderToken;
  const url = faceUrl(S);
  const frame = $("frame");
  frame.classList.add("loading");
  const img = new Image();
  img.onload = () => {
    if (token !== renderToken) return;
    $("face").src = url;
    $("pipe-face").setAttribute("href", url);
    frame.classList.remove("loading");
    if (remember) pushHistory();
  };
  img.onerror = () => frame.classList.remove("loading");
  img.src = url;
  $("download").href = faceUrl(S, +$("dl-size").value);
  $("download").download = `anime-face-seed${S.seed}${isEdited(S) ? "-edited" : ""}.png`;
  $("badge-text").textContent = `Seed ${S.seed}` + (isEdited(S) ? " · edited" : "");
  updateSaveBtn();
  if (activeTab === "variations") fillVariations();
  if (activeTab === "morph") fillMorphEnds();
}

function setPct(el) {
  const p = ((el.value - el.min) / (el.max - el.min)) * 100;
  el.style.setProperty("--p", p + "%");
  el.style.setProperty("--a", Math.min(p, 50) + "%");
  el.style.setProperty("--b", Math.max(p, 50) + "%");
}

function syncControls() {
  $("seed").value = S.seed;
  $("seed-big").textContent = S.seed;
  $("psi").value = S.psi;
  setPct($("psi"));
  $("psi-out").textContent = "ψ " + (+S.psi).toFixed(2);
  $("psi-dot").setAttribute("cx", 22 + (256 * Math.min(S.psi, 1.2)) / 1.2);
  $("seed2").value = S.seed2;
  $("face-b").src = plainUrl(S.seed2, S.psi, 176);
  document.querySelectorAll("#mix button").forEach((b) => b.classList.toggle("on", b.dataset.mix === S.mix));
  document.querySelectorAll(".edit input").forEach((el, i) => {
    el.value = S.e[i];
    setPct(el);
    el.closest(".edit").querySelector("output").textContent = (S.e[i] > 0 ? "+" : "") + (+S.e[i]).toFixed(1);
  });
  document.querySelectorAll(".pick").forEach((p) => p.classList.toggle("on", +p.dataset.seed === S.seed && !isEdited(S)));
}

/* ---------------- recent history ---------------- */
const recent = [];
function pushHistory() {
  const key = query(S);
  if (recent[0] && recent[0].key === key) return;
  const i = recent.findIndex((r) => r.key === key);
  if (i >= 0) recent.splice(i, 1);
  recent.unshift({ key, state: JSON.parse(JSON.stringify(S)) });
  recent.length = Math.min(recent.length, 10);
  $("history").innerHTML = "";
  recent.forEach((r) => {
    const im = document.createElement("img");
    im.src = faceUrl(r.state, 96);
    im.alt = `Seed ${r.state.seed}`;
    im.title = `Seed ${r.state.seed}`;
    im.onclick = () => { S = JSON.parse(JSON.stringify(r.state)); render({ remember: false }); };
    $("history").appendChild(im);
  });
}

/* ---------------- collection (saved in localStorage) ---------------- */
const COL_KEY = "animeFaceStudio.collection";
const loadCol = () => { try { return JSON.parse(localStorage.getItem(COL_KEY)) || []; } catch { return []; } };
const saveCol = (c) => localStorage.setItem(COL_KEY, JSON.stringify(c));
const inCol = () => loadCol().findIndex((c) => query(c) === query(S));

function updateSaveBtn() {
  const saved = inCol() >= 0;
  $("save").classList.toggle("saved", saved);
  $("save").lastChild.textContent = saved ? "Saved" : "Save";
}
function toggleSave() {
  const c = loadCol(), i = inCol();
  if (i >= 0) { c.splice(i, 1); toast("Removed from your collection"); }
  else { c.unshift(JSON.parse(JSON.stringify(S))); toast("Saved to your collection"); }
  saveCol(c);
  updateSaveBtn();
  fillCollection();
}
function fillCollection() {
  const c = loadCol();
  $("col-count").textContent = c.length;
  $("col-empty").classList.toggle("hide", c.length > 0);
  $("export-sheet").disabled = !c.length;
  const box = $("collection");
  box.innerHTML = "";
  c.forEach((s, i) => {
    const t = tile(faceUrl(s, 256), `Seed ${s.seed}${isEdited(s) ? " ·" : ""}`, () => { S = JSON.parse(JSON.stringify(s)); render(); scrollTo({ top: 0, behavior: "smooth" }); });
    const x = document.createElement("button");
    x.className = "x"; x.title = "Remove"; x.innerHTML = icon("x");
    x.onclick = (ev) => { ev.stopPropagation(); const cc = loadCol(); cc.splice(i, 1); saveCol(cc); fillCollection(); updateSaveBtn(); };
    t.appendChild(x);
    box.appendChild(t);
  });
}
async function exportSheet() {
  const c = loadCol();
  if (!c.length) return;
  const size = 256, gap = 16, cols = Math.min(c.length, 6), rows = Math.ceil(c.length / cols);
  const cv = document.createElement("canvas");
  cv.width = cols * size + (cols + 1) * gap;
  cv.height = rows * (size + 30) + (rows + 1) * gap;
  const g = cv.getContext("2d");
  g.fillStyle = "#15132E"; g.fillRect(0, 0, cv.width, cv.height);
  g.font = "600 16px Segoe UI, sans-serif"; g.fillStyle = "#A9A5D6"; g.textAlign = "center";
  const imgs = await Promise.all(c.map((s) => new Promise((res) => { const im = new Image(); im.onload = () => res(im); im.src = faceUrl(s, size); })));
  imgs.forEach((im, i) => {
    const x = gap + (i % cols) * (size + gap), y = gap + Math.floor(i / cols) * (size + 30 + gap);
    g.drawImage(im, x, y, size, size);
    g.fillText(`Seed ${c[i].seed}${isEdited(c[i]) ? " (edited)" : ""}`, x + size / 2, y + size + 22);
  });
  const a = document.createElement("a");
  a.href = cv.toDataURL("image/png"); a.download = "anime-face-collection.png"; a.click();
  toast("Collection exported");
}

/* ---------------- tools tabs ---------------- */
let activeTab = "discover";
function tile(src, label, onClick) {
  const d = document.createElement("div");
  d.className = "tile";
  d.innerHTML = `<img alt="${label}" loading="lazy" src="${src}"><span>${label}</span>`;
  d.onclick = onClick;
  return d;
}
let discoverSeeds = [];
function fillDiscover(reshuffle) {
  if (reshuffle || !discoverSeeds.length) discoverSeeds = Array.from({ length: 12 }, rand);
  const box = $("discover");
  box.innerHTML = "";
  discoverSeeds.forEach((seed) =>
    box.appendChild(tile(plainUrl(seed, S.psi, 256), `Seed ${seed}`, () => {
      S = { ...DEFAULT, seed, psi: S.psi, seed2: S.seed2, e: [0, 0, 0, 0, 0, 0] };
      render(); scrollTo({ top: 0, behavior: "smooth" });
    })));
}
let varBase = 1;
function fillVariations() {
  const box = $("variations");
  box.innerHTML = "";
  for (let k = 0; k < 12; k++) {
    const v = varBase + k;
    const s = { ...JSON.parse(JSON.stringify(S)), v };
    box.appendChild(tile(faceUrl(s, 256), `Variation ${k + 1}`, () => { S = s; render(); scrollTo({ top: 0, behavior: "smooth" }); }));
  }
}
function fillMorphEnds() {
  $("morph-a").src = faceUrl({ ...S, mix: "none", v: 0 }, 240);
  $("morph-b").src = faceUrl({ ...S, seed: S.seed2, mix: "none", v: 0 }, 240);
  $("morph-a-seed").textContent = "· seed " + S.seed;
  $("morph-b-seed").textContent = "· seed " + S.seed2;
}
function makeMorph() {
  const url = `/api/morph?${new URLSearchParams({ seed: S.seed, seed_b: S.seed2, psi: S.psi, e: S.e.join(","), frames: 28, size: 256 })}`;
  const btn = $("make-morph");
  btn.disabled = true; btn.lastChild.textContent = "Drawing frames…";
  const gif = $("morph-gif");
  gif.onload = () => {
    btn.disabled = false; btn.lastChild.textContent = "Make animation";
    $("dl-morph").hidden = false;
    $("dl-morph").href = url;
    $("dl-morph").download = `anime-face-morph-${S.seed}-to-${S.seed2}.gif`;
  };
  gif.src = url;
}
function openTab(name) {
  activeTab = name;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("on", p.id === "tab-" + name));
  if (name === "discover") fillDiscover(false);
  if (name === "variations") fillVariations();
  if (name === "morph") fillMorphEnds();
  if (name === "collection") fillCollection();
}

/* ---------------- misc ---------------- */
let toastTimer;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 1800);
}
async function copyLink() {
  const url = location.href;
  try { await navigator.clipboard.writeText(url); toast("Link copied: it recreates this exact face"); }
  catch { prompt("Copy this link:", url); }
}

/* ---------------- setup ---------------- */
function buildEdits() {
  const box = $("edits");
  DIRS.forEach((d, i) => {
    const el = document.createElement("div");
    el.className = "edit";
    el.innerHTML = `
      <div class="edit-top"><b>${d.name}</b><output>0.0</output></div>
      <input type="range" min="-4" max="4" step="0.25" value="0" aria-label="${d.name}">
      <div class="edit-ends"><span>${d.low}</span><span>${d.high}</span></div>`;
    const input = el.querySelector("input");
    input.addEventListener("input", () => { S.e[i] = +input.value; render(); });
    input.addEventListener("dblclick", () => { S.e[i] = 0; render(); });
    box.appendChild(el);
  });
}
function buildPicks() {
  const box = $("picks");
  GOOD_SEEDS.forEach((seed) => {
    const b = document.createElement("button");
    b.className = "pick"; b.dataset.seed = seed;
    b.innerHTML = `<img alt="" src="${plainUrl(seed, 0.7, 64)}">${seed}`;
    b.onclick = () => { S = { ...DEFAULT, seed, seed2: S.seed2, e: [0, 0, 0, 0, 0, 0] }; render(); };
    box.appendChild(b);
  });
}
function chips(info) {
  const items = [
    ["Model", "StyleGAN"],
    ["Size", `${info.params_m ?? "5.6"} M parameters`],
    ["FID", info.fid ? (+info.fid).toFixed(1) : "37.4"],
    ["Output", `${info.resolution} × ${info.resolution} px`],
  ];
  $("model-chips").innerHTML = items.map(([k, v]) => `<span class="chip">${k} <b>${v}</b></span>`).join("");
}

function bind() {
  const setSeed = (n) => { S.seed = clampSeed(n); S.v = 0; render(); };
  $("prev").onclick = () => setSeed(S.seed - 1);
  $("next").onclick = () => setSeed(S.seed + 1);
  $("random").onclick = $("random2").onclick = () => setSeed(rand());
  $("seed").addEventListener("change", (e) => setSeed(e.target.value));
  $("psi").addEventListener("input", (e) => { S.psi = +e.target.value; render(); if (activeTab === "discover") fillDiscover(false); });
  $("seed2").addEventListener("change", (e) => { S.seed2 = clampSeed(e.target.value); render(); });
  $("random-b").onclick = () => { S.seed2 = rand(); if (S.mix === "none") S.mix = "coarse"; render(); };
  document.querySelectorAll("#mix button").forEach((b) => (b.onclick = () => { S.mix = b.dataset.mix; render(); }));
  $("reset-edits").onclick = () => { S.e = [0, 0, 0, 0, 0, 0]; S.v = 0; render(); };
  $("save").onclick = toggleSave;
  $("share").onclick = copyLink;
  $("dl-size").onchange = () => { $("download").href = faceUrl(S, +$("dl-size").value); };
  document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => openTab(t.dataset.tab)));
  $("shuffle").onclick = () => fillDiscover(true);
  $("more-var").onclick = () => { varBase += 12; fillVariations(); };
  $("make-morph").onclick = makeMorph;
  $("export-sheet").onclick = exportSheet;
  $("clear-col").onclick = () => { if (confirm("Remove all saved faces?")) { saveCol([]); fillCollection(); updateSaveBtn(); } };
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input[type=number], select, textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "ArrowLeft" && !e.target.matches("input[type=range]")) { e.preventDefault(); setSeed(S.seed - 1); }
    else if (e.key === "ArrowRight" && !e.target.matches("input[type=range]")) { e.preventDefault(); setSeed(S.seed + 1); }
    else if (e.key === " " && !e.target.matches("button, a")) { e.preventDefault(); setSeed(rand()); }
    else if (e.key.toLowerCase() === "s") toggleSave();
  });
}

async function init() {
  paintIcons();
  const info = await fetch("/api/info").then((r) => r.json());
  DIRS = info.directions;
  chips(info);
  buildEdits();
  buildPicks();
  readHash();
  bind();
  render();
  fillDiscover(true);
  fillCollection();
  const tab = new URLSearchParams(location.search).get("tab");
  if (tab && document.getElementById("tab-" + tab)) openTab(tab);
  if (tab === "morph" && new URLSearchParams(location.search).has("play")) makeMorph();
}
init();
