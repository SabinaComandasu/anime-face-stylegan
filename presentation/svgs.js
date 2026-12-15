// Custom SVG diagrams for the presentation (also saved to svg/ for reuse in the report).
// Only plain SVG features are used (rect, line, path, polygon, circle, text, image) so that
// PowerPoint draws them correctly and "Convert to Shape" works.
const fs = require("fs");
const path = require("path");

// dark theme: "ink" is the main (light) text color, "card" the raised surface color
const COL = {
  ink: "#F5F4FF", night: "#15132E", card: "#221F48", line: "#3A3670", lav: "#2B2766", pink: "#FF5C9A", violet: "#8B7BFF",
  teal: "#2EC4D3", amber: "#FFB547", grey: "#9A9EC0", slate: "#B9B6E0", white: "#FFFFFF", dark: "#15132E",
  violetTint: "#2E2A6B", pinkTint: "#3A2350", tealTint: "#173B4E", amberTint: "#3D3028", greyTint: "#2A2A45",
};
const FONT = "Calibri, Segoe UI, Arial, sans-serif";
const MONO = "Consolas, Courier New, monospace";
const ASSETS = path.join(__dirname, "assets");

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function text(x, y, s, o = {}) {
  const { size = 16, weight = 400, fill = COL.ink, anchor = "start", italic = false, font = FONT } = o;
  return `<text x="${x}" y="${y}" font-family="${font}" font-size="${size}" font-weight="${weight}"` +
    `${italic ? ' font-style="italic"' : ""} fill="${fill}" text-anchor="${anchor}">${esc(s)}</text>`;
}
// several lines, `gap` = distance between baselines
const lines = (x, y, arr, o = {}) => arr.map((s, i) => text(x, y + i * (o.gap || (o.size || 16) * 1.25), s, o)).join("");

function rect(x, y, w, h, o = {}) {
  const { rx = 12, fill = "none", stroke = "none", sw = 2, dash } = o;
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" ry="${rx}" fill="${fill}" stroke="${stroke}"` +
    ` stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;
}
const circle = (cx, cy, r, fill, stroke = "none", sw = 0) =>
  `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`;

// polyline with a filled arrowhead at the last point (no SVG markers: not all renderers support them)
function arrow(pts, o = {}) {
  const { color = COL.slate, sw = 2.5, head = 11, dash } = o;
  const [x1, y1] = pts[pts.length - 2], [x2, y2] = pts[pts.length - 1];
  const a = Math.atan2(y2 - y1, x2 - x1);
  const bx = x2 - head * Math.cos(a), by = y2 - head * Math.sin(a);
  const line = pts.slice(0, -1).concat([[bx, by]]).map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
  const hw = head * 0.55;
  const p1 = [bx + hw * Math.sin(a), by - hw * Math.cos(a)], p2 = [bx - hw * Math.sin(a), by + hw * Math.cos(a)];
  return `<path d="${line}" fill="none" stroke="${color}" stroke-width="${sw}" stroke-linejoin="round"${dash ? ` stroke-dasharray="${dash}"` : ""}/>` +
    `<polygon points="${x2},${y2} ${p1[0].toFixed(1)},${p1[1].toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}" fill="${color}"/>`;
}

function image(x, y, w, h, file, frame = COL.white) {
  const b64 = fs.readFileSync(path.join(ASSETS, file)).toString("base64");
  return `<image x="${x}" y="${y}" width="${w}" height="${h}" href="data:image/png;base64,${b64}" xlink:href="data:image/png;base64,${b64}" preserveAspectRatio="xMidYMid slice"/>` +
    (frame ? rect(x, y, w, h, { rx: 0, stroke: frame, sw: 3 }) : "");
}
const badge = (cx, cy, n) => circle(cx, cy, 14, COL.amber) + text(cx, cy + 6, n, { size: 17, weight: 700, anchor: "middle", fill: COL.night });

const svg = (w, h, body) =>
  `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${body}</svg>`;

// ---------------------------------------------------------------- 1. How a GAN learns
function ganOverview() {
  let b = "";
  // random numbers z
  b += text(85, 60, "Random numbers z", { size: 17, weight: 700, anchor: "middle" });
  ["0.42", "-1.37", "0.85", "...", "-0.64"].forEach((v, i) => {
    b += rect(45, 72 + i * 28, 80, 24, { rx: 5, fill: COL.violetTint, stroke: COL.violet, sw: 1.5 });
    b += text(85, 90 + i * 28, v, { size: 15, anchor: "middle", font: MONO });
  });
  b += text(85, 230, "(256 numbers)", { size: 15, anchor: "middle", fill: COL.slate });
  b += arrow([[135, 140], [228, 140]]);
  // generator
  b += rect(235, 85, 190, 110, { rx: 16, fill: "#6D5BD0" });
  b += text(330, 135, "Generator", { size: 24, weight: 700, anchor: "middle", fill: COL.white });
  b += text(330, 163, "makes an image", { size: 16, anchor: "middle", fill: COL.white });
  b += arrow([[425, 140], [512, 140]]);
  // generated image
  b += text(580, 70, "Generated image", { size: 17, weight: 700, anchor: "middle" });
  b += image(520, 80, 120, 120, "face_31.png", COL.violet);
  // dataset and real image
  b += rect(235, 270, 190, 100, { rx: 16, fill: COL.tealTint, stroke: COL.teal, sw: 2 });
  b += text(330, 314, "Training dataset", { size: 19, weight: 700, anchor: "middle" });
  b += text(330, 340, "21,551 real faces", { size: 16, anchor: "middle", fill: COL.slate });
  b += arrow([[425, 320], [512, 320]]);
  b += image(520, 260, 120, 120, "real_b.png", COL.teal);
  b += text(580, 404, "Real image", { size: 17, weight: 700, anchor: "middle" });
  // discriminator
  b += arrow([[645, 140], [757, 205]]);
  b += arrow([[645, 320], [757, 255]]);
  b += rect(760, 170, 200, 120, { rx: 16, fill: COL.pink });
  b += text(860, 222, "Discriminator", { size: 24, weight: 700, anchor: "middle", fill: COL.white });
  b += text(860, 250, "judges the image", { size: 16, anchor: "middle", fill: COL.white });
  b += arrow([[960, 230], [1005, 230]]);
  // output
  b += rect(1010, 180, 175, 100, { rx: 14, fill: COL.card, stroke: COL.ink, sw: 2 });
  b += text(1097, 220, "Real or generated?", { size: 18, weight: 700, anchor: "middle" });
  b += text(1097, 248, "a probability, 0 to 1", { size: 15, anchor: "middle", fill: COL.slate });
  // feedback loops
  b += arrow([[1097, 178], [1097, 22], [330, 22], [330, 82]], { color: COL.violet, dash: "8 6", sw: 2.5 });
  b += text(713, 46, "The generator learns to fool the discriminator", { size: 19, weight: 700, anchor: "middle", fill: COL.violet });
  b += arrow([[1097, 282], [1097, 440], [860, 440], [860, 293]], { color: COL.pink, dash: "8 6", sw: 2.5 });
  b += text(978, 466, "The discriminator learns to catch fakes", { size: 19, weight: 700, anchor: "middle", fill: COL.pink });
  return svg(1200, 480, b);
}

// ---------------------------------------------------------------- 2. DCGAN baseline
function dcgan() {
  let b = "";
  const cy = 130;
  b += rect(30, cy - 80, 28, 160, { rx: 6, fill: COL.greyTint, stroke: COL.grey, sw: 2 });
  b += lines(44, 245, ["z", "128 numbers"], { size: 15, anchor: "middle", fill: COL.slate });
  const st = [
    { x: 150, w: 60, h: 40, a: "4×4", c: "512 channels" },
    { x: 300, w: 46, h: 70, a: "8×8", c: "256 channels" },
    { x: 440, w: 34, h: 110, a: "16×16", c: "128 channels" },
    { x: 570, w: 24, h: 160, a: "32×32", c: "64 channels" },
  ];
  b += arrow([[62, cy], [140, cy]]);
  b += text(101, cy - 12, "reshape", { size: 14, anchor: "middle", fill: COL.slate });
  st.forEach((s, i) => {
    b += rect(s.x + 9, cy - s.h / 2 - 9, s.w, s.h, { rx: 3, fill: COL.greyTint, stroke: COL.grey, sw: 1.5 });
    b += rect(s.x, cy - s.h / 2, s.w, s.h, { rx: 3, fill: COL.grey, stroke: COL.night, sw: 1.5 });
    b += lines(s.x + s.w / 2 + 4, 245, [s.a, s.c], { size: 15, anchor: "middle", fill: COL.slate });
    const nx = i < st.length - 1 ? st[i + 1].x : 690;
    b += arrow([[s.x + s.w + 14, cy], [nx - 8, cy]]);
    b += text((s.x + s.w + nx) / 2 + 3, cy - 12, "×2", { size: 15, weight: 700, anchor: "middle", fill: COL.ink });
  });
  b += image(690, cy - 80, 160, 160, "face_14.png", COL.grey);
  b += lines(770, 245, ["64×64", "color image"], { size: 15, anchor: "middle", fill: COL.slate });
  return svg(880, 290, b);
}

// ---------------------------------------------------------------- 3. StyleGAN generator
function stylegan() {
  let b = "";
  // mapping network
  b += rect(30, 30, 220, 50, { rx: 10, fill: COL.violetTint, stroke: COL.violet, sw: 2 });
  b += text(140, 62, "z: 256 random numbers", { size: 17, weight: 700, anchor: "middle" });
  b += arrow([[140, 82], [140, 108]]);
  b += rect(30, 112, 220, 205, { rx: 14, fill: "#6D5BD0" });
  b += text(140, 145, "Mapping network", { size: 20, weight: 700, anchor: "middle", fill: COL.white });
  b += text(140, 168, "8 fully connected layers", { size: 15, anchor: "middle", fill: COL.white });
  for (let i = 0; i < 8; i++) b += rect(60, 182 + i * 16, 160, 10, { rx: 3, fill: "#9E92E3" });
  b += badge(30, 112, "1");
  b += arrow([[140, 319], [140, 345]]);
  b += rect(30, 349, 220, 50, { rx: 10, fill: COL.violetTint, stroke: COL.violet, sw: 2 });
  b += text(140, 381, "w: style vector (256)", { size: 17, weight: 700, anchor: "middle" });
  // style bus
  b += `<path d="M250,374 L300,374 M300,66 L300,494" stroke="${COL.violet}" stroke-width="3" fill="none"/>`;
  const ys = [66, 151, 236, 321, 406, 494].slice(0, 5);
  const names = [["4×4", "learned constant"], ["8×8", "upsample + 2 conv"], ["16×16", "upsample + 2 conv"], ["32×32", "upsample + 2 conv"], ["64×64", "upsample + 2 conv"]];
  ys.forEach((y, i) => {
    b += arrow([[300, y], [376, y]], { color: COL.violet });
    b += circle(330, y, 13, COL.violet) + text(330, y + 6, "A", { size: 16, weight: 700, anchor: "middle", fill: COL.white });
    b += rect(380, y - 30, 200, 60, { rx: 10, fill: i === 0 ? COL.pinkTint : COL.card, stroke: COL.pink, sw: 2 });
    b += text(395, y - 3, names[i][0], { size: 20, weight: 700 });
    b += text(395, y + 19, names[i][1], { size: 15, fill: COL.slate });
    if (i < ys.length - 1) b += arrow([[480, y + 31], [480, ys[i + 1] - 32]], { color: COL.pink, sw: 2.5, head: 9 });
    // noise
    b += arrow([[660, y], [584, y]], { color: COL.teal });
    b += circle(625, y, 13, COL.teal) + text(625, y + 6, "B", { size: 16, weight: 700, anchor: "middle", fill: COL.white });
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
      const g = Math.round(110 + 130 * Math.abs(Math.sin((i + 1) * 12.9898 * (r * 4 + c + 1) * 78.233)));
      b += `<rect x="${664 + c * 9}" y="${y - 18 + r * 9}" width="9" height="9" fill="rgb(${g},${g},${g})"/>`;
    }
  });
  b += text(682, 28, "Noise", { size: 16, weight: 700, anchor: "middle", fill: COL.teal });
  b += badge(380, 36, "2");
  b += badge(300, 30, "3");
  b += badge(720, 23, "4");
  // output
  b += arrow([[480, 437], [480, 470]], { color: COL.pink });
  b += image(435, 474, 90, 90, "face_38.png", COL.pink);
  b += text(425, 525, "Generated image", { size: 16, weight: 700, anchor: "end" });
  return svg(760, 570, b);
}

// ---------------------------------------------------------------- 4. Where each run was trained
function trainingTimeline() {
  let b = "";
  const x0 = 175, x1 = 745, ep = (e) => x0 + (x1 - x0) * e / 30;
  const runs = [
    ["dcgan", [[0, 30, "colab"]]],
    ["stylegan", [[0, 25, "colab"], [25, 30, "kaggle"]]],
    ["stylegan_small", [[0, 20, "colab"], [20, 30, "kaggle"]]],
    ["stylegan_perc", [[0, 30, "kaggle"]]],
  ];
  for (let e = 0; e <= 30; e += 5) {
    b += `<line x1="${ep(e)}" y1="20" x2="${ep(e)}" y2="232" stroke="#2E2B5C" stroke-width="1.5"/>`;
    b += text(ep(e), 254, e, { size: 15, anchor: "middle", fill: COL.slate });
  }
  b += text((x0 + x1) / 2, 280, "Epoch", { size: 15, weight: 700, anchor: "middle", fill: COL.slate });
  runs.forEach(([name, parts], i) => {
    const y = 30 + i * 52;
    b += text(x0 - 12, y + 24, name, { size: 17, weight: 700, anchor: "end", font: MONO });
    parts.forEach(([a, z, where]) => {
      const colab = where === "colab";
      b += rect(ep(a) + 1, y, ep(z) - ep(a) - 2, 36, { rx: 6, fill: colab ? COL.amber : COL.teal });
      const label = colab ? `Colab, epochs ${a + 1} to ${z}` : (z - a >= 10 ? `Kaggle, epochs ${a + 1} to ${z}` : "Kaggle");
      b += text((ep(a) + ep(z)) / 2, y + 24, label, { size: 15, weight: 700, anchor: "middle", fill: colab ? COL.night : COL.white });
    });
  });
  return svg(760, 290, b);
}

// ---------------------------------------------------------------- 5. Colab -> Kaggle -> GitHub
function workflow() {
  let b = "";
  const steps = [
    { t: "Colab", l: ["Train on a free", "T4 GPU"], f: COL.amberTint, s: COL.amber },
    { t: "GPU limit", l: ["Free Colab time", "ran out"], f: COL.amberTint, s: COL.amber },
    { t: "Move", l: ["Checkpoints", "copied to Kaggle"], f: COL.tealTint, s: COL.teal },
    { t: "Kaggle", l: ["Finish training", "and evaluate"], f: COL.tealTint, s: COL.teal },
    { t: "GitHub", l: ["Save metrics", "and figures"], f: COL.greyTint, s: COL.grey },
  ];
  const w = 206, gap = 42;
  steps.forEach((st, i) => {
    const x = 6 + i * (w + gap);
    b += rect(x, 14, w, 150, { rx: 14, fill: st.f, stroke: st.s, sw: 2 });
    b += circle(x + 28, 46, 17, st.s) + text(x + 28, 53, i + 1, { size: 19, weight: 700, anchor: "middle", fill: COL.dark });
    b += text(x + 56, 55, st.t, { size: 25, weight: 700 });
    b += lines(x + 18, 104, st.l, { size: 19, gap: 26, fill: COL.slate });
    if (i < steps.length - 1) b += arrow([[x + w + 5, 89], [x + w + gap - 5, 89]], { color: COL.slate, head: 10 });
  });
  return svg(1240, 172, b);
}

// ---------------------------------------------------------------- 6. Truncation trick
function truncation() {
  let b = "";
  const cx = 230, cy = 215;
  // deterministic cloud of "w" points
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());
  for (let i = 0; i < 170; i++) b += circle(cx + gauss() * 85, cy + gauss() * 62, 4.5, "#4A4590");
  const wx = 420, wy = 72;
  b += arrow([[cx, cy], [wx - 8, wy + 6]], { color: COL.slate, dash: "7 5", sw: 2 });
  const mid = (p) => [cx + p * (wx - cx), cy + p * (wy - cy)];
  [[0.5, "ψ = 0.5"], [0.75, "ψ = 0.75"]].forEach(([p, l]) => {
    const [x, y] = mid(p);
    b += circle(x, y, 9, COL.violet, COL.white, 2);
    b += rect(x + 10, y + 6, 74, 24, { rx: 6, fill: COL.night }) + text(x + 16, y + 24, l, { size: 16, weight: 700, fill: COL.violet });
  });
  b += circle(wx, wy, 10, COL.amber, COL.white, 2);
  b += rect(wx - 112, wy - 40, 212, 26, { rx: 6, fill: COL.night }) + text(wx - 6, wy - 21, "w: a random style (ψ = 1)", { size: 16, weight: 700, anchor: "middle" });
  b += circle(cx, cy, 11, COL.pink, COL.white, 2.5);
  b += rect(cx - 62, cy + 16, 112, 48, { rx: 8, fill: COL.night }) + lines(cx - 6, cy + 35, ["average style", "(ψ = 0)"], { size: 16, weight: 700, anchor: "middle", fill: COL.pink, gap: 20 });
  b += rect(20, 330, 460, 52, { rx: 10, fill: COL.lav, stroke: COL.violet, sw: 1.5 });
  b += text(250, 364, "w′ = average + ψ × (w − average)", { size: 21, weight: 700, anchor: "middle", fill: COL.ink });
  return svg(500, 392, b);
}

// ---------------------------------------------------------------- 7. Jupyter notebook mock-up
function notebook() {
  let b = "";
  b += rect(4, 4, 452, 452, { rx: 14, fill: COL.card, stroke: COL.line, sw: 2 });
  b += `<path d="M4,18 Q4,4 18,4 L442,4 Q456,4 456,18 L456,44 L4,44 Z" fill="${COL.greyTint}"/>`;
  [[24, COL.pink], [44, COL.amber], [64, COL.teal]].forEach(([x, c]) => (b += circle(x, 24, 6, c)));
  b += text(90, 30, "anime_face_results.ipynb", { size: 15, fill: COL.slate, font: MONO });
  // markdown cell
  b += text(24, 80, "5. Quantitative evaluation", { size: 19, weight: 700 });
  b += text(24, 102, "FID, KID, precision and recall of each model", { size: 14, fill: COL.slate });
  // code cell 1
  b += text(24, 140, "[12]:", { size: 13, fill: COL.violet, font: MONO });
  b += rect(70, 122, 366, 52, { rx: 6, fill: COL.lav, stroke: COL.line, sw: 1 });
  b += text(82, 143, "ev = Evaluator(DATA_ROOT)", { size: 13.5, font: MONO });
  b += text(82, 163, "scores = ev.evaluate(G)", { size: 13.5, font: MONO });
  // output: bar chart
  const vals = [50.3, 37.4, 41.0, 28.0], cols = [COL.grey, COL.violet, COL.teal, COL.pink];
  b += `<line x1="80" y1="268" x2="430" y2="268" stroke="#3A3670" stroke-width="1.5"/>`;
  vals.forEach((v, i) => {
    const h = v * 1.25;
    b += rect(100 + i * 82, 268 - h, 56, h, { rx: 3, fill: cols[i] });
    b += text(128 + i * 82, 262 - h, v.toFixed(1), { size: 13, weight: 700, anchor: "middle" });
  });
  b += text(80, 288, "FID per model (output)", { size: 12.5, fill: COL.slate, italic: true });
  // code cell 2
  b += text(24, 326, "[13]:", { size: 13, fill: COL.violet, font: MONO });
  b += rect(70, 310, 366, 30, { rx: 6, fill: COL.lav, stroke: COL.line, sw: 1 });
  b += text(82, 330, "show_grid(G.sample(4))", { size: 13.5, font: MONO });
  ["face_9.png", "face_12.png", "face_17.png", "face_44.png"].forEach((f, i) => (b += image(80 + i * 88, 352, 80, 80, f, null)));
  return svg(460, 460, b);
}

// ---------------------------------------------------------------- 0. The idea in one picture
function idea() {
  let b = "";
  ["0.42", "-1.37", "0.85", "2.10", "...", "-0.64"].forEach((v, i) => {
    b += rect(20, 20 + i * 46, 120, 38, { rx: 8, fill: COL.violetTint, stroke: COL.violet, sw: 2 });
    b += text(80, 46 + i * 46, v, { size: 21, anchor: "middle", font: MONO });
  });
  b += text(80, 316, "random numbers", { size: 20, weight: 700, anchor: "middle", fill: COL.slate });
  b += arrow([[160, 155], [250, 155]], { color: COL.slate, sw: 4, head: 16 });
  b += rect(265, 75, 250, 160, { rx: 22, fill: "#6D5BD0" });
  b += text(390, 150, "Generator", { size: 34, weight: 700, anchor: "middle", fill: COL.white });
  b += text(390, 185, "neural network", { size: 20, anchor: "middle", fill: COL.white });
  b += arrow([[530, 155], [620, 155]], { color: COL.slate, sw: 4, head: 16 });
  ["face_31.png", "face_14.png", "face_38.png"].forEach((f, i) => (b += image(640 + i * 200, 60, 185, 185, f, COL.pink)));
  b += text(930, 288, "a new face that does not exist", { size: 20, weight: 700, anchor: "middle", fill: COL.pink });
  return svg(1240, 330, b);
}

const ALL = { idea, ganOverview, dcgan, stylegan, trainingTimeline, workflow, truncation, notebook };

function buildAll() {
  const out = {};
  const dir = path.join(__dirname, "svg");
  fs.mkdirSync(dir, { recursive: true });
  for (const [name, fn] of Object.entries(ALL)) {
    out[name] = fn();
    fs.writeFileSync(path.join(dir, `${name}.svg`), out[name]);
  }
  return out;
}

module.exports = { buildAll, COL };
