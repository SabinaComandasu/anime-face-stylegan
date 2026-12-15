// Builds anime_face_generation_presentation.pptx
// Run from this folder: node build.js
// Design: dark "presenter" deck. Slides carry visuals and short labels only;
// the explanation is in the speaker notes (View > Notes in PowerPoint).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const lu = require("react-icons/lu");
const JSZip = require("jszip");
const sharp = require("sharp");
const { buildAll } = require("./svgs");
const { applyTheme } = require("./apply_theme.js");

const OUT = process.env.DECK_OUT || path.join(__dirname, "anime_face_generation_presentation.pptx");
const A = (f) => path.join(__dirname, "assets", f);
const R = (f) => path.join(__dirname, "..", "results", f);

// ------------------------------------------------------------------ theme
const HEX = {
  night: "15132E", card: "221F48", line: "3A3670", white: "FFFFFF", muted: "B9B6E0",
  pink: "FF5C9A", violet: "8B7BFF", teal: "2EC4D3", amber: "FFB547", grey: "9A9EC0", deep: "6D5BD0",
};
const THEME = {
  name: "Anime GAN Night",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.night, lt1: HEX.white, dk2: HEX.card, lt2: HEX.muted,
    accent1: HEX.pink, accent2: HEX.violet, accent3: HEX.teal, accent4: HEX.amber, accent5: HEX.grey, accent6: HEX.deep,
    hlink: HEX.violet, folHlink: HEX.muted,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Anime Character Generation with a StyleGAN-inspired GAN";
pres.author = "Sabina Comandasu";
pres.subject = "Deep Learning project 6.4";
const C = pres.SchemeColor;
const NIGHT = C.text1, WHITE = C.background1, CARD = C.text2, MUTED = C.background2;
const PINK = C.accent1, VIOLET = C.accent2, TEAL = C.accent3, AMBER = C.accent4, GREY = C.accent5, DEEP = C.accent6;

// ------------------------------------------------------------------ layouts
const W = 13.333, H = 7.5, MX = 0.6, CW = W - 2 * MX;

pres.defineSlideMaster({
  title: "TITLE",
  background: { color: HEX.night },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 1.3, w: 6.5, h: 2.7, fontFace: THEME.headFontFace, fontSize: 38, bold: true, color: WHITE, align: "left", valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: MX, y: 3.95, w: 6.4, h: 0.6, fontSize: 20, color: MUTED, margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.night },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: MX, y: 0.42, w: 9, h: 0.3, fontSize: 12, bold: true, color: PINK, charSpacing: 4, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.72, w: CW, h: 0.8, fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: WHITE, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.1, y: 7.0, w: 0.63, h: 0.3, fontSize: 11, color: GREY, align: "right", margin: 0 },
});
pres.defineSlideMaster({
  title: "STATEMENT",
  background: { color: HEX.night },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: MX, y: 1.6, w: 7, h: 0.4, fontSize: 14, bold: true, color: PINK, charSpacing: 4, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 2.1, w: 6.4, h: 2.4, fontFace: THEME.headFontFace, fontSize: 48, bold: true, color: WHITE, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});

// ------------------------------------------------------------------ helpers
const SVG = buildAll();
const svgData = (s) => "image/svg+xml;base64," + Buffer.from(s).toString("base64");
function iconSvg(name, hex) {
  const m = renderToStaticMarkup(React.createElement(lu[name], { size: 256 }));
  return m.replace(/currentColor/g, "#" + hex).replace(/ style="[^"]*"/, "");
}
const addSvg = (slide, s, x, y, w, h, name) => slide.addImage({ data: svgData(s), x, y, w, h, objectName: name, altText: name });
const glow = (hex) => ({ type: "outer", color: hex, blur: 18, offset: 0, angle: 90, opacity: 0.55 });
function tile(slide, icon, x, y, size, fillScheme, fillHex) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: size, h: size, rectRadius: size * 0.24, fill: { color: fillScheme }, line: { type: "none" }, shadow: glow(fillHex), objectName: `tile ${icon}` });
  const p = size * 0.24;
  slide.addImage({ data: svgData(iconSvg(icon, HEX.night)), x: x + p, y: y + p, w: size - 2 * p, h: size - 2 * p, objectName: `icon ${icon}`, altText: icon });
}
function card(slide, x, y, w, h, name = "card") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.16, fill: { color: CARD }, line: { color: HEX.line, width: 1 }, objectName: name });
}
function pill(slide, t, x, y, w, colorScheme, h = 0.5) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: h / 2, fill: { color: CARD }, line: { color: colorScheme, width: 1.5 }, objectName: "pill" });
  txt(slide, t, { x, y, w, h, fontSize: 16, bold: true, color: WHITE, align: "center", valign: "middle" });
}
function txt(slide, t, o) {
  slide.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 16, color: WHITE, valign: "top", fontFace: THEME.bodyFontFace }, o));
}
function big(slide, t, o) {
  txt(slide, t, Object.assign({ fontFace: THEME.headFontFace, bold: true }, o));
}
function content(section, kicker, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(kicker, { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  s._t = title;
  return s;
}
// Speaker notes come from script_en.json (kept line by line in step with script_ro.json).
const EN = JSON.parse(require("fs").readFileSync(require("path").join(__dirname, "script_en.json"), "utf8"));
const notes = (s, lines) => s.addNotes((EN[s._t] || lines).join("\n\n"));

// ------------------------------------------------------------------ data
const METRICS = [
  // model, params (M), train min, FID, KIDx1e3, precision, recall, sharpness
  ["dcgan", 3.81, 25.9, 50.25, 53.32, 0.248, 0.054, 0.111],
  ["stylegan", 5.62, 194.0, 37.41, 33.40, 0.478, 0.058, 0.136],
  ["stylegan_small", 2.05, 81.3, 41.05, 35.44, 0.408, 0.020, 0.137],
  ["stylegan_perc", 5.62, 213.5, 28.00, 24.52, 0.522, 0.040, 0.120],
];
const PSI = ["0.3", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"];
const TRUNC = {
  stylegan: { fid: [74.56, 57.14, 50.65, 45.48, 41.20, 38.61, 38.29], prec: [0.890, 0.840, 0.773, 0.725, 0.640, 0.562, 0.477], rec: [0.0001, 0.0064, 0.0130, 0.0253, 0.0347, 0.0535, 0.0675] },
  dcgan: { fid: [293.62, 101.41, 78.14, 67.06, 59.70, 54.76, 51.34], prec: [0.000, 0.097, 0.205, 0.259, 0.267, 0.266, 0.248], rec: [0.0041, 0.0177, 0.0300, 0.0410, 0.0502, 0.0570, 0.0628] },
};
const chartText = { catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontSize: 14, valAxisLabelFontSize: 12,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  titleColor: HEX.white, titleFontSize: 16, dataLabelColor: HEX.white, dataLabelFontSize: 16, dataLabelFontBold: true };
const quietAxes = () => ({ valGridLine: { color: "2E2B5C", size: 0.75 }, catGridLine: { style: "none" }, catAxisLineColor: "3A3670", valAxisLineShow: false });
const WALL = [31, 14, 38, 9, 12, 17, 40, 44, 2, 21, 1, 3, 7, 10, 13, 15, 16, 19, 24, 27];

// ================================================================== 1. Title
{
  pres.addSection({ title: "Introduction" });
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
  s._t = "Anime Character Generation with a StyleGAN-inspired GAN";
  // wall of generated faces, bleeding off the right edge
  const g = 1.5, x0 = W - 4 * g + 0.0;
  WALL.forEach((seed, i) => s.addImage({ path: A(`face_${seed}.png`), x: x0 + (i % 4) * g, y: Math.floor(i / 4) * g, w: g, h: g, objectName: `wall ${seed}`, altText: "Generated anime face" }));
  s.addText("Anime Character Generation with a StyleGAN-inspired GAN", { placeholder: "title" });
  s.addText("Every face on this slide was made by my model", { placeholder: "subtitle" });
  // author block, lower on the slide: sparkle tile + name in pink serif italic
  tile(s, "LuSparkles", MX, 6.12, 0.48, PINK, HEX.pink);
  big(s, "Sabina Comandasu", { x: MX + 0.68, y: 6.05, w: 6, h: 0.42, fontSize: 22, italic: true, color: PINK });
  txt(s, "AIAC 1.1   ·   December 2026", { x: MX + 0.69, y: 6.5, w: 6, h: 0.3, fontSize: 13, color: MUTED, charSpacing: 1 });
  notes(s, [
    "Hi, I'm Sabina. My project is topic 6.4: anime character generation.",
    "Every face on this slide was made by my model. None of these characters exist.",
    "First I'll tell you how I worked, and show you the interactive part, Chibi Studio, live. Then how long the training took, a short overview, and then I'll go through the code in notebook order.",
  ]);
}

// ================================================================== 8. Why Jupyter
{
  pres.addSection({ title: "Workflow" });
  const s = content("Workflow", "HOW I WORKED", "Why a Jupyter notebook");
  addSvg(s, SVG.notebook, MX, 1.75, 5.0, 5.0, "Jupyter notebook illustration");
  const rows = [["LuCpu", "Free GPUs", "Colab and Kaggle", VIOLET, HEX.violet], ["LuNotebookPen", "One file", "code + results + notes", TEAL, HEX.teal], ["LuListOrdered", "Step by step", "rerun one part", AMBER, HEX.amber], ["LuShare2", "Shareable", "one public link", PINK, HEX.pink]];
  rows.forEach(([ic, h, sub, c, hx], i) => {
    const y = 1.9 + i * 1.2;
    tile(s, ic, 6.4, y, 0.78, c, hx);
    txt(s, h, { x: 7.5, y: y - 0.02, w: 5, h: 0.45, fontSize: 24, bold: true });
    txt(s, sub, { x: 7.5, y: y + 0.42, w: 5, h: 0.35, fontSize: 17, color: MUTED });
  });
  notes(s, [
    "I wrote the whole project as a Jupyter notebook, for four reasons.",
    "One: free GPUs. Training a GAN needs a GPU. The free GPUs I had, on Google Colab and on Kaggle, both run notebooks. The same notebook ran on both without changes.",
    "Two: one file. Code, results and explanations stay together, in the order of the experiment.",
    "Three: step by step. I can run one part, look at the images, and rerun only what I need, for example the evaluation, without training again.",
    "Four: easy to share. The assignment asks for a public notebook link.",
    "The model code itself is in a small Python package called animegan. The notebook calls it.",
  ]);
}

// ================================================================== Studio
{
  const s = content("Workflow", "THE INTERACTIVE PART", "Chibi Studio: live demo");
  const iw = 7.9, ih = iw * 1350 / 2160;
  s.addImage({ path: A("studio.png"), x: MX, y: 1.8, w: iw, h: ih, rounding: false, objectName: "studio screenshot", altText: "Screenshot of the Chibi Studio web tool" });
  const rows = [["LuSlidersHorizontal", "Edit", "hair, colors, pose", AMBER, HEX.amber], ["LuBlend", "Mix", "from a second face", TEAL, HEX.teal], ["LuFilm", "Morph", "A to B, as a GIF", VIOLET, HEX.violet], ["LuDownload", "Keep", "download and share", PINK, HEX.pink]];
  rows.forEach(([ic, h, sub, c, hx], i) => {
    const y = 1.85 + i * 1.2;
    tile(s, ic, 9.0, y, 0.78, c, hx);
    txt(s, h, { x: 10.05, y: y - 0.02, w: 2.8, h: 0.45, fontSize: 24, bold: true });
    txt(s, sub, { x: 10.05, y: y + 0.42, w: 2.8, h: 0.35, fontSize: 15, color: MUTED });
  });
  notes(s, [
    "I then used the trained model to build Chibi Studio, the interactive part of the project: a web tool where anyone can create and edit anime faces.",
    "You pick a face with a seed number, and choose between a typical and a unique face. You can borrow the pose or the colors from a second face, and edit the hair, colors and pose with sliders.",
    "Below that there are extra tools: you can browse new faces, see variations of the chosen face, or make an animation where one face turns into another.",
    "Finally, you can download the face, save it to your collection, or copy a link that recreates it exactly.",
    "Let me show it live.",
    "[Demo: seed 31, press Surprise me, move Hair color, borrow Colors from face B, open Morph and make an animation.]",
  ]);
}

// ================================================================== 9. Colab -> Kaggle
{
  const s = content("Workflow", "HOW I GOT THE RESULTS", "Started on Colab, finished on Kaggle");
  addSvg(s, SVG.workflow, MX, 1.75, CW, CW * 172 / 1240, "Training workflow from Colab to Kaggle to GitHub");
  addSvg(s, SVG.trainingTimeline, MX, 3.75, 7.3, 7.3 * 290 / 760, "Where each run was trained");
  card(s, 8.45, 4.0, W - MX - 8.45, 2.55);
  big(s, "Why Kaggle?", { x: 8.8, y: 4.3, w: 3.9, h: 0.7, fontSize: 32, color: TEAL });
  txt(s, "Free GPU hours every week", { x: 8.8, y: 5.2, w: 3.9, h: 0.4, fontSize: 18 });
  txt(s, "Runs without an open browser", { x: 8.8, y: 5.7, w: 3.9, h: 0.4, fontSize: 18 });
  notes(s, [
    "This is how I got the results.",
    "I started on Google Colab, with a free T4 GPU. After every epoch, the notebook saved a checkpoint to Google Drive, so nothing was lost when a session ended.",
    "Then my free Colab GPU time ran out. The baseline was finished, the main model was at epoch 25 of 30, and the small model at epoch 20.",
    "So I uploaded the checkpoints to Kaggle as a dataset. Kaggle gives free GPU hours every week. There, the notebook continued each model from its checkpoint and finished it. The perceptual-loss model was trained only on Kaggle. I used Save and Run All, so it ran in the background.",
    "The evaluation also ran on Kaggle. At the end I saved the scores and figures to GitHub.",
    "The chart shows which epochs ran where: orange is Colab, teal is Kaggle.",
  ]);
}

// ================================================================== Time
{
  const s = content("Workflow", "HOW LONG IT TOOK", "8.6 hours of GPU training");
  const hours = METRICS.map((m) => +(m[2] / 60).toFixed(2));
  s.addChart(pres.charts.BAR, [{ name: "Hours", labels: ["DCGAN", "StyleGAN", "StyleGAN small", "+ Perceptual"], values: hours }], Object.assign({
    x: MX, y: 1.75, w: 7.6, h: 5.0, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [HEX.grey, HEX.violet, HEX.teal, HEX.pink],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0" h"', showLegend: false,
    valAxisMinVal: 0, valAxisMaxVal: 4.5, valAxisHidden: true, barGapWidthPct: 40, objectName: "training time chart",
  }, chartText, { catAxisLabelFontSize: 16 }, quietAxes(), { valGridLine: { style: "none" } }));
  card(s, 8.6, 1.9, W - MX - 8.6, 4.8);
  big(s, "8.6 h", { x: 8.95, y: 2.25, w: 3.8, h: 1.3, fontSize: 80, color: AMBER });
  txt(s, "total GPU time", { x: 8.95, y: 3.6, w: 3.8, h: 0.4, fontSize: 20, color: MUTED });
  txt(s, "4 models", { x: 8.95, y: 4.55, w: 3.8, h: 0.45, fontSize: 22, bold: true });
  txt(s, "30 epochs each", { x: 8.95, y: 5.1, w: 3.8, h: 0.45, fontSize: 22, bold: true });
  notes(s, [
    "In total, training took 8.6 hours of GPU time.",
    "The baseline DCGAN was fast: 26 minutes. My main StyleGAN model took 3.2 hours. The small version took 1.4 hours.",
    "The perceptual-loss version was the slowest, 3.6 hours, because it also runs a second network, VGG16, on every batch.",
    "Every model trained for 30 epochs on the same data.",
  ]);
}

// ================================================================== 3. GAN
{
  pres.addSection({ title: "Overview" });
  const s = content("Overview", "OVERVIEW", "A GAN: two networks compete");
  addSvg(s, SVG.ganOverview, 0.9, 1.65, 11.55, 11.55 * 480 / 1200, "GAN training diagram");
  notes(s, [
    "Now a short overview of what a GAN is.",
    "It has two networks. The generator takes 256 random numbers and makes an image.",
    "The discriminator gets an image, either a real face from the dataset or a generated one, and says how likely it is to be real.",
    "They train together. The discriminator learns to catch fakes. The generator learns to fool it.",
    "After training I keep only the generator: new random numbers give a new face.",
    "Now I'll follow the notebook, section by section.",
  ]);
}

// ================================================================== 4. Dataset
{
  pres.addSection({ title: "Code" });
  const s = content("Code", "CODE  §1  ·  DATASET", "21,551 anime faces, no labels");
  s.addImage({ path: A("real_mosaic.png"), x: MX, y: 1.75, w: 5.0, h: 5.0, objectName: "real dataset faces", altText: "Real faces from the dataset" });
  const st = [["21,551", "unique faces", VIOLET], ["64 × 64", "pixels per image", TEAL], ["0", "labels needed", PINK]];
  st.forEach(([n, l, c], i) => {
    const y = 1.85 + i * 1.65;
    big(s, n, { x: 6.3, y, w: 3.6, h: 1.0, fontSize: 60, color: c });
    txt(s, l, { x: 6.3, y: y + 1.0, w: 6, h: 0.4, fontSize: 20, color: MUTED });
  });
  notes(s, [
    "Section 1 of the notebook is the data: the Anime Face Dataset from Kaggle.",
    "It has 21,551 faces, each 64 by 64 pixels. A GAN needs no labels, only images.",
    "One thing I found: the download has every image twice, in two folders. For the evaluation I removed the duplicates, so the scores are correct.",
  ]);
}

// ================================================================== 7. Runs
{
  const s = content("Code", "CODE  §2  ·  EXPERIMENTS", "Four runs, one change at a time");
  const runs = [
    ["dcgan", "Baseline", "3.8 M", "26 min", GREY, HEX.grey, "LuBox"],
    ["stylegan", "Main model", "5.6 M", "3.2 h", VIOLET, HEX.violet, "LuLayers"],
    ["stylegan_small", "Half the size", "2.0 M", "1.4 h", TEAL, HEX.teal, "LuMinimize2"],
    ["stylegan_perc", "+ Perceptual loss", "5.6 M", "3.6 h", PINK, HEX.pink, "LuEye"],
  ];
  const cw = (CW - 3 * 0.3) / 4;
  runs.forEach(([name, what, params, time, c, hx, ic], i) => {
    const x = MX + i * (cw + 0.3);
    card(s, x, 1.85, cw, 4.85);
    tile(s, ic, x + 0.35, 2.15, 0.8, c, hx);
    txt(s, name, { x: x + 0.35, y: 3.2, w: cw - 0.5, h: 0.4, fontSize: 17, color: MUTED, fontFace: "Consolas" });
    txt(s, what, { x: x + 0.35, y: 3.6, w: cw - 0.5, h: 0.5, fontSize: 22, bold: true });
    big(s, params, { x: x + 0.35, y: 4.55, w: cw - 0.5, h: 0.8, fontSize: 40, color: c });
    txt(s, "parameters", { x: x + 0.35, y: 5.35, w: cw - 0.5, h: 0.35, fontSize: 15, color: MUTED });
    txt(s, `${time} of training`, { x: x + 0.35, y: 5.95, w: cw - 0.5, h: 0.4, fontSize: 16, bold: true, color: WHITE });
  });
  notes(s, [
    "Section 2 sets up the experiments. I trained four models and changed one thing at a time.",
    "dcgan is the baseline from the course tutorial. It is a simple model where the image grows step by step.",
    "stylegan is my main model. stylegan_small is the same design at half the size, to check that the gain comes from the design and not from the size.",
    "stylegan_perc adds a perceptual loss. It also compares image features from a VGG16 network.",
    "All four use the same settings: 64-pixel images, batch size 64, 30 epochs.",
  ]);
}

// ================================================================== 6. StyleGAN
{
  const s = content("Code", "CODE  §3  ·  MAIN MODEL", "StyleGAN: style at every size");
  addSvg(s, SVG.stylegan, MX, 1.6, 6.9, 6.9 * 570 / 760, "StyleGAN generator diagram");
  const rows = [["1", "Mapping network", "numbers → style w"], ["2", "Learned start", "not random"], ["3", "Style at every size", "AdaIN"], ["4", "Noise", "fine details"]];
  rows.forEach(([n, h, sub], i) => {
    const x = 8.0, y = 1.85 + i * 1.2;
    s.addShape(pres.shapes.OVAL, { x, y, w: 0.62, h: 0.62, fill: { color: AMBER }, line: { type: "none" }, shadow: glow(HEX.amber), objectName: `badge ${n}` });
    txt(s, n, { x, y, w: 0.62, h: 0.62, fontSize: 22, bold: true, color: NIGHT, align: "center", valign: "middle" });
    txt(s, h, { x: x + 0.9, y: y - 0.04, w: 4.2, h: 0.4, fontSize: 22, bold: true });
    txt(s, sub, { x: x + 0.9, y: y + 0.38, w: 4.2, h: 0.35, fontSize: 16, color: MUTED });
  });
  notes(s, [
    "Section 3 trains the models. This is my main model, based on StyleGAN from NVIDIA.",
    "One: a mapping network turns the random numbers into a style, called w.",
    "Two: the image starts from a learned 4 by 4 block, not from the random numbers.",
    "Three: the style is applied at every size, from 4 up to 64 pixels. Early layers control the shape. Late layers control the colors.",
    "Four: noise adds small details, like single hair strands.",
    "It has 5.6 million parameters.",
  ]);
}

// ================================================================== Training progress
{
  const s = content("Code", "CODE  §3.3  ·  TRAINING", "From noise to faces");
  const iw = CW, ih = iw * 453 / 1884;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX - 0.1, y: 2.0, w: iw + 0.2, h: ih + 0.2, rectRadius: 0.12, fill: { color: WHITE }, line: { type: "none" }, objectName: "progress frame" });
  s.addImage({ path: R("progress_stylegan.png"), x: MX, y: 2.1, w: iw, h: ih, objectName: "training progress", altText: "StyleGAN samples after epoch 1, 8, 16 and 30" });
  const qw = iw / 4;
  [["Epoch 1", GREY], ["Epoch 8", VIOLET], ["Epoch 16", TEAL], ["Epoch 30", PINK]].forEach(([t, c], i) => pill(s, t, MX + i * qw + (qw - 2.0) / 2, 5.4, 2.0, c, 0.55));
  notes(s, [
    "Section 3.3 shows the training. These are the same random numbers after epoch 1, 8, 16 and 30.",
    "After 1 epoch it is only colored noise. By epoch 8 you can see faces. By epoch 30 the eyes and hair are clean.",
    "The loss curves in the notebook show that the two networks stay balanced during training.",
  ]);
}

// ================================================================== 11. FID chart
{
  const s = content("Code", "CODE  §4  ·  RESULTS", "StyleGAN wins clearly");
  s.addChart(pres.charts.BAR, [{ name: "FID", labels: ["DCGAN", "StyleGAN", "StyleGAN small", "+ Perceptual"], values: METRICS.map((m) => +m[3].toFixed(1)) }], Object.assign({
    x: MX, y: 1.7, w: 7.4, h: 5.2, barDir: "col", chartColors: [HEX.grey, HEX.violet, HEX.teal, HEX.pink],
    showTitle: true, title: "FID  (lower is better)", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    showLegend: false, valAxisMinVal: 0, valAxisMaxVal: 60, valAxisMajorUnit: 20, valAxisHidden: true, barGapWidthPct: 45, objectName: "FID chart",
  }, chartText, quietAxes()));
  card(s, 8.5, 1.9, W - MX - 8.5, 4.8);
  big(s, "−44%", { x: 8.85, y: 2.3, w: 3.9, h: 1.4, fontSize: 80, color: PINK });
  txt(s, "FID compared with the baseline", { x: 8.85, y: 3.75, w: 3.8, h: 0.4, fontSize: 18, color: MUTED });
  txt(s, "50.3  →  28.0", { x: 8.85, y: 4.65, w: 3.8, h: 0.6, fontSize: 30, bold: true });
  notes(s, [
    "Section 4 measures quality. The main score is FID. It compares 10,000 real and 10,000 generated images. Lower is better.",
    "The baseline gets 50.3. My StyleGAN gets 37.4.",
    "The half-size StyleGAN still beats the baseline with fewer parameters, so the design matters, not only the size.",
    "With the perceptual loss: 28.0. That is 44 percent better than the baseline.",
  ]);
}

// ================================================================== 12. Samples
{
  const s = content("Code", "CODE  §4.1  ·  RESULTS", "Same random numbers, four models");
  const iw = CW, ih = iw * 668 / 2820;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX - 0.1, y: 2.15, w: iw + 0.2, h: ih + 0.2, rectRadius: 0.12, fill: { color: WHITE }, line: { type: "none" }, objectName: "samples frame" });
  s.addImage({ path: R("samples_comparison.png"), x: MX, y: 2.25, w: iw, h: ih, objectName: "samples comparison", altText: "Generated samples of the four models" });
  const cols = [["FID 50.3", GREY], ["FID 37.4", VIOLET], ["FID 41.0", TEAL], ["FID 28.0", PINK]];
  const qw = iw / 4;
  cols.forEach(([t, c], i) => pill(s, t, MX + i * qw + (qw - 2.0) / 2, 5.75, 2.0, c, 0.55));
  notes(s, [
    "Section 4.1 shows the difference: the same random numbers for all four models.",
    "The baseline on the left has more broken faces. The StyleGAN models have cleaner eyes and hair.",
  ]);
}

// ================================================================== 13. Truncation idea
{
  const s = content("Code", "CODE  §5  ·  EXTENSION", "Truncation: closer to the average face");
  addSvg(s, SVG.truncation, MX, 1.8, 5.6, 5.6 * 392 / 500, "Truncation trick diagram");
  const iw = 5.5, ih = iw * 840 / 916;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.05, y: 1.6, w: iw + 0.2, h: ih + 0.2, rectRadius: 0.1, fill: { color: WHITE }, line: { type: "none" }, objectName: "grid frame" });
  s.addImage({ path: R("truncation_grid.png"), x: 7.15, y: 1.7, w: iw, h: ih, objectName: "truncation grid", altText: "Faces at different truncation values" });
  notes(s, [
    "Section 5 is my first extension: the truncation trick.",
    "All the styles have an average. The value psi controls how close each face is pulled to the average face.",
    "In the grid, each row is one face, and psi grows from left to right. Small psi gives clean but similar faces. Large psi gives more unique faces, but more mistakes.",
    "I measured it: realism goes up from 0.48 to 0.89, but variety drops almost to zero. I use psi 0.7 as a balance.",
  ]);
}

// ================================================================== 15. Style mixing
{
  const s = content("Code", "CODE  §6  ·  EXTENSION", "Style mixing: each layer has a job");
  const iw = CW, ih = iw * 724 / 2460;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX - 0.1, y: 1.75, w: iw + 0.2, h: ih + 0.2, rectRadius: 0.12, fill: { color: WHITE }, line: { type: "none" }, objectName: "mixing frame" });
  s.addImage({ path: R("style_mixing.png"), x: MX, y: 1.85, w: iw, h: ih, objectName: "style mixing", altText: "Style mixing grid" });
  const qw = iw / 3;
  [["Coarse → pose and shape", VIOLET], ["Middle → features", TEAL], ["Fine → colors", PINK]].forEach(([t, c], i) => pill(s, t, MX + i * qw + (qw - 3.4) / 2, 5.85, 3.4, c, 0.6));
  notes(s, [
    "Section 6 is style mixing. I take the styles of two faces and mix them layer by layer.",
    "Left: take the coarse layers from the other face, and the pose and face shape change.",
    "Middle: take the middle layers, and the eyes and hair details change.",
    "Right: take the fine layers, and only the colors change.",
    "So each layer has its own job.",
  ]);
}

// ================================================================== 17. Conclusion
{
  pres.addSection({ title: "Conclusion" });
  const s = content("Conclusion", "TAKEAWAYS", "What I learned");
  const cols = [
    ["LuCircleCheck", "Worked", ["StyleGAN: FID 50 → 37", "Perceptual loss: → 28", "Controllable styles"], TEAL, HEX.teal],
    ["LuTriangleAlert", "Limits", ["64 × 64 pixels only", "Low variety (recall)", "Final weights lost"], AMBER, HEX.amber],
    ["LuStar", "My part", ["GPU workaround", "Chibi Studio", "Built on the course"], PINK, HEX.pink],
  ];
  const cw = (CW - 2 * 0.35) / 3;
  cols.forEach(([ic, h, items, c, hx], i) => {
    const x = MX + i * (cw + 0.35);
    card(s, x, 1.85, cw, 4.35);
    tile(s, ic, x + 0.4, 2.2, 0.85, c, hx);
    big(s, h, { x: x + 1.5, y: 2.3, w: cw - 1.8, h: 0.7, fontSize: 32, color: c });
    items.forEach((t, j) => txt(s, t, { x: x + 0.4, y: 3.65 + j * 0.85, w: cw - 0.7, h: 0.5, fontSize: 21, bold: j === 0 }));
  });
  notes(s, [
    "To conclude.",
    "The StyleGAN design lowered FID from 50 to 37, and the perceptual loss lowered it to 28. The demo shows that the styles can be controlled.",
    "The limits: the images are only 64 by 64 pixels, the variety is low, and the final Kaggle weights were not saved, so the demo uses the Colab checkpoint from epoch 25.",
    "My part is on the next slide.",
  ]);
}

// ================================================================== Backup: my contribution
{
  const s = content("Conclusion", "MY CONTRIBUTION", "What I built");
  // starting point
  card(s, MX, 1.85, 3.6, 4.85);
  tile(s, "LuBookOpen", MX + 0.35, 2.2, 0.7, GREY, HEX.grey);
  txt(s, "Starting point", { x: MX + 0.35, y: 3.15, w: 3.0, h: 0.45, fontSize: 22, bold: true });
  txt(s, "from C. Bădică's course examples", { x: MX + 0.35, y: 3.6, w: 3.0, h: 0.6, fontSize: 15, color: MUTED });
  ["DCGAN baseline", "Anime Face Dataset"].forEach((t, i) => txt(s, t, { x: MX + 0.35, y: 4.45 + i * 0.6, w: 3.0, h: 0.4, fontSize: 18 }));
  // own work
  const items = [
    ["LuLayers", "StyleGAN model", "styles at every size", VIOLET, HEX.violet],
    ["LuFlaskConical", "4 experiments", "one change at a time", TEAL, HEX.teal],
    ["LuGauge", "Evaluation", "5 metrics, 10,000 images", AMBER, HEX.amber],
    ["LuSparkles", "Extensions", "truncation, style mixing", VIOLET, HEX.violet],
    ["LuCloud", "GPU workaround", "checkpoints, resume anywhere", TEAL, HEX.teal],
    ["LuAppWindow", "Chibi Studio", "interactive web tool", PINK, HEX.pink],
  ];
  const x0 = MX + 3.6 + 0.35, cw = (W - MX - x0 - 0.3) / 2, ch = 1.45;
  items.forEach(([ic, h, sub, c, hx], i) => {
    const x = x0 + (i % 2) * (cw + 0.3), y = 1.85 + Math.floor(i / 2) * (ch + 0.25);
    if (i === items.length - 1) s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: cw, h: ch, rectRadius: 0.16, fill: { color: CARD }, line: { color: PINK, width: 2 }, objectName: "studio card" });
    else card(s, x, y, cw, ch);
    tile(s, ic, x + 0.28, y + (ch - 0.68) / 2, 0.68, c, hx);
    txt(s, h, { x: x + 1.15, y: y + 0.35, w: cw - 1.3, h: 0.42, fontSize: 18, bold: true });
    txt(s, sub, { x: x + 1.15, y: y + 0.78, w: cw - 1.3, h: 0.35, fontSize: 14, color: MUTED });
  });
  notes(s, [
    "My contribution. The starting point was Mr. Bădică's course examples: the DCGAN baseline and the Anime Face Dataset.",
    "Everything else I built: the StyleGAN-inspired model, the four controlled experiments, the evaluation with five metrics, the extensions, a way to keep training when the free GPU ran out, and the Chibi Studio web tool.",
    "The GPU workaround was the most important part: checkpoints saved after every epoch, which I could move to another platform and continue where I stopped. Honestly, neither Colab nor Kaggle helped very much, because my dataset is images and training needs a lot of GPU.",
    "And the other part I am proud of is Chibi Studio.",
  ]);
}

// ================================================================== Backup: references
{
  const s = content("Conclusion", "SOURCES", "References");
  const refs = [
    "T. Karras, S. Laine, T. Aila. A Style-Based Generator Architecture for Generative Adversarial Networks. CVPR 2019.",
    "T. Karras et al. Analyzing and Improving the Image Quality of StyleGAN. CVPR 2020.",
    "A. Radford, L. Metz, S. Chintala. Unsupervised Representation Learning with Deep Convolutional GANs. ICLR 2016.",
    "L. Mescheder, A. Geiger, S. Nowozin. Which Training Methods for GANs do actually Converge? ICML 2018.",
    "M. Heusel et al. GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium. NeurIPS 2017.",
    "T. Kynkäänniemi et al. Improved Precision and Recall Metric for Assessing Generative Models. NeurIPS 2019.",
    "J. Johnson, A. Alahi, L. Fei-Fei. Perceptual Losses for Real-Time Style Transfer and Super-Resolution. ECCV 2016.",
    "E. Härkönen et al. GANSpace: Discovering Interpretable GAN Controls. NeurIPS 2020.",
    "S. Rakshit. Anime Face Dataset. Kaggle, 2019.",
    "M. Bhatia. Generating Anime Faces with GANs. 2022.",
    "C. Bădică. 30 Practical Deep Learning Projects, project 6.4.",
  ];
  [refs.slice(0, 6), refs.slice(6)].forEach((group, c) => {
    txt(s, group.map((t, j) => ({ text: t, options: { breakLine: j < group.length - 1, paraSpaceAfter: 10 } })), { x: MX + c * (CW / 2 + 0.2), y: 1.8, w: CW / 2 - 0.2, h: 5.0, fontSize: 14, color: MUTED });
  });
  notes(s, ["For references, I mostly relied on Mr. Bădică's examples from the course, together with the StyleGAN, DCGAN and metric papers listed here."]);
}

// ================================================================== 18. Thank you
{
  const s = pres.addSlide({ masterName: "STATEMENT", sectionTitle: "Conclusion" });
  const g = 1.5, x0 = W - 4 * g;
  WALL.slice().reverse().forEach((seed, i) => s.addImage({ path: A(`face_${seed}.png`), x: x0 + (i % 4) * g, y: Math.floor(i / 4) * g, w: g, h: g, objectName: `wall ${seed}`, altText: "Generated anime face" }));
  s.addText("THANK YOU", { placeholder: "kicker" });
  s.addText("Questions?", { placeholder: "title" });
  s._t = "Questions?";
  tile(s, "LuGithub", MX, 4.75, 0.6, VIOLET, HEX.violet);
  txt(s, "github.com/SabinaComandasu/anime-face-stylegan", { x: MX + 0.85, y: 4.85, w: 6, h: 0.4, fontSize: 17, color: MUTED });
  notes(s, [
    "Thank you. I'm happy to answer questions.",
  ]);
}

// ------------------------------------------------------------------ write + fix SVG fallback images
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  // pptxgenjs cannot draw the PNG fallback of an SVG in Node (it writes a "broken image" placeholder).
  // Modern PowerPoint draws the SVG itself; older viewers show the fallback, so render real ones.
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  const slides = Object.keys(zip.files).filter((f) => /^ppt\/slides\/slide\d+\.xml$/.test(f));
  let n = 0;
  for (const sf of slides) {
    const xml = await zip.file(sf).async("string");
    const rels = await zip.file(sf.replace("slides/", "slides/_rels/") + ".rels").async("string");
    const target = (id) => rels.match(new RegExp(`Id="${id}"[^>]*Target="([^"]+)"`))[1].replace("../", "ppt/");
    for (const m of xml.matchAll(/<a:blip r:embed="(rId\d+)">(?:(?!<\/a:blip>)[\s\S])*?<asvg:svgBlip[^>]*r:embed="(rId\d+)"/g)) {
      const png = target(m[1]), svgFile = target(m[2]);
      const buf = await sharp(Buffer.from(await zip.file(svgFile).async("nodebuffer")), { density: 200 }).png().toBuffer();
      zip.file(png, buf); n++;
    }
  }
  // copy files only: folder entries in the ZIP stop some cloud services from opening the deck
  const clean = new JSZip();
  for (const [name, f] of Object.entries(zip.files)) if (!f.dir) clean.file(name, await f.async("nodebuffer"), { createFolders: false });
  fs.writeFileSync(OUT, await clean.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log(`wrote ${OUT} (${n} SVG fallbacks rendered)`);
})();
