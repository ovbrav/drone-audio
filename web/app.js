/* global ort, DroneDSP, DRONE_CONFIG */
"use strict";

const CFG = window.DRONE_CONFIG;
const { SR, WIN, N_FRAMES } = DroneDSP;
const STEP = SR / 4;              // analyse every 0.25 s
const VIEW_S = 12;                // seconds shown on screen
const SMOOTH = [0, 2, 4];         // steps back: now, -0.5 s, -1 s  (mean over ~2 s of audio)

const $ = (id) => document.getElementById(id);
const spec = $("spec"), trace = $("trace");
const sctx = spec.getContext("2d"), tctx = trace.getContext("2d");

let session = null, mel = null;
let history = [];                 // [{t, p, smooth, col: Float32Array(64)}]
let stopCurrent = null;

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("vendor/ort/", location.href).href;

async function init() {
  mel = DroneDSP.decodeMel(await (await fetch("mel.json")).json());
  session = await ort.InferenceSession.create("model/droneaudio.onnx", { executionProviders: ["wasm"] });
  const h = CFG.headline;
  if (h) {
    $("headline").innerHTML =
      `Held-out test: <b>${pct(h.recall)}</b> of drone seconds detected, ` +
      `<b>${pct(h.far_esc50)}</b> false alarms on 50 kinds of everyday sounds, ` +
      `<b>${pct(h.far_site)}</b> on the recording site's own background. ` +
      `<span class="muted">(1-second windows, threshold ${CFG.threshold.toFixed(2)})</span>`;
  }
  $("examples").innerHTML = CFG.examples.map((e, i) =>
    `<button class="btn small" data-i="${i}">${e.title}</button>`).join("");
  $("examples").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => playUrl(CFG.examples[+b.dataset.i].file)));
  $("credits").innerHTML = CFG.credits;
  $("axisLeft").textContent = `-${VIEW_S} s`;
  setState("Ready. Pick a clip, upload a file, or use your microphone.");
  draw();
}

const pct = (x) => `${(100 * x).toFixed(1)}%`;
function setState(s) { $("state").textContent = s; }

async function score(wave, offset) {
  const feat = DroneDSP.logmel(wave, mel, offset);
  const out = await session.run({ logmel: new ort.Tensor("float32", feat, [1, 1, mel.n_mels, N_FRAMES]) });
  return { p: out.prob.data[0], feat };
}

function push(t, p, feat) {
  // spectrogram column for this 0.25 s step: mean of the newest 25 frames
  const col = new Float32Array(mel.n_mels);
  for (let m = 0; m < mel.n_mels; m++) {
    let s = 0;
    for (let f = N_FRAMES - 25; f < N_FRAMES; f++) s += feat[m * N_FRAMES + f];
    col[m] = s / 25;
  }
  history.push({ t, p, col });
  const n = history.length;
  const vals = SMOOTH.map((k) => history[n - 1 - k]).filter(Boolean).map((h) => h.p);
  const cur = history[n - 1];
  cur.smooth = vals.reduce((a, b) => a + b, 0) / vals.length;
  if (history.length > VIEW_S * 4) history.shift();
  const alarm = cur.smooth >= CFG.threshold;
  $("verdict").className = "verdict" + (alarm ? " alarm" : "");
  $("verdictText").textContent = alarm ? "DRONE DETECTED" : "no drone";
  $("prob").textContent = `p = ${cur.p.toFixed(2)}  ·  2 s avg ${cur.smooth.toFixed(2)}`;
  draw();
}

function color(v) { // log-mel value -> inferno-ish
  const x = Math.min(1, Math.max(0, (v + 14) / 16));
  const r = Math.round(255 * Math.min(1, 1.6 * x));
  const g = Math.round(255 * Math.max(0, Math.min(1, 1.8 * x - 0.6)));
  const b = Math.round(255 * Math.max(0, 0.55 - 1.2 * Math.abs(x - 0.25)) + 120 * Math.max(0, x - 0.8));
  return `rgb(${r},${g},${b})`;
}

function draw() {
  const W = spec.width, H = spec.height, n = VIEW_S * 4, cw = W / n;
  sctx.fillStyle = "#0b0e13"; sctx.fillRect(0, 0, W, H);
  tctx.fillStyle = "#0b0e13"; tctx.fillRect(0, 0, W, trace.height);
  const start = n - history.length;
  const bh = H / (mel ? mel.n_mels : 64);
  history.forEach((h, i) => {
    const x = (start + i) * cw;
    for (let m = 0; m < h.col.length; m++) {
      sctx.fillStyle = color(h.col[m]);
      sctx.fillRect(x, H - (m + 1) * bh, cw + 0.5, bh + 0.5);
    }
  });
  sctx.fillStyle = "#8b949e"; sctx.font = "12px system-ui";
  sctx.fillText("8 kHz", 6, 14); sctx.fillText("50 Hz", 6, H - 6);

  const TH = trace.height, y = (p) => TH - 8 - p * (TH - 16);
  history.forEach((h, i) => {
    if (h.smooth >= CFG.threshold) {
      tctx.fillStyle = "rgba(214,51,108,.28)";
      tctx.fillRect((start + i) * cw, 0, cw + 0.5, TH);
    }
  });
  tctx.strokeStyle = "#8b949e"; tctx.setLineDash([5, 5]); tctx.beginPath();
  tctx.moveTo(0, y(CFG.threshold)); tctx.lineTo(W, y(CFG.threshold)); tctx.stroke(); tctx.setLineDash([]);
  tctx.fillStyle = "#8b949e"; tctx.font = "12px system-ui";
  tctx.fillText(`alarm threshold ${CFG.threshold.toFixed(2)}`, 6, y(CFG.threshold) - 4);
  for (const [key, col, lw] of [["p", "rgba(88,166,255,.45)", 1.5], ["smooth", "#58a6ff", 2.5]]) {
    tctx.strokeStyle = col; tctx.lineWidth = lw; tctx.beginPath();
    history.forEach((h, i) => {
      const x = (start + i + 0.5) * cw;
      i ? tctx.lineTo(x, y(h[key])) : tctx.moveTo(x, y(h[key]));
    });
    tctx.stroke();
  }
  tctx.lineWidth = 1;
  tctx.fillText("drone probability", W - 110, 14);
}

function reset() {
  if (stopCurrent) stopCurrent();
  stopCurrent = null;
  history = [];
  draw();
  $("stop").disabled = false;
}

// ---- audio files: decode, resample to 16 kHz, play, and analyse in step with playback ----
async function toMono16k(arrayBuf) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const audio = await ctx.decodeAudioData(arrayBuf);
  ctx.close();
  const len = Math.ceil(audio.duration * SR);
  const off = new OfflineAudioContext(1, len, SR);
  const src = off.createBufferSource();
  src.buffer = audio; src.connect(off.destination); src.start();
  return { wave: (await off.startRendering()).getChannelData(0), audio };
}

async function playBuffer(arrayBuf, name) {
  reset();
  setState(`Analysing ${name}…`);
  const { wave, audio } = await toMono16k(arrayBuf);
  const ctx = new AudioContext();
  const src = ctx.createBufferSource();
  src.buffer = audio; src.connect(ctx.destination);
  const t0 = ctx.currentTime + 0.05;
  src.start(t0);
  let next = WIN, stopped = false, busy = false;
  const tick = async () => {
    if (stopped || busy) return;
    busy = true;
    const now = (ctx.currentTime - t0) * SR;
    while (next <= Math.min(now, wave.length)) {
      const { p, feat } = await score(wave, next - WIN);
      push(next / SR, p, feat);
      next += STEP;
    }
    busy = false;
    if (next > wave.length) { finish(); return; }
    requestAnimationFrame(tick);
  };
  const finish = () => { if (!stopped) { stopped = true; setState(`Done: ${name}`); $("stop").disabled = true; } };
  stopCurrent = () => { stopped = true; try { src.stop(); } catch (e) {} ctx.close(); };
  setState(`Playing ${name}`);
  requestAnimationFrame(tick);
}

async function playUrl(url) {
  playBuffer(await (await fetch(url)).arrayBuffer(), url.split("/").pop());
}

$("file").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (f) playBuffer(await f.arrayBuffer(), f.name);
  e.target.value = "";
});

// ---- microphone: keep a rolling 1 s buffer at 16 kHz and analyse every 0.25 s ----
$("mic").addEventListener("click", async () => {
  reset();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (e) { setState("Microphone permission denied."); return; }
  let ctx;
  try { ctx = new AudioContext({ sampleRate: SR }); ctx.createMediaStreamSource(stream); }
  catch (e) { ctx = new AudioContext(); }
  const ratio = ctx.sampleRate / SR;
  const srcNode = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const ring = new Float32Array(WIN);
  let filled = 0, sinceLast = 0, pos = 0, busy = false;
  proc.onaudioprocess = async (ev) => {
    const x = ev.inputBuffer.getChannelData(0);
    const n = Math.floor(x.length / ratio);
    for (let i = 0; i < n; i++) {           // box-filter resample to 16 kHz (identity when ratio = 1)
      const a = Math.floor(i * ratio), b = Math.max(a + 1, Math.min(x.length, Math.floor((i + 1) * ratio)));
      let acc = 0;
      for (let j = a; j < b; j++) acc += x[j];
      ring[(pos + i) % WIN] = acc / (b - a);
    }
    pos += n; filled += n; sinceLast += n;
    if (filled >= WIN && sinceLast >= STEP && !busy) {
      busy = true; sinceLast = 0;
      const head = pos % WIN, win = new Float32Array(WIN);   // unroll: oldest sample first
      win.set(ring.subarray(head)); win.set(ring.subarray(0, head), WIN - head);
      const t = pos;
      const { p, feat } = await score(win, 0);
      push(t / SR, p, feat);
      busy = false;
    }
  };
  srcNode.connect(proc); proc.connect(ctx.destination);
  stopCurrent = () => { proc.disconnect(); srcNode.disconnect(); stream.getTracks().forEach((tr) => tr.stop()); ctx.close(); };
  setState(`Listening (${Math.round(ctx.sampleRate)} Hz mic)…`);
});

$("stop").addEventListener("click", () => {
  if (stopCurrent) stopCurrent();
  stopCurrent = null; $("stop").disabled = true; setState("Stopped.");
});

init().catch((e) => { setState("Failed to load: " + e.message); console.error(e); });
