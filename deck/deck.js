/* MECH 492 T26 deck: navigation + the interactive pieces.
   All numbers come from window.DECK_DATA (deck_data.js, made by src/export_deck_data.py). */
"use strict";
const D = window.DECK_DATA;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const CLS = ["Normal", "IR", "Ball", "OR"];
const COL = { Normal: "#4f95ee", IR: "#f07a45", Ball: "#2fc48d", OR: "#f0b429" };
const NAME = { Normal: "Healthy", IR: "Inner race", Ball: "Ball", OR: "Outer race" };
const MODELS = ["SVM", "RF", "CNN"];
const MCOL = { SVM: "#a99bff", RF: "#5cc8e8", CNN: "#fe9f6d" };
const INK = "#eef0f5", INK2 = "#a8afbf", INK3 = "#6f7789", GRID = "#232a38";
const FS = D.signals.fs, WIN = D.signals.window, T_WIN = WIN / FS;
const ORD = D.signals.defect_orders;               // BPFI 5.4152, BPFO 3.5848, BSF 4.7135 (= 2*BSF)
const NB = 9, dBall = 0.3126, Dpitch = 1.537;      // CWRU drive-end bearing (inches)
const LOAD_RPM = [1797, 1772, 1750, 1730];
const STOPS = [[0, "#1b1830"], [0.2, "#3b0f70"], [0.45, "#8c2981"], [0.65, "#de4968"], [0.82, "#fe9f6d"], [1, "#fcfdbf"]];

// ------------------------------------------------------------------ helpers
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const rgba = (h, a) => `rgba(${hex(h).join(",")},${a})`;
function heat(v) {
  v = Math.max(0, Math.min(1, v));
  for (let i = 1; i < STOPS.length; i++) {
    if (v <= STOPS[i][0]) {
      const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], t = (v - a) / (b - a), A = hex(ca), B = hex(cb);
      return `rgb(${A.map((x, j) => Math.round(x + (B[j] - x) * t)).join(",")})`;
    }
  }
  return STOPS[STOPS.length - 1][1];
}
/** Size a canvas from its inline CSS size at 2x resolution; returns {ctx, w, h} in CSS pixels. */
function cv(c) {
  const r = 2, w = parseFloat(c.style.width), h = parseFloat(c.style.height);
  c.width = Math.round(w * r); c.height = Math.round(h * r);
  const ctx = c.getContext("2d");
  ctx.setTransform(r, 0, 0, r, 0, 0);
  return { ctx, w, h };
}
/** Draw axes into box {x,y,w,h}; returns value->pixel maps X, Y. */
function axes(ctx, box, xr, yr, o = {}) {
  const { x, y, w, h } = box;
  const lx = (v) => (o.xlog ? (Math.log(v) - Math.log(xr[0])) / (Math.log(xr[1]) - Math.log(xr[0])) : (v - xr[0]) / (xr[1] - xr[0]));
  const X = (v) => x + lx(v) * w;
  const Y = (v) => y + h - ((v - yr[0]) / (yr[1] - yr[0])) * h;
  ctx.save();
  ctx.font = `${o.fs || 14}px Segoe UI, sans-serif`;
  ctx.lineWidth = 1;
  for (const t of o.yticks || []) {
    ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(x, Math.round(Y(t)) + 0.5); ctx.lineTo(x + w, Math.round(Y(t)) + 0.5); ctx.stroke();
    ctx.fillStyle = INK3; ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(o.yfmt ? o.yfmt(t) : t, x - 8, Y(t));
  }
  for (const t of o.xticks || []) {
    if (o.xgrid) { ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(Math.round(X(t)) + 0.5, y); ctx.lineTo(Math.round(X(t)) + 0.5, y + h); ctx.stroke(); }
    ctx.fillStyle = INK3; ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(o.xfmt ? o.xfmt(t) : t, X(t), y + h + 6);
  }
  ctx.strokeStyle = "#3a4153"; ctx.beginPath(); ctx.moveTo(x, y + h + 0.5); ctx.lineTo(x + w, y + h + 0.5); ctx.stroke();
  if (o.xlabel) { ctx.fillStyle = INK2; ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(o.xlabel, x + w / 2, y + h + 26); }
  if (o.ylabel) {
    ctx.save(); ctx.translate(x - (o.ylabelOff || 48), y + h / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = INK2; ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(o.ylabel, 0, 0); ctx.restore();
  }
  ctx.restore();
  return { X, Y };
}
function poly(ctx, xs, ys, X, Y, color, lw = 1.5, dash = null) {
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineJoin = "round";
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  for (let i = 0; i < xs.length; i++) { const px = X(xs[i]), py = Y(ys[i]); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
  ctx.stroke(); ctx.restore();
}
function label(ctx, s, x, y, o = {}) {
  ctx.save(); ctx.font = `${o.weight || 400} ${o.size || 14}px Segoe UI, sans-serif`; ctx.fillStyle = o.color || INK2;
  ctx.textAlign = o.align || "left"; ctx.textBaseline = o.base || "alphabetic"; ctx.fillText(s, x, y); ctx.restore();
}
function vline(ctx, x, y0, y1, color, lw = 1, dash = null) {
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw; if (dash) ctx.setLineDash(dash);
  ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke(); ctx.restore();
}
/** Toggle a group of chip buttons; calls fn(value) on click. */
function chips(root, attr, fn) {
  const bs = $$(`[data-${attr}]`, root);
  bs.forEach((b) => b.addEventListener("click", () => {
    bs.forEach((x) => x.classList.toggle("on", x === b)); fn(b.dataset[attr]);
  }));
}
const fmt = (v, n = 3) => (v == null ? "–" : Number(v).toFixed(n));
let AC = null;                                       // one shared AudioContext (created on first click)
const audio = () => (AC ||= new (window.AudioContext || window.webkitAudioContext)());

// ------------------------------------------------- recordings grid (slides 4 + 11)
const FILES = {
  Normal: [97, 98, 99, 100], IR007: [105, 106, 107, 108], IR014: [169, 170, 171, 172], IR021: [209, 210, 211, 212],
  Ball007: [118, 119, 120, 121], Ball014: [185, 186, 187, 188], Ball021: [222, 223, 224, 225],
  OR007: [130, 131, 132, 133], OR014: [197, 198, 199, 200], OR021: [234, 235, 236, 237],
};
const ROWS = Object.keys(FILES).map((k) => {
  const type = k.replace(/\d+$/, ""), size = type === "Normal" ? 0 : +("0." + k.slice(type.length));
  return { key: k, type, size, label: type === "Normal" ? "Healthy" : `${type === "IR" ? "Inner" : type === "OR" ? "Outer" : "Ball"} ${size.toFixed(3)}` };
});
function buildGrid(el) {
  el.innerHTML = "";
  const add = (cls, html) => { const d = document.createElement("div"); d.className = cls; d.innerHTML = html; el.appendChild(d); return d; };
  add("h", "");
  LOAD_RPM.forEach((rpm, L) => add("h", `${L} HP <span class="faint" style="font-weight:400">· ${rpm} rpm</span>`));
  const cells = {};
  for (const r of ROWS) {
    add("rl", `<span style="color:${COL[r.type]}">${r.label}</span>`);
    cells[r.key] = FILES[r.key].map((f) => add("cell", f));
  }
  return cells;
}

// ======================================================================== components
const COMP = {};

/* ---- slide 1: listen to the bearing ---- */
COMP.hook = (root) => {
  const c = $(".wave", root), cap = $(".hook-cap", root), what = $(".hook-what", root);
  const WHAT = {   // what each clip shows
    Normal: "<b class='c-normal'>Healthy:</b> broadband noise, no periodic impacts.",
    IR: "<b class='c-ir'>Inner-race crack:</b> impacts at about 160 Hz. Amplitude varies once per shaft revolution as the crack passes through the load zone.",
    Ball: "<b class='c-ball'>Ball crack:</b> weaker, irregular impacts. The crack only strikes a race when the ball's rotation brings it into contact.",
    OR: "<b class='c-or'>Outer-race crack:</b> evenly spaced impacts at about 106 Hz, one per ball passing the fixed crack.",
  };
  const wrap = document.createElement("div"); wrap.style.position = "relative"; wrap.style.width = c.style.width;
  c.replaceWith(wrap); wrap.appendChild(c);
  const head = document.createElement("div");
  head.style.cssText = `position:absolute;top:0;height:${parseFloat(c.style.height) - 26}px;width:2px;`
    + "background:#fff;opacity:0;left:0;box-shadow:0 0 10px #fff;pointer-events:none";
  wrap.appendChild(head);
  const pcm = {};
  for (const k of CLS) {
    const b = atob(D.signals.audio[k]), a = new Float32Array(b.length / 2);
    for (let i = 0; i < a.length; i++) a[i] = (((b.charCodeAt(2 * i) | (b.charCodeAt(2 * i + 1) << 8)) << 16) >> 16) / 32768;
    pcm[k] = a;
  }
  let cls = "OR", speed = 0.25, src = null, raf = 0;
  function draw() {
    const { ctx, w, h } = cv(c), x = pcm[cls], n = x.length, mid = (h - 28) / 2, amp = mid - 8;
    ctx.fillStyle = COL[cls];
    for (let px = 0; px < w; px++) {
      const i0 = Math.floor((px * n) / w), i1 = Math.max(i0 + 1, Math.floor(((px + 1) * n) / w));
      let lo = 1, hi = -1;
      for (let i = i0; i < i1; i++) { if (x[i] < lo) lo = x[i]; if (x[i] > hi) hi = x[i]; }
      ctx.fillRect(px, mid - hi * amp, 1, Math.max(1, (hi - lo) * amp));
    }
    for (let s = 0; s <= 10; s++) label(ctx, `${(s / 10).toFixed(1)} s`, (s / 10) * (w - 1), h - 6, { color: INK3, align: s === 0 ? "left" : s === 10 ? "right" : "center", size: 14 });
    label(ctx, NAME[cls] + (cls === "Normal" ? "" : " crack, 0.021 in"), 6, 22, { color: COL[cls], size: 20, weight: 650 });
    const m = D.signals.meta[cls], ratio = m.std_g / D.signals.meta.Normal.std_g;
    what.innerHTML = WHAT[cls];
    cap.textContent = `CWRU file ${m.file_id} (${m.name}), motor at ${m.load_hp} HP, ${m.rpm.toFixed(0)} rpm, 1 s shown.`
      + (cls === "Normal" ? ` RMS ${m.std_g.toFixed(3)} g.` : ` Actual RMS is ${ratio.toFixed(1)}× that of the healthy bearing.`);
  }
  function stop() { if (src) { try { src.stop(); } catch (e) { /* already stopped */ } src = null; } cancelAnimationFrame(raf); head.style.opacity = 0; }
  function play() {
    stop();
    const ac = audio(), buf = ac.createBuffer(1, pcm[cls].length, FS);
    buf.copyToChannel(pcm[cls], 0);
    src = ac.createBufferSource(); src.buffer = buf; src.playbackRate.value = speed;
    const g = ac.createGain(); g.gain.value = 0.7; src.connect(g).connect(ac.destination);
    const t0 = ac.currentTime + 0.02, dur = 1 / speed;
    src.start(t0);
    head.style.opacity = 1;
    const step = () => {
      const f = (ac.currentTime - t0) / dur;
      if (f >= 1) { head.style.opacity = 0; return; }
      head.style.left = `${Math.max(0, f) * 100}%`;
      raf = requestAnimationFrame(step);
    };
    step();
  }
  $$("[data-cls]", root).forEach((b) => b.addEventListener("click", () => {
    $$("[data-cls]", root).forEach((x) => x.classList.toggle("on", x === b));
    cls = b.dataset.cls; draw(); play();
  }));
  chips(root, "speed", (v) => { speed = +v; });
  draw();
  return { leave: stop };
};

/* ---- slide 2: tiny waveform in the pipeline diagram ---- */
function drawMiniWave() {
  const x = D.signals.windows.OR, p = [];
  for (let i = 0; i < 600; i++) p.push(`${i ? "L" : "M"}${(262 + (i / 600) * 146).toFixed(1)},${(85 - Math.max(-4, Math.min(4, x[i])) * 9).toFixed(1)}`);
  $("#miniwave").setAttribute("d", p.join(""));
}

/* ---- slide 3: bearing kinematics explorer ---- */
COMP.bearing = (root) => {
  const svg = $(".brg", root), NS = "http://www.w3.org/2000/svg";
  const mk = (tag, at, parent = svg) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; };
  const Rp = 100, rb = (Rp * dBall) / Dpitch, rIn = Rp - rb, rOut = Rp + rb, SLOW = 40;
  mk("circle", { r: (rOut + 150) / 2, fill: "none", stroke: "#2c3344", "stroke-width": 150 - rOut });
  mk("circle", { r: rOut, fill: "none", stroke: "#4a5266", "stroke-width": 1.5 });
  const shaft = mk("g", {});
  mk("circle", { r: (rIn + 40) / 2, fill: "none", stroke: "#2c3344", "stroke-width": rIn - 40 }, shaft);
  mk("circle", { r: rIn, fill: "none", stroke: "#4a5266", "stroke-width": 1.5 }, shaft);
  mk("circle", { r: 38, fill: "#1b2030", stroke: "#6f7789" }, shaft);
  mk("rect", { x: -5, y: -38, width: 10, height: 14, fill: "#6f7789" }, shaft);
  mk("text", { y: 6, "text-anchor": "middle", "font-size": 13, fill: "#a8afbf", "font-family": "Segoe UI" }, shaft).textContent = "shaft";
  mk("circle", { r: Rp, fill: "none", stroke: "#6f7789", "stroke-dasharray": "2 5", "stroke-width": 1 });
  const irCrack = mk("path", { d: `M-6 ${rIn + 0.5}L0 ${rIn - 9}L6 ${rIn + 0.5}Z`, fill: COL.IR }, shaft);
  const orCrack = mk("path", { d: `M-6 ${rOut - 0.5}L0 ${rOut + 9}L6 ${rOut - 0.5}Z`, fill: COL.OR });
  const balls = [];
  for (let i = 0; i < NB; i++) {
    const g = mk("g", {});
    mk("circle", { r: rb - 1.3, fill: "#c9ced8", stroke: "#0b0d12", "stroke-width": 1 }, g);
    const spin = mk("g", {}, g);
    mk("line", { x1: 0, y1: -(rb - 5), x2: 0, y2: rb - 5, stroke: "#7d8596", "stroke-width": 1.6 }, spin);
    balls.push({ g, spin });
  }
  const ballCrack = mk("circle", { cx: 0, cy: rb - 4, r: 3.4, fill: COL.Ball }, balls[0].spin);
  const flash = mk("circle", { r: 10, fill: "none", stroke: "#ffffff", "stroke-width": 3, opacity: 0 });

  const trace = $(".trace", root), rpmIn = $(".rpm", root), snd = $(".snd", root);
  let fault = "OR", rpm = 1772, th = { s: 0, c: 0, b: 0 }, ticks = [], tPhys = 0, last = 0, raf = 0, flashT = -1, counts = null;
  const rates = () => {
    const fr = rpm / 60, k = dBall / Dpitch, fc = (fr / 2) * (1 - k);
    return { fr, fc, OR: NB * fc, IR: NB * (fr - fc), Ball: (Dpitch / dBall) * fr * (1 - k * k), bsf: (Dpitch / (2 * dBall)) * fr * (1 - k * k) };
  };
  function readout() {
    const r = rates();
    $(".v-fr", root).textContent = `${r.fr.toFixed(2)} Hz`;
    for (const f of ["OR", "IR", "Ball"]) $(`.v-${f}`, root).textContent = `${r[f].toFixed(1)} Hz`;
    $$(".formula", root).forEach((e) => e.classList.toggle("on", e.dataset.f === fault));
    const nm = { OR: "BPFO", IR: "BPFI", Ball: "2·BSF" }[fault], f = r[fault];
    $(".readout", root).innerHTML = `<b>${NAME[fault]} crack</b> at ${rpm} rpm: ${nm} = <b>${f.toFixed(1)} Hz</b> → one impact every <b>${(1000 / f).toFixed(1)} ms</b> → <b class="accent">${(f * T_WIN).toFixed(0)} impacts</b> per 0.17 s window.`;
    $(".rpmv", root).textContent = `${rpm} rpm`;
    irCrack.style.display = fault === "IR" ? "" : "none";
    orCrack.style.display = fault === "OR" ? "" : "none";
    ballCrack.style.display = fault === "Ball" ? "" : "none";
  }
  const tickCount = () => {
    const P = (2 * Math.PI) / NB;
    if (fault === "OR") return Math.floor((th.c - Math.PI / 2) / P);
    if (fault === "IR") return Math.floor((th.s - th.c + Math.PI / 2) / P);
    return Math.floor(th.b / Math.PI);
  };
  function click() {
    if (!snd.checked) return;
    const ac = audio(), t = ac.currentTime, o = ac.createOscillator(), g = ac.createGain();
    o.frequency.value = 2600; o.type = "triangle";
    g.gain.setValueAtTime(0.35, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.05);
    o.connect(g).connect(ac.destination); o.start(t); o.stop(t + 0.06);
  }
  function pose() {
    shaft.setAttribute("transform", `rotate(${(th.s * 180) / Math.PI})`);
    balls.forEach((b, i) => {
      const a = th.c + (2 * Math.PI * i) / NB;
      b.g.setAttribute("transform", `translate(${Rp * Math.cos(a)},${Rp * Math.sin(a)})`);
      b.spin.setAttribute("transform", `rotate(${((a - Math.PI / 2 - th.b) * 180) / Math.PI})`);
    });
  }
  function drawTrace() {
    const { ctx, w, h } = cv(trace), span = T_WIN, mid = h / 2 - 8;
    ctx.fillStyle = "#11151d"; ctx.fillRect(0, 0, w, h - 18);
    const t0 = tPhys - span, tau = 0.0016, fv = 900;
    ctx.strokeStyle = COL[fault]; ctx.lineWidth = 1.2; ctx.beginPath();
    for (let px = 0; px <= w; px += 0.5) {
      const t = t0 + (px / w) * span;
      let y = 0;
      for (const ti of ticks) { const dt = t - ti; if (dt >= 0 && dt < 8 * tau) y += Math.exp(-dt / tau) * Math.sin(2 * Math.PI * fv * dt); }
      const py = mid - y * (mid - 6);
      px ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.stroke();
    label(ctx, `last 0.17 s of machine time = one 2048-sample window · ${ticks.filter((t) => t > t0).length} impacts`, 8, h - 3, { color: INK3, size: 13 });
  }
  function frame(now) {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    const r = rates(), dp = dt / SLOW;
    tPhys += dp;
    th.s += 2 * Math.PI * r.fr * dp; th.c += 2 * Math.PI * r.fc * dp; th.b += 2 * Math.PI * r.bsf * dp;
    const n = tickCount();
    if (counts !== null && n !== counts) {
      ticks.push(tPhys); click(); flashT = now;
      let p;
      if (fault === "OR") p = [0, rOut];
      else if (fault === "IR") p = [Math.cos(th.s + Math.PI / 2) * rIn, Math.sin(th.s + Math.PI / 2) * rIn];
      else { const a = th.c, out = Math.cos(th.b) > 0, rr = out ? rOut : rIn; p = [Math.cos(a) * rr, Math.sin(a) * rr]; }
      flash.setAttribute("cx", p[0]); flash.setAttribute("cy", p[1]);
    }
    counts = n;
    ticks = ticks.filter((t) => t > tPhys - T_WIN - 0.01);
    const fa = flashT < 0 ? 0 : Math.max(0, 1 - (now - flashT) / 260);
    flash.setAttribute("opacity", fa); flash.setAttribute("r", 8 + 14 * (1 - fa));
    pose(); drawTrace();
    raf = requestAnimationFrame(frame);
  }
  chips(root, "fault", (v) => { fault = v; counts = null; ticks = []; readout(); });
  rpmIn.addEventListener("input", () => { rpm = +rpmIn.value; readout(); });
  readout();
  tPhys = T_WIN;                                     // start with one window of ticks already in the trace
  for (let ti = 0.004; ti < T_WIN; ti += 1 / rates().OR) ticks.push(ti);
  pose(); drawTrace();
  return {
    enter() { last = performance.now(); cancelAnimationFrame(raf); raf = requestAnimationFrame(frame); },
    leave() { cancelAnimationFrame(raf); },
  };
};

/* ---- slide 4: data grid + example windows ---- */
COMP.data = (root) => {
  const cells = buildGrid($(".recgrid", root));
  for (const r of ROWS) cells[r.key].forEach((c) => {
    const a = r.type === "Normal" ? 1 : { 0.007: 0.5, 0.014: 0.72, 0.021: 1 }[r.size];
    c.style.background = rgba(COL[r.type], a);
  });
  const { ctx, w, h } = cv($(".wins", root)), rowH = (h - 26) / 4;
  CLS.forEach((k, i) => {
    const x = D.signals.windows[k], y0 = i * rowH + rowH / 2;
    ctx.strokeStyle = COL[k]; ctx.lineWidth = 1; ctx.beginPath();
    for (let n = 0; n < x.length; n++) {
      const px = 110 + (n / (x.length - 1)) * (w - 116), py = y0 - (Math.max(-6, Math.min(6, x[n])) / 6) * (rowH / 2 - 4);
      n ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.stroke();
    label(ctx, NAME[k], 0, y0 + 5, { color: COL[k], size: 16, weight: 650 });
  });
  [0, 50, 100, 150].forEach((ms) => label(ctx, `${ms} ms`, 110 + ((ms / 1000) / T_WIN) * (w - 116), h - 4, { color: INK3, size: 13, align: "center" }));
};

/* ---- slide 5: spectra after the low-pass ---- */
COMP.checks = (root) => {
  const { ctx, w, h } = cv($(".spec", root)), f = D.signals.rawspec.f;
  const all = CLS.flatMap((k) => D.signals.rawspec.db[k]), top = Math.ceil(Math.max(...all) / 20) * 20, bot = top - 180;
  const { X, Y } = axes(ctx, { x: 70, y: 30, w: w - 90, h: h - 90 }, [0, 6000], [bot, top], {
    xticks: [0, 1000, 2000, 3000, 4000, 5000, 6000], xfmt: (v) => v / 1000, yticks: [bot, bot + 40, bot + 80, bot + 120, bot + 160],
    xlabel: "frequency (kHz)", ylabel: "power (dB)", fs: 14,
  });
  vline(ctx, X(5000), 30, h - 60, "#fe9f6d", 1.5, [5, 4]);
  label(ctx, "5 kHz low-pass", X(5000) - 6, 48, { color: "#fe9f6d", align: "right", size: 15, weight: 600 });
  CLS.forEach((k, i) => {
    poly(ctx, f, D.signals.rawspec.db[k].map((v) => Math.max(bot, v)), X, Y, COL[k], 1.6);
    label(ctx, NAME[k], 90, Y(bot + 60) + i * 22, { color: COL[k], size: 16, weight: 650 });
  });
};

/* ---- slide 6: envelope analysis ---- */
COMP.envelope = (root) => {
  const e = D.envcheck;
  $(".envcheck", root).innerHTML = [["IR", "Inner"], ["OR", "Outer"], ["Ball", "Ball"]].map(([k, n]) => {
    const tot = Object.values(e[k]).reduce((a, b) => a + b, 0);
    return `<span style="color:${COL[k]}">${n} ${tot}/12</span>`;
  }).join(" &nbsp;·&nbsp; ") + `<div class="faint" style="font-family:var(--sans); font-size:16px; margin-top:4px">All four outer-race 0.014 in recordings fail (largest peak at BPFI).</div>`;
  {
    const { ctx, w, h } = cv($(".env", root)), b = D.signals.or_band, en = D.signals.or_env;
    const t = b.map((_, i) => (i / FS) * 1000), m = Math.max(...en) * 1.05;
    const { X, Y } = axes(ctx, { x: 40, y: 30, w: w - 50, h: h - 70 }, [0, T_WIN * 1000], [-m, m], { xticks: [0, 25, 50, 75, 100, 125, 150], xlabel: "time (ms) · one outer-race window", fs: 13 });
    poly(ctx, t, b, X, Y, "#5b6477", 0.8);
    poly(ctx, t, en, X, Y, COL.OR, 2);
    label(ctx, "band-passed 2–5 kHz (ringing)", 44, 20, { color: INK2, size: 15 });
    label(ctx, "envelope e(t)", 300, 20, { color: COL.OR, size: 15, weight: 650 });
  }
  const sc = $(".envspec", root);
  function spec(k) {
    const { ctx, w, h } = cv(sc), f = D.signals.envspec.f, a = D.signals.envspec.a[k], fr = D.signals.meta[k].rpm / 60;
    const { X, Y } = axes(ctx, { x: 40, y: 44, w: w - 50, h: h - 90 }, [0, 600], [0, 1.08], { xticks: [0, 100, 200, 300, 400, 500, 600], xlabel: "envelope frequency (Hz)", fs: 13 });
    vline(ctx, X(fr), 44, h - 46, INK3, 1, [2, 3]);
    label(ctx, "f_r", X(fr), 38, { color: INK3, size: 13, align: "center" });
    const lines = [["BPFI", "IR", "BPFI"], ["BPFO", "OR", "BPFO"], ["BSF", "Ball", "2·BSF"]];
    for (const [key, c, nm] of lines) {
      for (let hm = 1; hm <= 4; hm++) {
        const fx = hm * ORD[key] * fr; if (fx > 600) break;
        vline(ctx, X(fx), 44, h - 46, rgba(COL[c], hm === 1 ? 0.95 : 0.45), hm === 1 ? 1.6 : 1, [5, 4]);
      }
      label(ctx, nm, X(ORD[key] * fr), key === "BSF" ? 22 : 38, { color: COL[c], size: 14, weight: 700, align: "center" });
    }
    poly(ctx, f, a, X, Y, COL[k], 1.6);
    const m = D.signals.meta[k];
    label(ctx, `${NAME[k]}${k === "Normal" ? "" : " 0.021 in"}, file ${m.file_id}, ${m.rpm.toFixed(0)} rpm`, w - 8, 22, { color: COL[k], size: 15, weight: 650, align: "right" });
  }
  chips(root, "cls", spec);
  spec("OR");
};

/* ---- slide 7: convolution explorer ---- */
COMP.conv = (root) => {
  const F = D.filters, x = D.signals.windows.OR, K = 64, S = 8, P = 28;
  const xp = new Float32Array(WIN + 2 * P); xp.set(x, P);
  let fi = F.peak_khz.findIndex((p) => p >= 3) >= 0 ? F.peak_khz.findIndex((p) => p >= 3) : 8, t = 0, raf = 0, playing = false, y = [];
  const sel = $(".fsel", root), slider = $(".tpos", root), playB = $(".play", root);
  F.peak_khz.forEach((p, i) => {
    const b = document.createElement("button");
    b.className = "chip"; b.style.cssText = `padding:5px 0; width:33px; font-size:14px; border-color:${heat(0.25 + 0.75 * (p / 6))}`;
    b.textContent = i + 1; b.title = `peak ${p} kHz`;
    b.addEventListener("click", () => { fi = i; compute(); drawAll(); });
    sel.appendChild(b);
  });
  function compute() {
    const w = F.taps[fi];
    y = Array.from({ length: 256 }, (_, tt) => { let s = 0; for (let k = 0; k < K; k++) s += w[k] * xp[S * tt + k]; return s; });
    $$("button", sel).forEach((b, i) => b.classList.toggle("on", i === fi));
  }
  function drawTaps() {
    const { ctx, w, h } = cv($(".taps", root)), taps = F.taps[fi], m = Math.max(...taps.map(Math.abs));
    const a = axes(ctx, { x: 10, y: 30, w: 260, h: h - 70 }, [0, 63], [-m * 1.1, m * 1.1], { xticks: [0, 32, 63], xlabel: "tap k", fs: 13 });
    ctx.strokeStyle = heat(0.85); ctx.lineWidth = 2;
    taps.forEach((v, k) => { ctx.beginPath(); ctx.moveTo(a.X(k), a.Y(0)); ctx.lineTo(a.X(k), a.Y(v)); ctx.stroke(); });
    label(ctx, `weights w (filter ${fi + 1})`, 10, 18, { color: INK, size: 15, weight: 650 });
    const b = axes(ctx, { x: 320, y: 30, w: w - 330, h: h - 70 }, [0, 6000], [0, 1.05], { xticks: [0, 2000, 4000, 6000], xfmt: (v) => v / 1000, xlabel: "frequency (kHz)", fs: 13 });
    ctx.save(); ctx.fillStyle = "rgba(254,159,109,.08)"; ctx.fillRect(b.X(2500), 30, b.X(3800) - b.X(2500), h - 70); ctx.restore();
    poly(ctx, F.f, F.H[fi], b.X, b.Y, heat(0.85), 2);
    label(ctx, `|W(f)|, peak ${F.peak_khz[fi]} kHz`, 320, 18, { color: INK, size: 15, weight: 650 });
  }
  function drawSig() {
    const { ctx, w, h } = cv($(".sig", root));
    const { X, Y } = axes(ctx, { x: 10, y: 28, w: w - 20, h: h - 72 }, [-P, WIN + P], [-7, 7], { xticks: [0, 512, 1024, 1536, 2048], xlabel: "sample n", fs: 13 });
    poly(ctx, x.map((_, n) => n), x.map((v) => Math.max(-7, Math.min(7, v))), X, Y, "#7b8396", 0.8);
    const s0 = S * t - P, s1 = s0 + K;
    ctx.fillStyle = "rgba(254,159,109,.18)"; ctx.fillRect(X(s0), 28, X(s1) - X(s0), h - 72);
    ctx.strokeStyle = "#fe9f6d"; ctx.lineWidth = 1.5; ctx.strokeRect(X(s0), 28, X(s1) - X(s0), h - 72);
    const taps = F.taps[fi], m = Math.max(...taps.map(Math.abs));
    poly(ctx, taps.map((_, k) => s0 + k), taps.map((v) => (v / m) * 5.5), X, Y, "#ffffff", 1.6);
    label(ctx, "input x[n] (outer race, z-scored) with kernel w at position t", 10, 18, { color: INK, size: 15, weight: 650 });
    label(ctx, `t = ${t} → samples ${s0} … ${s1 - 1}`, w - 10, 18, { color: "#fe9f6d", size: 15, align: "right", weight: 600 });
  }
  function drawOut() {
    const { ctx, w, h } = cv($(".out", root)), m = Math.max(...y.map(Math.abs)) * 1.1;
    const { X, Y } = axes(ctx, { x: 10, y: 28, w: w - 20, h: h - 72 }, [0, 255], [-m, m], { xticks: [0, 64, 128, 192, 255], xlabel: "output index t (256 values)", fs: 13 });
    poly(ctx, y.map((_, i) => i), y, X, Y, "#3a4153", 1.2);
    poly(ctx, y.slice(0, t + 1).map((_, i) => i), y.slice(0, t + 1), X, Y, heat(0.85), 1.8);
    ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(X(t), Y(y[t]), 4.5, 0, 7); ctx.fill();
    label(ctx, `output y[t] = dot product = ${y[t].toFixed(2)}`, 10, 18, { color: INK, size: 15, weight: 650 });
  }
  function drawAll() { drawTaps(); drawSig(); drawOut(); slider.value = t; }
  slider.addEventListener("input", () => { t = +slider.value; drawSig(); drawOut(); });
  function stopPlay() { playing = false; cancelAnimationFrame(raf); playB.textContent = "▶ play"; }
  playB.addEventListener("click", () => {
    if (playing) return stopPlay();
    playing = true; playB.textContent = "❚❚ pause";
    if (t >= 255) t = 0;
    let lastT = performance.now();
    const step = (now) => {
      if (now - lastT > 22) { t = Math.min(255, t + 1); lastT = now; slider.value = t; drawSig(); drawOut(); }
      if (t >= 255) return stopPlay();
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
  });
  compute(); drawAll();
  return { leave: stopPlay };
};

/* ---- slide 8: architecture table + receptive field ---- */
const LAYERS = [
  ["Input", "z-scored window", "1 × 2048", "–", 1],
  ["Conv 1", "16 kernels, K = 64, s = 8", "16 × 256", "1,040", 64],
  ["Pool 1", "max over 2", "16 × 128", "", 72],
  ["Conv 2", "32 kernels, K = 3", "32 × 128", "1,568", 104],
  ["Pool 2", "max over 2", "32 × 64", "", 120],
  ["Conv 3", "64 kernels, K = 3", "64 × 64", "6,208", 184],
  ["Pool 3", "max over 2", "64 × 32", "", 216],
  ["Conv 4", "64 kernels, K = 3", "64 × 32", "12,352", 344],
  ["Pool 4", "max over 2", "64 × 16", "", 408],
  ["GAP", "mean over time", "64", "–", 2048],
  ["Linear", "64 → 10, softmax", "10", "650", 2048],
];
COMP.arch = (root) => {
  const tab = $(".layers", root), cap = $(".rfcap", root), x = D.signals.windows.OR;
  const period = FS / (ORD.BPFO * (D.signals.meta.OR.rpm / 60));     // samples between outer-race ticks
  tab.innerHTML = `<tr><th>layer</th><th>operation</th><th>output</th><th>params</th><th>sees (samples)</th></tr>`
    + LAYERS.map((L, i) => `<tr class="click" data-i="${i}"><td><b>${L[0]}</b></td><td class="muted" style="text-align:left">${L[1]}</td><td class="mono">${L[2]}</td><td class="mono">${L[3]}</td><td class="mono">${L[4] >= 2048 ? "all" : L[4]}</td></tr>`).join("");
  function show(i) {
    $$("tr[data-i]", tab).forEach((r) => r.classList.toggle("sel", +r.dataset.i === i));
    const rf = Math.min(LAYERS[i][4], WIN), { ctx, w, h } = cv($(".rf", root));
    const { X, Y } = axes(ctx, { x: 10, y: 34, w: w - 20, h: h - 100 }, [0, WIN], [-7, 7], { fs: 13 });
    poly(ctx, x.map((_, n) => n), x.map((v) => Math.max(-7, Math.min(7, v))), X, Y, "#7b8396", 0.8);
    const s0 = rf >= WIN ? 0 : 1024 - rf / 2, s1 = s0 + rf;
    ctx.fillStyle = "rgba(254,159,109,.16)"; ctx.fillRect(X(s0), 34, Math.max(2, X(s1) - X(s0)), h - 100);
    ctx.strokeStyle = "#fe9f6d"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(X(s0), 30); ctx.lineTo(X(s0), 24); ctx.lineTo(X(s1), 24); ctx.lineTo(X(s1), 30); ctx.stroke();
    label(ctx, `${LAYERS[i][0]}: ${rf} samples = ${((rf / FS) * 1000).toFixed(1)} ms`, X((s0 + s1) / 2), 18, { color: "#fe9f6d", size: 15, weight: 700, align: "center" });
    const ry = h - 40;  // ruler of outer-race tick periods
    ctx.strokeStyle = COL.OR; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(X(0), ry); ctx.lineTo(X(WIN), ry); ctx.stroke();
    for (let s = 0; s <= WIN; s += period) { ctx.beginPath(); ctx.moveTo(X(s), ry - 6); ctx.lineTo(X(s), ry + 6); ctx.stroke(); }
    label(ctx, `outer-race impact spacing: ${period.toFixed(0)} samples = ${((period / FS) * 1000).toFixed(1)} ms`, 10, h - 12, { color: COL.OR, size: 14 });
    const nt = rf / period;
    cap.innerHTML = i === 0 ? "Input: one value = one sample."
      : rf >= WIN ? "Each output depends on the <b>whole window</b> (about 18 outer-race impacts), independent of where the impacts occur."
      : `Receptive field of <b>${LAYERS[i][0]}</b>: ${rf} samples = <b>${((rf / FS) * 1000).toFixed(1)} ms</b> ≈ <b class="accent">${nt.toFixed(1)}</b> outer-race impact periods`
        + (nt >= 2 ? ", so one value spans several impacts." : ", so one value covers at most one impact.");
  }
  $$("tr[data-i]", tab).forEach((r) => r.addEventListener("click", () => show(+r.dataset.i)));
  show(8);
};

/* ---- slide 9: parameter breakdown ---- */
COMP.params = (c) => {
  const parts = [["Conv 1", 1040], ["Conv 2", 1568], ["Conv 3", 6208], ["Conv 4", 12352], ["Batch-norm", 352], ["Linear", 650]];
  const tot = parts.reduce((a, p) => a + p[1], 0), { ctx, w } = cv(c);
  let x0 = 0;
  parts.forEach(([n, v], i) => {
    const pw = (v / tot) * w, col = heat(0.3 + 0.12 * i);
    ctx.fillStyle = col; ctx.fillRect(x0, 20, pw - 2, 46);
    if (pw > 60) label(ctx, n, x0 + 6, 86, { color: INK, size: 15, weight: 650 }), label(ctx, v.toLocaleString(), x0 + 6, 106, { color: INK2, size: 14 });
    x0 += pw;
  });
  label(ctx, "small parts: Conv 1 1,040 · Conv 2 1,568 · Batch-norm 352 (γ, β) · Linear 650", 0, 150, { color: INK2, size: 15 });
  label(ctx, "Conv 4 = 64 × 64 × 3 + 64 = 12,352 (more than half of all weights)", 0, 176, { color: INK2, size: 15 });
};

/* ---- slide 11: split toggle ---- */
COMP.splits = (root) => {
  const cells = buildGrid($(".recgrid", root)), sub = $(".sub", root), R = D.results;
  let mode = "lolo", load = 1, size = "021";
  const TXT = {
    leaky: ["Random windows (negative control)", "Windows are assigned at random, so every recording appears in both sets and overlapping windows share samples. Not a valid test."],
    lolo: ["Unseen load (LOLO, required split)", "Train on three loads, test on the fourth. No recording is in both sets, but each test bearing was seen in training at the other loads."],
    loso: ["Unseen bearing (LOSO, added test)", "Hold out one crack size <b>and</b> one load, so the test bearings were never seen in training. 4 classes (fault type only)."],
  };
  function subControls() {
    sub.innerHTML = "";
    const grp = (lbl, vals, cur, fn, fmtv) => {
      const s = document.createElement("span"); s.className = "label"; s.textContent = lbl; sub.appendChild(s);
      vals.forEach((v) => {
        const b = document.createElement("button"); b.className = "chip" + (v === cur ? " on" : ""); b.textContent = fmtv(v);
        b.addEventListener("click", () => { fn(v); subControls(); paint(); }); sub.appendChild(b);
      });
    };
    if (mode !== "leaky") grp("test load", [0, 1, 2, 3], load, (v) => (load = v), (v) => `${v}`);
    if (mode === "loso") grp("  size", ["007", "014", "021"], size, (v) => (size = v), (v) => `.${v}`);
    if (mode === "leaky") sub.innerHTML = '<span class="label">random 80 / 20 split of all windows</span>';
  }
  function role(r, L) {
    if (mode === "leaky") return "mix";
    if (mode === "lolo") return L === load ? "test" : "train";
    const held = r.type !== "Normal" && Math.abs(r.size - +("0." + size)) < 1e-6;
    if (L === load) return r.type === "Normal" || held ? "test" : "unused";
    return held ? "unused" : "train";
  }
  function paint() {
    for (const r of ROWS) cells[r.key].forEach((c, L) => {
      const ro = role(r, L);
      c.style.background = ro === "mix" ? "repeating-linear-gradient(135deg,#4f95ee 0 7px,#fe9f6d 7px 11px)"
        : ro === "test" ? "#fe9f6d" : ro === "train" ? "#4f95ee" : "#222836";
      c.style.color = ro === "unused" ? "#4a5266" : "#0b0d12";
    });
    $(".modetitle", root).textContent = TXT[mode][0];
    $(".modetext", root).innerHTML = TXT[mode][1];
    const val = (m) => mode === "leaky" ? R.summary.LEAKY_random[m].mean
      : mode === "lolo" ? R.lolo_folds[m][load] : R.loso_folds[m][`LOSO_s${size}_L${load}`];
    $(".bars", root).innerHTML = MODELS.map((m) => `<div class="bar"><b style="color:${MCOL[m]}">${m}</b><div class="track"><div class="fill" style="background:${MCOL[m]}"></div></div><span class="v">${fmt(val(m))}</span></div>`).join("");
    requestAnimationFrame(() => $$(".fill", root).forEach((f, i) => (f.style.width = `${val(MODELS[i]) * 100}%`)));
    $(".scorecap", root).textContent = mode === "loso"
      ? `4-class macro-F1 on this fold (guessing ≈ 0.25). Unseen ${"0." + size} in at ${load} HP.`
      : mode === "lolo" ? `10-class macro-F1, test load ${load} HP.` : "10-class macro-F1 (1 fold).";
  }
  $(".sumtab", root).innerHTML = `<tr><th>mean ± sd</th><th>random</th><th>unseen load</th><th>unseen bearing</th></tr>`
    + MODELS.map((m) => {
      const s = R.summary, cell = (k) => `${fmt(s[k][m].mean, 2)}${s[k][m].n > 1 ? ` <span class="faint">± ${fmt(s[k][m].std, 2)}</span>` : ""}`;
      return `<tr><td style="color:${MCOL[m]}"><b>${m}</b></td><td class="mono">${cell("LEAKY_random")}</td><td class="mono">${cell("LOLO")}</td><td class="mono">${cell("LOSO")}</td></tr>`;
    }).join("");
  chips(root, "mode", (v) => { mode = v; subControls(); paint(); });
  subControls(); paint();
};

/* ---- slide 12: unseen bearing: confusion + embedding ---- */
COMP.loso = (root) => {
  const cm = $(".cm", root), sc = $(".sc", root);
  function drawCM(s) {
    const { ctx, w, h } = cv(cm), C = D.confusion[`loso_${s}`].counts, n = 4, x0 = 140, y0 = 40, cs = Math.min((w - x0 - 10) / n, (h - y0 - 70) / n);
    C.forEach((row, i) => {
      const tot = row.reduce((a, b) => a + b, 0);
      row.forEach((v, j) => {
        const p = tot ? v / tot : 0;
        ctx.fillStyle = p > 0 ? heat(0.12 + 0.88 * p) : "#141822"; ctx.fillRect(x0 + j * cs + 2, y0 + i * cs + 2, cs - 4, cs - 4);
        label(ctx, `${Math.round(p * 100)}%`, x0 + j * cs + cs / 2, y0 + i * cs + cs / 2 + 8, { color: p > 0.6 ? "#1b1306" : INK, size: 22, weight: 700, align: "center" });
      });
      label(ctx, NAME[CLS[i]], x0 - 12, y0 + i * cs + cs / 2 + 6, { color: COL[CLS[i]], size: 17, weight: 650, align: "right" });
      label(ctx, NAME[CLS[i]], x0 + i * cs + cs / 2, y0 + n * cs + 24, { color: COL[CLS[i]], size: 16, weight: 650, align: "center" });
    });
    label(ctx, "predicted →", x0 + (n * cs) / 2, y0 + n * cs + 50, { color: INK2, size: 15, align: "center" });
    label(ctx, "true ↓", x0 - 12, 26, { color: INK2, size: 15, align: "right" });
    label(ctx, `CNN, unseen 0.${s} in, all 4 loads (% of each true class)`, x0, 26, { color: INK, size: 15, weight: 650 });
    const parts = [1, 2, 3].map((i) => { const r = C[i], j = r.indexOf(Math.max(...r)), p = Math.round((100 * r[j]) / r.reduce((a, b) => a + b, 0)); return `${NAME[CLS[i]]} → ${j === i ? "<b>correct</b>" : `<b>${NAME[CLS[j]]}</b>`} (${p}%)`; });
    $(".cmcap", root).innerHTML = parts.join(" · ") + `<br>CNN macro-F1 for unseen 0.${s} in: <b>${fmt(D.results.loso_by_size.CNN["0." + s], 2)}</b> (RF ${fmt(D.results.loso_by_size.RF["0." + s], 2)}, SVM ${fmt(D.results.loso_by_size.SVM["0." + s], 2)})`;
  }
  function drawSC(space) {
    const E = D.embed, Z = E[space], { ctx, w, h } = cv(sc);
    const xs = Z.map((p) => p[0]), ys = Z.map((p) => p[1]);
    const pad = (a) => { const lo = Math.min(...a), hi = Math.max(...a), d = (hi - lo) * 0.06; return [lo - d, hi + d]; };
    const { X, Y } = axes(ctx, { x: 30, y: 30, w: w - 40, h: h - 70 }, pad(xs), pad(ys), { xlabel: "PC 1", fs: 13 });
    label(ctx, space === "cnn" ? "CNN: 64 global-average-pool outputs → 2-D" : "Hand-crafted: 27 features → 2-D", 30, 20, { color: INK, size: 15, weight: 650 });
    const order = Z.map((_, i) => i).sort((a, b) => E.test[a] - E.test[b]);
    for (const i of order) {
      const c = COL[CLS[E.cls[i]]], px = X(Z[i][0]), py = Y(Z[i][1]);
      if (E.test[i]) {
        ctx.strokeStyle = "#0b0d12"; ctx.lineWidth = 4.5; ctx.beginPath(); ctx.moveTo(px - 5, py - 5); ctx.lineTo(px + 5, py + 5); ctx.moveTo(px + 5, py - 5); ctx.lineTo(px - 5, py + 5); ctx.stroke();
        ctx.strokeStyle = c; ctx.lineWidth = 2.2; ctx.stroke();
      } else {
        ctx.fillStyle = rgba(c, 0.45);
        if (Math.abs(E.size[i] - 0.014) < 1e-6) ctx.fillRect(px - 2.6, py - 2.6, 5.2, 5.2);
        else { ctx.beginPath(); ctx.arc(px, py, 2.8, 0, 7); ctx.fill(); }
      }
    }
  }
  $(".scleg", root).innerHTML = CLS.map((k) => `<span><i style="background:${COL[k]}"></i>${NAME[k]}</span>`).join("")
    + `<span>● 0.007 train</span><span>■ 0.014 train</span><span style="color:#fff">✕ 0.021 never seen (test, 1 HP)</span>`;
  chips(root, "size", drawCM);
  chips(root, "space", drawSC);
  drawCM("021"); drawSC("cnn");
};

/* ---- ResNet comparison ---- */
COMP.resnet = (root) => {
  const RN = D.resnet, COLS = { ...MCOL, "ResNet-S": "#f07ab8", "ResNet-D": "#e0457b", "Plain-D": "#8f97a8" };
  const CONVS = { CNN: 4, "ResNet-S": 7, "ResNet-D": 17, "Plain-D": 17 };
  $(".rtab", root).innerHTML = `<tr><th>model</th><th>params</th><th>conv layers</th><th>train / fold</th><th>load</th><th>bearing</th></tr>`
    + ["CNN", "ResNet-S", "ResNet-D", "Plain-D"].map((m) => `<tr><td style="color:${COLS[m]}; white-space:nowrap"><b>${m}</b></td>`
      + `<td class="mono">${RN.info[m].params.toLocaleString()}</td><td class="mono">${CONVS[m]}</td><td class="mono">${RN.info[m].fit_s} s</td>`
      + `<td class="mono">${fmt(RN.scores.LOLO[m].mean, 2)}</td><td class="mono">${fmt(RN.scores.LOSO[m].mean, 2)}</td></tr>`).join("");
  function bars(test) {
    const { ctx, w, h } = cv($(".rbars", root)), S = RN.scores[test], ms = RN.order;
    const { X, Y } = axes(ctx, { x: 50, y: 30, w: w - 60, h: h - 64 }, [0, ms.length], [0, 1.05],
      { yticks: [0, 0.25, 0.5, 0.75, 1.0], yfmt: (v) => v.toFixed(2), fs: 13 });
    label(ctx, `${test === "LOLO" ? "Unseen load, 10 classes" : "Unseen bearing, 4 classes"}: macro-F1, mean over folds (line = min–max)`, 50, 18,
      { color: INK, size: 15, weight: 650 });
    ms.forEach((m, i) => {
      const s = S[m], x0 = X(i + 0.18), x1 = X(i + 0.82), xc = X(i + 0.5);
      ctx.fillStyle = COLS[m]; ctx.fillRect(x0, Y(s.mean), x1 - x0, Y(0) - Y(s.mean));
      ctx.strokeStyle = "#d0d4dc"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(xc, Y(s.min)); ctx.lineTo(xc, Y(s.max)); ctx.stroke();
      label(ctx, s.mean.toFixed(2), xc, Y(Math.max(s.mean, s.max)) - 6, { color: INK, size: 14, weight: 700, align: "center" });
      label(ctx, m, xc, h - 14, { color: COLS[m], size: 14, weight: 650, align: "center" });
    });
  }
  {
    const { ctx, w, h } = cv($(".rcurve", root)), C = RN.curves;
    const { X, Y } = axes(ctx, { x: 50, y: 30, w: w - 70, h: h - 72 }, [1, 20], [Math.log10(0.002), Math.log10(3)], {
      xticks: [1, 3, 5, 10, 15, 20], yticks: [-2, -1, 0], yfmt: (v) => String(10 ** v), xlabel: "epoch", fs: 13, xgrid: true,
    });
    for (const m of ["ResNet-S", "Plain-D", "ResNet-D"]) {
      const c = C[m], n = c.epoch.filter((e) => e <= 20).length;
      poly(ctx, c.epoch.slice(0, n), c.train_loss.slice(0, n).map((v) => Math.log10(v)), X, Y, COLS[m], m === "ResNet-S" ? 1.5 : 2.6, m === "ResNet-S" ? [5, 4] : null);
    }
    ["ResNet-D", "Plain-D", "ResNet-S"].forEach((m, i) => label(ctx, m + (m === "Plain-D" ? " (no skips)" : ""), w - 24, 50 + i * 20, { color: COLS[m], size: 14, weight: 650, align: "right" }));
    const a = C["ResNet-D"].train_loss[2], b = C["Plain-D"].train_loss[2];
    vline(ctx, X(3), 30, h - 42, "#fe9f6d", 1, [3, 3]);
    label(ctx, "Training loss (log), mean of 4 unseen-load folds", 50, 18, { color: INK, size: 15, weight: 650 });
    label(ctx, `epoch 3: ${b.toFixed(3)} no skips, ${a.toFixed(3)} with skips`, w - 10, 18, { color: "#fe9f6d", size: 15, weight: 650, align: "right" });
  }
  chips(root, "test", bars);
  bars("LOSO");
};

/* ---- slide 13: data amount, model size, cost ---- */
COMP.studies = (root) => {
  const R = D.results;
  {
    const { ctx, w, h } = cv($(".lc", root));
    const { X, Y } = axes(ctx, { x: 70, y: 20, w: w - 84, h: h - 76 }, [0.7, 9.5], [0.3, 1.02], {
      xlog: true, xticks: [0.81, 2.02, 4.03, 8.07], xfmt: (v) => v.toFixed(1), yticks: [0.4, 0.6, 0.8, 1.0], yfmt: (v) => v.toFixed(1),
      xlabel: "seconds of each training recording", ylabel: "macro-F1", ylabelOff: 50, fs: 14, xgrid: true,
    });
    for (const t of ["LOLO", "LOSO"]) for (const m of MODELS) {
      const c = R.curve[t][m];
      poly(ctx, c.seconds, c.mean, X, Y, MCOL[m], 2.4, t === "LOSO" ? [7, 5] : null);
      c.seconds.forEach((s, i) => { ctx.fillStyle = MCOL[m]; ctx.beginPath(); ctx.arc(X(s), Y(c.mean[i]), 3.5, 0, 7); ctx.fill(); });
    }
    MODELS.forEach((m, i) => label(ctx, m, X(0.8) + i * 60, Y(0.36), { color: MCOL[m], size: 16, weight: 700 }));
    label(ctx, "unseen load (solid)", w - 16, Y(1.0) + 24, { color: INK2, size: 14, align: "right" });
    label(ctx, "unseen bearing (dashed)", X(0.8), Y(0.85), { color: INK2, size: 14 });
  }
  {
    const { ctx, w, h } = cv($(".ms", root));
    const L = R.size.LOLO, S = R.size.LOSO;
    const { X, Y } = axes(ctx, { x: 70, y: 20, w: w - 90, h: h - 76 }, [1400, 110000], [0.3, 1.02], {
      xlog: true, xticks: L.params, xfmt: (v) => (v >= 1000 ? `${(v / 1000).toFixed(v < 10000 ? 1 : 0)}k` : v), yticks: [0.4, 0.6, 0.8, 1.0], yfmt: (v) => v.toFixed(1),
      xlabel: "CNN parameters", ylabel: "macro-F1", ylabelOff: 50, fs: 14, xgrid: true,
    });
    poly(ctx, L.params, L.mean, X, Y, MCOL.CNN, 2.4);
    poly(ctx, S.params, S.mean, X, Y, MCOL.CNN, 2.4, [7, 5]);
    [L, S].forEach((s) => s.params.forEach((p, i) => { ctx.fillStyle = MCOL.CNN; ctx.beginPath(); ctx.arc(X(p), Y(s.mean[i]), 3.5, 0, 7); ctx.fill(); }));
    label(ctx, "unseen load", w - 20, Y(L.mean[3]) + 22, { color: INK2, size: 14, align: "right" });
    label(ctx, "unseen bearing", w - 20, Y(S.mean[3]) - 14, { color: INK2, size: 14, align: "right" });
  }
  $(".timing", root).innerHTML = `<tr><th>model</th><th>train (s)</th><th>predict / window (ms)</th></tr>`
    + R.timing.map((t) => `<tr><td style="color:${MCOL[t.model]}"><b>${t.model}</b></td><td class="mono">${t.train_s.toFixed(1)}</td><td class="mono">${t.predict_ms.toFixed(2)}${t.single_ms ? ` <span class="faint">(${t.single_ms.toFixed(2)} alone)</span>` : ""}</td></tr>`).join("");
};

/* ---- backup: per-fold tables ---- */
COMP.backupTables = (root) => {
  const R = D.results;
  $(".lolo", root).innerHTML = `<tr><th>test load</th>${MODELS.map((m) => `<th style="color:${MCOL[m]}">${m}</th>`).join("")}</tr>`
    + [0, 1, 2, 3].map((L) => `<tr><td>${L} HP</td>${MODELS.map((m) => `<td class="mono">${fmt(R.lolo_folds[m][L])}</td>`).join("")}</tr>`).join("")
    + `<tr><td><b>mean</b></td>${MODELS.map((m) => `<td class="mono"><b>${fmt(R.summary.LOLO[m].mean)}</b></td>`).join("")}</tr>`;
  $(".loso", root).innerHTML = `<tr><th>unseen size</th>${MODELS.map((m) => `<th style="color:${MCOL[m]}">${m}</th>`).join("")}</tr>`
    + ["0.007", "0.014", "0.021"].map((s) => `<tr><td>${s} in</td>${MODELS.map((m) => `<td class="mono">${fmt(R.loso_by_size[m][s])}</td>`).join("")}</tr>`).join("")
    + `<tr><td><b>mean</b></td>${MODELS.map((m) => `<td class="mono"><b>${fmt(R.summary.LOSO[m].mean)}</b></td>`).join("")}</tr>`;
};

// ======================================================================== deck core
const stage = $("#stage"), slides = $$(".slide"), notesP = $("#notes-panel");
const live = new Map();                    // element -> {enter, leave}
let cur = -1, timerOn = false, timerStart = 0, timerAcc = 0;

function fit() {
  const s = Math.min(innerWidth / 1600, innerHeight / 900);
  stage.style.transform = `scale(${s})`;
  stage.style.left = `${(innerWidth - 1600 * s) / 2}px`;
  stage.style.top = `${(innerHeight - 900 * s) / 2}px`;
}
function initComps(slide) {
  for (const el of $$("[data-comp]", slide)) {
    if (live.has(el)) continue;
    try { live.set(el, COMP[el.dataset.comp](el) || {}); } catch (e) { console.error(el.dataset.comp, e); live.set(el, {}); }
  }
}
function go(n) {
  n = Math.max(0, Math.min(slides.length - 1, n));
  if (n === cur) return;
  if (cur >= 0) for (const el of $$("[data-comp]", slides[cur])) live.get(el)?.leave?.();
  slides.forEach((s, i) => s.classList.toggle("active", i === n));
  cur = n;
  const s = slides[n];
  initComps(s);
  for (const el of $$("[data-comp]", s)) live.get(el)?.enter?.();
  const fr = $("iframe[data-src]", s);
  if (fr && !fr.src) fr.src = fr.dataset.src;
  $("#count").textContent = `${n + 1} / ${slides.length}`;
  $("#hud .prog").style.width = `${((n + 1) / slides.length) * 100}%`;
  $(".txt", notesP).textContent = $(".notes", s)?.textContent.trim() || "(no notes)";
  history.replaceState(null, "", `#${n + 1}`);
}
function tickTimer() {
  const t = timerAcc + (timerOn ? performance.now() - timerStart : 0), s = Math.floor(t / 1000);
  $("#timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}${timerOn ? "" : " (paused)"}`;
  $("#timer").style.color = s >= 600 ? "#de4968" : s >= 540 ? "#fab219" : "";
  if (timerOn) requestAnimationFrame(tickTimer);
}
function preparePrint() { slides.forEach(initComps); }

addEventListener("keydown", (e) => {
  if (e.target.matches && e.target.matches("input[type=range]") && ["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const k = e.key;
  if (["ArrowRight", "PageDown", " ", "ArrowDown"].includes(k)) { e.preventDefault(); go(cur + 1); }
  else if (["ArrowLeft", "PageUp", "ArrowUp", "Backspace"].includes(k)) { e.preventDefault(); go(cur - 1); }
  else if (k === "Home") go(0);
  else if (k === "End") go(slides.length - 1);
  else if (k === "f" || k === "F") (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {});
  else if (k === "n" || k === "N") notesP.classList.toggle("show");
  else if (k === "t" || k === "T") {
    $("#timer").classList.add("show");
    if (timerOn) { timerAcc += performance.now() - timerStart; timerOn = false; } else { timerStart = performance.now(); timerOn = true; }
    tickTimer();
  } else if (k === "r" || k === "R") { timerAcc = 0; timerStart = performance.now(); tickTimer(); }
  else if (k === "p" || k === "P") { preparePrint(); setTimeout(() => print(), 200); }
});
// buttons and sliders give focus back to the deck so Space / arrows keep navigating
document.addEventListener("click", (e) => { if (e.target.closest("button")) e.target.closest("button").blur(); });
document.addEventListener("pointerup", (e) => { if (e.target.matches("input[type=range]")) setTimeout(() => e.target.blur(), 0); });
$("#prev").addEventListener("click", () => go(cur - 1));
$("#next").addEventListener("click", () => go(cur + 1));
addEventListener("resize", fit);
addEventListener("beforeprint", preparePrint);
addEventListener("hashchange", () => go((parseInt(location.hash.slice(1), 10) || 1) - 1));

window.TeX.render(stage);
drawMiniWave();
fit();
go((parseInt(location.hash.slice(1), 10) || 1) - 1);
if (new URLSearchParams(location.search).has("print")) preparePrint();
setTimeout(() => ($("#help").style.opacity = 0), 5000);
window.__deck = { go, COMP, live };
