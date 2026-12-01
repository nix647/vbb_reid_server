// Runs the gap check page's player script (the <script> of /follow, written to a file by tests/test_follow_check.py) against
// a fake DOM and a fake <video>, as tests/player_harness.js does for the activity page, and records every box drawn.
// usage: node follow_harness.js <script.js> <scenario>      -> one JSON object on stdout
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8");
const scenario = process.argv[3];

function make() {
  const els = {}, listeners = {}, raf = [], drawn = [];
  const mk = id => els[id] || (els[id] = { id, textContent: "", className: "", hidden: false, value: "", tagName: "DIV", dataset: {},
    children: [], classList: { toggle() {} }, appendChild(c) { this.children.push(c); }, onclick: null, onchange: null,
    blur() {}, disabled: false });
  const v = mk("v");
  Object.assign(v, { paused: true, ended: false, readyState: 0, duration: NaN, _t: 0, playbackRate: 1, muted: true, videoWidth: 1920,
    videoHeight: 1080, clientWidth: 1920, clientHeight: 1080, _src: "", plays: [],
    addEventListener(n, f) { (listeners[n] = listeners[n] || []).push(f); },
    fire(n) { (listeners[n] || []).forEach(f => f()); },
    play() { if (this.ended) { this._t = 0; this.ended = false; } this.paused = false; this.plays.push({ src: this._src, t: this._t }); return Promise.resolve(); },
    pause() { this.paused = true; } });
  Object.defineProperty(v, "currentTime", { get() { return this._t; }, set(x) { this._t = isNaN(this.duration) ? x : Math.min(x, this.duration); this.ended = false; } });
  Object.defineProperty(v, "src", { get() { return this._src; }, set(x) { this._src = x; this.paused = true; this.ended = false; this.readyState = 0; this._t = 0; this.duration = NaN; } });
  const c = mk("c"); c.width = 0; c.height = 0;
  const ctx = { strokeStyle: "", lineWidth: 0, clearRect() { drawn.length = 0; }, strokeRect(x) { drawn.push([this.strokeStyle, Math.round(x)]); } };
  c.getContext = () => ctx;
  const g = {
    document: { getElementById: mk, createElement: () => mk("_" + Math.random()), querySelectorAll: () => [], addEventListener() {} },
    requestAnimationFrame: f => raf.push(f), localStorage: { getItem: () => "", setItem() {} }, confirm: () => true,
    fetch: (url, opts) => Promise.resolve({ ok: true, json: () => Promise.resolve({ answers: {}, reviewer: "" }), text: () => Promise.resolve("") }),
    location: {}, console, __raf: raf,
  };
  const fn = new Function(...Object.keys(g), src + "\n;return {tick: () => { const q = __raf.splice(0); q.forEach(f => f()); }};");
  return { v, els, drawn, api: fn(...Object.values(g)) };
}
const settle = () => new Promise(r => setTimeout(r, 0));

(async () => {
  const { v, els, drawn, api } = make();
  await settle();
  const out = {};
  v.readyState = 1; v.duration = 1000; v.fire("loadedmetadata");
  if (scenario === "boxes") {
    for (const t of ["101.0", "101.2", "101.45", "101.69", "101.71", "99.9", "99.95", "100.05", "99.05", "110"]) {
      v._t = parseFloat(t); v.paused = true; api.tick();
      out["at_" + t] = drawn.slice();
    }
  } else if (scenario === "ends") {
    out.first_play = v.plays[v.plays.length - 1].t;
    v._t = 120.3; api.tick();
    out.paused_at_end = v.paused; out.toggle = els.toggle.textContent;
    els.toggle.onclick();
    out.replay = v.plays[v.plays.length - 1].t;
  }
  process.stdout.write(JSON.stringify(out));
})();
