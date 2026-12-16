// Runs the activity page's player script (the <script> of /act/<unit>, written to a file by tests/test_act.py) against a fake
// DOM and a fake <video> that models the browser behaviour the script relies on: setting `src` resets paused / currentTime /
// readyState; play() on an ended element seeks to 0; currentTime cannot pass `duration`; no event fires on its own.
// usage: node player_harness.js <script.js> <scenario>      -> one JSON object on stdout
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8");
const scenario = process.argv[3];

function make() {
  const els = {}, listeners = {}, raf = [], fetched = [], drawn = [];
  const mk = id => els[id] || (els[id] = { id, textContent: "", className: "", hidden: false, value: "", tagName: "DIV", dataset: {},
    children: [], classList: { toggle() {} }, appendChild(c) { this.children.push(c); }, onclick: null, onchange: null,
    blur() {}, disabled: false });
  const v = mk("v");
  Object.assign(v, { paused: true, ended: false, readyState: 0, duration: NaN, _t: 0, playbackRate: 1, muted: true, videoWidth: 1920,
    videoHeight: 1080, clientWidth: 960, clientHeight: 540, _src: "", plays: [],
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
    fetch: (url, opts) => { fetched.push({ url, method: (opts && opts.method) || "GET" });
      return Promise.resolve({ ok: true, json: () => Promise.resolve({ answers: {}, reviewer: "" }), text: () => Promise.resolve("") }); },
    location: {}, console, __raf: raf,
  };
  const fn = new Function(...Object.keys(g), src + "\n;return {tick: () => { const q = __raf.splice(0); q.forEach(f => f()); }};");
  return { v, els, fetched, drawn, api: fn(...Object.values(g)) };
}
const settle = () => new Promise(r => setTimeout(r, 0));
const text = el => (el && el.textContent) || "";

(async () => {
  const { v, els, api, fetched, drawn } = make();
  await settle();                                   // the saved-answers fetch has answered: the first clip is loaded
  const out = {};
  if (scenario === "boxes") {                       // which boxes are drawn at a moment (the probe times come as argv[4])
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");
    out.bluenote_hidden = els.bluenote ? els.bluenote.hidden : true;   // the page's HTML hides it; only the script shows it
    for (const t of JSON.parse(process.argv[4])) { v._t = parseFloat(t); v.paused = true; api.tick(); out["at_" + t] = drawn.slice(); }
  } else if (scenario === "ended_early") {                 // the mp4 is shorter than the clip's nominal end
    v.readyState = 1; v.duration = 1799.4; v.fire("loadedmetadata");
    v._t = 1799.4; v.paused = true; v.ended = true; v.fire("ended"); api.tick();
    out.toggle_after_end = text(els.toggle);
    els.toggle.onclick();
    out.plays = v.plays;
  } else if (scenario === "error") {                // part 2 cannot be loaded
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");
    v._t = 1800; api.tick();                        // part 1 reaches clip_to: on to part 2
    out.src = v.src;
    v.fire("error");
    out.note = text(els.vnote); out.note_hidden = els.vnote.hidden; out.toggle = text(els.toggle);
    // the answer buttons still work
    const before = fetched.length;
    els.choices.children[0].onclick();
    await settle();
    out.answer_posted = fetched.slice(before).some(f => f.method === "POST");
    // and a later clip load clears the note
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");
    out.note_after_load_hidden = els.vnote.hidden;
  } else if (scenario === "switch") {               // control: a normal two-part clip
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");
    out.start = v._t;
    v._t = 1800; api.tick(); out.src = v.src;
    v.readyState = 1; v.duration = 900; v.fire("loadedmetadata");
    out.part2_start = v._t;
    v._t = 705; api.tick();
    out.stopped = v.paused; out.toggle = text(els.toggle);
    els.toggle.onclick();                           // back to part 0: its file loads, then the clip starts at its own start
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");
    out.plays = v.plays.slice(-1);
  }
  console.log(JSON.stringify(out));
})();
