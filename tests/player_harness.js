// Runs the activity page's player script (the <script> of /act/<unit>, written to a file by tests/test_act.py) against a fake
// DOM and a fake <video> that models the browser behaviour the script relies on: setting `src` resets paused / currentTime /
// readyState; play() on an ended element seeks to 0; currentTime cannot pass `duration`; no event fires on its own. The fake
// server keeps the answers the way the real one does (a clip's set, an empty set clears it) and can hold a save's reply back.
// usage: node player_harness.js <script.js> <scenario>      -> one JSON object on stdout
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8");
const scenario = process.argv[3];

function make() {
  const els = {}, listeners = {}, raf = [], fetched = [], drawn = [], docListeners = {}, held = [], hold = { on: false },
    saved = { answers: {} }, fail = { next: 0 };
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
    document: { getElementById: mk, createElement: () => mk("_" + Math.random()), querySelectorAll: () => [],
      addEventListener(n, f) { docListeners[n] = f; } },
    requestAnimationFrame: f => raf.push(f), localStorage: { getItem: () => "", setItem() {} }, confirm: () => true,
    fetch: (url, opts) => { const method = (opts && opts.method) || "GET", body = opts && opts.body ? JSON.parse(opts.body) : null;
      fetched.push({ url, method, body });
      const failing = method === "POST" && fail.next > 0 && fail.next-- > 0;   // this save fails, and changes nothing
      const reply = () => { if (failing) return { ok: false, json: () => Promise.reject(new Error("no json")),
                                                  text: () => Promise.resolve("boom") };
        if (body && "i" in body && Array.isArray(body.answer)) {
          if (body.answer.length) saved.answers[String(body.i)] = body.answer; else delete saved.answers[String(body.i)]; }
        return { ok: true, json: () => Promise.resolve({ answers: JSON.parse(JSON.stringify(saved.answers)), reviewer: "" }),
                 text: () => Promise.resolve("") }; };
      if (hold.on) return new Promise(r => held.push(() => r(reply())));
      return Promise.resolve(reply()); },
    location: {}, console, __raf: raf,
  };
  const fn = new Function(...Object.keys(g), src + "\n;return {tick: () => { const q = __raf.splice(0); q.forEach(f => f()); }};");
  return { v, els, fetched, drawn, docListeners, held, hold, fail, api: fn(...Object.values(g)) };
}
const settle = () => new Promise(r => setTimeout(r, 0));
const text = el => (el && el.textContent) || "";

(async () => {
  const { v, els, api, fetched, drawn, docListeners, held, hold, fail } = make();
  const key = k => docListeners.keydown({ key: k, target: { tagName: "BODY" }, preventDefault() {} });
  const posts = () => fetched.filter(f => f.method === "POST");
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
  } else if (scenario === "ticks") {                // several answers per clip: whole sets, one save at a time, no jump
    hold.on = true;
    key("1"); await settle();                       // holding: posted, its reply held back
    els.choices.children[2].onclick(); await settle();   // feeding, while the first save has not answered
    out.posted_while_first_waits = posts().length;
    hold.on = false;
    held.shift()(); await settle(); await settle();
    key("9"); await settle();                       // the box answer stands alone
    key("1"); await settle();                       // an activity clears it
    key("1"); await settle();                       // unticking the last: the clip is unanswered again
    out.src = v.src;
    hold.on = true;
    key("1"); await settle();                       // a tick whose save has not answered yet ...
    els.done.onclick(); await settle();             // ... and "Mark done" right after it
    out.done_waits = !posts().some(f => f.body && f.body.done);
    key("3"); await settle();                       // a tick while the unit is being marked done: refused, not lost
    out.late_status = text(els.status);
    hold.on = false;
    while (held.length) { held.shift()(); await settle(); await settle(); }
    out.bodies = posts().filter(f => f.body && "answer" in f.body).map(f => f.body.answer);
    const last = posts()[posts().length - 1].body;
    out.last_post = { done: last.done };
    key("ArrowRight"); out.after_next = v.src;
  } else if (scenario === "keys") {                 // each button shows its key; letters tick the new answers; shortcuts do not
    out.labels = els.choices.children.map(b => b.textContent);
    const shortcut = (k, mod) => docListeners.keydown({ key: k, [mod]: true, target: { tagName: "BODY" }, preventDefault() {} });
    for (const k of ["q", "W", "e", "1"]) { key(k); await settle(); }   // W: with caps lock on
    shortcut("w", "ctrlKey"); await settle();       // closing the tab is not an answer
    shortcut("1", "metaKey"); await settle();       // nor is going to the first tab
    shortcut("e", "altKey"); await settle();        // nor anything with Alt
    docListeners.keydown({ key: "w", target: { tagName: "INPUT" }, preventDefault() {} }); await settle();   // typing a name
    for (const k of ["r", "7", "8", "9", "0"]) { key(k); await settle(); }
    out.bodies = posts().filter(f => f.body && "answer" in f.body).map(f => f.body.answer);
    out.lists = posts().filter(f => f.body && "answer" in f.body).map(f => f.body.list);
  } else if (scenario === "fail") {                 // a save that fails: nothing hides it, done waits, a re-read keeps newer ticks
    key("1"); await settle();                       // clip 1: holding, saved
    fail.next = 1; key("3"); await settle(); await settle();   // feeding: this save fails; the page re-reads what is saved
    out.after_fail = text(els.status);
    key("ArrowRight"); key("2"); await settle(); await settle();   // clip 2 saves fine ...
    out.after_other_save = text(els.status);         // ... and the failure on clip 1 still shows
    els.done.onclick(); await settle(); await settle();
    out.done_refused = !posts().some(f => f.body && f.body.done);
    out.after_done = text(els.status);
    key("ArrowLeft"); key("3"); await settle(); await settle();   // clip 1: feeding again, saved this time
    out.after_fix = text(els.status);
    hold.on = true; fail.next = 1;
    key("6"); await settle();                       // soothing: its save will fail
    held.shift()(); await settle(); await settle(); // it fails; the re-read of the saved answers is out
    key("7"); await settle();                       // nearby, while the re-read is out
    held.shift()(); await settle(); await settle(); // the re-read answers
    key("5"); await settle();                       // dressing, from what the page shows now
    hold.on = false;
    while (held.length) { held.shift()(); await settle(); await settle(); }
    out.bodies = posts().filter(f => f.body && "answer" in f.body).map(f => [f.body.i, f.body.answer]);
    out.end = text(els.status);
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
