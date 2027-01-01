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
    saved = { answers: {}, texts: {} }, fail = { next: 0 }, confirms = [];
  if (scenario === "check_done") { saved.answers = { "0": ["holding:right", "~0"] }; saved.texts = { "0": "made-up note" }; }   // what was saved before it was done
  const mk = id => els[id] || (els[id] = { id, textContent: "", className: "", hidden: false, value: "", tagName: "DIV", dataset: {},
    children: [], style: {}, classList: { toggle() {} }, appendChild(c) { this.children.push(c); }, replaceChildren() { this.children.length = 0; }, onclick: null, onchange: null,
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
    document: { getElementById: mk, createElement: () => mk("_" + Math.random()), createTextNode: t => ({ textContent: t }), querySelectorAll: () => [], activeElement: null,
      addEventListener(n, f) { docListeners[n] = f; } },
    requestAnimationFrame: f => raf.push(f), localStorage: { getItem: () => "", setItem() {} },
    confirm: m => { confirms.push(m); return true; },
    fetch: (url, opts) => { const method = (opts && opts.method) || "GET", body = opts && opts.body ? JSON.parse(opts.body) : null;
      fetched.push({ url, method, body });
      const failing = method === "POST" && fail.next > 0 && fail.next-- > 0;   // this save fails, and changes nothing
      const reply = () => { if (failing) return { ok: false, json: () => Promise.reject(new Error("no json")),
                                                  text: () => Promise.resolve("boom") };
        if (body && "i" in body && Array.isArray(body.answer)) {
          if (body.answer.length) saved.answers[String(body.i)] = body.answer; else delete saved.answers[String(body.i)];
          if ("text" in body) { if (body.text) saved.texts[String(body.i)] = body.text; else delete saved.texts[String(body.i)]; } }
        return { ok: true, json: () => Promise.resolve({ answers: JSON.parse(JSON.stringify(saved.answers)),
                                                         texts: Object.assign({}, saved.texts), reviewer: "" }),
                 text: () => Promise.resolve("") }; };
      if (hold.on) return new Promise(r => held.push(() => r(reply())));
      return Promise.resolve(reply()); },
    location: {}, console, __raf: raf,
  };
  const fn = new Function(...Object.keys(g), src + "\n;return {tick: () => { const q = __raf.splice(0); q.forEach(f => f()); }};");
  return { v, els, fetched, drawn, docListeners, held, hold, fail, confirms, saved, doc: g.document, api: fn(...Object.values(g)) };
}
const settle = () => new Promise(r => setTimeout(r, 0));
const text = el => (el && el.textContent) || "";

(async () => {
  const { v, els, api, fetched, drawn, docListeners, held, hold, fail, confirms, saved, doc } = make();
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
  } else if (scenario === "other_text") {           // 其它 and its words: the box shows with the tick; words save on their own
    const answered = () => posts().filter(f => f.body && "answer" in f.body);
    out.hidden_at_start = els.text.hidden; out.hint = els.text.placeholder;
    key("y"); await settle();
    out.hidden_after_other = els.text.hidden;
    els.text.value = " 剪头发 "; els.text.onchange(); await settle();
    key("1"); await settle();                       // another tick: no words travel with it
    key("ArrowRight");
    out.hidden_on_next = els.text.hidden; out.value_on_next = els.text.value;
    const before = answered().length;
    els.text.value = "x"; els.text.onchange(); await settle();   // words typed on a clip that has no 其它
    out.typed_while_other_is_not_ticked = answered().length - before;
    key("ArrowLeft"); out.value_back = els.text.value; key("ArrowRight");
    key("y"); await settle();                       // clip 2: 其它 with no words
    els.done.onclick(); await settle(); await settle();
    out.confirms = confirms;
    out.posts = answered().map(f => [f.body.i, f.body.answer, "text" in f.body ? f.body.text : null]);
  } else if (scenario === "done_links") {           // a finished unit's note links onward; an open unit's has nothing
    out.links = ((els.donenote || {}).children || []).filter(c => c.href).map(c => [c.textContent, c.href]);
  } else if (scenario === "text_fail") {            // words whose save failed: kept, in sight, and sent with the next save
    const answered = () => posts().filter(f => f.body && "answer" in f.body);
    key("y"); await settle();
    fail.next = 1;
    els.text.value = "剪头发"; els.text.onchange(); await settle(); await settle();   // this save fails; the page re-reads
    out.after_fail = text(els.status); out.box_after_fail = els.text.value;
    els.done.onclick(); await settle(); await settle();
    out.done_refused = !posts().some(f => f.body && f.body.done);
    key("1"); await settle(); await settle();       // a tick on the same clip: the owed words go with it
    out.after_tick = text(els.status); out.box_after_tick = els.text.value; out.saved_texts = Object.assign({}, saved.texts);
    key("7"); await settle();
    out.posts = answered().map(f => [f.body.i, f.body.answer, "text" in f.body ? f.body.text : null]);
  } else if (scenario === "typing") {               // a save's reply arrives while the reviewer is typing in the box
    const answered = () => posts().filter(f => f.body && "answer" in f.body);
    hold.on = true; key("y"); await settle();       // 其它: its save has not answered yet
    doc.activeElement = els.text; els.text.value = "正在打字";
    hold.on = false; held.shift()(); await settle(); await settle();
    out.value_while_typing = els.text.value;
    let blurred = 0; els.text.blur = () => { blurred++; };
    els.text.onkeydown({ key: "Enter", isComposing: true });   // Enter that confirms a word in an input method
    out.enter_in_an_input_method_does_not = blurred === 0;
    els.text.onkeydown({ key: "Enter", isComposing: false });
    out.enter_blurs = blurred === 1;
    doc.activeElement = null; els.text.onchange(); await settle();
    out.value_after_leaving = els.text.value;
    out.posts = answered().map(f => [f.body.i, f.body.answer, "text" in f.body ? f.body.text : null]);
  } else if (scenario === "closing") {              // words typed while "Mark done" waits for a save
    key("y"); await settle();
    hold.on = true; key("1"); await settle();       // a tick whose save has not answered
    els.done.onclick(); await settle();             // "Mark done" waits for it
    els.text.value = "太晚了"; els.text.onchange(); await settle();
    out.status = text(els.status); out.box = els.text.value;
    hold.on = false;
    while (held.length) { held.shift()(); await settle(); await settle(); }
    out.texts_sent = posts().filter(f => f.body && "text" in f.body).length;
  } else if (scenario === "second") {               // the second look: a row a word, three marks a row, its own address
    const rows = () => els.choices.children.map(r => r.children.map(c => c.textContent));
    out.rows = rows();
    out.done_hidden = els.done.hidden; out.howto = text(els.howto); out.head = text(els.secondq); out.title = text(els.title);
    out.text_hidden = els.text.hidden; out.hint = els.text.placeholder;
    key("1"); await settle(); key("2"); await settle(); key("4"); await settle(); key("2"); await settle();
    els.text.value = "备注"; els.text.onchange(); await settle();
    out.posts = posts().map(f => [f.url, f.body.i, f.body.answer, "text" in f.body ? f.body.text : null]);
    out.gets = fetched.filter(f => f.method === "GET").map(f => f.url);
    els.next.onclick(); await settle();
    out.rows_of_the_next_clip = rows();
    key("3"); await settle();
    out.next_post = posts().slice(-1).map(f => [f.url, f.body.i, f.body.answer, "text" in f.body ? f.body.text : null])[0];
  } else if (scenario === "check") {                // the check page: the model's words in rows, then what the reviewer adds
    out.choices = els.choices.children.map(r => r.children.length ? r.children.map(c => c.textContent) : r.textContent);
    out.boxline = els.boxline.children.map(c => c.textContent); out.boxline_hidden = els.boxline.hidden;
    out.done_hidden = els.done.hidden; out.howto = text(els.howto); out.head = text(els.secondq); out.title = text(els.title);
    out.text_hidden = els.text.hidden; out.hint = els.text.placeholder;
    for (const k of ["1", "h", "q", "2", "z", "q"]) { key(k); await settle(); }
    els.text.value = "剪指甲"; els.text.onchange(); await settle();
    out.posts = posts().map(f => [f.url, f.body.i, f.body.answer, "text" in f.body ? f.body.text : null]);
    out.gets = fetched.filter(f => f.method === "GET").map(f => f.url);
    els.done.onclick(); await settle(); await settle();
    out.confirms = confirms;
    const last = posts()[posts().length - 1]; out.done_post = [last.url, last.body];
  } else if (scenario === "check_done") {           // a done check unit: its marks and its note still show, and nothing changes them
    out.text = [els.text.hidden, els.text.readOnly, els.text.value];
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata"); v._t = 1001; v.paused = true; api.tick();
    out.prox = [els.prox.hidden, text(els.proxd), els.prox.className];
    for (const k of ["1", "q", "z", "x"]) { key(k); await settle(); }
    els.proxx.onclick(); v.onclick({ offsetX: 60, offsetY: 150 }); await settle();
    out.posts = posts().length; out.done_hidden = els.done.hidden;
    key("ArrowRight");
    out.text_on_a_clip_without_a_note = [els.text.hidden, els.text.value];
  } else if (scenario === "prox") {                 // 距离 on the box: the reading in force, and the three ways to mark it wrong
    out.label = text(els.proxx);
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");
    const look = t => { v._t = t; v.paused = true; api.tick(); return [els.prox.hidden, text(els.proxd)]; };
    const where = () => ({ left: els.prox.style.left, top: els.prox.style.top, minWidth: els.prox.style.minWidth });
    out.at = {}; for (const t of [996, 1001, 1019, 1021, 1041]) out.at[t] = look(t);
    look(1001); out.on_the_box = where();
    look(1021); out.off_the_box = where();
    els.proxx.onclick(); await settle();            // the button, on the second reading
    look(1021); out.class_when_marked = els.prox.className;
    look(1001); key("x"); await settle();           // the key, on the first reading
    v.onclick({ offsetX: 60, offsetY: 150 }); await settle();   // a click inside the red box: the first reading's mark is taken back
    let n = posts().length;
    v.onclick({ offsetX: 10, offsetY: 10 }); await settle();
    out.a_click_beside_the_box = posts().length - n;
    look(1041); key("x"); els.proxx.onclick(); await settle();
    out.where_no_reading_is = posts().length - n;
    look(1021); els.proxx.onclick(); await settle();
    look(1021); out.class_after = els.prox.className;
    out.posts = posts().map(f => [f.body.i, f.body.answer]);
    key("ArrowRight"); v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");
    n = posts().length;
    const next = look(1001); key("x"); await settle();
    out.on_the_next_clip = [next[0], posts().length - n];
  } else if (scenario === "timebar") {              // the clip's length, where it is, what was seen; a click or a drag moves it
    const bar = () => [text(els.tnow), els.now.style.left];
    out.at_load = text(els.tnow);
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");
    for (let t = 100; t <= 110; t += 0.5) { v._t = t; api.tick(); }
    out.after_ten_seconds = [...bar(), text(els.tseen)]; out.shaded = els.track.style.background;
    els.track.getBoundingClientRect = () => ({ left: 0, width: 200 });
    v.paused = true;                                // paused, the bar dragged along the first part and left there: nothing of it was seen
    els.track.onpointerdown({ clientX: 24, pointerId: 1 }); api.tick();
    for (const x of [40, 50, 60]) { els.track.onpointermove({ clientX: x }); api.tick(); }
    els.track.onpointerup(); api.tick(); api.tick();
    out.seen_after_a_paused_drag = text(els.tseen);
    els.replay.onclick(); v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata"); api.tick();   // playing again, from the start
    els.track.onpointerdown({ clientX: 50, pointerId: 1 }); api.tick();
    out.moved_in_the_part = [v._t, ...bar()];
    els.track.onpointerup(); els.track.onpointermove({ clientX: 180 });
    out.moved_without_pressing = v._t;
    els.track.onpointerdown({ clientX: 50, pointerId: 1 }); els.track.onpointermove({ clientX: 60 }); api.tick();
    out.dragged = v._t;
    els.track.onpointermove({ clientX: 140 });      // on into the second part: its file loads, then the clip goes on from there
    out.into_the_next_part = v.src;
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata"); api.tick();
    out.starts_there_at = v._t; out.then = text(els.tnow);
    els.track.onpointerup(); els.track.onpointermove({ clientX: 10 });
    out.after_release = v._t;
    out.seen_while_dragged = text(els.tseen);
    api.tick();                                     // released and playing: the second now on screen is seen
    out.seen_after = text(els.tseen);
    els.replay.onclick(); v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");   // the first part again
    els.track.onpointerdown({ clientX: 140, pointerId: 1 }); els.track.onpointerup();   // moved into the second part: its file is loading
    els.replay.onclick();                           // a replay pressed before it has loaded
    v.readyState = 1; v.duration = 1800; v.fire("loadedmetadata");
    out.replay_starts_at = [v._t, v.src.endsWith("/video/0/0")];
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
