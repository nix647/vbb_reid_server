"""Gap check (#69, owner 2026-12-01: "go ahead 69"): the hand check of SAM 3's following across the gaps in the red box.

The activity check page draws a red box where the board measured the person; between two red boxes of one activity there
are gaps. A trial (``follow_trial --save-boxes``, runs A and B) followed the person across those gaps with SAM 3, forward
from the red box before and backward from the one after, and saved the result as numbers in a private folder: the red boxes
around each gap and, per frame fed, the forward, backward and agreed box. This page shows a fixed list of those gaps: the
red box where the board had it and, inside the gap, a blue box where the two runs agree. The reviewer says whether the blue
box ever went to someone else. The reading was fixed before the runs: per gap length, one gap where the blue box goes to
someone else rules out SAM 3 drawing a box on its own for that length, and more than a third "can't tell" leaves it
undecided.

- ``build`` (``follow-check-build``): reads the trial's files (``follow_boxes_*.json``) in the folder, picks the gaps (only
  gaps where both runs hold: the only ones a box would be drawn on), finds each gap's recording in the backend's footage
  list (the read the activity check makes), and writes ``follow_list.json`` there, once; when a gap's recording is not
  found exactly once, nothing is written. A list that exists is never built again: the answers refer to its clips.
- ``FollowStore`` and the page helpers: what ``verify-serve --follow-dir`` serves under ``/follow``. The browser receives
  only a clip's address on this server, its start and end, the gap's start and end, the boxes and the frame size: never why
  a gap was picked, its day, board or activity, or a link to the picture site. Results open only after "Mark done", and a
  list marked done takes no more answers.

The final reading (#78, owner 2026-12-06, plan #49): ``follow-check-build --final-reading`` builds the same kind of list from
trial runs on the days kept unread (from 2026-11-29 on, and only those), drawing ``FINAL_PER_LENGTH`` gaps at random per gap
length from the gaps where both runs hold and at least one box is kept, and the blue box shows only the kept boxes: exactly
what the activity check would draw. The reading is the same.

The folder must belong to the user running this, be closed to everyone else (mode 700) and lie outside the page's root,
which the office network reaches through the page. Every file written there is mode 600 (the list 400).
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import act
from .verify import _STYLE, MAX_POST, _js

IN_FORMAT = "follow_boxes 1"
LIST_FORMAT = "follow_list 1"
LIST_FILE, MARKS_FILE, LOG_FILE = "follow_list.json", "follow_marks.json", "follow_marks.log"
INPUT_GLOB = "follow_boxes_*.json"
HELD_OUT_FROM = "2026-11-29"   # days from here on are kept unread for the final reading: never shown here
BOTH_HOLD = "both runs hold"   # follow_trial.BOTH_HOLD
LONG = ("60-120 s", "120-300 s")
LENGTHS = ["under 1 s", "1-3 s", "3-10 s", "10-30 s", "30-60 s", "60-120 s", "120-300 s", "over 300 s"]
SOMEONE_ELSE = ("a track ANOTHER person's activity lists", "a track the board named ONLY as other people")
GROUPS: list[tuple[str, str]] = [
    ("long", "a gap of 60 s or more"),
    ("label", "the agreed box sits on a track the labels give to someone else"),
    ("clash", "a kept box is not where the base linking rules put their box"),
    ("beside", "a kept box sits on a track seen beside the red box at the same moment"),
    ("random", "drawn at random from the other gaps"),
    ("final", "drawn at random, 4 per gap length, from the days kept for the final reading"),
]
N_RANDOM = 12
FINAL_PER_LENGTH = 4
PAD_S = 5.0          # the clip runs from this long before the gap to this long after it (the red boxes saved with a gap)
START_TOL_S = 0.001  # a gap's recording is the board's footage whose start is this near the saved start
RED_NEAR_S = 0.5     # the activity check's rule: a red box is drawn within 0.5 s of its moment
BLUE_NEAR_S = 0.3    # the blue box: the nearest frame fed (0.2 s apart), and only that one's box
OPTIONS: list[tuple[str, str]] = [
    ("same", "蓝框没有跑到别人身上"),
    ("other", "蓝框跑到了别人身上"),
    ("cant_tell", "看不清"),
]
OPTION_KEYS = [k for k, _ in OPTIONS]
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_DID = re.compile(r"\d{1,12}")
_LOCK = threading.Lock()   # the page server is threaded: two answers must not save over each other


# ------------------------------------------------------------------------------------- helpers --
def _num(x) -> bool:
    return act._num(x)


def _box(b) -> bool:
    return isinstance(b, list) and len(b) == 4 and all(_num(x) for x in b) and b[2] > b[0] and b[3] > b[1]


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = w * h if w > 0 and h > 0 else 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def private_folder(folder: Path, root: Path | None = None) -> Path:
    """The folder, checked: a real folder (not a link) of this user, closed to everyone else, and not inside ``root`` (the
    page's root, which the office network reaches through the page). Raises ValueError."""
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    st = folder.stat()
    if st.st_uid != os.getuid():
        raise ValueError(f"{folder} belongs to another user")
    if st.st_mode & 0o077:
        raise ValueError(f"{folder} is open to others (mode {st.st_mode & 0o777:o}); it must be 700")
    if root is not None:
        real, r = folder.resolve(), Path(root).resolve()
        if real == r or r in real.parents:
            raise ValueError(f"{folder} lies inside the page's root")
    return folder


def _write_private(path: Path, obj, mode: int = 0o600) -> None:
    """Whole or not at all, readable by this user only: written beside, synced, renamed over."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.fchmod(fh.fileno(), 0o600)   # whatever the caller's mask, and whatever an older .tmp had
            json.dump(obj, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        os.chmod(path, mode)
    finally:
        if tmp.exists():
            tmp.unlink()


def _append_private(path: Path, lines: list[dict]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        os.fchmod(fh.fileno(), 0o600)
        for line in lines:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------------ the input --
def _check_stretch(s, where: str) -> None:
    """One saved gap, as ``follow_trial`` writes it; raises ValueError naming what is wrong."""
    if not isinstance(s, dict):
        raise ValueError(f"{where}: not an object")
    if not (isinstance(s.get("day"), str) and _DAY.fullmatch(s["day"])):
        raise ValueError(f"{where}: bad day")
    if not (isinstance(s.get("did"), str) and _DID.fullmatch(s["did"])):
        raise ValueError(f"{where}: bad board")
    if not isinstance(s.get("what"), str) or not isinstance(s.get("how"), str) or s.get("group") not in LENGTHS:
        raise ValueError(f"{where}: bad label")
    if not all(_num(s.get(k)) for k in ("rec_start", "u0", "u1")) or not s["u1"] > s["u0"] >= 0:
        raise ValueError(f"{where}: bad times")
    for k in ("frame_w", "frame_h"):
        if s.get(k) is not None and not (_num(s[k]) and s[k] > 0):
            raise ValueError(f"{where}: bad frame size")
    if not isinstance(s.get("red"), list) or not all(
            isinstance(r, list) and len(r) == 5 and _num(r[0]) and _box(r[1:]) for r in s["red"]):
        raise ValueError(f"{where}: bad red boxes")
    if not isinstance(s.get("frames"), list):
        raise ValueError(f"{where}: no frames")
    for f in s["frames"]:
        if not (isinstance(f, dict) and _num(f.get("t")) and (f.get("a") is None or _box(f["a"]))
                and (f.get("rule") is None or _box(f["rule"]))):
            raise ValueError(f"{where}: bad frame")


def read_input(path: Path, facility, final: bool = False) -> dict:
    """One file of ``follow_trial --save-boxes``, checked: its format, a run that ended well, this facility, and no day
    kept for the final reading; with ``final``, only such days. -> its contents. Raises ValueError."""
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except ValueError:
        raise ValueError(f"{path.name}: not JSON") from None
    if not isinstance(data, dict) or data.get("format") != IN_FORMAT:
        raise ValueError(f"{path.name}: not a file of {IN_FORMAT!r}")
    if data.get("exit_code") != 0:
        raise ValueError(f"{path.name}: written by a run that did not end well (exit code {data.get('exit_code')!r})")
    if str(data.get("facility")) != str(facility):
        raise ValueError(f"{path.name}: facility {data.get('facility')!r}, not {facility}")
    if not isinstance(data.get("stretches"), list):
        raise ValueError(f"{path.name}: no gaps")
    for k, s in enumerate(data["stretches"]):
        _check_stretch(s, f"{path.name}, gap {k}")
        if final and s["day"] < HELD_OUT_FROM:
            raise ValueError(f"{path.name}, gap {k}: day {s['day']} is not one kept for the final reading")
        if not final and s["day"] >= HELD_OUT_FROM:
            raise ValueError(f"{path.name}, gap {k}: day {s['day']} is kept for the final reading")
    data["_md5"] = hashlib.md5(raw).hexdigest()
    return data


def _agreed_inside(s: dict) -> list[dict]:
    return [f for f in s["frames"] if f.get("in") is True and f.get("a") is not None]


def _kept_inside(s: dict) -> list[dict]:
    """The frames inside the gap with a box the activity check would draw: the runs agree and the box is kept."""
    return [f for f in _agreed_inside(s) if f.get("kept") is True]


def group_of(s: dict) -> str | None:
    """Why a gap goes on the list, the first that applies, in the order of ``GROUPS``; "random" = a gap the random draw
    picks from; None = never on the list (a run does not hold: no box would be drawn there)."""
    if s.get("how") != BOTH_HOLD:
        return None
    if s["group"] in LONG:
        return "long"
    inside = _agreed_inside(s)
    if any(f.get("place") in SOMEONE_ELSE for f in inside):
        return "label"
    if any(f.get("kept") is True and f.get("rule") is not None and iou(f["a"], f["rule"]) < 0.5 for f in inside):
        return "clash"
    if any(f.get("kept") is True and f.get("body") is True for f in inside):
        return "beside"
    return "random"


def _key(s: dict) -> tuple:
    return (s["day"], int(s["did"]), s["what"], s["rec_start"], s["u0"], s["u1"])


def pick(stretches: list[dict], seed, n_random: int = N_RANDOM) -> list[tuple[str, dict]]:
    """-> ``(group, gap)`` for every gap of the fixed groups and ``n_random`` drawn from the rest, in a seeded mixed order.
    A gap saved twice counts once."""
    seen, fixed, pool = set(), [], []
    for s in sorted(stretches, key=_key):
        k = _key(s)
        if k in seen:
            continue
        seen.add(k)
        g = group_of(s)
        if g == "random":
            pool.append(s)
        elif g is not None:
            fixed.append((g, s))
    rng = random.Random(f"follow:{seed}")
    picks = fixed + [("random", s) for s in rng.sample(pool, min(n_random, len(pool)))]
    rng.shuffle(picks)
    return picks


def pick_final(stretches: list[dict], seed, per_length: int = FINAL_PER_LENGTH) -> list[tuple[str, dict]]:
    """The final reading's draw: up to ``per_length`` gaps per gap length, at random, from the gaps where both runs hold
    and at least one box inside is kept; in a seeded mixed order. A gap saved twice counts once."""
    seen, pool = set(), defaultdict(list)
    for s in sorted(stretches, key=_key):
        k = _key(s)
        if k in seen:
            continue
        seen.add(k)
        if s.get("how") == BOTH_HOLD and _kept_inside(s):
            pool[s["group"]].append(s)
    rng = random.Random(f"follow-final:{seed}")
    picks = [("final", s) for n in LENGTHS for s in rng.sample(pool[n], min(per_length, len(pool[n])))]
    rng.shuffle(picks)
    return picks


# ------------------------------------------------------------------------------------- the build --
def _recordings(media: list, did: str, start: float) -> list[dict]:
    """The board's recordings that began at the saved start, one per link."""
    hits = {}
    for m in media:
        if (isinstance(m, dict) and m.get("kind") == "footage" and str(m.get("did")) == did and act.video_url_ok(m.get("url"))
                and _num(m.get("start_ts_wall")) and _num(m.get("end_ts_wall")) and m["end_ts_wall"] > m["start_ts_wall"]
                and abs(m["start_ts_wall"] - start) <= START_TOL_S):
            hits[m["url"]] = m
    return list(hits.values())


def build(client, folder, facility, seed=1, root=None, log=print, now: float | None = None, final: bool = False) -> Path:
    """Write ``<folder>/follow_list.json`` once. -> its path. Raises ValueError (nothing written) when the folder is not
    private, a list is already there, an input is wrong, or a gap's recording is not found exactly once. ``final``: the
    final reading's list (only the days kept for it; ``pick_final``; only the kept boxes shown)."""
    folder = private_folder(Path(folder), root)
    out = folder / LIST_FILE
    if out.exists():
        raise ValueError(f"{out.name} is already there: a list is built once (its answers refer to its clips)")
    inputs = sorted(folder.glob(INPUT_GLOB))
    if not inputs:
        raise ValueError(f"no {INPUT_GLOB} in {folder}")
    read = [(p, read_input(p, facility, final)) for p in inputs]
    stretches = [s for _, d in read for s in d["stretches"]]
    picks = pick_final(stretches, seed) if final else pick(stretches, seed)
    if not picks:   # an empty list could never be built again
        raise ValueError("no gap where both runs hold" + (" and a box is kept" if final else "") + ": nothing to check")
    media_of: dict[str, list] = {}
    items, missing = [], []
    for group, s in picks:
        if s["day"] not in media_of:
            media_of[s["day"]] = [m for m in client.pull_media(facility, s["day"]) if isinstance(m, dict)]
        recs = _recordings(media_of[s["day"]], s["did"], s["rec_start"])
        if len(recs) != 1:
            why = "no recording began at the saved start" if not recs else "more than one recording began then"
            missing.append(f"{s['day']} board {s['did']} {s['what']} ({why})")
            continue
        rec = recs[0]
        length = rec["end_ts_wall"] - rec["start_ts_wall"]
        # every frame fed, so that the page's nearest-frame rule holds at the gap's edges; a box only inside the gap and
        # where the two runs agree (in the final reading: and the box is kept), a bare time elsewhere (nothing is drawn there)
        blue = [[round(f["t"], 3)] + ([round(v, 1) for v in f["a"]] if f.get("in") is True and f.get("a") is not None
                                      and (not final or f.get("kept") is True) else [])
                for f in s["frames"]]
        items.append({"group": group, "day": s["day"], "did": s["did"], "what": s["what"], "length": s["group"],
                      "near": s.get("near"), "rec_start": s["rec_start"], "video_url": rec["url"],
                      "clip_from": round(max(0.0, s["u0"] - PAD_S), 3), "clip_to": round(min(s["u1"] + PAD_S, length), 3),
                      "gap": [round(s["u0"], 3), round(s["u1"], 3)], "frame_w": s.get("frame_w"),
                      "frame_h": s.get("frame_h"), "red": s["red"], "blue": blue})
    if missing:   # the list is built once: a gap left out now could never be added
        raise ValueError(f"{len(missing)} of {len(picks)} gaps have no single recording: " + "; ".join(missing))
    for i, it in enumerate(items):
        it["i"] = i
    counts = {g: n for g, _ in GROUPS if (n := sum(1 for it in items if it["group"] == g))}
    data = {"format": LIST_FORMAT, "mode": "final" if final else "first", "facility": str(facility), "seed": str(seed),
            "built_at": int(time.time() if now is None else now),
            "inputs": [{"name": p.name, "md5": d["_md5"], "script_md5": d.get("script_md5"), "gaps": len(d["stretches"])}
                       for p, d in read],
            "counts": counts, "items": items}
    if out.exists():   # a second build ran meanwhile
        raise ValueError(f"{out.name} is already there")
    _write_private(out, data, 0o400)
    log(f"[follow] {out.name}: {len(items)} gaps (" + ", ".join(f"{g} {n}" for g, n in counts.items()) + ")")
    for p, d in read:
        log(f"[follow] read {p.name}: {len(d['stretches'])} gaps, md5 {d['_md5']}, written by a script of md5 "
            f"{d.get('script_md5')}")
    return out


# ------------------------------------------------------------------------------------- the store --
class FollowStore:
    """The list and its answers in the private folder; where footage comes from."""

    def __init__(self, folder, root=None, open_video=None):
        self.dir = private_folder(Path(folder), root)
        self.open_video = open_video or act.default_open_video

    def list(self) -> dict | None:
        """The list; None when none was built or it cannot be read."""
        f = self.dir / LIST_FILE
        try:
            data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("format") == LIST_FORMAT \
            and isinstance(data.get("items"), list) else None

    def marks(self) -> dict:
        f = self.dir / MARKS_FILE
        if f.exists():
            m = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(m, dict):
                return {"answers": dict(m.get("answers") or {}), "done": m.get("done") is True,
                        "reviewer": str(m.get("reviewer") or ""), "updated_at": m.get("updated_at")}
        return {"answers": {}, "done": False, "reviewer": "", "updated_at": None}

    def save(self, fl: dict, body) -> dict:
        """One answer (``i`` and ``answer``) and/or ``done: true``. A later answer for the same clip replaces the earlier one
        in the answers file; the log keeps every one. Once done, the list takes no more answers: the results show why each
        gap was picked, so an answer after them would no longer be blind."""
        if not isinstance(body, dict):
            raise ValueError("the answer must be an object")
        has_answer = "i" in body or "answer" in body
        done = body.get("done") is True
        if not has_answer and not done:
            raise ValueError("nothing to save")
        i = body.get("i")
        if has_answer:
            if type(i) is not int or not 0 <= i < len(fl["items"]):
                raise ValueError(f"bad clip number {i!r}")
            if body.get("answer") not in OPTION_KEYS:
                raise ValueError(f"bad answer {body.get('answer')!r}")
        reviewer = str(body.get("reviewer") or "")[:40]
        at = int(time.time())
        with _LOCK:
            m = self.marks()
            if has_answer and m["done"]:
                raise ValueError("this list is done: its answers can no longer be changed")
            lines = []
            if has_answer:
                lines.append({"at": at, "i": i, "answer": body["answer"], "replaced": m["answers"].get(str(i)),
                              "reviewer": reviewer or m["reviewer"]})
                m["answers"][str(i)] = body["answer"]
            if done and not m["done"]:
                m["done"] = True
                lines.append({"at": at, "done": True, "reviewer": reviewer or m["reviewer"]})
            if lines:
                m["reviewer"] = reviewer or m["reviewer"]
                m["updated_at"] = at
                _write_private(self.dir / MARKS_FILE, m)
                _append_private(self.dir / LOG_FILE, lines)
        return m


# ------------------------------------------------------------------------------------- the reading --
def tally(fl: dict, mk: dict) -> dict:
    """The answers by group and by gap length, and the reading fixed before the runs, per length: one "other" rules SAM 3
    out for that length; otherwise more than a third "can't tell" (an unanswered gap counts as one) leaves it undecided."""
    answers = mk.get("answers") or {}
    by_group: dict[str, Counter] = {g: Counter() for g, _ in GROUPS}
    by_len: dict[str, Counter] = defaultdict(Counter)
    rows = []
    for it in fl["items"]:
        a = answers.get(str(it["i"]))
        a = a if a in OPTION_KEYS else "unanswered"
        for c in (by_group.setdefault(it["group"], Counter()), by_len[it["length"]]):
            c["gaps"] += 1
            c[a] += 1
        rows.append({"i": it["i"], "day": it["day"], "did": it["did"], "what": it["what"], "length": it["length"],
                     "group": it["group"], "answer": a})
    reading = {}
    for length in [x for x in LENGTHS if x in by_len]:
        c = by_len[length]
        if c["other"]:
            reading[length] = f"ruled out: the blue box went to someone else in {c['other']} of {c['gaps']} gaps"
        elif 3 * (c["cant_tell"] + c["unanswered"]) > c["gaps"]:
            reading[length] = (f"undecided: can't tell or unanswered in {c['cant_tell'] + c['unanswered']} of "
                               f"{c['gaps']} gaps")
        else:
            reading[length] = f"no blue box on someone else in {c['same']} of {c['gaps']} gaps"
    return {"by_group": by_group, "by_len": dict(by_len), "reading": reading, "rows": rows}


# ------------------------------------------------------------------------------------- the pages --
def page_data(fl: dict, done: bool = False) -> dict:
    """What the reviewer's browser receives. Never why a gap was picked, its day, board, activity or length group, nor a
    link to the picture site."""
    items = [{"i": it["i"], "video": f"/follow/video/{it['i']}", "clip_from": it["clip_from"], "clip_to": it["clip_to"],
              "gap": it["gap"], "red": it["red"], "blue": it["blue"], "frame_w": it.get("frame_w"),
              "frame_h": it.get("frame_h")} for it in fl["items"]]
    return {"n": len(items), "done": bool(done), "options": [list(o) for o in OPTIONS], "items": items}


def list_html(data: dict) -> str:
    return _PAGE.replace("__DATA__", _js(data))


def results_html(fl: dict, mk: dict) -> str:
    e = html.escape
    t = tally(fl, mk)
    cols = ["gaps", "same", "other", "cant_tell", "unanswered"]
    head = "".join(f"<th>{e(x)}</th>" for x in ["gaps", "not on someone else", "on someone else", "can't tell", "unanswered"])
    groups = "".join(f"<tr><td>{e(why)}</td>" + "".join(f"<td>{t['by_group'][g][x]}</td>" for x in cols) + "</tr>"
                     for g, why in GROUPS if t["by_group"][g]["gaps"])
    lengths = "".join(f"<tr><td>{e(n)}</td>" + "".join(f"<td>{t['by_len'][n][x]}</td>" for x in cols)
                      + f"<td><b>{e(t['reading'][n])}</b></td></tr>" for n in LENGTHS if n in t["by_len"])
    why = dict(GROUPS)
    words = {"same": "not on someone else", "other": "on someone else", "cant_tell": "can't tell", "unanswered": "unanswered"}
    rows = "".join(f"<tr><td>{r['i'] + 1}</td><td>{e(r['day'])}</td><td>{e(r['did'])}</td><td>{e(r['what'])}</td>"
                   f"<td>{e(r['length'])}</td><td>{e(why.get(r['group'], r['group']))}</td><td>{e(words[r['answer']])}</td></tr>"
                   for r in t["rows"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Gap check results</title>{_STYLE}</head>
<body><main><p><a href="/follow">← the gap check</a></p><h2>Gap check results</h2>
<h3>By gap length, with the reading fixed before the runs</h3>
<table><tr><th>red box missing for</th>{head}<th>reading</th></tr>{lengths}</table>
<p class=muted>Every gap here is one where both of SAM 3's runs hold, so a box would be drawn on it. One gap where the blue box
goes to someone else rules out SAM 3 drawing alone for that length. Otherwise more than a third "can't tell" (an unanswered gap
counts as one) leaves the length undecided. The lengths with few gaps say little either way.</p>
<h3>By why the gap was picked</h3>
<table><tr><th>picked because</th>{head}</tr>{groups}</table>
<h3>Every gap</h3>
<table><tr><th>clip</th><th>day</th><th>board</th><th>activity</th><th>red box missing for</th><th>picked because</th><th>answer</th></tr>{rows}</table>
</main></body></html>"""


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Gap check</title>""" + _STYLE + """
<style>
.stage{position:relative;display:inline-block;max-width:100%;background:#000;border-radius:6px;margin-top:8px}
#v{display:block;max-width:100%;max-height:62vh;background:#000}
#c{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}
.choices{display:grid;grid-template-columns:repeat(auto-fill,minmax(14em,1fr));gap:6px;margin:10px 0}
.choices button{text-align:left;padding:8px 12px;font-size:15px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}
.choices button.on{outline:3px solid var(--accent)}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:8px}
.bar button{padding:5px 12px;font-size:14px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}
.bar button.on{outline:2px solid var(--accent)}
.blue{color:#3b82f6;font-weight:600}.red{color:#ef4444;font-weight:600}
#status.bad{color:var(--bad)}
</style></head><body><main>
<div class="bar"><a href="/act">← activity check</a><b>Gap check</b><span id="progress"></span>
<label class="muted">Your name <input id="reviewer" maxlength="40" style="width:9em"></label><span id="status" class="muted"></span></div>
<p class="muted">The <span class="red">red box</span> is the person as the board saw them. For a while it is missing. In that
stretch a <span class="blue">blue box</span> shows where a computer followed the person. Watch the whole clip: is the blue box ever
on someone other than the person the red box held? The blue box may vanish for a moment; that alone is fine. Keys: 1, 2, 3
pick an answer, ← → move, space replays.</p>
<p class="muted" id="gapnote"></p>
<p class="muted" id="donenote" hidden>This list is marked done: its answers can no longer be changed. <a href="/follow/results">Results</a></p>
<div class="stage"><video id="v" muted playsinline preload="auto"></video><canvas id="c"></canvas></div>
<div class="bar"><button id="replay">↻ Replay</button><button id="toggle">Pause</button><span class="muted">Speed</span>
<span id="rates"></span><span class="muted" id="clock"></span></div>
<p class="bad" id="vnote" hidden></p>
<div class="choices" id="choices"></div>
<div class="bar"><button id="prev">← Back</button><button id="next">Next →</button><button id="done">Mark done</button></div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const v = $("v"), c = $("c"), ctx = c.getContext("2d");
let cur = 0, finished = false, answers = {}, loaded = false, rate = 1;
const FROM_START = "▶ play from the start of the clip";
function status(t, bad){ $("status").textContent = t; $("status").className = bad ? "bad" : "muted"; }
function item(){ return D.items[cur]; }
D.items.forEach(it => { it.red.sort((a, b) => a[0] - b[0]); it.blue.sort((a, b) => a[0] - b[0]); });
D.options.forEach((o, k) => { const b = document.createElement("button"); b.textContent = (k + 1) + ". " + o[1]; b.dataset.v = o[0];
  b.onclick = () => { b.blur(); answer(o[0]); }; $("choices").appendChild(b); });
[1, 2, 4].forEach(r => { const b = document.createElement("button"); b.textContent = r + "×"; b.dataset.r = r;
  b.onclick = () => { rate = r; v.playbackRate = r; marks(); }; $("rates").appendChild(b); });
function mm(s){ s = Math.max(0, Math.round(s)); return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); }
function marks(){ document.querySelectorAll("#choices button").forEach(b => b.classList.toggle("on", answers[String(item().i)] === b.dataset.v));
  document.querySelectorAll("#rates button").forEach(b => b.classList.toggle("on", Number(b.dataset.r) === rate));
  $("progress").textContent = "Clip " + (cur + 1) + " of " + D.n + " · " + Object.keys(answers).length + " answered";
  const it = item(); $("gapnote").textContent = "In this clip the red box is missing from " + mm(it.gap[0] - it.clip_from) + " to "
    + mm(it.gap[1] - it.clip_from) + " (clip length " + mm(it.clip_to - it.clip_from) + ")."; }
function begin(){ finished = false; $("vnote").hidden = true; v.currentTime = item().clip_from; v.playbackRate = rate;
  v.play().catch(() => {}); $("toggle").textContent = "Pause"; }
function finish(){ finished = true; v.pause(); $("toggle").textContent = FROM_START; }  // the clip is over, though the file may be shorter than its end
function load(){ v.pause(); ctx.clearRect(0, 0, c.width, c.height); v.src = item().video; v.muted = true; marks(); }
function replay(){ begin(); }  // from the clip's start, never 0:00 of the file; the speed carries over
v.addEventListener("loadedmetadata", begin);
v.addEventListener("ended", finish);
v.addEventListener("error", () => { v.pause(); $("toggle").textContent = "Play"; $("vnote").hidden = false;
  $("vnote").textContent = "这一段录像打不开。看不清的话，请选「看不清」作答。（This footage cannot be played; if you cannot tell, answer 看不清.）"; });
$("replay").onclick = replay;
$("toggle").onclick = () => { if (finished) replay();
  else if (v.paused) { v.play().catch(() => {}); $("toggle").textContent = "Pause"; }
  else { v.pause(); $("toggle").textContent = "Play"; } };
// the entry nearest t when within `within` seconds of it, else null; an entry with no box (a moment the runs did not agree) is
// returned too, so that nothing is drawn there rather than a box from a neighbouring moment
function nearest(bs, t, within){ if (!bs.length) return null; let lo = 0, hi = bs.length - 1;
  while (lo < hi) { const m = (lo + hi) >> 1; if (bs[m][0] < t) lo = m + 1; else hi = m; }
  let best = bs[lo]; if (lo > 0 && Math.abs(bs[lo - 1][0] - t) < Math.abs(best[0] - t)) best = bs[lo - 1];
  return Math.abs(best[0] - t) <= within ? best : null; }
// The boxes are drawn where the picture is shown: the video keeps its shape inside its element, so scale from the frame the
// boxes were measured in to the displayed picture, plus the bars on either side.
function draw(it){ const w = v.clientWidth, h = v.clientHeight;
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  ctx.clearRect(0, 0, w, h);
  $("clock").textContent = mm(v.currentTime - it.clip_from);
  if (!v.videoWidth) return;
  const fw = it.frame_w || v.videoWidth, fh = it.frame_h || v.videoHeight, ar = v.videoWidth / v.videoHeight;
  let dw = w, dh = w / ar; if (dh > h) { dh = h; dw = h * ar; }
  const ox = (w - dw) / 2, oy = (h - dh) / 2, sx = dw / fw, sy = dh / fh;
  // a dark edge under each box: a blue box on blue clothes, or a red one on red, still shows
  const one = (b, color) => { const x = ox + b[1] * sx, y = oy + b[2] * sy, bw = (b[3] - b[1]) * sx, bh = (b[4] - b[2]) * sy;
    ctx.strokeStyle = "rgba(0,0,0,0.85)"; ctx.lineWidth = 7; ctx.strokeRect(x, y, bw, bh);
    ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.strokeRect(x, y, bw, bh); };
  const r = nearest(it.red, v.currentTime, """ + str(RED_NEAR_S) + """); if (r) one(r, "#ef4444");
  const b = nearest(it.blue, v.currentTime, """ + str(BLUE_NEAR_S) + """); if (b && b.length === 5) one(b, "#3b82f6"); }
function tick(){ const it = item();
  if (it && v.readyState > 0) {
    if (!v.paused && v.currentTime >= it.clip_to) { v.currentTime = it.clip_to; finish(); }
    draw(it); }
  requestAnimationFrame(tick); }
async function post(body){ const r = await fetch("/follow/marks", {method: "POST",
    headers: {"Content-Type": "application/json", "X-Review": "1"}, body: JSON.stringify(Object.assign({reviewer: $("reviewer").value}, body))});
  if (!r.ok) throw new Error(await r.text()); return r.json(); }
async function answer(key){ if (D.done) return; if (!loaded) { status("Still loading saved answers…", true); return; }
  const k = String(item().i), before = answers[k]; answers[k] = key; marks();
  try { await post({i: item().i, answer: key}); status("Saved"); }
  catch (e) { if (before === undefined) delete answers[k]; else answers[k] = before; marks(); status("Not saved: " + e.message, true); return; }
  if (cur < D.n - 1) { cur++; load(); } }
$("prev").onclick = () => { if (cur > 0) { cur--; load(); } };
$("next").onclick = () => { if (cur < D.n - 1) { cur++; load(); } };
$("done").onclick = async () => { const left = D.n - Object.keys(answers).length;
  if (left && !confirm(left + " clip(s) have no answer. Mark the list done anyway? It takes no more answers after that.")) return;
  try { await post({done: true}); location.href = "/follow/results"; } catch (e) { status("Not saved: " + e.message, true); } };
$("reviewer").onchange = () => { try { localStorage.setItem("reviewer", $("reviewer").value); } catch (e) {} };
try { $("reviewer").value = localStorage.getItem("reviewer") || ""; } catch (e) {}
document.addEventListener("keydown", ev => { if (ev.target.tagName === "INPUT") return; const k = ev.key;
  if (k === "ArrowLeft") return $("prev").onclick(); if (k === "ArrowRight") return $("next").onclick();
  if (k === " ") { ev.preventDefault(); return replay(); }
  if (/^[1-9]$/.test(k)) { const o = D.options[Number(k) - 1]; if (o) answer(o[0]); } });
fetch("/follow/marks").then(r => r.json()).then(m => { answers = m.answers || {}; if (!$("reviewer").value) $("reviewer").value = m.reviewer || "";
  loaded = true; const first = D.items.findIndex(it => !(String(it.i) in answers)); cur = first < 0 ? 0 : first; load(); })
  .catch(() => status("Could not load saved answers; reload the page", true));
if (D.done) { $("choices").hidden = true; $("done").hidden = true; $("donenote").hidden = false; }
if (D.n) { load(); tick(); } else { $("choices").textContent = "The list is empty."; }
</script></main></body></html>"""


# ------------------------------------------------------------------------------------- the routes --
def handle_get(h, F: FollowStore, parts: list[str]) -> None:
    fl = F.list()
    if fl is None:
        return h._send(404, b"no gap list has been built", "text/plain")
    if parts in (["follow"], ["follow", "marks"], ["follow", "results"]):
        try:
            mk = F.marks()
        except ValueError:   # a damaged or hand-edited answers file: say so, rather than drop the connection
            return h._send(500, b"the answers file cannot be read", "text/plain")
    if parts == ["follow"]:
        return h._send(200, list_html(page_data(fl, mk["done"])).encode(), "text/html; charset=utf-8")
    if parts == ["follow", "marks"]:
        return h._json(200, mk)
    if parts == ["follow", "results"]:
        if not mk["done"]:
            return h._send(403, b"results are shown when the list is marked done", "text/plain")
        return h._send(200, results_html(fl, mk).encode(), "text/html; charset=utf-8")
    if len(parts) == 3 and parts[1] == "video" and act._ITEM_NO.fullmatch(parts[2]):
        i, items = int(parts[2]), fl["items"]
        if i >= len(items) or items[i].get("i") != i:
            return h._send(404, b"no such clip", "text/plain")
        return act.serve_video(h, F, items[i].get("video_url"))
    return h._send(404, b"not found", "text/plain")


def handle_post(h, F: FollowStore, parts: list[str]) -> None:
    """``POST /follow/marks``: one answer, or done. The caller has checked the host name and the review header."""
    fl = F.list()
    if fl is None:
        return h._send(404, b"no gap list has been built", "text/plain")
    raw = h.headers.get("Content-Length")
    if raw is None or not re.fullmatch(r"[0-9]{1,9}", raw.strip()):
        return h._json(400, {"error": "a plain Content-Length is required"})
    size = int(raw)
    if size > MAX_POST:
        return h._send(413, b"too large", "text/plain")
    try:
        out = F.save(fl, json.loads(h.rfile.read(size) or b"{}"))
    except (ValueError, RecursionError) as e:   # RecursionError: a body nested too deep to read
        return h._json(400, {"error": str(e)})
    return h._json(200, out)
