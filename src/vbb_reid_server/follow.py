"""Blue boxes for the activity check (#80; owner 2026-12-06: plan #49 approved, "defaults look ok. Go ahead").

The activity check page (``act``) draws a red box where the board measured the person. Between two red boxes of one
activity there are gaps. Here SAM 3 (Ultralytics') follows the person across each gap of 1 s to 180 s, forward from the
last measured red box before it and backward from the first one after it. Where both runs arrive at the other red box, and
inside the gap the two runs agree (their shapes overlap 0.5 or more), the box around the pixels both take is kept, unless it
sits on a board track another person's activity lists, on a track the board named only as other people, or over two board
tracks. The kept boxes are the BLUE boxes. These are the rules the owner hand-checked (#69, 32 gaps, 2026-12-06), with the
trial's settings; given the same followed shapes this module keeps exactly the boxes the trial (``follow_trial``) kept
(``tests/test_follow.py``), so what is drawn is what was checked.

``build`` (``follow-build``, each morning after ``act-build``): for every unit under ``<root>/act`` of the facility and the
days asked that has a readable ``frozen.json`` drawn since the page notes first visits, no ``follow.json``, and nobody who
has opened its page or answered it yet, it rebuilds each clip part's red boxes from the same activity record and board track file (they must equal the frozen ones
and the trial's, or that part gets no blue box), finds the gaps, follows across them and writes ``follow.json`` (read-only)
beside ``frozen.json``. A unit already opened or answered is never given blue boxes, and the page shows them only when
``follow.json`` was written before the unit's page was first opened and before its first answer, so no reviewer sees the
boxes change halfway through a unit.

What it touches: the day's activity records and file links from the backend (the reads ``act-build`` makes), every board
track file the day's activities are played from (to know which tracks another person's activity lists), and the RECORDINGS
of the clips it follows, downloaded one at a time into its own scratch folder and deleted as soon as each is done. It keeps
no picture: ``follow.json`` holds numbers (times and boxes) and counts.
"""

from __future__ import annotations

import bisect
import fcntl
import http.client
import json
import os
import subprocess
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from . import act
from . import link as L
from .follow_check import private_folder
from .verify import IMAGE_PREFIX, _atomic_json

FORMAT, FILE = act.FOLLOW_FORMAT, act.FOLLOW_FILE   # one definition: the page reads what this writes
MIN_GAP_S, MAX_GAP_S = 1.0, 180.0   # owner 2026-12-16: "fill gaps up to 3 min" (hand-checked up to 2 min 12 s)
STEP = 0.2            # frames fed are at least this far apart: the page draws at most 5 boxes a second
SEED_BACK_S = 2.0     # a gap's starting box is the nearest MEASURED red box, at most this far from the gap's edge
LINE_S = 0.12         # a fed moment with no frame line of its own is judged on the line within this long of it
MAX_OFF_S = 0.15      # a gap is left out when a wanted moment has no video frame this near
AGREE = 0.5           # the forward and backward shapes overlap at least this much
ARRIVE = 0.5          # a run starts on its box and ends on the other red box: overlap at least this much
IMGSZ = 1008          # the follower's picture size (the model's own), as in the trial
P = L.Params()
TODAY_P = replace(P, rule_a=False, max_depth=0)   # the page as it is: listed tracks only (follow_trial.TODAY_P)
OURS = ("rec.mp4", "clip.avi")   # the only files written in the scratch folder (clip.avi: an older driver's)
TRANSIENT = (OSError, EOFError, ValueError, zlib.error, http.client.HTTPException)


class Stop(BaseException):
    """The run was told to stop (a signal). Not an ``Exception``: nothing that counts an error and goes on may swallow it."""


# ------------------------------------------------------------------------------------ geometry --
def box_of(mask):
    """The tight box (x1, y1, x2, y2) around a mask's pixels; None for no mask or an empty one."""
    if mask is None:
        return None
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(ys):
        return None
    return (float(xs[0]), float(ys[0]), float(xs[-1] + 1), float(ys[-1] + 1))


def main_piece(mask):
    """The largest connected piece of a mask; None for no mask or an empty one."""
    if mask is None or not mask.any():
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def seen_box(mask):
    """The box drawn for a followed shape: the tight box of its largest connected piece (a stray speck far away must not
    stretch it: seen on gpu-ubun 2026-11-30 with Ultralytics' half precision)."""
    return box_of(main_piece(mask))


def mask_iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else 0.0


def arrives(box, truth) -> bool:
    return box is not None and L.iou(box, truth) >= ARRIVE


# ------------------------------------------------------------------------------------ the frames --
def shrink(im, long_side: int):
    """A frame with its long side at most ``long_side`` (the follower would shrink it anyway)."""
    h, w = im.shape[:2]
    s = min(1.0, long_side / max(h, w))
    if s < 1.0:
        im = cv2.resize(im, (max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)), interpolation=cv2.INTER_AREA)
    return im


def read_frames(cap, times: list, long_side: int):
    """For each of ``times`` (ascending video seconds) the frame on screen then, shrunk. -> (frames, None where the video
    ended first; the largest distance between a wanted time and its frame's own time)."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    half = 0.5 / fps if fps and fps > 0 else 0.02
    out, worst = [], 0.0
    for from_start in (False, True):
        if from_start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, times[0] - 1.0) * 1000.0)
        out, worst, k, first = [], 0.0, 0, None
        while k < len(times) and cap.grab():
            pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0   # after a grab: the grabbed frame's own time
            first = pos if first is None else first
            if pos < times[k] - half:
                continue
            ok, im = cap.retrieve()
            if not ok:
                break
            im = shrink(im, long_side)
            while k < len(times) and pos >= times[k] - half:
                out.append(im)
                worst = max(worst, abs(pos - times[k]))
                k += 1
        if first is not None and first <= times[0] + half:
            break   # the seek landed at or before the first wanted frame, as it must; else read again from the start
    return out + [None] * (len(times) - len(out)), worst


def fed_times(by_vt: list, ta: float, ia: int, tb: float, ib: int, step: float = STEP) -> list:
    """The moments fed from the starting box at ``ta`` to the one at ``tb``: the frame lines' own times, at least ``step``
    apart, and any hole longer than two steps filled every ``step``. -> ``[(video time, frame line or None)]``."""
    out, ms = [(ta, ia)], round(step * 1000)   # whole milliseconds, as the builder compares

    def apart(later, earlier):
        return round(later * 1000) - round(earlier * 1000)

    def fill(upto):
        while apart(upto, out[-1][0]) > 2 * ms:
            out.append((round(out[-1][0] + step, 3), None))

    for vt, i in by_vt[bisect.bisect_right(by_vt, (ta, float("inf"))):bisect.bisect_left(by_vt, (tb, -1))]:
        fill(vt)
        if apart(vt, out[-1][0]) >= ms and apart(tb, vt) >= ms:
            out.append((vt, i))
    fill(tb)
    out.append((tb, ib))
    return out


def unboxed(red: list, s0: float, s1: float) -> list:
    """The stretches of [s0, s1] with no red box within the page's 0.5 s. ``red``: the red picks' video times, ascending.
    -> ``(from, to, between two red boxes, index of the red pick before it)``."""
    near = act.BOX_NEAR_S
    if s1 <= s0 or not red:
        return []
    out = []
    for k in range(len(red) - 1):
        u0, u1 = max(s0, red[k] + near), min(s1, red[k + 1] - near)
        if u1 > u0:
            out.append((u0, u1, k))
    return out


# ------------------------------------------------------------------------------------ the day --
def read_names(raw: bytes):
    """-> (tracker run or None, {track id: registered person ids the board named it}) from a track-box file."""
    text = zlib.decompressobj(31).decompress(raw).decode("utf-8", "replace")
    run, names = None, defaultdict(set)
    for line in text.splitlines():
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if not isinstance(o, dict):
            continue
        if o.get("kind") == "header":
            run = o.get("tracker_run") if isinstance(o.get("tracker_run"), str) and o.get("tracker_run") else None
        elif o.get("kind") == "identity" and type(o.get("track_id")) is int and o.get("identity_state") == "known" \
                and o.get("person_id"):
            names[o["track_id"]].add(str(o["person_id"]))
    return run, names


@dataclass
class Rec:
    """One recording's board track file: its frames as the page reads them, by track, and what the board and the day's
    activities say about its tracks."""
    did: str
    url: str
    start: float
    raw: dict                                       # act._read_tracks
    tr: "L.Tracks"
    names: dict                                     # track id -> registered people the board named it (whole tracker run)
    vt: list = field(default_factory=list)
    by_vt: list = field(default_factory=list)
    listers: dict = field(default_factory=lambda: defaultdict(set))   # track id -> activities (actor keys) listing it here

    def line_at(self, t: float, within: float = LINE_S):
        j = bisect.bisect_left(self.by_vt, (t, -1))
        best = min(self.by_vt[max(0, j - 1):j + 1], key=lambda x: abs(x[0] - t), default=None)
        return best[1] if best is not None and abs(best[0] - t) <= within else None


class Day:
    """One day of one facility: the activities, the recordings and their track files, read as the trial read them."""

    def __init__(self, client, facility, day: str, fetch, log=print):
        self.day, self.log = day, log
        acts = [a for a in client.pull_activities(facility, day) if isinstance(a, dict)]
        recs: dict = defaultdict(list)
        tracks_of: dict = {}
        for m in client.pull_media(facility, day):
            did, session = str(m.get("did")), m.get("session_id")
            if m.get("kind") == "footage" and act.video_url_ok(m.get("url")) and act._num(m.get("start_ts_wall")) \
                    and act._num(m.get("end_ts_wall")) and m["end_ts_wall"] > m["start_ts_wall"]:
                recs[did].append({"start": m["start_ts_wall"], "end": m["end_ts_wall"], "url": m["url"], "session": session,
                                  "camera": m["camera"] if isinstance(m.get("camera"), str) and m["camera"] else None})
            elif m.get("kind") == "tracks" and isinstance(session, str) and isinstance(m.get("url"), str):
                tracks_of[(did, session)] = m["url"]
        for rs in recs.values():
            rs.sort(key=lambda r: (r["start"], r["url"]))
        self.recs = recs
        files: dict = {}
        run_names: dict = defaultdict(lambda: defaultdict(set))
        self.unreadable = 0

        def load(did, rec):
            key = (did, rec["session"])
            if key not in files:
                files[key] = None
                url = tracks_of.get(key)
                if url and url.startswith(IMAGE_PREFIX):
                    try:
                        raw = fetch(url)
                        t = act._read_tracks(raw)
                        run, names = read_names(raw)
                    except TRANSIENT:
                        self.unreadable += 1
                    else:
                        shared = run_names[(did, run)] if run else defaultdict(set)
                        for tid, who in names.items():
                            shared[tid] |= who
                        tr = L.Tracks(t["frames"], t["w"], t["h"])
                        vt = [f["t"] if act._num(f.get("t")) else f["ts"] - rec["start"] for f in tr.frames]
                        files[key] = Rec(did, rec["url"], rec["start"], t, tr, shared, vt,
                                         sorted((v, i) for i, v in enumerate(vt)))
            return files[key]

        # every activity part of the day, as the page cuts it: who lists which track in which recording
        for a in acts:
            did = str(a.get("did"))
            if not (act._num(a.get("start")) and act._num(a.get("last")) and a["last"] >= a["start"]):
                continue
            seen = act._seen(a)
            if not seen:
                continue
            for rec in act._chain(recs.get(did, []), a):
                r = load(did, rec)
                if r is not None:
                    for tid in L.link(r.tr, seen, params=TODAY_P).members:
                        r.listers[tid].add(str(a.get("actor_key")))
        self._load = load

    def meta(self, did: str, url: str):
        """The board's recording with this link, as the footage list gives it; None unless there is exactly one."""
        hit = [r for r in self.recs.get(str(did), []) if r["url"] == url]
        return hit[0] if len(hit) == 1 else None

    def rec(self, did: str, meta: dict):
        """That recording's track file, read; None when it has none or it cannot be read."""
        return self._load(str(did), meta)


# ------------------------------------------------------------------------------------ the gaps --
@dataclass
class Gap:
    item: int
    part: int
    u0: float
    u1: float
    ta: float
    ia: int
    box_a: tuple
    tb: float
    ib: int
    box_b: tuple
    me: str
    person: str | None


def part_gaps(a: dict, rec: Rec, seen: dict, lo: float, hi: float, lo_open: bool, frozen_boxes: list, n: Counter,
              item: int, part: int) -> list[Gap] | None:
    """The gaps of one clip part to follow across; None when the part's red boxes, rebuilt now, differ from the frozen ones
    (the activity record or its track file changed since the draw), or from the trial's (see below): no blue box there."""
    if act._boxes(rec.raw, rec.start, seen, lo, hi, lo_open) != frozen_boxes:
        n["clip parts whose red boxes changed since the draw (no blue box)"] += 1
        return None
    red = [(vt, i, tid, tuple(box), m) for vt, i, tid, box, m in
           sorted(act._picks(rec.raw, rec.start, seen, lo, hi, lo_open, thin=False))]   # every frame, as the trial
    # the trial drew its red boxes through link, which leaves out a listed track that is not on screen when the activity
    # says it was seen (refusal 6; a number from another tracker run, say); the page draws it. Where the two differ the
    # red boxes may be on someone else, so the part gets no blue box: blue only where both say the same.
    trial = sorted((rec.vt[i], i, tid, tuple(box), m) for i, tid, box, _, m in
                   L.pick(rec.tr, L.link(rec.tr, seen, params=TODAY_P), seen, lo, hi, P.apart_iou, lo_open))
    if red != trial:
        n["clip parts where the page draws a listed track the trial left out (no blue box)"] += 1
        return None
    s0, s1 = max(a["start"], lo) - rec.start, min(a["last"], hi) - rec.start
    me, person = str(a.get("actor_key")), str(a["person_id"]) if a.get("person_id") else None
    out = []
    for u0, u1, k in unboxed([r[0] for r in red], s0, s1):
        if not MIN_GAP_S <= u1 - u0 <= MAX_GAP_S:
            n[f"gaps under {MIN_GAP_S:g} s or over {MAX_GAP_S:g} s (not followed)"] += 1
            continue
        sa = next((r for r in reversed(red[:k + 1]) if r[4] and red[k][0] - r[0] <= SEED_BACK_S), None)
        sb = next((r for r in red[k + 1:] if r[4] and r[0] - red[k + 1][0] <= SEED_BACK_S), None)
        if sa is None or sb is None:
            n["gaps with no measured red box within 2 s of an end (not followed)"] += 1
            continue
        out.append(Gap(item, part, u0, u1, sa[0], sa[1], tuple(sa[3]), sb[0], sb[1], tuple(sb[3]), me, person))
    return out


def under(rec: Rec, i, box):
    """The board track a box sits on at frame line ``i`` (overlap 0.5 or more); None when there is none."""
    if i is None:
        return None
    v, tid = max(((L.iou(box, x.box), tid) for tid, x in rec.tr.people[i].items()), default=(0.0, None))
    return tid if v >= 0.5 else None


def someone_else(rec: Rec, i, box, me: str, person) -> bool:
    """The box sits on a track another person's activity lists here, or that the board named only as other people (and
    this person's own activities do not list it)."""
    tid = under(rec, i, box)
    if tid is None:
        return False
    who = rec.listers.get(tid, set())
    if me in who:
        return False
    if who:
        return True
    named = set(rec.names.get(tid) or ())
    return person is not None and bool(named) and person not in named


def covers_two(rec: Rec, i, box) -> bool:
    """The box holds two board tracks, each with 0.7 or more of its own box inside."""
    if i is None:
        return False
    inside = 0
    for x in rec.tr.people[i].values():
        w = min(box[2], x.box[2]) - max(box[0], x.box[0])
        h = min(box[3], x.box[3]) - max(box[1], x.box[1])
        inside += w > 0 and h > 0 and w * h >= 0.7 * L.area(x.box) > 0
    return inside >= 2


def decide(rec: Rec, g: Gap, times: list, fwd: list, bwd: list, to_track, n: Counter) -> list[list]:
    """The blue entries of one gap, from the two runs' shapes (a mask or None per fed moment, in the video's order): one per
    fed moment, ``[t, x1, y1, x2, y2]`` where a box is kept, a bare ``[t]`` elsewhere (so the page draws no neighbour's box
    there). [] when a run does not start on its box or does not end on the other red box."""
    last = len(times) - 1
    fb, bb = [to_track(seen_box(m)) for m in fwd], [to_track(seen_box(m)) for m in bwd]
    if not (arrives(fb[0], g.box_a) and arrives(fb[last], g.box_b) and arrives(bb[last], g.box_b) and arrives(bb[0], g.box_a)):
        n["gaps where a run does not hold (no blue box)"] += 1
        return []
    n["gaps where both runs hold"] += 1
    out = []
    for k, (vt, i) in enumerate(times):
        entry = [round(vt, 3)]
        if 0 < k < last and g.u0 < vt < g.u1 and mask_iou(fwd[k], bwd[k]) >= AGREE:
            shared = fwd[k] & bwd[k]
            box, spread = to_track(seen_box(shared)), to_track(box_of(shared))
            line = rec.line_at(vt) if i is None else i
            if someone_else(rec, line, box, g.me, g.person):
                n["agreed boxes refused: on someone else's track"] += 1
            elif covers_two(rec, line, spread):
                n["agreed boxes refused: over two board tracks"] += 1
            else:
                entry += [round(v, 1) for v in box]
                n["blue boxes"] += 1
        out.append(entry)
    return out


# ------------------------------------------------------------------------------------ the run --
def download(open_video, url: str, path: Path, max_bytes: int, meter: list | None = None):
    """A recording into the scratch folder. -> its size, or None when it is over ``max_bytes`` (nothing is kept then).
    Every byte read is added to ``meter[0]``, also when the recording is then left out or arrives short: the download
    allowance counts what was fetched, not what was kept."""
    resp = open_video(url, None)
    try:
        if getattr(resp, "status", 200) != 200:
            raise OSError("the recording was not served")
        size = resp.headers.get("Content-Length") if getattr(resp, "headers", None) is not None else None
        if size is not None and str(size).isdigit() and int(size) > max_bytes:
            return None
        got = 0
        with open(path, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    if size is not None and str(size).isdigit() and int(size) != got:
                        raise OSError("the recording arrived short")   # a dropped connection reads as an end
                    return got
                got += len(chunk)
                if meter is not None:
                    meter[0] += len(chunk)
                if got > max_bytes:
                    return None
                f.write(chunk)
    finally:
        close = getattr(resp, "close", None)
        if close:
            close()


def gpu_others(min_mib: int):
    """Other programs holding GPU memory -> (how many hold ``min_mib`` or more, the MiB they hold); None when it cannot
    be told."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    k = mib = 0
    for line in out.splitlines():
        pid, _, used = (x.strip() for x in line.partition(","))
        if pid.isdigit() and int(pid) != os.getpid() and used.isdigit() and int(used) >= min_mib:
            k, mib = k + 1, mib + int(used)
    return k, mib


def self_test(follower, n: int = 40, w: int = 640, h: int = 360, at_least: float = 0.8) -> str | None:
    """A drawn clip with a known answer, followed forward and backward before any recording: a red block walks right past a
    still blue one on a grey floor. -> None when every frame's box overlaps the block ``at_least``, else what went wrong.
    It catches a broken library or model (or a state that is not emptied between clips) before any box is drawn."""
    floor = np.full((h, w, 3), 128, np.uint8)
    frames, truth = [], []
    for k in range(n):
        f = floor.copy()
        x = 60 + k * 8
        cv2.rectangle(f, (420, 120), (480, 260), (200, 60, 30), -1)
        cv2.rectangle(f, (x, 100), (x + 70, 280), (30, 40, 210), -1)
        frames.append(f)
        truth.append((float(x), 100.0, float(x + 71), 281.0))
    for name, fr, tr in (("forward", frames, truth), ("backward", frames[::-1], truth[::-1])):
        masks = follower.follow(fr, tr[0])
        if len(masks) != n:
            return f"{name}: {len(masks)} results for {n} frames"
        worst = min(L.iou(seen_box(m), t) if m is not None else 0.0 for m, t in zip(masks, tr))
        if worst < at_least:
            return f"{name}: a frame's box overlaps the block only {worst:.2f}"
    return None


def _not_fresh(A: "act.ActStore", night: str) -> str | None:
    """Why a unit may no longer be given blue boxes: someone opened its page or answered it (the page would then show the
    boxes halfway through). None while nobody has."""
    if (A.root / night / act.OPENED_FILE).exists():
        return "opened"
    try:
        mk = A.marks(night)
    except ValueError:   # a damaged answers file: someone has answered
        return "answered"
    # a unit whose last tick was taken back has no answer left, but someone answered it: its log says so
    return "answered" if mk["answers"] or mk["done"] or A.first_answer_at(night) is not None else None


def units_to_follow(A: "act.ActStore", facility, days: list[str], n: Counter) -> list[str]:
    """The units of these days with a readable draw, no follow.json, and nobody who has opened or answered them yet."""
    out = []
    for night in A.nights():
        f_id, _, rest = night.partition("_")
        day = rest[:10]
        if f_id != str(facility) or day not in days:
            continue
        unit = A.root / night
        if (unit / FILE).exists():
            continue
        fz = A.frozen(night)
        if fz is None:
            n["units whose frozen.json cannot be read"] += 1
            continue
        if fz.get("first_visit_noted") is not True:
            n["units drawn before first visits were noted (never given blue boxes)"] += 1
            continue
        why = _not_fresh(A, night)
        if why:
            n[f"units already {why} (never given blue boxes)"] += 1
            continue
        out.append(night)
    return out


def build(client, root, facility, days: list[str], make_follower, fetch=None, open_video=None, scratch=None,
          minutes: float = 60, max_file_bytes: int = 4 << 30, max_total_bytes: float = 8 << 30, imgsz: int = IMGSZ,
          busy=lambda: False, log=print, now=None, clock=time.monotonic) -> list[Path]:
    """Write ``follow.json`` for every unit that needs one, as far as time and the download allowance go. -> the files
    written. No unit or recording is begun after ``minutes``, nor a recording once ``max_total_bytes`` were fetched, and no
    gap after ``minutes``; every byte read counts toward ``max_total_bytes``. A unit not finished (out of time or allowance,
    its records that could not be read, a recording that could not be fetched or opened, an error while following) gets no
    file and is tried again on the next run while nobody has opened or answered it; the run's first unit alone keeps what
    was followed when time or the allowance runs out, so one heavy unit never holds the others up morning after morning.
    Raises RuntimeError, after writing what was finished, when the scratch folder is refused or held by another run, when
    the follower fails its self-test, when another program uses the GPU (or that cannot be told), or when a unit was not
    finished for any reason but time or allowance: the morning script then records FAILED."""
    A = act.ActStore(Path(root))
    n: Counter = Counter()
    todo = units_to_follow(A, facility, days, n)
    if not todo:
        log(f"[follow] nothing to follow ({dict(n) or 'no new unit'})")
        return []
    if busy():
        raise RuntimeError("another program is using the GPU, or that cannot be told: nothing followed; tried again on "
                           "the next run")
    fetch = fetch or act.default_fetch
    open_video = open_video or act.default_open_video
    scratch = Path(scratch or "/tmp/act_follow")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not scratch.is_symlink() and scratch.is_dir() and scratch.stat().st_uid == os.getuid():
        os.chmod(scratch, 0o700)   # recordings of real people: closed to every other account on the box
    try:
        private_folder(scratch, Path(root))   # not a link, this user's, closed to others, outside the page's root
    except ValueError as e:
        raise RuntimeError(f"the scratch folder is refused: {e}") from None
    lock = os.open(scratch, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)   # two runs would overwrite each other's rec.mp4
    except OSError:
        os.close(lock)
        raise RuntimeError("another follow-build is using the scratch folder: nothing followed") from None
    try:
        return _follow_units(A, todo, client, facility, make_follower, fetch, open_video, scratch, minutes,
                             max_file_bytes, max_total_bytes, imgsz, busy, log, now, clock)
    finally:
        os.close(lock)


def _follow_units(A, todo, client, facility, make_follower, fetch, open_video, scratch, minutes, max_file_bytes,
                  max_total_bytes, imgsz, busy, log, now, clock) -> list[Path]:
    """``build``'s work once the scratch folder is checked and held."""
    strangers = [p.name for p in scratch.iterdir() if p.name not in OURS]
    if strangers:
        raise RuntimeError(f"the scratch folder holds {len(strangers)} files this step did not write: look at them")
    t0 = clock()
    follower = make_follower(scratch)
    why = self_test(follower)
    if why:
        raise RuntimeError(f"the follower failed its self-test ({why}): nothing followed")
    log(f"[follow] follower ready and self-tested in {clock() - t0:.0f} s; {len(todo)} units to follow")
    deadline = t0 + minutes * 60
    meter, written, failed, gpu_taken = [0], [], [], False   # meter: bytes fetched in this run
    by_day: dict[str, Day] = {}
    video = scratch / "rec.mp4"
    try:
        for k, night in enumerate(todo):
            if clock() > deadline or meter[0] >= max_total_bytes:
                log(f"[follow] out of {'time' if clock() > deadline else 'download allowance'}: {len(todo) - k} units "
                    f"left for the next run")
                break
            u: Counter = Counter()
            gaps_by_url: dict[str, list] = defaultdict(list)
            recs: dict[str, Rec] = {}
            try:   # one unit's records (a backend call that fails, a damaged row) must not stop the others
                fz = A.frozen(night)
                if fz["day"] not in by_day:
                    by_day[fz["day"]] = Day(client, facility, fz["day"], fetch, log)
                    if by_day[fz["day"]].unreadable:
                        log(f"[follow] {fz['day']}: {by_day[fz['day']].unreadable} track files could not be read")
                day = by_day[fz["day"]]
                for it in fz["items"]:
                    a = it.get("activity") or {}
                    seen = act._seen(a)
                    chain = [day.meta(it["did"], p["video_url"]) for p in it["parts"]]
                    if not all(chain) or not (act._num(a.get("start")) and act._num(a.get("last"))):
                        u["clips whose recordings are no longer listed (no blue box)"] += 1
                        continue
                    for j, (rec_m, lo, hi, lo_open) in enumerate(act._spans(a, chain)):
                        part = it["parts"][j]
                        if not part["boxes"]:
                            continue
                        rec = day.rec(it["did"], rec_m)
                        if rec is None:
                            u["clip parts whose track file cannot be read now (no blue box)"] += 1
                            continue
                        gaps = part_gaps(a, rec, seen, lo, hi, lo_open, part["boxes"], u, it["i"], j)
                        if gaps:
                            recs[rec.url] = rec
                            gaps_by_url[rec.url] += gaps
            except Exception as e:   # the kind of error only: a message can carry a link
                log(f"[follow] {night}: not finished (its records could not be read: {e.__class__.__name__}); "
                    f"tried again on the next run")
                failed.append(night)
                continue
            blue: dict[str, dict[str, list]] = {}
            state, handled = "done", []
            for url, gaps in gaps_by_url.items():
                if busy():
                    state = "busy"
                elif clock() > deadline:
                    state = "time"
                elif meter[0] >= max_total_bytes:
                    state = "allowance"
                if state != "done":
                    break
                try:
                    size = download(open_video, url, video, int(max_file_bytes), meter)
                except TRANSIENT as e:
                    state = f"a recording could not be fetched ({e.__class__.__name__})"
                    video.unlink(missing_ok=True)
                    break
                if size is None:
                    u["recordings over the size allowed (no blue box)"] += 1
                    handled += gaps
                    video.unlink(missing_ok=True)
                    continue
                try:
                    state = follow_recording(recs[url], gaps, video, follower, imgsz, u, blue, deadline, clock, handled)
                    if state == "open":
                        state = "a recording could not be opened"
                except Stop:
                    raise
                except Exception as e:   # one unit's trouble must not stop the others; the run still ends FAILED
                    state = f"error ({e.__class__.__name__}: {e})"
                finally:
                    video.unlink(missing_ok=True)
                if state != "done":
                    break
            if state in ("time", "allowance") and k == 0:   # one heavy unit never holds the others up morning after morning
                what = "time" if state == "time" else "download allowance"
                u[f"gaps not followed: out of {what} (the run's first unit keeps what was followed)"] += (
                    sum(len(g) for g in gaps_by_url.values()) - len(handled))
                state = "done"
            if state != "done":
                log(f"[follow] {night}: not finished ({state}); tried again on the next run")
                if state in ("busy", "time", "allowance"):
                    gpu_taken = state == "busy"
                    break
                failed.append(night)   # a recording not fetched or not opened, or an error: the morning says FAILED
                continue
            why = _not_fresh(A, night)
            if why:   # opened or answered while it was being followed: the page would not show the boxes anyway
                log(f"[follow] {night}: {why} meanwhile, no follow.json")
                continue
            out = A.root / night / FILE
            data = {"format": FORMAT, "unit": night, "written_at": int(time.time() if now is None else now),
                    "settings": {"min_gap_s": MIN_GAP_S, "max_gap_s": MAX_GAP_S, "agree": AGREE, "arrive": ARRIVE,
                                 "imgsz": imgsz, "step_s": STEP},
                    "follower": getattr(follower, "name", type(follower).__name__),
                    "counts": dict(sorted(u.items())), "items": blue}
            _atomic_json(out, data)
            os.chmod(out, 0o444)
            written.append(out)
            log(f"[follow] {night}: {u['blue boxes']} blue boxes in {u['gaps where both runs hold']} of "
                f"{u['gaps followed']} gaps followed")
    finally:
        video.unlink(missing_ok=True)
        (scratch / "clip.avi").unlink(missing_ok=True)
    log(f"[follow] {len(written)} units written, {meter[0] / 2 ** 20:.0f} MiB downloaded, {clock() - t0:.0f} s")
    if gpu_taken:
        raise RuntimeError("another program started using the GPU: the rest is tried again on the next run")
    if failed:
        raise RuntimeError(f"{len(failed)} units failed while being followed ({', '.join(failed)}); tried again on the "
                           f"next run")
    return written


def follow_recording(rec: Rec, gaps: list[Gap], path: Path, follower, imgsz: int, n: Counter, blue: dict,
                     deadline: float = float("inf"), clock=time.monotonic, handled: list | None = None) -> str:
    """Follow across each gap of one downloaded recording; the entries go to ``blue[item][part]`` and each gap dealt with
    (followed, or left out for good) to ``handled``. -> "done"; "open" when the recording cannot be opened (nothing is
    kept from it); "time" when the deadline passed before a gap."""
    handled = [] if handled is None else handled
    cap = cv2.VideoCapture(str(path))
    try:
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not cap.isOpened() or w <= 0 or h <= 0:
            return "open"
        if rec.tr.w is None or rec.tr.h is None or abs((w / h) / (rec.tr.w / rec.tr.h) - 1) > 0.02:
            n["recordings whose picture is not the shape the track file says (no blue box)"] += 1
            handled += gaps
            return "done"
        for g in gaps:
            if clock() > deadline:
                return "time"
            handled.append(g)
            times = fed_times(rec.by_vt, g.ta, g.ia, g.tb, g.ib)
            frames, worst = read_frames(cap, [t for t, _ in times], imgsz)
            if any(f is None for f in frames):
                n["gaps the recording ends before (no blue box)"] += 1
                continue
            if worst > MAX_OFF_S:
                n[f"gaps with a moment that has no frame within {MAX_OFF_S} s (no blue box)"] += 1
                continue
            kx, ky = frames[0].shape[1] / rec.tr.w, frames[0].shape[0] / rec.tr.h

            def to_track(b):
                return None if b is None else (b[0] / kx, b[1] / ky, b[2] / kx, b[3] / ky)

            fwd = follower.follow(frames, (g.box_a[0] * kx, g.box_a[1] * ky, g.box_a[2] * kx, g.box_a[3] * ky))
            bwd = follower.follow(frames[::-1], (g.box_b[0] * kx, g.box_b[1] * ky, g.box_b[2] * kx, g.box_b[3] * ky))[::-1]
            n["gaps followed"] += 1
            entries = decide(rec, g, times, fwd, bwd, to_track, n)
            if entries:
                blue.setdefault(str(g.item), {}).setdefault(str(g.part), []).extend(entries)
        return "done"
    finally:
        cap.release()
