"""Can SAM 3 follow one person across the stretches where the activity check page shows no red box? A trial (owner
2026-11-30: "go ahead with the SAM 3 trial"). Nothing here feeds the page.

It measures four things on days already looked at:

1. hidden stretches: take a track the board measured without a break, pretend a stretch of it is missing, follow the person
   across it forward from the box before and backward from the box after, and compare with the boxes that were hidden.
2. real gaps: between two red boxes of one activity, does following forward land on the red box after the gap, and backward
   on the one before; and where the two runs agree inside the gap, what the board's own labels say about that place, and
   where the base linking rules (``link``) would draw their box on the same frame.
3. the wrong-person count: followed boxes that sit on someone else.
4. the cost: seconds of GPU work per frame fed, and the most GPU memory held.

A box would be offered only where the forward and the backward run agree, so every table gives the two runs alone and
together. The frames fed are at least 0.2 s apart: the page draws at most 5 boxes a second.

The labels can say that an agreed box is on someone else only where the board named or listed the track under it. One
more test needs no label (table S): a board track that is measured in a frame line where one of the activity's red tracks
is measured too, somewhere else, is another body (refusal 1 of the linking rules). It can show a box to be wrong; it
cannot show one to be right.

What it touches: it reads the days' activities and file links from the backend (the two reads the check builder makes),
downloads track-box files into memory and RECORDINGS into its own scratch directory on this box, deletes each recording as
soon as it is done with it, and prints tables of counts. It keeps no picture and prints no person id, name, token or link.
With ``--save-boxes FILE`` (for the hand check) it also writes the followed boxes of every real gap to that file, as
numbers: no picture, no person id, name, key, token or link; a recording is named by its board and its start time.
SAM 3 runs through Ultralytics (AGPL-3.0), imported only when the trial runs: it is not a dependency of this package.

Stages, each stopping the run when it fails: ``facts`` (this box: versions, GPU free, disk), ``made-up`` (drawn clips with
a known answer prove how the video reader and the library behave here), ``trial``.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

try:
    from . import link_eval as E
except ImportError:  # run as a plain file beside link.py and link_eval.py (before the module is installed on the box)
    import importlib.util
    _spec = importlib.util.spec_from_file_location("vbb_link_eval", str(Path(__file__).with_name("link_eval.py")))
    E = importlib.util.module_from_spec(_spec)
    sys.modules["vbb_link_eval"] = E
    _spec.loader.exec_module(E)
L = E.L

P = L.Params()
TODAY_P = replace(P, rule_a=False, max_depth=0)   # the page as it is: listed tracks only
STEP = 0.2            # frames fed are at least this far apart in video time
NEAR_S = 0.5          # the page's rule: a moment is boxed when a box is within 0.5 s of it
LINE_S = 0.12         # a fed frame is judged against the frame line within this long of it
SEED_BACK_S = 2.0     # a gap's starting box is the nearest MEASURED red box, at most this far from the gap's edge
MAX_OFF_S = 0.15      # a stretch is dropped when a wanted moment has no video frame this near
HELD_OUT_FROM = "2026-11-29"   # days from here on are kept unread for the final reading
HIDDEN, GAP = "hidden stretch", "real gap"
HIDE_LENGTHS = (5.0, 15.0, 30.0)
GAP_BINS = [(1.0, 3.0, "1-3 s"), (3.0, 10.0, "3-10 s"), (10.0, 30.0, "10-30 s"), (30.0, 60.0, "30-60 s"),
            (60.0, 120.0, "60-120 s"), (120.0, 300.0, "120-300 s")]
UNDER, OVER = "under 1 s", "over 300 s"
BETWEEN, BEFORE, AFTER, NONE = ("between two red boxes", "before the first red box", "after the last red box",
                                "no red box in this part")
AGREE = (0.3, 0.5, 0.7)   # the forward and the backward shape overlap at least this much
SHIFTS = (-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4)
RIGHT, PARTLY, ELSEWHERE, NOTHING, APART = ("on the person", "partly on the person", "somewhere else", "nothing followed",
                                             "not agreed")
VERDICTS = [RIGHT, PARTLY, ELSEWHERE, NOTHING]
OWN, NAMED_ME, UNNAMED, NO_TRACK, NO_LINE, NAMED_MIXED, OTHERS_LIST, NAMED_OTHERS = (
    "a track this person's other activity lists", "a track the board named as this person only", "a track nobody named",
    "no board track there", "no frame line at that moment", "a track the board named as this person and as others",
    "a track ANOTHER person's activity lists", "a track the board named ONLY as other people")
PLACES = [OWN, NAMED_ME, UNNAMED, NO_TRACK, NO_LINE, NAMED_MIXED, OTHERS_LIST, NAMED_OTHERS]
SOMEONE_ELSE = (OTHERS_LIST, NAMED_OTHERS)
# a run holds when it starts on the box it was given and ends on the box at the other side of the stretch
BOTH_HOLD, FWD_HOLDS, BWD_HOLDS, NONE_HOLDS = ("both runs hold", "only the forward run holds", "only the backward run holds",
                                               "neither run holds")
HOLDS = {(True, True): BOTH_HOLD, (True, False): FWD_HOLDS, (False, True): BWD_HOLDS, (False, False): NONE_HOLDS}
# one frame inside a gap, two witnesses: the box the base linking rules would draw there, and the runs' kept box (the two
# runs agree at 0.5, not on someone else by the labels, not holding two board tracks)
W_SAME, W_ONE, W_CLASH, W_NEITHER, W_REFUSED, W_RUNS, W_NOTHING = (
    "a rule box, and the runs' kept box is on it", "a rule box, the runs do not agree, one run is on it",
    "a rule box, and the runs' kept box is somewhere else", "a rule box, the runs do not agree, no run is on it",
    "a rule box, and the runs agree on a place that is not kept", "no rule box, the runs' kept box", "no rule box, no kept box")
WITNESSES = [W_SAME, W_ONE, W_CLASH, W_NEITHER, W_REFUSED, W_RUNS, W_NOTHING]
DRAWN = (W_SAME, W_ONE, W_RUNS)   # with two witnesses a box is drawn on these
OURS = ("rec.mp4", "clip.avi", "made_up.mp4", "made_up.avi")   # the only files the trial writes in its scratch directory
SAVE_PAD_S = 5.0      # the red boxes saved with a gap: from this long before it to this long after it
BOXES_FORMAT = "follow_boxes 1"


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
    """The box drawn for a followed shape: the tight box of its largest connected piece. A box around every pixel is at the
    mercy of one stray speck (gpu-ubun, 2026-11-30, half precision: a speck beside another block on one frame of a drawn
    clip took the overlap with the followed block from 0.96 to 0.18)."""
    return box_of(main_piece(mask))


def spans(numbers: list) -> str:
    """Whole numbers in rising order, runs written as ranges: [0, 1, 2, 5] -> '0-2, 5'."""
    out, i = [], 0
    while i < len(numbers):
        j = i
        while j + 1 < len(numbers) and numbers[j + 1] == numbers[j] + 1:
            j += 1
        out.append(str(numbers[i]) if i == j else f"{numbers[i]}-{numbers[j]}")
        i = j + 1
    return ", ".join(out)


def mask_iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else 0.0


def judge(box, truth) -> str:
    """Where a followed box is, against the box the person is known to be in."""
    if box is None:
        return NOTHING
    v = L.iou(box, truth)
    return RIGHT if v >= 0.5 else PARTLY if v >= 0.3 else ELSEWHERE


def lies(box, truth) -> str:
    """How a box that is not on the known box sits against it."""
    w, h = min(box[2], truth[2]) - max(box[0], truth[0]), min(box[3], truth[3]) - max(box[1], truth[1])
    shared = w * h if w > 0 and h > 0 else 0.0
    if not shared:
        return "apart from the hidden box"
    if shared >= 0.7 * L.area(box):
        return "inside the hidden box (a part of it)"
    if shared >= 0.7 * L.area(truth):
        return "around the hidden box (it holds more)"
    return "beside the hidden box, overlapping it"


def length_bin(seconds: float) -> str:
    if seconds < GAP_BINS[0][0]:
        return UNDER
    return next((name for lo, hi, name in GAP_BINS if seconds < hi or (hi == GAP_BINS[-1][1] and seconds <= hi)), OVER)


def thin(pairs: list, step: float = STEP) -> list:
    """``(video time, ...)`` tuples in ascending order, without those that come less than ``step`` after the one kept before:
    the page draws at most 5 boxes a second."""
    out: list = []
    for x in pairs:
        if not out or round(x[0] * 1000) - round(out[-1][0] * 1000) >= round(step * 1000):
            out.append(x)
    return out


def unboxed(red: list, s0: float, s1: float) -> list:
    """The stretches of [s0, s1] with no red box within ``NEAR_S`` (the page's rule). ``red``: the red boxes' video times,
    ascending. -> ``(from, to, kind, k)``; for a stretch between two red boxes, ``k`` is the index of the one before it."""
    if s1 <= s0:
        return []
    if not red:
        return [(s0, s1, NONE, None)]
    out = []
    if red[0] - NEAR_S > s0:
        out.append((s0, min(s1, red[0] - NEAR_S), BEFORE, None))
    for k in range(len(red) - 1):
        u0, u1 = max(s0, red[k] + NEAR_S), min(s1, red[k + 1] - NEAR_S)
        if u1 > u0:
            out.append((u0, u1, BETWEEN, k))
    if red[-1] + NEAR_S < s1:
        out.append((max(s0, red[-1] + NEAR_S), s1, AFTER, None))
    return out


def fed_times(by_vt: list, ta: float, ia: int, tb: float, ib: int, step: float = STEP) -> list:
    """The video moments fed to the follower from the starting box at ``ta`` to the one at ``tb``: the frame lines' own
    times, at least ``step`` apart, and any hole longer than two steps filled every ``step``.
    -> ``[(video time, index of its frame line or None)]``; the first and the last are the two starting boxes' lines."""
    out, ms = [(ta, ia)], round(step * 1000)   # whole milliseconds, as the builder compares: 20.3 - 20.1 is not 0.2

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


# --------------------------------------------------------------------------------------- video --
def shrink(im, long_side: int):
    """A frame with its long side at most ``long_side`` (the follower's own size: it would shrink the frame anyway)."""
    h, w = im.shape[:2]
    s = min(1.0, long_side / max(h, w))
    if s < 1.0:
        im = cv2.resize(im, (max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)), interpolation=cv2.INTER_AREA)
    return im


def read_frames(cap, times: list, long_side: int):
    """For each of ``times`` (ascending video seconds) the frame that is on screen then, shrunk.
    -> (frames, None where the video ended first; the largest distance between a wanted time and its frame's own time;
    whether the first seek landed too late and the video was read again from its start)."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    half = 0.5 / fps if fps and fps > 0 else 0.02
    out, worst, again = [], 0.0, False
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
            break   # the seek landed at or before the first wanted frame, as it must
        again = True
    return out + [None] * (len(times) - len(out)), worst, again


def write_clip(path, frames: list) -> None:
    """The frames as a short video the library can open: every frame a picture of its own (Motion JPEG), so the count is
    exact and a reversed clip is the same pictures in reverse."""
    h, w = frames[0].shape[:2]
    wr = cv2.VideoWriter(str(path), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (w, h))
    if not wr.isOpened():
        raise RuntimeError("the clip could not be written")
    try:
        wr.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
        for f in frames:
            wr.write(f)
    finally:
        wr.release()


class Sam3Follower:
    """SAM 3 through Ultralytics' video predictor, one person a run. Read at the box's version (8.4.89): the box is applied
    on the first frame and followed forward only (so a backward run is fed the frames reversed); a frame where nothing is
    followed comes back with no mask; the predictor keeps the last video's state, which must be emptied before a new clip
    or the new box is ignored; by default it would save drawn-over video and report its use online, both switched off; and
    its default ``compile: False`` is read as "compile" by the SAM 3 builder (it tests ``is not None``), so None is passed."""

    def __init__(self, weights, imgsz: int, fp16: bool, scratch: Path):
        os.environ["YOLO_OFFLINE"] = "true"   # before the import: no usage report, no download of anything missing
        import torch
        from ultralytics.models.sam import SAM3VideoPredictor
        self.torch = torch
        over = dict(conf=0.25, task="segment", mode="predict", model=str(weights), imgsz=imgsz, save=False, save_txt=False,
                    save_crop=False, show=False, verbose=False, compile=None)
        if fp16:
            over["quantize"] = 16
        self.predictor = SAM3VideoPredictor(overrides=over)
        self.predictor.setup_model(None, verbose=False)   # build the model now: the library would wait for the first clip
        self.clip = Path(scratch) / "clip.avi"
        self.seconds, self.frames = 0.0, 0

    def follow(self, frames: list, box, reset: bool = True) -> list:
        """``frames[0]`` shows the person inside ``box`` (pixels of these frames). -> a mask (bool, the frame's size) per
        frame, None where nothing is followed. ``reset=False`` exists only for the made-up stage's check of the reset."""
        write_clip(self.clip, frames)
        try:
            if reset:
                self.predictor.inference_state = {}
            t0, out = time.monotonic(), []
            for r in self.predictor(source=str(self.clip), bboxes=[[float(x) for x in box]], stream=True):
                m = r.masks.data[0].cpu().numpy().astype(bool) if r.masks is not None and len(r.masks) else None
                out.append(m if m is not None and m.any() else None)
            if self.torch.cuda.is_available():
                self.torch.cuda.synchronize()
            self.seconds += time.monotonic() - t0
            self.frames += len(frames)
        finally:
            self.clip.unlink(missing_ok=True)
        if len(out) != len(frames):
            raise RuntimeError(f"{len(out)} results for {len(frames)} frames")
        bad = next((m.shape for m in out if m is not None and m.shape != frames[0].shape[:2]), None)
        if bad:
            raise RuntimeError(f"a mask of {bad} for frames of {frames[0].shape[:2]}")
        return out

    def peak_mib(self):
        cuda = self.torch.cuda
        return (cuda.max_memory_allocated() >> 20, cuda.max_memory_reserved() >> 20) if cuda.is_available() else (0, 0)


# ---------------------------------------------------------------------------------------- data --
@dataclass
class Rec:
    """One recording: its link, its track-box file by track, and what the labels say about its tracks."""
    day: str
    did: str
    url: str
    start: float
    tr: "L.Tracks"
    names: dict                                    # track id -> the registered people the board named it
    vt: list = field(default_factory=list)         # the video time of each frame line
    by_vt: list = field(default_factory=list)      # (video time, frame line), ascending
    listers: dict = field(default_factory=lambda: defaultdict(set))   # track id -> whose activities list it here
    # track id -> (the key of an activity that lists it here, the registered person that activity is now taken for)
    resolved: dict = field(default_factory=lambda: defaultdict(set))

    def line_at(self, t: float, within: float = LINE_S):
        """The frame line whose video time is nearest ``t``, when within ``within`` of it."""
        j = bisect.bisect_left(self.by_vt, (t, -1))
        best = min(self.by_vt[max(0, j - 1):j + 1], key=lambda x: abs(x[0] - t), default=None)
        return best[1] if best is not None and abs(best[0] - t) <= within else None


@dataclass
class Cand:
    """A stretch to follow across: the starting box before it (``a``) and the one after it (``b``)."""
    kind: str
    rec: Rec
    label: str          # its length group
    near: bool          # HIDDEN: someone else overlaps the person inside the stretch; GAP: someone overlaps a starting box
    ta: float
    ia: int
    tid_a: int
    box_a: tuple
    tb: float
    ib: int
    tid_b: int
    box_b: tuple
    u0: float = 0.0     # GAP: the stretch with no red box itself
    u1: float = 0.0
    me: str = ""
    person: str | None = None
    what: str = ""      # for the list of cases: the activity, or the track
    rules: dict = field(default_factory=dict)   # GAP: frame line -> the box the base linking rules would draw (joined tracks)
    red: frozenset = frozenset()                # GAP: the activity's red tracks in this recording (what the page draws today)
    around: list = field(default_factory=list)  # GAP: (video time, red box) near the gap, at most 5 a second

    @property
    def row(self):
        return (self.label, "someone near" if self.near else "nobody near")


class Tally:
    def __init__(self):
        self.n = Counter()        # plain counts and controls
        self.pop = Counter()      # (kind, length group[, near]) -> stretches; the same + "s" -> seconds
        self.hid = Counter()      # hidden stretches: (row, ...) -> frames
        self.end = Counter()      # real gaps, the far end: (row, ...) -> gaps
        self.mid = Counter()      # real gaps, inside: (row, ...) -> frames
        self.place = Counter()    # (agreement, place) -> frames
        self.how = Counter()      # (kind, how the two runs ended, ...) -> stretches or frames, at agreement 0.5
        self.far = Counter()      # place -> runs that ended away from the red box there
        self.wit = Counter()      # what the two witnesses say on a frame inside a gap -> frames
        self.same = Counter()     # the same-moment test, at agreement 0.5: (place | "kept" | "same person" | row, ...) -> frames
        self.beside = []          # gaps where a kept box sits on another body by that test
        self.flagged = 0          # the cases at the head of the list: a box on a wrong place
        self.shift = Counter()    # time shift -> the summed overlap
        self.video = Counter()    # (width, height, frames a second) -> recordings
        self.cost = Counter()
        self.cases = []
        self.worst = 0.0


def load_day(act, client, fetch, facility, day: str, n: Counter) -> list:
    """The day's activity parts ``(activity, Rec, seen, lo, hi, lo_open)``: one per recording an activity is played from,
    cut as the check builder cuts it. Every recording's track-box file is read once."""
    acts = [a for a in client.pull_activities(facility, day) if isinstance(a, dict)]
    recs: dict = defaultdict(list)
    tracks_of: dict = {}
    for m in client.pull_media(facility, day):
        did, session = str(m.get("did")), m.get("session_id")
        if m.get("kind") == "footage" and act.video_url_ok(m.get("url")) and L._num(m.get("start_ts_wall")) \
                and L._num(m.get("end_ts_wall")) and m["end_ts_wall"] > m["start_ts_wall"]:
            recs[did].append({"start": m["start_ts_wall"], "end": m["end_ts_wall"], "url": m["url"], "session": session,
                              "camera": m["camera"] if isinstance(m.get("camera"), str) and m["camera"] else None})
        elif m.get("kind") == "tracks" and isinstance(session, str) and isinstance(m.get("url"), str):
            tracks_of[(did, session)] = m["url"]
    for rs in recs.values():
        rs.sort(key=lambda r: (r["start"], r["url"]))
    files: dict = {}
    run_names: dict = defaultdict(lambda: defaultdict(set))

    def load(did, rec):
        key = (did, rec["session"])
        if key not in files:
            files[key] = None
            url = tracks_of.get(key)
            if url and url.startswith(act.IMAGE_PREFIX):
                try:
                    raw = fetch(url)
                    t = act._read_tracks(raw)
                    run, names = E.read_names(raw)
                except Exception as e:  # counted, never echoed: the message may hold a link
                    n[f"track-box files not readable ({e.__class__.__name__})"] += 1
                else:
                    shared = run_names[(did, run)] if run else defaultdict(set)
                    for tid, who in names.items():
                        shared[tid] |= who
                    tr = L.Tracks(t["frames"], t["w"], t["h"])
                    vt = [E.act_vt(f, rec["start"]) for f in tr.frames]
                    files[key] = Rec(day, did, rec["url"], rec["start"], tr, shared, vt,
                                     sorted((v, i) for i, v in enumerate(vt)))
                    n["track-box files read"] += 1
        return files[key]

    parts = []
    for a in acts:
        n["activities"] += 1
        did = str(a.get("did"))
        if not (L._num(a.get("start")) and L._num(a.get("last")) and a["last"] >= a["start"]):
            n["activities with no usable times"] += 1
            continue
        seen: dict = {}
        for t in a.get("tracks") or []:
            if isinstance(t, (list, tuple)) and len(t) >= 2 and type(t[0]) is int and L._num(t[1]):
                seen[t[0]] = min(seen.get(t[0], t[1]), t[1])
        if not seen:
            n["activities that list no track"] += 1
            continue
        chain = act._chain(recs.get(did, []), a)
        if not chain:
            n["activities with no recording at their start"] += 1
            continue
        prev_hi = None
        for rec in chain:
            hi = min(a["last"] + act.MARGIN_S, rec["end"])
            lo = a["start"] - act.MARGIN_S if prev_hi is None else prev_hi
            lo_open, prev_hi = prev_hi is not None, hi
            r = load(did, rec)
            if r is not None:
                parts.append((a, r, seen, lo, hi, lo_open))
    for a, r, seen, *_ in parts:   # a track counts as listed wherever the page draws it (refusal 6 lets it stand)
        for tid in L.link(r.tr, seen, params=TODAY_P).members:
            r.listers[tid].add(str(a.get("actor_key")))
            r.resolved[tid].add((str(a.get("actor_key")), str(a["person_id"]) if a.get("person_id") else None))
    return parts


def _near(tr, i: int, box, same) -> bool:
    return any(tid not in same and L.iou(x.box, box) > P.near_iou for tid, x in tr.people[i].items())


def gap_cands(part, max_gap: float, T: Tally, min_gap: float = 1.0) -> list:
    """The real gaps of one activity part that can be tried, and every stretch with no red box counted in ``T.pop``."""
    a, rec, seen, lo, hi, lo_open = part
    tr = rec.tr
    today = L.link(tr, seen, params=TODAY_P)
    red = sorted((rec.vt[i], i, tid, box, measured)
                 for i, tid, box, _, measured in L.pick(tr, today, seen, lo, hi, P.apart_iou, lo_open))
    s0, s1 = max(a["start"], lo) - rec.start, min(a["last"], hi) - rec.start
    out = []
    for u0, u1, kind, k in unboxed([r[0] for r in red], s0, s1):
        secs = u1 - u0
        group = length_bin(secs)
        key = (kind, group)
        sa = sb = None
        if kind == BETWEEN and max(1.0, min_gap) <= secs <= max_gap:
            sa = next((r for r in reversed(red[:k + 1]) if r[4] and red[k][0] - r[0] <= SEED_BACK_S), None)
            sb = next((r for r in red[k + 1:] if r[4] and r[0] - red[k + 1][0] <= SEED_BACK_S), None)
            if sa is None or sb is None:
                key = (kind, group, "no measured red box at an end")
                T.n["real gaps not tried: no measured red box within 2 s of an end"] += 1
            else:
                near = _near(tr, sa[1], sa[3], today.members) or _near(tr, sb[1], sb[3], today.members)
                key = (kind, group, near)
                out.append(Cand(GAP, rec, group, near, sa[0], sa[1], sa[2], sa[3], sb[0], sb[1], sb[2], sb[3], u0, u1,
                                str(a.get("actor_key")), str(a["person_id"]) if a.get("person_id") else None,
                                f"activity {a.get('activity_id')}"))
        T.pop[key] += 1
        T.pop[key + ("s",)] += secs
    if out:   # the second witness: the boxes the base linking rules would draw in this part, on the tracks they join
        me = str(a.get("actor_key"))
        base = L.link(tr, seen, taken={tid for tid, who in rec.listers.items() if who - {me}}, names=rec.names,
                      person=str(a["person_id"]) if a.get("person_id") else None, params=P)
        rules = {i: box for i, _, box, src, _ in L.pick(tr, base, seen, lo, hi, P.apart_iou, lo_open) if src != L.LISTED}
        for c in out:
            c.rules, c.red = rules, frozenset(today.members)
            c.around = thin([(vt, box) for vt, _, _, box, _ in red if c.u0 - SAVE_PAD_S <= vt <= c.u1 + SAVE_PAD_S])
    return out


def hidden_cands(rec: Rec, rng: random.Random, lengths=HIDE_LENGTHS) -> list:
    """For each listed track of a recording and each length, one stretch cut out of a run the board measured without a
    break (no hole over 0.5 s), a second or more away from the run's ends."""
    out = []
    for tid in sorted(rec.listers):
        runs, run = [], []
        for vt, o in sorted(((rec.vt[o.i], o) for o in rec.tr.obs[tid]), key=lambda x: (x[0], x[1].i)):
            if o.measured and run and vt - run[-1][0] <= NEAR_S:
                run.append((vt, o))
                continue
            if len(run) > 1:
                runs.append(run)
            run = [(vt, o)] if o.measured else []
        if len(run) > 1:
            runs.append(run)
        for length in lengths:
            fit = [r for r in runs if r[-1][0] - r[0][0] >= length + 2]
            if not fit:
                continue
            r = rng.choice(fit)
            t0 = r[0][0] + 1 + rng.random() * (r[-1][0] - r[0][0] - length - 2)
            a = min(r, key=lambda x: abs(x[0] - t0))
            b = min(r, key=lambda x: abs(x[0] - (a[0] + length)))
            near = any(_near(rec.tr, o.i, o.box, {tid}) for vt, o in r if a[0] < vt < b[0])
            out.append(Cand(HIDDEN, rec, f"{length:.0f} s", near, a[0], a[1].i, tid, a[1].box, b[0], b[1].i, tid, b[1].box,
                            what=f"track {tid}"))
    return out


def choose(cands: list, per_group: int, per_recording: int, rng: random.Random, hidden_per_group=None) -> list:
    """Up to ``per_group`` of each (kind, length, near) (``hidden_per_group`` for the hidden stretches, when given), at most
    ``per_recording`` from one recording, the rarer groups first. -> the chosen stretches, one list per recording, in a
    shuffled order of recordings."""
    quota = {GAP: per_group, HIDDEN: per_group if hidden_per_group is None else hidden_per_group}
    cands = list(cands)
    rng.shuffle(cands)
    size = Counter((c.kind, c.row) for c in cands)
    by_rec: dict = defaultdict(list)
    for c in cands:
        by_rec[id(c.rec)].append(c)
    got, out = Counter(), []
    for group in by_rec.values():
        took = []
        for c in sorted(group, key=lambda c: size[(c.kind, c.row)]):
            if got[(c.kind, c.row)] < quota[c.kind] and len(took) < per_recording:
                got[(c.kind, c.row)] += 1
                took.append(c)
        if took:
            out.append(sorted(took, key=lambda c: c.tb - c.ta))   # the short ones first: time running out drops the long
    return out


# ------------------------------------------------------------------------------------- scoring --
def under(rec: Rec, i, box):
    """The board track a followed box sits on at frame line ``i`` (overlap 0.5 or more); None when there is none."""
    if i is None:
        return None
    v, tid = max(((L.iou(box, x.box), tid) for tid, x in rec.tr.people[i].items()), default=(0.0, None))
    return tid if v >= 0.5 else None


def another_body(rec: Rec, tid, red) -> bool:
    """The same-moment test, for the track under a followed box: it is measured in a frame line where one of the activity's
    red tracks is measured too, somewhere else (refusal 1 of the linking rules). One body is not in two places."""
    return tid is not None and tid not in red and L._two_places(rec.tr, tid, red, P.apart_iou)


def place(rec: Rec, i, box, me: str, person) -> str:
    """What the labels say about the board track a followed box sits on (overlap 0.5 or more)."""
    if i is None:
        return NO_LINE
    tid = under(rec, i, box)
    if tid is None:
        return NO_TRACK
    who = rec.listers.get(tid, ())
    if me in who:
        return OWN
    if who:
        return OTHERS_LIST
    return {E.N_ONLY: NAMED_ME, E.N_MIXED: NAMED_MIXED, E.N_OTHERS: NAMED_OTHERS}.get(
        E.naming(rec.names.get(tid), person), UNNAMED)


def covers_two(rec: Rec, i, box) -> bool:
    """The followed box holds two board tracks, each with 0.7 or more of its own box inside."""
    if i is None:
        return False
    inside = 0
    for x in rec.tr.people[i].values():
        w = min(box[2], x.box[2]) - max(box[0], x.box[0])
        h = min(box[3], x.box[3]) - max(box[1], x.box[1])
        inside += w > 0 and h > 0 and w * h >= 0.7 * L.area(x.box) > 0
    return inside >= 2


def score(c: Cand, times: list, fwd: list, bwd: list, to_track, T: Tally, keep=None) -> None:
    """Add one stretch to the tables. ``fwd`` and ``bwd``: a mask or None per fed frame, both in the video's order.
    ``keep``: a list that takes the numbers of each real gap (``--save-boxes``)."""
    rec, tr, row, last = c.rec, c.rec.tr, c.row, len(times) - 1
    fb, bb = [to_track(seen_box(m)) for m in fwd], [to_track(seen_box(m)) for m in bwd]
    for m in fwd + bwd:   # how often a shape is more than one piece, and how often that would have moved the box
        if m is not None:
            piece = main_piece(m)
            T.n["followed shapes: all"] += 1
            T.n["followed shapes: with pixels outside their largest piece"] += int(piece.sum()) != int(m.sum())
            T.n["followed shapes: where a box around every pixel would overlap the drawn box under 0.5"] += (
                L.iou(box_of(m), box_of(piece)) < 0.5)
    both = [mask_iou(f, b) for f, b in zip(fwd, bwd)]
    # where the two runs agree, the box that would be drawn is around the pixels BOTH take (their largest piece), so what
    # only one run takes cannot move it. The box around every shared pixel is kept beside it: it shows a shape that both
    # runs spread over two people, also when its pieces do not touch
    shared = [None if f is None or b is None else f & b for f, b in zip(fwd, bwd)]
    offered, spread = [to_track(seen_box(m)) for m in shared], [to_track(box_of(m)) for m in shared]
    lines = [rec.line_at(vt) if i is None else i for vt, i in times]   # a moment that fills a hole may sit beside a line
    where = f"{rec.day} board {rec.did} {c.what}, recording that began {time.strftime('%H:%M:%S', time.gmtime(rec.start + 8 * 3600))}"

    def told(what, k):
        return f"{c.kind}, {row[0]}: {what} at {times[k][0]:.1f} s into the {where}"

    def case(what, k, first=False):
        line = told(what, k)
        if first:   # a box on a wrong place goes before the runs that only ended away: the printed list is cut short
            T.cases.insert(T.flagged, f"{line} ({how})")
            T.flagged += 1
        else:
            T.cases.append(line)

    # the control of the yardstick: on its own starting frame a run is on the person for certain
    f_start, b_start = judge(fb[0], c.box_a), judge(bb[last], c.box_b)
    T.n["starting frames: the followed box is " + f_start] += 1
    T.n["starting frames: the followed box is " + b_start] += 1
    f_end, b_end = judge(fb[last], c.box_b), judge(bb[0], c.box_a)
    how = HOLDS[(f_start == RIGHT and f_end == RIGHT, b_start == RIGHT and b_end == RIGHT)]
    T.how[(c.kind, how, "stretches")] += 1
    if c.kind == HIDDEN:
        T.hid[(row, "stretches")] += 1
        wrong = False
        for k in range(1, last):
            vt, i = times[k][0], lines[k]
            truth = tr.people[i].get(c.tid_a) if i is not None else None
            if truth is None or not truth.measured:
                continue
            T.hid[(row, "frames")] += 1
            T.hid[(row, "forward", judge(fb[k], truth.box))] += 1
            T.hid[(row, "backward", judge(bb[k], truth.box))] += 1
            for thr in AGREE:
                v = judge(offered[k], truth.box) if both[k] >= thr else APART
                T.hid[(row, thr, v)] += 1
                if thr == 0.5:
                    T.how[(HIDDEN, how, v)] += 1
                    if v in (PARTLY, ELSEWHERE):
                        T.n[f"hidden, agreed at 0.5, {v}: the agreed box is {lies(offered[k], truth.box)}"] += 1
                if v == ELSEWHERE and thr == 0.5 and not wrong:
                    wrong = True
                    case("the two runs agree on a place that is not the hidden box", k, first=True)
            if fb[k] is None:
                continue
            # are the video and the track file in step? Where the person moves, the same-time box must fit best
            shifted = []
            for d in SHIFTS:
                j = rec.line_at(vt + d)
                x = tr.people[j].get(c.tid_a) if j is not None else None
                shifted.append(x.box if x is not None and x.measured else None)
            if all(shifted) and L.iou(shifted[0], shifted[-1]) < 0.7:
                T.n["in step: frames where the person was moving"] += 1
                for d, box in zip(SHIFTS, shifted):
                    T.shift[d] += L.iou(fb[k], box)
        return
    T.end[(row, "gaps")] += 1
    T.end[(row, "forward", f_end)] += 1
    T.end[(row, "backward", b_end)] += 1
    T.end[(row, "both land")] += f_end == RIGHT and b_end == RIGHT
    if f_end == ELSEWHERE:
        case("the forward run ends away from the red box after the gap", last)
        T.far[place(rec, lines[last], fb[last], c.me, c.person)] += 1
    if b_end == ELSEWHERE:
        case("the backward run ends away from the red box before the gap", 0)
        T.far[place(rec, lines[0], bb[0], c.me, c.person)] += 1
    wrong = clash = beside = False
    body, inside = {}, {}   # track id -> another body by the same-moment test; fed frame -> what was read there (saved)
    for k in range(1, last):
        vt, i = times[k][0], lines[k]
        if not c.u0 < vt < c.u1:
            continue
        inside[k] = {}
        T.mid[(row, "frames")] += 1
        T.mid[(row, "forward follows something")] += fb[k] is not None
        T.mid[(row, "backward follows something")] += bb[k] is not None
        T.mid[(row, "neither follows anything")] += fb[k] is None and bb[k] is None
        T.how[(GAP, how, "frames")] += 1
        kept5 = other5 = False
        for thr in AGREE:
            if both[k] < thr:
                continue
            p = place(rec, i, offered[k], c.me, c.person)
            two = covers_two(rec, i, spread[k])
            kept = p not in SOMEONE_ELSE and not two
            if thr == 0.5:   # the same-moment test: the track under the agreed box, whatever the labels say about it
                tid = under(rec, i, offered[k])
                if tid not in body:
                    body[tid] = another_body(rec, tid, c.red)
                other5 = body[tid]
                for key in ((p,), (p, how)) + ((("kept",), ("kept", how)) if kept else ()):
                    T.same[key + ("frames",)] += 1
                    T.same[key + ("another body",)] += other5
                others = [pid for key, pid in rec.resolved.get(tid, ()) if key != c.me]
                if p == OTHERS_LIST and c.person is not None and others and all(pid == c.person for pid in others):
                    T.same[("same person", "frames")] += 1
                    T.same[("same person", how, "frames")] += 1
                if kept and other5 and not beside:
                    beside = True
                    T.beside.append(told("a kept box sits on a track measured beside this activity's red box", k) + f" ({how})")
                inside[k] = {"place": p, "kept": kept, "body": other5}
            T.mid[(row, thr, "agreed")] += 1
            T.mid[(row, thr, "kept")] += kept
            T.place[(thr, p)] += 1
            T.place[(thr, "holds two board tracks")] += two
            if thr == 0.5:
                kept5 = kept
                T.how[(GAP, how, "agreed")] += 1
                T.how[(GAP, how, "kept")] += kept
                T.how[(GAP, how, "on someone else")] += p in SOMEONE_ELSE
                T.how[(GAP, how, "holding two tracks")] += two
            if p in SOMEONE_ELSE and thr == 0.5 and not wrong:
                wrong = True
                case(f"the two runs agree on {p}", k, first=True)
        # the second witness: the box the base linking rules would draw on this frame line
        rule = c.rules.get(i)
        if rule is None:
            w = W_RUNS if kept5 else W_NOTHING
        elif kept5:
            w = W_SAME if L.iou(offered[k], rule) >= 0.5 else W_CLASH
        elif both[k] >= 0.5:
            w = W_REFUSED
        else:
            w = W_ONE if any(b is not None and L.iou(b, rule) >= 0.5 for b in (fb[k], bb[k])) else W_NEITHER
        T.wit[w] += 1
        T.mid[(row, "kept, both runs hold")] += kept5 and how == BOTH_HOLD
        T.same[(row, "one body")] += kept5 and how == BOTH_HOLD and not other5
        if rule is not None:
            inside[k]["rule"] = [round(v, 1) for v in rule]
        T.mid[(row, "rule box")] += rule is not None
        T.mid[(row, "two witnesses")] += w in DRAWN
        if w == W_CLASH and not clash:
            clash = True
            case("the runs' kept box is not where the base rules put their box", k, first=True)
    if keep is not None:
        def flat(b):
            return None if b is None else [round(v, 1) for v in b]

        keep.append({"day": rec.day, "did": rec.did, "what": c.what, "rec_start": rec.start, "group": row[0], "near": c.near,
                     "how": how, "u0": round(c.u0, 3), "u1": round(c.u1, 3), "ta": round(c.ta, 3), "tb": round(c.tb, 3),
                     "box_a": flat(c.box_a), "box_b": flat(c.box_b), "frame_w": tr.w, "frame_h": tr.h,
                     "red": [[round(vt, 3)] + flat(box) for vt, box in c.around],
                     "frames": [{"t": round(times[k][0], 3), "in": k in inside, "f": flat(fb[k]), "b": flat(bb[k]),
                                 "a": flat(offered[k]) if both[k] >= 0.5 else None, "iou": round(both[k], 3),
                                 **inside.get(k, {})} for k in range(last + 1)]})


# --------------------------------------------------------------------------------------- stages --
def gpu_others(min_mib: int):
    """Other programs holding GPU memory -> (how many hold ``min_mib`` or more, the MiB they hold); None when it cannot
    be told."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    n = mib = 0
    for line in out.splitlines():
        pid, _, used = (x.strip() for x in line.partition(","))
        if pid.isdigit() and int(pid) != os.getpid() and used.isdigit() and int(used) >= min_mib:
            n, mib = n + 1, mib + int(used)
    return n, mib


def checks(title: str, rows: list, out=print) -> bool:
    """Print ``(what, passed or None for a note, detail)`` rows. -> whether none failed."""
    out("")
    out(f"----- {title} -----")
    for what, ok, detail in rows:
        out(f"  {'PASS' if ok else 'note' if ok is None else 'FAIL'}  {what}" + (f" ({detail})" if detail != "" else ""))
    return all(ok is not False for _, ok, _ in rows)


def facts(args, scratch: Path) -> list:
    rows = [("python, OpenCV, numpy", None, f"{sys.version.split()[0]}, {cv2.__version__}, {np.__version__}")]
    try:
        os.environ["YOLO_OFFLINE"] = "true"
        import timm   # the SAM 3 backbone needs it, and offline nothing is installed on the way
        import torch
        import ultralytics
        rows.append(("torch, Ultralytics and timm import", True, f"{torch.__version__}, {ultralytics.__version__}, {timm.__version__}"))
        cuda = torch.cuda.is_available()
        rows.append(("a CUDA GPU is there", cuda, torch.cuda.get_device_name(0) if cuda else ""))
    except Exception as e:
        rows.append(("torch, Ultralytics and timm import", False, e.__class__.__name__))
    w = Path(args.weights)
    rows.append(("the SAM 3 weights file is there", w.is_file(), f"{w.stat().st_size >> 20} MiB" if w.is_file() else ""))
    others = gpu_others(args.busy_mib)
    rows.append(("no other program is using the GPU", bool(others is not None and others[0] == 0),
                 "nvidia-smi could not say" if others is None else f"{others[0]} programs holding {others[1]} MiB"))
    free = shutil.disk_usage(scratch).free / 2 ** 30
    rows.append((f"{args.min_free_gb} GB or more free for recordings", free >= args.min_free_gb, f"{free:.0f} GB free"))
    return rows


def drawn(n: int = 40, w: int = 640, h: int = 360, gone_from=None, other: bool = True, mirror: bool = False):
    """Made-up frames: a red block that walks right 6 pixels a frame and a blue block that stands still, on a mottled
    floor. From frame ``gone_from`` on the red block is not drawn; ``other=False`` leaves the blue block out;
    ``mirror=True`` flips every picture left to right, so the red block walks left.
    -> (frames, the red block's boxes, the blue block's box). A box names the block's corner pixels, both drawn."""
    floor = cv2.GaussianBlur(np.random.default_rng(7).integers(60, 200, (h, w, 3), dtype=np.uint8), (0, 0), 4)
    blue = (430, 150, 490, 300)

    def placed(b):
        return tuple(float(x) for x in ((w - 1 - b[2], b[1], w - 1 - b[0], b[3]) if mirror else b))

    frames, reds = [], []
    for k in range(n):
        f = floor.copy()
        red = (40 + 6 * k, 60, 100 + 6 * k, 210)
        if other:
            cv2.rectangle(f, blue[:2], blue[2:], (200, 60, 30), -1)
        if gone_from is None or k < gone_from:
            cv2.rectangle(f, red[:2], red[2:], (30, 40, 210), -1)
        frames.append(np.ascontiguousarray(f[:, ::-1]) if mirror else f)
        reds.append(placed(red))
    return frames, reds, placed(blue)


def numbered(path: Path, n: int = 75, fps: float = 15.0) -> bool:
    """A made-up recording whose every frame carries its own number as 8 black or white squares. -> whether it was written."""
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*("mp4v" if path.suffix == ".mp4" else "MJPG")), fps, (640, 360))
    if not wr.isOpened():
        return False
    for k in range(n):
        f = np.full((360, 640, 3), 90, np.uint8)
        for bit in range(8):
            if k >> bit & 1:
                f[40:120, 40 + 70 * bit:100 + 70 * bit] = 255
        wr.write(f)
    wr.release()
    return True


def number_of(frame) -> int:
    h, w = frame.shape[:2]
    return sum(1 << bit for bit in range(8)
               if frame[h * 40 // 360:h * 120 // 360, w * (40 + 70 * bit) // 640:w * (100 + 70 * bit) // 640].mean() > 127)


def made_up(follower, scratch: Path, imgsz: int) -> list:
    """What the video reader and the follower do on this box, on drawn pictures with a known answer."""
    rows = []
    path = next((p for p in (scratch / "made_up.mp4", scratch / "made_up.avi") if numbered(p)), None)
    if path is None:
        rows.append(("a made-up recording could be written", False, ""))
    else:
        try:
            cap = cv2.VideoCapture(str(path))
            want = [1.0, 1.2, 1.4, 2.0, 3.0, 4.6]
            frames, worst, again = read_frames(cap, want, imgsz)
            cap.release()
            got = [None if f is None else number_of(f) for f in frames]
            rows.append(("the video reader gives the frame of each wanted moment", got == [round(t * 15) for t in want],
                         f"{path.suffix[1:]}, frames {got}, furthest {worst:.3f} s, read again from the start: {again}"))
        finally:
            for p in (scratch / "made_up.mp4", scratch / "made_up.avi"):
                p.unlink(missing_ok=True)

    frames, reds, blue = drawn()

    def fit(masks, boxes):
        return [0.0 if m is None else L.iou(seen_box(m), b) for m, b in zip(masks, boxes)]

    def inside(m, b):   # how many of the mask's pixels lie in a drawn block
        return int(m[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1].sum())

    def told(v, masks, boxes, given, others=()):
        """One run in words: where its overlap with the block is lowest, what the shape is there, and its stray pixels."""
        k = min(range(len(v)), key=v.__getitem__)
        said = (f"lowest overlap {v[k]:.2f} at frame {k} of 0-{len(v) - 1}; on frame {given}, where the box was given, "
                f"{v[given]:.2f}; frames under 0.5: {spans([i for i, x in enumerate(v) if x < 0.5]) or 'none'}; "
                f"nothing followed on {sum(m is None for m in masks)}")
        m = masks[k]
        if m is not None:
            n = int(m.sum())
            said += (f"; at frame {k} the box is {tuple(int(x) for x in seen_box(m))}, the shape has {n} pixels, "
                     f"{100 * inside(m, boxes[k]) // n}% of them in the block"
                     + "".join(f", {100 * inside(m, o) // n}% in the other block" for o in others))
        stray = [0 if m is None else int(m.sum()) - int(main_piece(m).sum()) for m in masks]
        j = max(range(len(stray)), key=stray.__getitem__)
        if not stray[j]:
            return said + ("; no pixel outside the largest piece" if any(m is not None for m in masks) else "")
        return said + (f"; pixels outside the largest piece: on {sum(x > 0 for x in stray)} of {len(stray)} frames, at most "
                       f"{stray[j]} at frame {j}, where a box around every pixel would overlap "
                       f"{L.iou(box_of(masks[j]), boxes[j]):.2f}")

    def back(clip, boxes):   # the library only follows forward: a backward run is the clip fed reversed
        return follower.follow(clip[::-1], boxes[-1])[::-1]

    last = len(frames) - 1
    first = back(frames, reds)   # before any other clip, so a failure here is not about the clip that came before
    v = fit(first, reds)
    rows.append(("fed the frames reversed as the very first clip, it follows the block back to the first frame",
                 min(v) >= 0.5, told(v, first, reds, last, [blue])))
    red_run = follower.follow(frames, reds[0])
    v = fit(red_run, reds)
    rows.append(("the box given on the first frame is the shape followed there", v[0] >= 0.6, f"overlap {v[0]:.2f}"))
    rows.append(("it follows the walking block to the last frame", min(v) >= 0.5, told(v, red_run, reds, 0, [blue])))
    again = back(frames, reds)
    v = fit(again, reds)
    rows.append(("fed the frames reversed after a forward clip, it follows the block back to the first frame",
                 min(v) >= 0.5, told(v, again, reds, last, [blue])))
    # notes: the same clip with one thing changed at a time, to say what a failure above depends on
    alone, reds_a, _ = drawn(other=False)
    run = back(alone, reds_a)
    rows.append(("the reversed clip without the blue block", None, told(fit(run, reds_a), run, reds_a, last)))
    mirrored, reds_m, blue_m = drawn(mirror=True)
    run = follower.follow(mirrored, reds_m[0])
    rows.append(("the picture mirrored and fed forward (the red block walks left, towards the blue one)", None,
                 told(fit(run, reds_m), run, reds_m, 0, [blue_m])))
    run = back(mirrored, reds_m)
    rows.append(("the picture mirrored and fed reversed (the red block starts beside the blue one and walks right)", None,
                 told(fit(run, reds_m), run, reds_m, last, [blue_m])))
    still = follower.follow(frames, blue)
    v = fit(still, [blue] * len(frames))
    rows.append(("a later clip on the same loaded model follows its own box, the blue block (the state was emptied)",
                 min(v) >= 0.5, f"lowest overlap {min(v):.2f}"))
    try:   # a note only: what the library does when the state is NOT emptied (read in its source: the new box is ignored)
        follower.follow(frames, reds[0])
        kept = follower.follow(frames, blue, reset=False)
        v, old = fit(kept, [blue] * len(frames)), fit(kept, reds)
        said = (f"overlap with the new box {min(v):.2f} to {max(v):.2f}, with the block of the clip before "
                f"{min(old):.2f} to {max(old):.2f}")
    except Exception as e:
        said = f"it raised {e.__class__.__name__}"
    rows.append(("without emptying the state, a second clip", None, said))
    gone, reds2, _ = drawn(gone_from=20)
    left = follower.follow(gone, reds2[0])
    rows.append(("once the block is gone, nothing is followed", None,
                 f"{sum(m is None for m in left[20:])} of {len(left) - 20} frames after it left; "
                 f"{sum(m is None for m in left[:20])} of 20 before"))
    extra = sorted(p.name for p in scratch.iterdir() if p.name not in OURS)
    rows.append(("the library left no file of its own in the scratch directory", not extra, f"{len(extra)} found"))
    return rows


# ---------------------------------------------------------------------------------------- trial --
def download(open_video, url: str, path: Path, max_bytes: int):
    """A recording into the scratch directory. -> its size, or None when it is over ``max_bytes`` (nothing is kept then)."""
    resp = open_video(url, None)
    try:
        if getattr(resp, "status", 200) != 200:
            raise OSError("the recording was not served")
        size = resp.headers.get("Content-Length") if getattr(resp, "headers", None) is not None else None
        if size is not None and str(size).isdigit() and int(size) > max_bytes:
            return None
        n = 0
        with open(path, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    if size is not None and str(size).isdigit() and int(size) != n:
                        raise OSError("the recording arrived short")   # a dropped connection reads as an end
                    return n
                n += len(chunk)
                if n > max_bytes:
                    return None
                f.write(chunk)
    finally:
        close = getattr(resp, "close", None)
        if close:
            close()


def run_recording(rec: Rec, group: list, path: Path, follower, T: Tally, imgsz: int, deadline: float, keep=None) -> None:
    cap = cv2.VideoCapture(str(path))
    try:
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not cap.isOpened() or w <= 0 or h <= 0:
            T.n["recordings that could not be opened"] += 1
            return
        if rec.tr.w is None or rec.tr.h is None:
            T.n["recordings whose track-box file gives no picture size"] += 1
            return
        if abs((w / h) / (rec.tr.w / rec.tr.h) - 1) > 0.02:
            T.n["recordings whose picture is not the shape the track-box file says"] += 1
            return
        T.video[(round(w), round(h), round(cap.get(cv2.CAP_PROP_FPS), 2), f"{rec.tr.w:.0f}x{rec.tr.h:.0f}")] += 1
        for c in group:
            if time.monotonic() > deadline:
                return
            times = fed_times(rec.by_vt, c.ta, c.ia, c.tb, c.ib)
            t0 = time.monotonic()
            frames, worst, again = read_frames(cap, [t for t, _ in times], imgsz)
            T.cost["decode s"] += time.monotonic() - t0
            T.n["seeks that landed too late (the recording was read again from its start)"] += again
            if any(f is None for f in frames):
                T.n["stretches dropped: the recording ends before the stretch does"] += 1
                continue
            if worst > MAX_OFF_S:
                T.n[f"stretches dropped: a wanted moment has no frame within {MAX_OFF_S} s"] += 1
                continue
            T.worst = max(T.worst, worst)
            kx, ky = frames[0].shape[1] / rec.tr.w, frames[0].shape[0] / rec.tr.h

            def to_track(b):
                return None if b is None else (b[0] / kx, b[1] / ky, b[2] / kx, b[3] / ky)

            fwd = follower.follow(frames, (c.box_a[0] * kx, c.box_a[1] * ky, c.box_a[2] * kx, c.box_a[3] * ky))
            bwd = follower.follow(frames[::-1], (c.box_b[0] * kx, c.box_b[1] * ky, c.box_b[2] * kx, c.box_b[3] * ky))[::-1]
            T.cost["frames fed"] += 2 * len(frames)
            T.n[f"{c.kind}es followed" if c.kind == HIDDEN else f"{c.kind}s followed"] += 1
            T.n[f"stretches followed on board {rec.did}"] += 1
            score(c, times, fwd, bwd, to_track, T, keep)
    finally:
        cap.release()


def trial(act, client, fetch, open_video, follower, scratch: Path, T: Tally, *, facility, days, minutes: float,
          per_group: int, per_recording: int, max_gap: float, imgsz: int, max_bytes: int, seed, max_recordings: int = 10 ** 6,
          max_total_bytes: float = float("inf"), busy=lambda: False, log=print, min_gap: float = 1.0,
          hidden_per_group=None, hide_lengths=HIDE_LENGTHS, keep=None) -> None:
    rng = random.Random(f"follow:{seed}")
    cands, recs = [], {}
    for day in days:
        for part in load_day(act, client, fetch, facility, day, T.n):
            recs[id(part[1])] = part[1]
            cands += gap_cands(part, max_gap, T, min_gap)
    for rec in recs.values():
        cands += hidden_cands(rec, rng, hide_lengths)
    T.n["real gaps that could be tried"] = sum(c.kind == GAP for c in cands)
    T.n["hidden stretches that could be tried"] = sum(c.kind == HIDDEN for c in cands)
    for c in cands:
        T.n[f"stretches that could be tried on board {c.rec.did}"] += 1
    chosen = choose(cands, per_group, per_recording, rng, hidden_per_group)[:max_recordings]
    T.n["stretches chosen"] = sum(len(g) for g in chosen)
    T.n["recordings they are in"] = len(chosen)
    log(f"follow_trial: {T.n['stretches chosen']} stretches chosen in {len(chosen)} recordings")
    deadline = time.monotonic() + minutes * 60
    path = Path(scratch) / "rec.mp4"
    try:
        for group in chosen:
            if time.monotonic() > deadline:
                T.n["STOPPED EARLY: the time allowed ran out"] = 1
                break
            if busy():
                T.n["STOPPED EARLY: another program began using the GPU"] = 1
                break
            if T.cost["download bytes"] >= max_total_bytes:
                T.n["STOPPED EARLY: the limit on all downloads was reached"] = 1
                break
            t0 = time.monotonic()
            try:
                size = download(open_video, group[0].rec.url, path, max_bytes)
            except Exception as e:  # counted, never echoed: the message may hold a link
                T.n[f"recordings not downloaded ({e.__class__.__name__})"] += 1
                continue
            finally:
                T.cost["download s"] += time.monotonic() - t0
            if size is None:
                T.n["recordings over the size limit"] += 1
                path.unlink(missing_ok=True)
                continue
            T.cost["download bytes"] += size
            T.cost["largest recording bytes"] = max(T.cost["largest recording bytes"], size)
            T.cost["recordings downloaded"] += 1
            run_recording(group[0].rec, group, path, follower, T, imgsz, deadline, keep)
            path.unlink(missing_ok=True)
    finally:   # whatever stopped the run, no recording stays and the work done so far is counted
        path.unlink(missing_ok=True)
        T.cost["follow s"] = getattr(follower, "seconds", 0.0)


# --------------------------------------------------------------------------------------- report --
def report(title: str, T: Tally, out=print) -> None:
    def table(head, rows):
        rows = rows or [["(none)"] + ["-"] * (len(head) - 1)]
        widths = [max(len(str(r[c])) for r in [head] + rows) for c in range(len(head))]
        for r in [head] + rows:
            out("  " + "  ".join(str(x).ljust(widths[c]) if c == 0 else str(x).rjust(widths[c]) for c, x in enumerate(r)))

    def pct(a, b):
        return f"{100 * a / b:.1f}%" if b else "-"

    out("")
    out(f"===== {title} =====")
    table(["", "n"], [[k, v] for k, v in sorted(T.n.items())])
    out("")
    out("P. Every stretch of an activity with no red box (all activities of these days; no video is read for this table)")
    kinds = [BETWEEN, BEFORE, AFTER, NONE]
    groups = [UNDER] + [g[2] for g in GAP_BINS] + [OVER]
    secs = {(k, g): sum(v for key, v in T.pop.items() if key[:2] == (k, g) and key[-1] == "s") for k in kinds for g in groups}
    count = {(k, g): sum(v for key, v in T.pop.items() if key[:2] == (k, g) and key[-1] != "s") for k in kinds for g in groups}
    total = sum(secs.values())
    table(["where it sits"] + [f"{g}: stretches / s" for g in groups] + ["all s", "share"],
          [[k] + [f"{count[(k, g)]} / {secs[(k, g)]:.0f}" for g in groups]
           + [f"{sum(secs[(k, g)] for g in groups):.0f}", pct(sum(secs[(k, g)] for g in groups), total)] for k in kinds])

    out("")
    out("H. Hidden stretches: frames where the hidden box is known. Forward and backward alone, then where the two agree")
    rows_h = sorted({k[0] for k in T.hid}, key=lambda r: (float(r[0].split()[0]), r[1]))
    table(["hidden for", "near", "stretches", "frames"] + [f"forward {v}" for v in VERDICTS] + [f"backward {v}" for v in VERDICTS],
          [[r[0], r[1], T.hid[(r, "stretches")], T.hid[(r, "frames")]] + [T.hid[(r, "forward", v)] for v in VERDICTS]
           + [T.hid[(r, "backward", v)] for v in VERDICTS] for r in rows_h])
    out("  where the two runs agree (their shapes overlap at least this much):")
    table(["overlap", "near", "frames", "agreed", "share"] + [f"agreed, {v}" for v in VERDICTS[:3]],
          [[thr, near, n, n - T_apart, pct(n - T_apart, n)] + [sum(T.hid[(r, thr, v)] for r in rows_h if r[1] == near)
                                                                 for v in VERDICTS[:3]]
           for thr in AGREE for near in ("nobody near", "someone near")
           for n in [sum(T.hid[(r, "frames")] for r in rows_h if r[1] == near)]
           for T_apart in [sum(T.hid[(r, thr, APART)] for r in rows_h if r[1] == near)]])
    moving = T.n["in step: frames where the person was moving"]
    out("  in step: the forward box against the hidden track's box a little earlier or later, mean overlap over the "
        f"{moving} frames where the person was moving")
    means = {d: T.shift[d] / moving if moving else 0.0 for d in SHIFTS}
    table([f"{d:+.1f} s" for d in SHIFTS], [[f"{means[d]:.3f}" for d in SHIFTS]] if moving else [])
    out("  " + ("too few moving frames to tell whether the video and the track file are in step (30 needed)" if moving < 30
               else "PASS  the same-time column fits best: the video and the track file are in step"
               if means[0.0] >= max(means.values()) - 0.01
               else "FAIL  another time fits better than the same time: the video and the track file are NOT in step"))

    out("")
    out("G. Real gaps between two red boxes. The far end: does a run land on the red box at the other side")
    rows_g = sorted({k[0] for k in list(T.end) + list(T.mid)}, key=lambda r: (groups.index(r[0]), r[1]))
    table(["no red box for", "near", "gaps"] + [f"forward {v}" for v in VERDICTS] + [f"backward {v}" for v in VERDICTS]
          + ["both land"],
          [[r[0], r[1], T.end[(r, "gaps")]] + [T.end[(r, "forward", v)] for v in VERDICTS]
           + [T.end[(r, "backward", v)] for v in VERDICTS] + [T.end[(r, "both land")]] for r in rows_g])
    out("  inside the gap: frames fed, and where the two runs agree. Kept = agreed, not on someone else by the labels, and")
    out("  not holding two board tracks")
    table(["no red box for", "near", "frames", "forward follows something", "backward follows something",
           "neither follows anything"] + [f"{what} at {thr}" for thr in AGREE for what in ("agreed", "kept")],
          [[r[0], r[1], T.mid[(r, "frames")], T.mid[(r, "forward follows something")], T.mid[(r, "backward follows something")],
            T.mid[(r, "neither follows anything")]]
           + [T.mid[(r, thr, what)] for thr in AGREE for what in ("agreed", "kept")] for r in rows_g])
    out("  what the labels say about the place the two runs agree on (frames):")
    table(["the agreed box sits on"] + [f"overlap {thr}" for thr in AGREE],
          [[p] + [T.place[(thr, p)] for thr in AGREE] for p in PLACES + ["holds two board tracks"]])

    out("")
    out("B. By how the two runs ended, at overlap 0.5. A run holds when its shape on its starting frame is on the box it was")
    out("   given and its last frame is on the box at the other side of the stretch")
    table(["hidden stretches", "stretches", "frames", "agreed"] + [f"agreed, {v}" for v in VERDICTS[:3]],
          [[h, T.how[(HIDDEN, h, "stretches")], sum(T.how[(HIDDEN, h, v)] for v in VERDICTS[:3] + [APART]),
            sum(T.how[(HIDDEN, h, v)] for v in VERDICTS[:3])] + [T.how[(HIDDEN, h, v)] for v in VERDICTS[:3]]
           for h in HOLDS.values()])
    table(["real gaps", "gaps", "frames", "agreed", "kept", "on someone else", "holding two tracks"],
          [[h] + [T.how[(GAP, h, x)] for x in ("stretches", "frames", "agreed", "kept", "on someone else", "holding two tracks")]
           for h in HOLDS.values()])
    out("  where a run that ends away from the red box ends, by the labels (runs):")
    table(["its last box sits on", "runs"], [[p, T.far[p]] for p in PLACES])

    out("")
    out("W. Two witnesses inside the gaps, frame by frame: the box the base linking rules would draw, and the runs' kept box")
    out("   (agreed at 0.5, not on someone else by the labels, not holding two tracks). 'Two witnesses' draws on lines 1, 2, 6")
    table(["on a frame inside a gap there is", "frames", "share"],
          [[w, T.wit[w], pct(T.wit[w], sum(T.wit.values()))] for w in WITNESSES])

    out("")
    out("R. The two numbers the plan reads: boxes that are wrong where the runs agree, and how much of the missing time comes")
    out("   back. A length group's share is applied to all its seconds on these days; groups not tried count as nothing back")
    between = sum(secs[(BETWEEN, g)] for g in groups)
    rows = []
    for thr in AGREE:
        back, untried = 0.0, 0
        for g in groups:
            for near, name in ((False, "nobody near"), (True, "someone near")):
                frames = T.mid[((g, name), "frames")]
                if frames:
                    back += T.pop[(BETWEEN, g, near, "s")] * T.mid[((g, name), thr, "kept")] / frames
                else:
                    untried += T.pop[(BETWEEN, g, near)]
        agreed_h = sum(T.hid[(r, thr, v)] for r in rows_h for v in VERDICTS[:3])
        agreed_g = sum(T.mid[(r, thr, "agreed")] for r in rows_g)
        rows.append([thr, agreed_h, sum(T.hid[(r, thr, ELSEWHERE)] for r in rows_h), agreed_g,
                     sum(T.place[(thr, p)] for p in SOMEONE_ELSE), T.place[(thr, "holds two board tracks")],
                     f"{back:.0f}", pct(back, between), pct(back, total), untried])
    table(["overlap", "hidden: agreed frames", "of them somewhere else", "gaps: agreed frames", "of them on someone else",
           "holding two tracks", "s back", "of the s between two red boxes", "of all s with no red box",
           "gaps in groups never tried"], rows)

    out("")
    out("L. By gap length, at overlap 0.5: the seconds that would come back under each way of drawing. A group's share of")
    out("   frames is applied to all its seconds on these days, as in R; '-' = no gap of the group was followed")
    ways = [("the runs' kept box", (0.5, "kept")), ("the same, only where both runs hold", ("kept, both runs hold",)),
            ("the base rules alone", ("rule box",)), ("two witnesses, as in W", ("two witnesses",))]

    def by_length(counted: list) -> tuple:
        """For each way of counting a group's frames: the seconds back by length group. -> (group, gaps followed, cells)
        for every group, and the totals."""
        per, sums = [], [0.0] * len(counted)
        for g in groups:
            halves = [(near, (g, name)) for near, name in ((False, "nobody near"), (True, "someone near"))]
            followed = sum(T.end[(r, "gaps")] for _, r in halves)
            cells = []
            for n, frames_of in enumerate(counted):
                back = sum(T.pop[(BETWEEN, g, near, "s")] * frames_of(r) / T.mid[(r, "frames")]
                           for near, r in halves if T.mid[(r, "frames")])
                sums[n] += back
                cells.append(f"{back:.0f}" if followed else "-")
            per.append((g, followed, cells))
        return per, [f"{x:.0f} ({pct(x, between)})" for x in sums]

    per, totals = by_length([lambda r, key=key: T.mid[(r,) + key] for _, key in ways])
    rows = [[g, f"{count[(BETWEEN, g)]} / {secs[(BETWEEN, g)]:.0f}", followed] + cells for g, followed, cells in per]
    rows.append(["all lengths", f"{sum(count[(BETWEEN, g)] for g in groups)} / {between:.0f}",
                 sum(T.end[(r, 'gaps')] for r in rows_g)] + totals)
    table(["no red box for", "gaps / s on these days", "gaps followed"] + [name for name, _ in ways], rows)

    out("")
    out("S. The same-moment test, at overlap 0.5. A board track that is measured in a frame line where one of this activity's")
    out("   red tracks is measured too, somewhere else, is another body: it can show an agreed box to be wrong, never to be")
    out("   right. Frames inside the gaps where the two runs agree, by what the labels say about the track under the box")

    def tested(key, speaks=True):
        return [T.same[key + ("frames",)], T.same[key + ("another body",)] if speaks else "-",
                T.same[key + (BOTH_HOLD, "frames")], T.same[key + (BOTH_HOLD, "another body")] if speaks else "-"]

    table(["the agreed box sits on", "frames", "on another body", "both runs hold: frames", "both runs hold: on another body"],
          [[p] + tested((p,)) for p in PLACES if p not in (NO_TRACK, NO_LINE)] + [[NO_TRACK] + tested((NO_TRACK,), False)]
          + [["kept (a box would be drawn)"] + tested(("kept",))])
    out(f"  of the frames on {OTHERS_LIST}, every such activity is now taken for this same person: "
        f"{T.same[('same person', 'frames')]} (both runs hold: {T.same[('same person', BOTH_HOLD, 'frames')]})")
    out("  seconds back by gap length when a box is drawn only where both runs hold, and when the frames whose track is")
    out("  another body are left out too:")
    per, totals = by_length([lambda r: T.mid[(r, "kept, both runs hold")], lambda r: T.same[(r, "one body")]])
    table(["no red box for", "only where both runs hold (as in L)", "and the track under the box is not another body"],
          [[g] + cells for g, _, cells in per] + [["all lengths"] + totals])
    out(f"  gaps where a kept box sits on another body by this test ({len(T.beside)}; the first 20)")
    for line in T.beside[:20]:
        out("  " + line)

    out("")
    out("C. Cost")
    fed, s = T.cost["frames fed"], T.cost["follow s"]
    table(["", "value"], [
        ["frames fed to the follower (both runs)", fed],
        ["seconds the follower worked", f"{s:.0f}"],
        ["seconds per frame fed", f"{s / fed:.3f}" if fed else "-"],
        ["seconds of work for one second of footage, both runs, 5 frames a second", f"{10 * s / fed:.2f}" if fed else "-"],
        ["most GPU memory in use / held by the program, MiB", f"{T.cost['peak MiB in use']} / {T.cost['peak MiB held']}"],
        ["seconds to load the model", f"{T.cost['load s']:.0f}"],
        ["recordings downloaded", T.cost["recordings downloaded"]],
        ["their size, MB / the largest, MB", f"{T.cost['download bytes'] / 1e6:.0f} / {T.cost['largest recording bytes'] / 1e6:.0f}"],
        ["seconds downloading / reading frames", f"{T.cost['download s']:.0f} / {T.cost['decode s']:.0f}"],
        ["furthest a fed frame was from its wanted moment, s", f"{T.worst:.3f}"]])
    table(["recordings by picture", "n"], [[f"{w}x{h} at {fps} frames a second, track-box file {tw}", v]
                                           for (w, h, fps, tw), v in sorted(T.video.items())])
    out("")
    out(f"X. Cases to look at by hand ({len(T.cases)}; the first 40)")
    for line in T.cases[:40]:
        out("  " + line)


# ------------------------------------------------------------------------------------------ cli --
def clear_scratch(scratch: Path) -> list:
    """Remove the files the trial writes. -> the names of anything else found there (left alone)."""
    for name in OURS:
        (scratch / name).unlink(missing_ok=True)
    return sorted(p.name for p in scratch.iterdir())


def part_of(path: Path) -> Path:
    return path.with_name(path.name + ".part")


def write_boxes(path: Path, data: dict) -> int:
    """Write the saved numbers as a NEW file that only this user can read, whole or not at all: never over a file that is
    there, nor over a half-written one a killed run left. -> its size in bytes."""
    part = part_of(path)
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)   # fails when a .part is there: it is not ours
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.fchmod(fh.fileno(), 0o600)   # whatever the caller's mask
            json.dump(data, fh, separators=(",", ":"))
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(part, path)   # unlike a rename, this fails when the name was taken meanwhile
        except FileExistsError:
            raise
        except OSError:           # a disk that allows no hard links
            if path.exists():
                raise FileExistsError(str(path)) from None
            os.rename(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path.stat().st_size


def main(argv=None, make_follower=None) -> int:
    """``make_follower`` (tests only): a follower to use in place of SAM 3; the box's facts are then not checked."""
    ap = argparse.ArgumentParser(description="Trial: can SAM 3 follow one person across the stretches with no red box.")
    ap.add_argument("--backend", default=os.environ.get("VBB_RUN_BACKEND", "https://vbb.yuexingren.cn"))
    ap.add_argument("--token-file", required=True, help="the worker token file of this facility (mode 600)")
    ap.add_argument("--facility", type=int, default=5)
    ap.add_argument("--days", required=True, help="DAY,DAY: days already looked at")
    ap.add_argument("--final-reading", action="store_true", help=f"allow days from {HELD_OUT_FROM} on (read them once)")
    ap.add_argument("--stage", choices=("facts", "made-up", "trial"), default="trial", help="stop after this stage")
    ap.add_argument("--weights", default="/home/dosomi/dev/ReID/models/sam3/sam3.pt")
    ap.add_argument("--imgsz", type=int, default=1008, help="the follower's picture size (1008 is the model's own)")
    ap.add_argument("--fp32", action="store_true", help="full precision (the default is half, as in the library's example)")
    ap.add_argument("--scratch", default="/tmp/follow_trial")
    ap.add_argument("--minutes", type=float, default=60, help="no new stretch is begun after this long")
    ap.add_argument("--per-group", type=int, default=12, help="stretches tried of each kind, length and near/not near")
    ap.add_argument("--per-recording", type=int, default=8)
    ap.add_argument("--max-recordings", type=int, default=25, help="at most this many recordings are downloaded")
    ap.add_argument("--max-gap", type=float, default=60.0)
    ap.add_argument("--min-gap", type=float, default=1.0, help="real gaps shorter than this are counted and not tried")
    ap.add_argument("--hidden-per-group", type=int, default=None,
                    help="hidden stretches tried of each length and near/not near (default: --per-group)")
    ap.add_argument("--hide-lengths", type=lambda v: tuple(float(x) for x in v.split(",")), default=HIDE_LENGTHS,
                    help="the lengths of the hidden stretches, in seconds: S,S")
    ap.add_argument("--max-file-gb", type=float, default=4.0)
    ap.add_argument("--max-total-gb", type=float, default=30.0, help="no recording is begun once this much was downloaded")
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    ap.add_argument("--busy-mib", type=int, default=500, help="another program holding this much GPU memory is 'using' it")
    ap.add_argument("--seed", default="1")
    ap.add_argument("--save-boxes", default=None, metavar="FILE",
                    help="also write the followed boxes of every real gap to FILE, as numbers (for the hand check). FILE must "
                         "not exist, its folder must, and it must lie outside the scratch directory")
    ap.add_argument("--code", default="/home/dosomi/dev/vbb_reid_server/src", help="where vbb_reid_server lives, if not installed")
    args = ap.parse_args(argv)
    days = [d for d in args.days.split(",") if d]
    if not days:
        ap.error("--days wants DAY,DAY")
    if not args.final_reading and any(d >= HELD_OUT_FROM for d in days):
        ap.error(f"days from {HELD_OUT_FROM} on are kept unread for the final reading")
    boxes = None
    if args.save_boxes:   # refused here, before anything is made or downloaded
        boxes = Path(args.save_boxes).resolve()   # before the working directory changes
        if args.stage != "trial":
            ap.error("--save-boxes goes with the trial stage")
        if Path(args.scratch).resolve() in boxes.parents:
            ap.error("--save-boxes lies inside the scratch directory, which is removed at the end")
        if not boxes.parent.is_dir():
            ap.error("the folder for --save-boxes is not there")
        if boxes.exists() or part_of(boxes).exists():
            ap.error(f"{boxes.name} or {part_of(boxes).name} is already there: --save-boxes never writes over a file")
    keep = [] if boxes is not None else None
    try:   # read now: the run moves to its scratch directory, and the file may be named from where it was started
        script_md5 = hashlib.md5(Path(__file__).read_bytes()).hexdigest()
    except OSError:
        script_md5 = None
    for k in ("no_proxy", "NO_PROXY"):  # before the backend client is imported: it reads the proxy settings once
        os.environ[k] = E._BYPASS + ("," + os.environ[k] if os.environ.get(k) else "")
    try:
        from vbb_reid_server import act
        from vbb_reid_server.api import BackendClient
    except ImportError:
        sys.path.insert(0, args.code)
        from vbb_reid_server import act
        from vbb_reid_server.api import BackendClient
    try:
        token = Path(args.token_file).read_text(encoding="utf-8").strip()
    except OSError as e:
        raise SystemExit(f"cannot read the token file: {e.strerror}") from None
    try:
        client = BackendClient(args.backend, token)
    except ValueError as e:  # the message never contains the token
        raise SystemExit(str(e)) from None

    scratch = Path(args.scratch).resolve()
    args.weights = str(Path(args.weights).resolve())   # before the working directory changes
    scratch.mkdir(parents=True, exist_ok=True)
    strangers = clear_scratch(scratch)
    if strangers:
        print(f"follow_trial: the scratch directory holds {len(strangers)} files the trial did not write; nothing was run")
        return 5
    came_from = os.getcwd()
    os.chdir(scratch)   # anything the library writes by itself lands here, where it is looked for

    def on_term(*_):
        raise Stop()

    for sig in (signal.SIGTERM, signal.SIGHUP):   # `timeout`, and a terminal that closed
        signal.signal(sig, on_term)

    def busy():
        others = gpu_others(args.busy_mib)
        return make_follower is None and (others is None or others[0] > 0)

    def stages() -> int:
        nonlocal T, follower
        if make_follower is None and not checks("facts about this box", facts(args, scratch)):
            print("follow_trial: stopped at the facts; nothing was downloaded")
            return 3
        if args.stage == "facts":
            return 0
        t0 = time.monotonic()
        follower = make_follower(scratch) if make_follower else Sam3Follower(args.weights, args.imgsz, not args.fp32, scratch)
        load_s = time.monotonic() - t0
        if not checks("made-up clips", made_up(follower, scratch, args.imgsz)):
            print("follow_trial: stopped at the made-up clips; no recording was downloaded")
            return 3
        if args.stage == "made-up":
            return 0
        follower.seconds, follower.frames = 0.0, 0   # the made-up clips are not part of the cost
        T = Tally()
        T.cost["load s"] = load_s
        trial(act, client, act.default_fetch, act.default_open_video, follower, scratch, T, facility=args.facility,
              days=days, minutes=args.minutes, per_group=args.per_group, per_recording=args.per_recording,
              max_gap=args.max_gap, imgsz=args.imgsz, max_bytes=int(args.max_file_gb * 2 ** 30), seed=args.seed,
              max_recordings=args.max_recordings, max_total_bytes=args.max_total_gb * 2 ** 30, busy=busy,
              min_gap=args.min_gap, hidden_per_group=args.hidden_per_group, hide_lengths=args.hide_lengths, keep=keep)
        return 0

    T, follower, t_all, code = None, None, time.monotonic(), 1
    try:
        code = stages()
    except Stop:
        print("follow_trial: stopped by a signal; what was measured until then follows")
        code = 124
    except Exception as e:  # never echo the token
        print("follow_trial failed: " + client.redact(f"{e.__class__.__name__}: {e}"))
        code = 1
    finally:
        strangers = clear_scratch(scratch)   # first: a second signal while the tables print cannot leave a recording behind
        if not strangers:
            os.chdir(came_from)
            scratch.rmdir()
        if T is not None:
            if hasattr(follower, "peak_mib"):
                T.cost["peak MiB in use"], T.cost["peak MiB held"] = follower.peak_mib()
            report(f"SAM 3 FOLLOWING TRIAL: {', '.join(days)}", T)
            print(f"\n  ({time.monotonic() - t_all:.0f} s in all)")
        if strangers:
            print(f"follow_trial: {len(strangers)} files the trial did not write are in the scratch directory: LOOK AT THEM")
            code = code or 6
        if boxes is not None and T is not None:   # also after a signal: what was followed until then
            flags = ("min_gap", "max_gap", "per_group", "per_recording", "hidden_per_group", "hide_lengths", "max_recordings",
                     "minutes", "imgsz", "fp32")
            try:
                size = write_boxes(boxes, {
                    "format": BOXES_FORMAT, "script_md5": script_md5,
                    "facility": args.facility, "days": days, "seed": str(args.seed), "exit_code": code,
                    "flags": {k: getattr(args, k) for k in flags}, "stretches": keep})
                print(f"follow_trial: the numbers of {len(keep)} real gaps were written to {boxes.name} ({size} bytes)")
            except Exception as e:  # the tables above are printed whatever happens here; never echoed: it may hold a path
                print(f"follow_trial: the numbers of the real gaps could NOT be written ({e.__class__.__name__})")
                code = code or 7
    if code == 0:
        print(f"\nfollow_trial: done ({args.stage})")
    return code


if __name__ == "__main__":
    sys.exit(main())
