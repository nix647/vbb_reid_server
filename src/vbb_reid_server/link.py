"""Re-joining a person's broken tracks, offline (owner 2026-11-29: the activity check page loses its red box).

The board's tracker drops a track once the person has gone unseen for 1.5 s and never re-joins it: it would sooner break one
person into several tracks than mix two people. An activity lists only the tracks that were on screen at the moments a camera
window was analysed AND the board recognised the person there. So for long stretches the person is on screen under a track
nobody listed. Measured on the 59 clips of 2026-11-24 and 11-27: the box is missing for a third of the activity's seconds.

``link`` starts from the listed tracks and adds unlisted ones of the same recording. A box on the wrong person is worse than
no box, so a track is added only when a rule says it is the same person and no refusal fires:

- rule A: the board itself named the track as the activity's person (its identity lines).
- rule B: a member track is last measured, and a new track's first box sits in the same place a moment later (or, backwards:
  a track is last measured where a member track's first box appears a moment later).
- rule C: rule B after a longer absence, allowed only while nobody else came near that place for the whole absence.

Refusals (any one blocks the track):

1. two places at once: it is measured in the same frame as a member track, somewhere else.
2. another person's activity lists it.
3. the board named it as a different registered person.
4. someone else is near at the hand-over: another track overlaps the old box or the new one around that moment.
5. the old track ended at the left or right edge of the picture (the person walked out), or the new one began there.
6. a listed track that is not on screen at the time the activity says it was seen is not used at all (track ids start again
   when the board program restarts). When that time lies in another recording of the same activity, the track must be on
   screen at this file's nearest end instead: a track that carried on across the two recordings is.
7. more than one track passes for the same hand-over.

Nothing here reads a picture: the input is the board's track-box file (``footage_tracks``) and the activity's own list.
``Params`` holds every threshold; the values come from ``link_eval`` (known true and known false hand-overs in our own
footage), not from a guess. The switches named ``refuse_*`` exist only so that ``link_eval`` can measure what each refusal
prevents.
"""

from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from dataclasses import dataclass, field

LISTED, RULE_A, RULE_B, RULE_C = "listed", "A", "B", "C"
AFTER, BEFORE = "after", "before"


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


@dataclass(frozen=True)
class Params:
    """Every threshold of ``link``. NOT YET FITTED: these are the starting point ``link_eval`` sweeps around."""

    gap_s: float = 3.0       # rule B: the new track's first frame is at most this long after the old one's last measured frame
    early_s: float = 0.4     # ... or this long before it (the old track is still coasting while the new one is confirmed)
    fill_s: float = 0.0      # rule C: the same, after an absence of up to this long (0 = rule C off)
    min_iou: float = 0.5     # rules B and C: overlap of the old track's last measured box and the new track's first box
    near_iou: float = 0.05   # refusal 4: another track overlaps either box by more than this ...
    near_s: float = 1.0      # ... from this long before the old box to this long after the new one
    apart_iou: float = 0.3   # refusal 1: both measured in one frame, overlapping less than this
    seen_s: float = 1.0      # refusal 6: a listed track must be on screen within this long of its seen time
    edge: float = 0.01       # refusal 5: a box within this share of the frame width from the left or right edge
    max_depth: int = 3       # how many joins away from a listed track a track may be
    rule_a: bool = True
    refuse_taken: bool = True
    refuse_named: bool = True
    refuse_near: bool = True
    refuse_edge: bool = True


@dataclass(frozen=True)
class Obs:
    ts: float
    box: tuple
    measured: bool   # False = the tracker predicted this box (``missed`` > 0): the person was not detected in that round
    i: int           # index of its frame line


class Tracks:
    """One recording's track-box file, by track. ``frames``: the frame lines as ``act._read_tracks`` gives them."""

    def __init__(self, frames: list, frame_w=None, frame_h=None):
        self.w = frame_w if _num(frame_w) and frame_w > 0 else None
        self.h = frame_h if _num(frame_h) and frame_h > 0 else None
        self.frames = sorted((f for f in frames if isinstance(f, dict) and _num(f.get("ts"))
                              and isinstance(f.get("people"), list)), key=lambda f: f["ts"])
        self.ts = [f["ts"] for f in self.frames]
        self.obs: dict[int, list[Obs]] = defaultdict(list)
        self.people: list[dict[int, Obs]] = []   # per frame line: track id -> its box there
        for i, f in enumerate(self.frames):
            here: dict[int, Obs] = {}
            for p in f["people"]:
                if not (isinstance(p, dict) and type(p.get("track_id")) is int and isinstance(p.get("box"), list)
                        and len(p["box"]) == 4 and all(_num(x) for x in p["box"])):
                    continue
                tid = p["track_id"]
                if tid in here:  # a track written twice in one frame line: the first one counts, as in the builder
                    continue
                missed = p.get("missed")
                here[tid] = Obs(f["ts"], tuple(p["box"]), not (_num(missed) and missed > 0), i)
                self.obs[tid].append(here[tid])
            self.people.append(here)
        self.first = {tid: o[0] for tid, o in self.obs.items()}
        self.last = {tid: o[-1] for tid, o in self.obs.items()}
        self.last_measured = {tid: next((x for x in reversed(o) if x.measured), None) for tid, o in self.obs.items()}
        self._by_first = sorted((o.ts, tid) for tid, o in self.first.items())
        self._by_last_measured = sorted((o.ts, tid) for tid, o in self.last_measured.items() if o is not None)

    def born_between(self, t0: float, t1: float) -> list[int]:
        """Tracks whose first frame line is in (t0, t1]."""
        a = bisect.bisect_right(self._by_first, (t0, float("inf")))
        b = bisect.bisect_right(self._by_first, (t1, float("inf")))
        return [tid for _, tid in self._by_first[a:b]]

    def last_measured_between(self, t0: float, t1: float) -> list[int]:
        """Tracks whose last measured frame line is in [t0, t1)."""
        a = bisect.bisect_left(self._by_last_measured, (t0, float("-inf")))
        b = bisect.bisect_left(self._by_last_measured, (t1, float("-inf")))
        return [tid for _, tid in self._by_last_measured[a:b]]

    def frame_range(self, t0: float, t1: float) -> range:
        """Indexes of the frame lines with t0 <= ts <= t1."""
        return range(bisect.bisect_left(self.ts, t0), bisect.bisect_right(self.ts, t1))

    def at_side_edge(self, box, share: float) -> bool:
        return self.w is not None and (box[0] <= share * self.w or box[2] >= (1 - share) * self.w)


@dataclass
class Member:
    src: str                 # LISTED, RULE_A, RULE_B or RULE_C
    depth: int               # joins away from a listed track (0 = listed)
    via: int | None = None   # the member track it was joined to
    way: str = ""            # AFTER: it follows ``via``; BEFORE: it comes before ``via``
    gap: float | None = None
    iou: float | None = None


@dataclass
class Linked:
    members: dict[int, Member] = field(default_factory=dict)
    refused: Counter = field(default_factory=Counter)


def _two_places(tr: Tracks, tid: int, members, apart_iou: float) -> bool:
    """Refusal 1: ``tid`` is measured in a frame line where a member track is measured too, somewhere else."""
    for o in tr.obs[tid]:
        if not o.measured:
            continue
        for other, x in tr.people[o.i].items():
            if other != tid and other in members and x.measured and iou(o.box, x.box) < apart_iou:
                return True
    return False


def _someone_near(tr: Tracks, t0: float, t1: float, boxes, same_person, near_iou: float) -> bool:
    """Refusal 4: from t0 to t1 a track that is not the person overlaps one of ``boxes``."""
    for i in tr.frame_range(t0, t1):
        for tid, x in tr.people[i].items():
            if tid not in same_person and any(iou(x.box, b) > near_iou for b in boxes):
                return True
    return False


def link(tr: Tracks, listed: dict, *, taken=frozenset(), names: dict | None = None, person: str | None = None,
         params: Params = Params()) -> Linked:
    """The tracks of one recording that are the activity's person.

    ``listed``: track id -> the time the activity says that track was seen. ``taken``: tracks that another person's activity
    lists. ``names``: track id -> the registered person ids the board named that track (its identity lines). ``person``: the
    activity's own person id, in the board's ids."""
    p, names = params, names or {}
    out = Linked()

    def named_other(tid) -> bool:
        n = names.get(tid)
        return bool(n) and (person is None or set(n) != {person})

    def refused(tid):
        """Refusals 2 and 3, which need no other track. -> the reason, or None."""
        if p.refuse_taken and tid in taken:
            return "another person's activity lists it"
        if p.refuse_named and named_other(tid):
            return "the board named it as someone else"
        return None

    for tid, seen in sorted(listed.items()):
        o = tr.obs.get(tid)
        # refusal 6. An activity can run over several recordings, so the seen time may lie outside this file: a track that
        # carries on from (or into) another recording is on screen at this file's first (or last) frame line.
        at = min(max(seen, tr.ts[0]), tr.ts[-1]) if tr.ts else seen
        if not o and abs(at - seen) > p.seen_s:
            continue  # seen in another recording and not in this file: nothing to draw here, nothing refused
        if not o or min(abs(x.ts - at) for x in o) > p.seen_s:
            out.refused["a listed track is not on screen when the activity says it was seen"] += 1
            continue
        out.members[tid] = Member(LISTED, 0)
    if not out.members:
        return out

    if p.rule_a and person is not None:
        for tid in sorted(tr.obs):
            if tid in out.members or set(names.get(tid) or ()) != {person}:
                continue
            why = ("another person's activity lists it" if p.refuse_taken and tid in taken
                   else "in two places at once" if _two_places(tr, tid, out.members, p.apart_iou) else None)
            if why:
                out.refused[f"rule A: {why}"] += 1
            else:
                out.members[tid] = Member(RULE_A, 1)

    reach = max(p.gap_s, p.fill_s)
    for depth in range(p.max_depth):
        for a in sorted(t for t, m in out.members.items() if m.depth == depth):
            for way in (AFTER, BEFORE):
                if way == AFTER:
                    old = tr.last_measured[a]
                    if old is None or tr.last[a].i == len(tr.frames) - 1:
                        continue  # never measured, or still on screen when the file ends: it did not end here
                    if p.refuse_edge and tr.at_side_edge(old.box, p.edge):
                        continue  # refusal 5: it walked out of the picture
                    pairs = [(b, old, tr.first[b]) for b in tr.born_between(old.ts - p.early_s, old.ts + reach)]
                else:
                    new = tr.first[a]
                    if p.refuse_edge and tr.at_side_edge(new.box, p.edge):
                        continue  # refusal 5: it walked into the picture, so nothing came before it here
                    pairs = [(b, tr.last_measured[b], new)
                             for b in tr.last_measured_between(new.ts - reach, new.ts + p.early_s)]
                ok = []
                for b, old, new in pairs:
                    if b == a or b in out.members:
                        continue
                    if way == BEFORE and tr.first[b].ts >= new.ts:
                        continue  # born with or after the member track (always so when that one opens the file)
                    v = iou(old.box, new.box)
                    if v < p.min_iou:
                        continue
                    gap = new.ts - old.ts
                    rule = RULE_C if gap > p.gap_s else RULE_B
                    why = refused(b)
                    if why is None and p.refuse_edge and tr.at_side_edge(new.box if way == AFTER else old.box, p.edge):
                        why = "it began or ended at the edge of the picture"
                    if why is None and _two_places(tr, b, out.members, p.apart_iou):
                        why = "in two places at once"
                    if why is None and (p.refuse_near or rule == RULE_C) and _someone_near(
                            tr, old.ts - p.near_s, new.ts + p.near_s, (old.box, new.box), set(out.members) | {b}, p.near_iou):
                        why = "someone else is near at the hand-over"
                    if why:
                        out.refused[f"rule {rule}: {why}"] += 1
                    else:
                        ok.append((b, Member(rule, depth + 1, a, way, round(gap, 3), round(v, 3))))
                if len(ok) > 1:
                    out.refused["more than one track passes for the same hand-over"] += 1
                elif ok:
                    out.members[ok[0][0]] = ok[0][1]
    return out


def pick(tr: Tracks, linked: Linked, listed: dict, lo: float, hi: float, apart_iou: float = Params.apart_iou,
         lo_open: bool = False) -> list[tuple]:
    """``(frame index, track id, box, source, measured)`` for the frame lines in [lo, hi] that show the person.

    A frame line that shows a listed track gets exactly the builder's choice (``act._boxes``): the listed track seen latest
    at or before the frame's time, else the earliest. Only a frame line with no listed track can show a joined one: a
    measured box before a predicted one, then the fewest joins; and none at all when two joined tracks are measured there in
    different places."""
    out = []
    for i in tr.frame_range(lo, hi):
        ts = tr.ts[i]
        if lo_open and ts == lo:
            continue
        here = tr.people[i]
        mine = [(listed[tid], k, tid) for k, tid in enumerate(here) if tid in linked.members
                and linked.members[tid].src == LISTED]
        if mine:
            before = [c for c in mine if c[0] <= ts]
            tid = (max(before, key=lambda c: (c[0], -c[1])) if before else min(mine, key=lambda c: (c[0], c[1])))[2]
        else:
            joined = sorted((not here[tid].measured, linked.members[tid].depth, tid) for tid in here
                            if tid in linked.members)
            if not joined:
                continue
            measured = [t for unmeasured, _, t in joined if not unmeasured]
            if any(iou(here[x].box, here[y].box) < apart_iou for x in measured for y in measured if x < y):
                continue
            tid = joined[0][2]
        out.append((i, tid, here[tid].box, linked.members[tid].src, here[tid].measured))
    return out

