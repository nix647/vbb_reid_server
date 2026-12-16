"""How well ``link`` re-joins broken tracks, measured on our own footage with no reviewer (owner 2026-11-29).

READ-ONLY: it pulls the days' activities and the footage and track-box links from the backend (the same two reads the
activity check's builder makes), downloads the track-box files into memory, and prints tables of counts. It writes no file
and prints no person id, name, token or link.

Two kinds of label already exist, and neither was made by ``link``'s geometry: which tracks an activity lists, and which
registered person the board named a track. They give:

- the control: with joining and refusal 6 off, the pick must be exactly the boxes the page's builder draws.
- hide-one: hide one of an activity's listed tracks and run ``link`` on the rest; found again = right, and a joined track
  drawn somewhere else while the hidden one is measured = a box on the wrong person. Every listed track was named by the
  board, and a named track never reaches rules B and C, so the test is run twice: with the hidden track's name kept (this
  measures rule A) and with its name hidden too, as if the board had not recognised it (this measures rules B and C).
- another person's track / named as someone else: with refusal 2 or 3 switched off, the joined tracks it would have stopped.
- rules B and C on their own (rule A and refusals 2 and 3 off): every track they join, judged by the two labels.
- the hand-overs: every pair "one track ends, another begins nearby" around a listed track, each pair once, by label,
  overlap, gap and whether someone else is near.
- how the board named the listed tracks: the two labels disagree, and this says how often.

Run ``python link_eval.py --group fit=2026-11-23,2026-11-25 --group more=... --token-file ...``. Choose thresholds on days
already looked at; read fresh days once, after choosing.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import sys
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

_BYPASS = "vbb.yuexingren.cn,upvbbv.yuexingren.cn"  # as scripts/act_build.sh: keep the token and the links off any proxy

try:
    from . import link as L
except ImportError:  # run as a plain file beside link.py (before the module is installed on the box)
    import importlib.util
    _spec = importlib.util.spec_from_file_location("vbb_link", str(Path(__file__).with_name("link.py")))
    L = importlib.util.module_from_spec(_spec)
    sys.modules["vbb_link"] = L
    _spec.loader.exec_module(L)

STEP, NEAR_S = 0.2, 0.5   # a moment counts as boxed by the page's rule: a box within 0.5 s of it
TODAY = "today: listed tracks only"
IOU_ROWS = [">=0.7", "0.5-0.7", "0.3-0.5", "0.1-0.3", "<0.1"]
GAP_COLS = ["<=1s", "1-3s", "3-10s"]
SAME, SAME_NAME, ELSE, ELSE_NAME, MIXED, UNKNOWN = (
    "same person: one person's activities list both tracks",
    "same person by the board's name: one track is listed, the board named the other as that person and nobody else",
    "someone else: two different people's activities list the two tracks",
    "someone else by the board's name: one track is listed, the board named the other only as other people",
    "mixed: one track is listed, the board named the other as that person and as others",
    "unknown: one track is listed, the other is not listed and was never named")
PAIR_LABELS = [SAME, SAME_NAME, ELSE, ELSE_NAME, MIXED, UNKNOWN]
N_ONLY, N_MIXED, N_OTHERS, N_NEVER, N_NO_ID = ("that person only", "that person and others", "only other people",
                                                "never named", "(the activity has no person id)")
NAMINGS = [N_ONLY, N_MIXED, N_OTHERS, N_NEVER, N_NO_ID]
BY_LIST = ["this person's other activity lists it", "another person's activity lists it", "no activity lists it"]
VARIANTS = [("kept", "the hidden track keeps its name: this measures rule A"),
            ("hidden", "the hidden track's name is hidden too, as if the board had not recognised it: this measures B and C")]


def naming(n, person) -> str:
    """How the registered people the board named a track sit with one person id."""
    n = set(n or ())
    if person is None:
        return N_NO_ID
    if not n:
        return N_NEVER
    return N_ONLY if n == {person} else N_MIXED if person in n else N_OTHERS


class _Without:
    """``names`` as if the board had never named one track."""

    def __init__(self, names, tid):
        self._names, self._tid = names, tid

    def get(self, tid, default=None):
        return default if tid == self._tid else self._names.get(tid, default)


def settings(base: "L.Params") -> list:
    """(name, params): the base and one change at a time around it, then a strict and a loose corner."""
    return [
        (TODAY, replace(base, rule_a=False, max_depth=0)),
        ("base", base),
        ("gap 1 s", replace(base, gap_s=1.0)),
        ("gap 5 s", replace(base, gap_s=5.0)),
        ("overlap 0.3", replace(base, min_iou=0.3)),
        ("overlap 0.7", replace(base, min_iou=0.7)),
        ("1 join deep", replace(base, max_depth=1)),
        ("6 joins deep", replace(base, max_depth=6)),
        ("no rule A", replace(base, rule_a=False)),
        ("refusal 4 off (someone near)", replace(base, refuse_near=False)),
        ("refusal 5 off (edge)", replace(base, refuse_edge=False)),
        ("rule C up to 10 s", replace(base, fill_s=10.0)),
        ("rule C up to 30 s", replace(base, fill_s=30.0)),
        ("rule C up to 60 s", replace(base, fill_s=60.0)),
        ("strict: gap 1 s, overlap 0.7, 1 deep", replace(base, gap_s=1.0, min_iou=0.7, max_depth=1)),
        ("loose: gap 5 s, overlap 0.3, C 60 s, 6 deep", replace(base, gap_s=5.0, min_iou=0.3, fill_s=60.0, max_depth=6)),
    ]


HIDE_ONE = ("base", "rule C up to 30 s", "strict: gap 1 s, overlap 0.7, 1 deep", "loose: gap 5 s, overlap 0.3, C 60 s, 6 deep")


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


def act_vt(f: dict, rec_start: float) -> float:
    """A frame line's video time, by the builder's rule."""
    return f["t"] if L._num(f.get("t")) else f["ts"] - rec_start


def seconds_by_source(tr, picks, lo: float, hi: float) -> Counter:
    """Samples (one per 0.2 s of [lo, hi]) by the source of the nearest drawn box within 0.5 s; "none" where there is none."""
    ts = [tr.ts[i] for i, *_ in picks]
    out: Counter = Counter()
    n = int((hi - lo) / STEP + 1e-9) + 1
    for k in range(n):
        tau = lo + k * STEP
        j = min(bisect.bisect_left(ts, tau), len(ts) - 1) if ts else -1
        if j > 0 and abs(ts[j - 1] - tau) < abs(ts[j] - tau):
            j -= 1
        out[picks[j][3] if j >= 0 and abs(ts[j] - tau) <= NEAR_S else "none"] += 1
    return out


class Group:
    """The counts of one group of days."""

    def __init__(self):
        self.n = Counter()
        self.by_setting = defaultdict(Counter)
        self.hide = defaultdict(Counter)      # (setting, variant) -> counts
        self.pairs = Counter()
        self.refused = Counter()
        self.naming = Counter()


def _thin(act, tr, picks, rec_start: float) -> list:
    """A pick as the builder stores it: ``[video_t, x1, y1, x2, y2]``, at most 5 a second of video time."""
    out, last_ms = [], None
    for i, _, box, _, _ in picks:
        vt = act_vt(tr.frames[i], rec_start)
        ms = round(vt * 1000)
        if last_ms is not None and ms - last_ms < act.MIN_BOX_GAP_S * 1000:
            continue
        last_ms = ms
        out.append([round(vt, 3), *box])
    return out


def hand_overs(tr, x: int, early_s: float, reach: float = 10.0):
    """``(old track, new track, old's last measured box, new's first box)`` for every track born within ``reach`` after
    ``x`` was last measured, and every track last measured within ``reach`` before ``x`` was born. The same pair comes out
    the same from either of its two tracks."""
    for way in (L.AFTER, L.BEFORE):
        if way == L.AFTER:
            old = tr.last_measured[x]
            if old is None:
                continue
            found = [(x, b, old, tr.first[b]) for b in tr.born_between(old.ts - early_s, old.ts + reach)]
        else:
            new = tr.first[x]
            found = [(b, x, tr.last_measured[b], new) for b in tr.last_measured_between(new.ts - reach, new.ts + early_s)]
        for o_tid, n_tid, o, nw in found:
            if o_tid == n_tid or tr.first[o_tid].ts >= nw.ts or tr.last[o_tid].i == len(tr.frames) - 1:
                continue  # the old one was born first, and it did end inside this file
            yield o_tid, n_tid, o, nw


def pair_label(per_file: dict, names, pid_of: dict, o_tid: int, n_tid: int) -> str:
    """What the two labels say about two tracks of one recording, at least one of them listed."""
    lo_, ln_ = per_file.get(o_tid, set()), per_file.get(n_tid, set())
    if lo_ & ln_:
        return SAME
    if lo_ and ln_:
        return ELSE
    listed, other = (o_tid, n_tid) if lo_ else (n_tid, o_tid)
    pids = {pid_of.get(k) for k in per_file[listed]} - {None}
    n = set(names.get(other) or ())
    if not n or not pids:
        return UNKNOWN
    if any(n == {p} for p in pids):
        return SAME_NAME
    return MIXED if n & pids else ELSE_NAME


def evaluate(act, client, fetch, facility: int, days, group: Group, base=None, log=print) -> None:
    """Add the days' activities to ``group``."""
    base = base or L.Params()
    sets = settings(base)
    today_p = sets[0][1]
    for day in days:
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
                        run, names = read_names(raw)
                    except Exception as e:  # counted, never echoed: the message may hold a link
                        group.n[f"track-box file not readable ({e.__class__.__name__})"] += 1
                    else:
                        shared = run_names[(did, run)] if run else defaultdict(set)
                        for tid, who in names.items():
                            shared[tid] |= who
                        files[key] = (L.Tracks(t["frames"], t["w"], t["h"]), shared, run)
                        group.n["track-box files read"] += 1
            return files[key]

        usable = []
        pid_of: dict = {}
        for a in acts:
            group.n["activities"] += 1
            did = str(a.get("did"))
            if not (L._num(a.get("start")) and L._num(a.get("last")) and a["last"] >= a["start"]):
                group.n["activities with no usable times"] += 1
                continue
            seen = {}
            for t in a.get("tracks") or []:
                if isinstance(t, (list, tuple)) and len(t) >= 2 and type(t[0]) is int and L._num(t[1]):
                    seen[t[0]] = min(seen.get(t[0], t[1]), t[1])
            if not seen:
                group.n["activities that list no track"] += 1
                continue
            chain = act._chain(recs.get(did, []), a)
            if not chain:
                group.n["activities with no recording at their start"] += 1
                continue
            for rec in chain:   # read every file first: an identity line may sit in a later recording of the same run
                load(did, rec)
            usable.append((a, did, seen, chain))
            pid_of[str(a.get("actor_key"))] = str(a["person_id"]) if a.get("person_id") else None

        # who lists each track, per recording (a listed track counts in every recording where refusal 6 lets it stand):
        # a track another person's activity lists is that person's
        listers: dict = defaultdict(lambda: defaultdict(set))
        for a, did, seen, chain in usable:
            for rec in chain:
                loaded = load(did, rec)
                if loaded:
                    for tid in L.link(loaded[0], seen, params=today_p).members:
                        listers[(did, rec["session"])][tid].add(str(a.get("actor_key")))
        for per_file in listers.values():
            group.n["tracks listed by an activity"] += len(per_file)
            group.n["tracks listed by two people's activities"] += sum(1 for who in per_file.values() if len(who) > 1)

        counted_naming: set = set()
        for a, did, seen, chain in usable:
            prev_hi, measured = None, False
            person = str(a["person_id"]) if a.get("person_id") else None
            for rec in chain:
                hi = min(a["last"] + act.MARGIN_S, rec["end"])
                lo = a["start"] - act.MARGIN_S if prev_hi is None else prev_hi
                lo_open, prev_hi = prev_hi is not None, hi
                loaded = load(did, rec)
                if loaded is None:
                    continue
                tr, names, run = loaded
                me = str(a.get("actor_key"))
                per_file = listers[(did, rec["session"])]
                taken = {tid for tid, who in per_file.items() if who - {me}}
                span_lo, span_hi = max(a["start"], lo), min(a["last"], hi)
                if span_hi < span_lo:
                    continue
                measured = True
                kw = {"taken": taken, "names": names, "person": person}

                def named_else(tid):
                    n = names.get(tid)
                    return bool(n) and (person is None or set(n) != {person})

                # the control: with joining and refusal 6 off, the pick is the boxes the page's builder draws, exactly
                listed_only = L.link(tr, seen, params=today_p, **kw)
                all_listed = L.link(tr, seen, params=replace(today_p, seen_s=float("inf")), **kw)
                plain = L.pick(tr, all_listed, seen, lo, hi, base.apart_iou, lo_open)
                theirs = act._boxes({"frames": tr.frames}, rec["start"], seen, lo, hi, lo_open=lo_open)
                group.n["control: boxes the builder draws"] += len(theirs)
                group.n["control: recordings of an activity where the listed-only pick is not the builder's boxes (must be 0)"] \
                    += _thin(act, tr, plain, rec["start"]) != theirs
                group.n["control: listed tracks left out by refusal 6"] += sum(
                    v for k, v in listed_only.refused.items() if k.startswith("a listed track is not on screen"))
                group.n["control: frame lines where today's box is on a track refusal 6 leaves out"] += sum(
                    1 for x in plain if x[1] not in listed_only.members)

                for tid in listed_only.members:
                    s = seen[tid]
                    if tr.ts[0] - base.seen_s <= s <= tr.ts[-1] + base.seen_s:
                        where = "seen in this recording"
                    else:
                        home = next((load(did, r) for r in chain if r is not rec and r["start"] - 1 <= s <= r["end"] + 1
                                     and load(did, r)), None)
                        where = ("carried over from a time no recording of the activity holds" if home is None
                                 else "carried over from another recording, tracker run not known" if not (run and home[2])
                                 else "carried over from another recording of the same tracker run" if run == home[2]
                                 else "carried over from a recording of ANOTHER tracker run")
                    group.n[f"listed tracks on screen: {where}"] += 1
                    if (did, rec["session"], tid, me) not in counted_naming:
                        counted_naming.add((did, rec["session"], tid, me))
                        group.naming[naming(names.get(tid), person)] += 1

                for name, p in sets:
                    c = group.by_setting[name]
                    full = listed_only if name == TODAY else L.link(tr, seen, params=p, **kw)
                    picks = L.pick(tr, full, seen, lo, hi, p.apart_iou, lo_open)
                    c.update({f"s:{k}": v for k, v in seconds_by_source(tr, picks, span_lo, span_hi).items()})
                    for src in (L.RULE_A, L.RULE_B, L.RULE_C):
                        c[f"drawn:{src}"] += len({x[1] for x in picks if x[3] == src})
                    if name == TODAY:
                        continue  # nothing is joined: every count below is zero
                    if name == "base":
                        group.refused.update(full.refused)
                    for label, off in (("another person's", replace(p, refuse_taken=False)),
                                       ("named as someone else", replace(p, refuse_named=False))):
                        loose = L.link(tr, seen, params=off, **kw)
                        bad = {tid for tid, m in loose.members.items() if m.src != L.LISTED
                               and (tid in taken if label == "another person's" else named_else(tid))}
                        c[f"{label}: tracks"] += len(bad)
                        if bad:
                            c[f"{label}: frame lines drawn"] += sum(
                                1 for x in L.pick(tr, loose, seen, lo, hi, p.apart_iou, lo_open) if x[1] in bad)

                    # rules B and C on their own, judged by the two labels they were not allowed to use
                    solo = L.link(tr, seen, params=replace(p, rule_a=False, refuse_taken=False, refuse_named=False), **kw)
                    lines = Counter(x[1] for x in L.pick(tr, solo, seen, lo, hi, p.apart_iou, lo_open))
                    for tid, m in solo.members.items():
                        if m.src == L.LISTED:
                            continue
                        who = per_file.get(tid, ())
                        for dim, cls in (("list", BY_LIST[0 if me in who else 1 if who else 2]),
                                         ("name", naming(names.get(tid), person))):
                            c[f"solo:{dim}:{cls}:tracks"] += 1
                            c[f"solo:{dim}:{cls}:lines"] += lines[tid]

                    if name in HIDE_ONE:
                        present = [t for t in seen if t in full.members and full.members[t].src == L.LISTED]
                        if len(present) < 2:
                            continue
                        for hidden in present:
                            rest = {t: s for t, s in seen.items() if t != hidden}
                            for variant, nm in (("kept", names), ("hidden", _Without(names, hidden))):
                                h = group.hide[(name, variant)]
                                got = L.link(tr, rest, taken=taken, names=nm, person=person, params=p)
                                h["hidden tracks"] += 1
                                m = got.members.get(hidden)
                                h[f"found again by rule {m.src}" if m else "not found"] += 1
                                still = {t for t, x in got.members.items() if x.src == L.LISTED}
                                h["open frame lines"] += sum(
                                    1 for o in tr.obs[hidden] if o.measured and lo <= o.ts <= hi
                                    and not (lo_open and o.ts == lo) and not any(t in still for t in tr.people[o.i]))
                                wrong: Counter = Counter()
                                for i, tid, box, src, _ in L.pick(tr, got, rest, lo, hi, p.apart_iou, lo_open):
                                    truth = tr.people[i].get(hidden)
                                    if src == L.LISTED or truth is None or not truth.measured:
                                        continue
                                    if tid == hidden or L.iou(box, truth.box) >= p.apart_iou:
                                        h["frame lines: box on the hidden track or in its place"] += 1
                                    else:
                                        wrong[src] += 1
                                for src, k in wrong.items():
                                    h[f"frame lines: rule {src} box somewhere else"] += k
                                    h[f"hidden tracks: rule {src} box somewhere else"] += 1
            group.n["activities measured"] += measured

        # the hand-overs around every listed track, each pair once
        for (did, session), per_file in listers.items():
            tr, names, _ = files[(did, session)]
            done: set = set()
            for x in sorted(per_file):
                for o_tid, n_tid, o, nw in hand_overs(tr, x, base.early_s):
                    if (o_tid, n_tid) in done:
                        continue
                    done.add((o_tid, n_tid))
                    v, gap = L.iou(o.box, nw.box), nw.ts - o.ts
                    people = per_file.get(o_tid) or per_file.get(n_tid)
                    same = {t for t, who in per_file.items() if who & people} | {o_tid, n_tid}
                    someone = L._someone_near(tr, o.ts - base.near_s, nw.ts + base.near_s, (o.box, nw.box), same,
                                              base.near_iou)
                    row = IOU_ROWS[0 if v >= 0.7 else 1 if v >= 0.5 else 2 if v >= 0.3 else 3 if v >= 0.1 else 4]
                    col = GAP_COLS[0 if gap <= 1 else 1 if gap <= 3 else 2]
                    group.pairs[(pair_label(per_file, names, pid_of, o_tid, n_tid), row, col, someone)] += 1


def report(title: str, g: Group, out=print) -> None:
    def table(head, rows):
        widths = [max(len(str(r[c])) for r in [head] + rows) for c in range(len(head))]
        for r in [head] + rows:
            out("  " + "  ".join(str(x).ljust(widths[c]) if c == 0 else str(x).rjust(widths[c]) for c, x in enumerate(r)))

    def sec(n):
        return f"{n * STEP:.0f}"

    joined = [(name, c) for name, c in g.by_setting.items() if name != TODAY]
    out("")
    out(f"===== {title} =====")
    table(["", "n"], [[k, v] for k, v in sorted(g.n.items())])
    out("")
    out("A. Seconds of the activity spans by what draws the box (page rule: a box within 0.5 s), and the two switched-off tests")
    out("   (+C s counts the track joined after a long absence; the absence itself is not drawn yet)")
    rows = []
    for name, c in g.by_setting.items():
        total = sum(v for k, v in c.items() if k.startswith("s:"))
        boxed = total - c["s:none"]
        rows.append([name, sec(total), f"{100 * c['s:' + L.LISTED] / total:.1f}%" if total else "-",
                     sec(c["s:A"]), sec(c["s:B"]), sec(c["s:C"]), f"{100 * boxed / total:.1f}%" if total else "-",
                     c["drawn:A"], c["drawn:B"], c["drawn:C"],
                     c["another person's: tracks"], c["another person's: frame lines drawn"],
                     c["named as someone else: tracks"], c["named as someone else: frame lines drawn"]])
    table(["setting", "span s", "by listed tracks", "+A s", "+B s", "+C s", "boxed after", "tracks drawn by A", "by B", "by C",
           "refusal 2 off: another person's tracks", "frame lines", "refusal 3 off: named someone else", "frame lines"], rows)
    out("")
    out("B. Hide-one: one listed track hidden at a time (activities with 2+ listed tracks on screen). Open frame lines: the")
    out("   hidden track is measured and no other listed track is on screen, so a joined box could be drawn there")
    keys = ["hidden tracks", "found again by rule A", "found again by rule B", "found again by rule C", "not found",
            "open frame lines", "frame lines: box on the hidden track or in its place",
            "frame lines: rule A box somewhere else", "frame lines: rule B box somewhere else",
            "frame lines: rule C box somewhere else", "hidden tracks: rule A box somewhere else",
            "hidden tracks: rule B box somewhere else", "hidden tracks: rule C box somewhere else"]
    for variant, what in VARIANTS:
        out(f"  {what}:")
        table(["setting"] + keys, [[name] + [h[k] for k in keys] for (name, v), h in g.hide.items() if v == variant]
              or [["(none)"] + [0] * len(keys)])
    out("")
    out("C. Hand-overs around a listed track: a track born within 10 s after another was last measured. Each pair once, by")
    out("   what the labels say, how well the two boxes overlap, the gap, and whether someone else is near")
    for label in PAIR_LABELS:
        out(f"  {label}:")
        head = ["boxes overlap"] + [f"{c}, {'near' if s else 'apart'}" for c in GAP_COLS for s in (False, True)]
        table(head, [[r] + [g.pairs[(label, r, c, s)] for c in GAP_COLS for s in (False, True)] for r in IOU_ROWS])
    out("")
    out("D. Why tracks were refused (base setting)")
    table(["reason", "n"], [[k, v] for k, v in g.refused.most_common()] or [["(none)", 0]])
    out("")
    out("E. Rules B and C on their own (rule A off, refusals 2 and 3 off): the tracks they join, judged by the two labels.")
    out("   Each cell: tracks / frame lines drawn")
    for dim, classes, what in (("list", BY_LIST, "by the activities' lists"), ("name", NAMINGS, "by the board's names:")):
        out(f"  {what}")
        table(["setting"] + classes, [[name] + [f"{c[f'solo:{dim}:{k}:tracks']} / {c[f'solo:{dim}:{k}:lines']}" for k in classes]
                                      for name, c in joined] or [["(none)"] + ["0 / 0"] * len(classes)])
    out("")
    out("F. How the board named the listed tracks (each track once per person who lists it)")
    table(["the board named it", "n"], [[k, g.naming[k]] for k in NAMINGS])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Measure link (re-joining broken tracks) on our own footage. Read-only.")
    ap.add_argument("--backend", default=os.environ.get("VBB_RUN_BACKEND", "https://vbb.yuexingren.cn"))
    ap.add_argument("--token-file", required=True, help="the worker token file of this facility (mode 600)")
    ap.add_argument("--facility", type=int, default=5)
    ap.add_argument("--group", action="append", required=True, metavar="NAME=DAY,DAY",
                    help="a group of days reported together; repeat for more groups")
    ap.add_argument("--code", default="/home/dosomi/dev/vbb_reid_server/src", help="where vbb_reid_server lives, if not installed")
    args = ap.parse_args(argv)
    groups = []
    for spec in args.group:
        name, _, days = spec.partition("=")
        days = [d for d in days.split(",") if d]
        if not name or not days:
            ap.error(f"--group wants NAME=DAY,DAY (got {spec!r})")
        groups.append((name, days))
    for k in ("no_proxy", "NO_PROXY"):  # before the backend client is imported: it reads the proxy settings once
        os.environ[k] = _BYPASS + ("," + os.environ[k] if os.environ.get(k) else "")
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
    print(f"link_eval: base setting {L.Params()}")
    try:
        for name, days in groups:
            g, t0 = Group(), time.monotonic()
            evaluate(act, client, act.default_fetch, args.facility, days, g)
            report(f"GROUP {name}: {', '.join(days)}", g)
            print(f"\n  ({time.monotonic() - t0:.0f} s for this group)")
    except Exception as e:  # never echo the token
        raise SystemExit("link_eval failed: " + client.redact(f"{e.__class__.__name__}: {e}")) from None
    print("\nlink_eval: done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
