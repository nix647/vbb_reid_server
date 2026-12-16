"""``follow_trial``: the trial counts what it claims to count. Made-up tracks and drawn pictures only: no real person is
here, and SAM 3 is not run (a follower that goes by colour stands in for it)."""

from __future__ import annotations

import gzip
import io
import json
import random
import re
from collections import Counter

import cv2
import numpy as np
import pytest

from vbb_reid_server import act
from vbb_reid_server import follow_trial as F
from vbb_reid_server.verify import IMAGE_PREFIX

L = F.L
DAY, DID, S = "2026-11-27", "73", 1_795_800_000
W, H = 1280, 720                    # the track-box file's picture; the drawn recording is half that size
BOX, RIGHT_SIDE = (100, 200, 300, 600), (700, 200, 900, 600)
RED, BLUE, GREEN, YELLOW = (30, 40, 210), (200, 60, 30), (40, 190, 40), (20, 200, 220)   # blue, green, red order


# ------------------------------------------------------------------------------------ the world --
def x_box(t):
    """X stands at BOX until 20 s, walks right until 40 s, stands at RIGHT_SIDE."""
    dx = 600 * min(max(t - 20, 0), 20) / 20
    return (100 + dx, 200, 300 + dx, 600)


def z_box(t):
    """Z walks from x 100 to 700 and back, 60 pixels a second, from 60 s on."""
    dx = 600 * abs(((t - 60) / 10) % 2 - 1)
    return (700 - dx, 200, 900 - dx, 600)


Y_BOX, D_BOX = (1000, 200, 1150, 600), (500, 630, 600, 710)
# (track id, from, to, where it is at a time, the colour of the person drawn there)
TRACKS = [(1, 0, 20, x_box, RED), (2, 40, 60, x_box, RED), (3, 25, 30, x_box, RED), (4, 30, 35, x_box, RED),
          (5, 0, 120.1, lambda t: Y_BOX, BLUE), (7, 60, 120.1, z_box, GREEN), (9, 80, 90, lambda t: D_BOX, YELLOW)]
NAMES = [(1, "PA"), (2, "PA"), (3, "PA"), (4, "PQ"), (5, "PB"), (7, "PC")]


def tracks_file(shift=0.0, tracks=TRACKS, names=NAMES, end=120, w=W, h=H):
    """10 frame lines a second. ``shift``: the file's video times are this much later than the pictures they describe."""
    lines = [{"kind": "header", "v": 1, "frame_w": w, "frame_h": h, "tracker_run": "run1", "start_ts_wall": S}]
    for k in range(end * 10 + 1):
        t = k / 10
        lines.append({"kind": "frame", "ts": S + t, "t": round(t + shift, 3),
                      "people": [{"track_id": tid, "box": [round(v, 2) for v in where(t)], "conf": 0.9, "missed": 0}
                                 for tid, t0, t1, where, _ in tracks if t0 <= t < t1]})
    lines += [{"kind": "identity", "ts": S + 1, "track_id": tid, "identity_state": "known", "person_id": pid}
              for tid, pid in names]
    return gzip.compress("\n".join(json.dumps(x) for x in lines).encode())


def activity(i, person, start, last, *tracks):
    return {"activity_id": str(i), "did": DID, "camera": "wide", "kind": "holding", "actor_key": f"p:{person}",
            "person_id": person, "start": S + start, "last": S + last, "tracks": [[t, S + s] for t, s in tracks]}


# 1: X, between two red boxes for 19.1 s (tracks 3 and 4 are on X inside it: the board named 3 PA and 4 PQ).
# 2: Y, boxed throughout. 3: Z, boxed throughout. 4: D, no red box for 9.5 s before and 9.6 s after.
# 5: a person whose listed track is not on screen in the activity at all: 10 s with no red box in the part.
ACTS = [activity(1, "PA", 5, 55, (1, 6), (2, 41)), activity(2, "PB", 10, 110, (5, 11)), activity(3, "PC", 65, 115, (7, 66)),
        activity(4, "PD", 70, 100, (9, 81)), activity(5, "PE", 100, 110, (2, 41))]
URL = f"{IMAGE_PREFIX}evidence/{DID}/{DAY}/s1"
MEDIA = [{"did": DID, "kind": "footage", "camera": "wide", "url": URL + ".mp4", "session_id": "s1",
          "start_ts_wall": S, "end_ts_wall": S + 120},
         {"did": DID, "kind": "tracks", "camera": "wide", "url": URL + ".tracks.jsonl.gz", "session_id": "s1"}]


class Client:
    def __init__(self, acts=ACTS, media=MEDIA):
        self.acts, self.media = acts, media

    def pull_activities(self, facility, day):
        return [dict(a) for a in self.acts]

    def pull_media(self, facility, day):
        return [dict(m) for m in self.media]


@pytest.fixture(scope="session")
def recording(tmp_path_factory):
    """The drawn recording: 120 s at 10 frames a second, half the track-box file's size, X Y Z D as coloured blocks. X is
    drawn the whole first minute, with or without a track on them."""
    path = tmp_path_factory.mktemp("rec") / "drawn.mp4"
    floor = cv2.GaussianBlur(np.random.default_rng(3).integers(90, 170, (H // 2, W // 2, 3), dtype=np.uint8), (0, 0), 4)
    floor[..., 1] = floor[..., 0]
    floor[..., 2] = floor[..., 0]   # a grey floor: no coloured pixel that is not a person
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W // 2, H // 2))
    assert wr.isOpened()
    people = [(0, 60, x_box, RED), (0, 121, lambda t: Y_BOX, BLUE), (60, 121, z_box, GREEN), (80, 90, lambda t: D_BOX, YELLOW)]
    for k in range(1201):
        f, t = floor.copy(), k / 10
        for t0, t1, where, colour in people:
            if t0 <= t < t1:
                b = [round(v / 2) for v in where(t)]
                cv2.rectangle(f, (b[0], b[1]), (b[2] - 1, b[3] - 1), colour, -1)
        wr.write(f)
    wr.release()
    return path


class Served:
    """A recording as the picture site serves it."""
    status = 200

    def __init__(self, path, headers=None):
        self.f, self.headers = open(path, "rb"), headers or {}

    def read(self, n):
        return self.f.read(n)

    def close(self):
        self.f.close()


class ByColour:
    """Stands in for SAM 3 on drawn pictures: it follows the colour in the middle of the starting box."""
    seconds, frames = 0.0, 0

    def follow(self, frames, box, reset=True):
        x, y = round((box[0] + box[2]) / 2), round((box[1] + box[3]) / 2)
        colour = frames[0][y - 2:y + 3, x - 2:x + 3].reshape(-1, 3).mean(axis=0)
        out = []
        for f in frames:
            m = np.abs(f.astype(int) - colour).sum(axis=2) < 90
            out.append(m if m.sum() >= 50 else None)
        self.frames += len(frames)
        return out


def run_trial(recording, tmp_path, tracks=None, follower=None, **kw):
    T = F.Tally()
    files = {URL + ".tracks.jsonl.gz": tracks or tracks_file()}
    opts = dict(facility=5, days=[DAY], minutes=30, per_group=12, per_recording=20, max_gap=60.0, imgsz=1008,
                max_bytes=1 << 30, seed=1)
    opts.update(kw)
    F.trial(act, Client(), lambda u: files[u], lambda u, r: Served(recording), follower or ByColour(), tmp_path, T,
            log=lambda *_: None, **opts)
    return T


def text_of(T):
    lines = []
    F.report("made-up", T, out=lines.append)
    return lines


# ---------------------------------------------------------------------------------- the helpers --
def mask(box, w=128, h=72):
    m = np.zeros((h, w), bool)
    m[box[1]:box[3], box[0]:box[2]] = True
    return m


def test_box_of_is_the_tight_box_of_the_pixels():
    assert F.box_of(mask((10, 20, 30, 50))) == (10.0, 20.0, 30.0, 50.0)
    assert F.box_of(None) is None and F.box_of(np.zeros((72, 128), bool)) is None
    two = mask((10, 20, 30, 50)) | mask((100, 5, 110, 9))
    assert F.box_of(two) == (10.0, 5.0, 110.0, 50.0)


def test_main_piece_is_the_largest_connected_piece():
    m = np.zeros((40, 60), bool)
    m[5:15, 5:15] = True          # 100 pixels
    m[20:30, 30:45] = True        # 150 pixels, the largest
    m[30, 45] = True              # touches it by a corner only: still the same piece
    piece = F.main_piece(m)
    assert F.box_of(piece) == (30.0, 20.0, 46.0, 31.0) and piece.sum() == 151
    assert F.main_piece(None) is None and F.main_piece(np.zeros((4, 4), bool)) is None
    assert F.box_of(F.main_piece(m[:16])) == (5.0, 5.0, 15.0, 15.0)      # one piece: itself


def test_the_drawn_box_is_the_box_of_the_largest_piece():
    m = np.zeros((40, 60), bool)
    m[10:30, 10:25] = True
    assert F.seen_box(m) == F.box_of(m) == (10.0, 10.0, 25.0, 30.0)
    m[2, 55] = True                                   # one stray pixel far away
    assert F.box_of(m) == (10.0, 2.0, 56.0, 30.0) and F.seen_box(m) == (10.0, 10.0, 25.0, 30.0)
    assert F.seen_box(None) is None and F.seen_box(np.zeros((4, 4), bool)) is None


def test_spans_writes_runs_as_ranges():
    assert F.spans([]) == "" and F.spans([7]) == "7"
    assert F.spans([0, 1, 2, 5, 8, 9]) == "0-2, 5, 8-9"
    assert F.spans([0, 2, 4, 5]) == "0, 2, 4-5"      # one missing between two numbers: not a run
    assert F.spans(list(range(40))) == "0-39"


def test_mask_iou():
    a, b = mask((0, 0, 20, 10)), mask((10, 0, 30, 10))
    assert F.mask_iou(a, b) == pytest.approx(100 / 300)
    assert F.mask_iou(a, a) == 1.0 and F.mask_iou(a, None) == 0.0 and F.mask_iou(None, None) == 0.0
    assert F.mask_iou(np.zeros((4, 4), bool), np.zeros((4, 4), bool)) == 0.0


def test_judge_at_its_two_edges():
    truth = (0, 0, 100, 100)
    assert F.judge(None, truth) == F.NOTHING
    assert F.judge((0, 0, 100, 50), truth) == F.RIGHT          # overlap 0.5 exactly
    assert F.judge((0, 0, 100, 49), truth) == F.PARTLY
    assert F.judge((0, 0, 100, 30), truth) == F.PARTLY         # 0.3 exactly
    assert F.judge((0, 0, 100, 29), truth) == F.ELSEWHERE
    assert F.judge((500, 0, 600, 100), truth) == F.ELSEWHERE


def test_length_groups_at_their_edges():
    assert [F.length_bin(s) for s in (0.99, 1.0, 2.99, 3.0, 9.99, 10.0, 30.0, 59.99, 60.0, 119.99, 120.0, 300.0, 300.01)] == [
        F.UNDER, "1-3 s", "1-3 s", "3-10 s", "3-10 s", "10-30 s", "30-60 s", "30-60 s", "60-120 s", "60-120 s", "120-300 s",
        "120-300 s", F.OVER]
    assert F.OVER == "over 300 s"


def test_unboxed_follows_the_pages_half_second_rule():
    assert F.unboxed([], 5, 15) == [(5, 15, F.NONE, None)]
    assert F.unboxed([1.0], 5, 5) == [] and F.unboxed([], 6, 5) == []
    # red at 4, 4.2, 10 and 30 against an activity from 5 to 20
    assert F.unboxed([4.0, 4.2, 10.0, 30.0], 5, 20) == [(5, 9.5, F.BETWEEN, 1), (10.5, 20, F.BETWEEN, 2)]
    # exactly one second apart is boxed all the way
    assert F.unboxed([6.0, 7.0], 6, 7) == []
    assert F.unboxed([8.0, 9.5], 5, 20) == [(5, 7.5, F.BEFORE, None), (8.5, 9.0, F.BETWEEN, 0), (10.0, 20, F.AFTER, None)]
    # every red box is in the margin after the activity, or before it: the whole activity, once
    assert F.unboxed([22.0], 5, 20) == [(5, 20, F.BEFORE, None)]
    assert F.unboxed([1.0], 5, 20) == [(5, 20, F.AFTER, None)]


def lines_every(step, n):
    return [(round(k * step, 3), k) for k in range(n)]


def test_fed_times_are_the_frame_lines_two_tenths_apart():
    by_vt = lines_every(0.1, 400)
    got = F.fed_times(by_vt, 19.9, 199, 21.0, 210)
    assert got == [(19.9, 199), (20.1, 201), (20.3, 203), (20.5, 205), (20.7, 207), (21.0, 210)]
    # 5 s: both ends and 24 lines between them
    assert len(F.fed_times(by_vt, 3.0, 30, 8.0, 80)) == 26
    # two starting boxes closer than a step: just the two
    assert F.fed_times(by_vt, 3.0, 30, 3.1, 31) == [(3.0, 30), (3.1, 31)]


def test_fed_times_fill_a_hole_in_the_frame_lines():
    by_vt = [(0.0, 0), (0.1, 1), (0.3, 2), (2.0, 3), (2.05, 4), (2.3, 5), (3.0, 6)]
    got = F.fed_times(by_vt, 0.0, 0, 3.0, 6)
    # 0.1 is too close to the start; after 0.3 nothing until 2.0: filled every 0.2 s while more than 0.4 s is open
    assert got == [(0.0, 0), (0.3, 2), (0.5, None), (0.7, None), (0.9, None), (1.1, None), (1.3, None), (1.5, None),
                   (1.7, None), (2.0, 3), (2.3, 5), (2.5, None), (2.7, None), (3.0, 6)]
    gaps = [round(b[0] - a[0], 3) for a, b in zip(got, got[1:])]
    assert min(gaps) >= 0.2 and max(gaps) <= 0.4


# --------------------------------------------------------------------------------------- video --
def test_read_frames_gives_the_frame_of_each_wanted_moment(tmp_path):
    p = tmp_path / "made_up.mp4"
    assert F.numbered(p)
    cap = cv2.VideoCapture(str(p))
    want = [0.0, 1.0, 1.2, 1.21, 2.0, 2 + 1 / 15, 4.6, 4.93, 9.0]
    frames, worst, again = F.read_frames(cap, want, 1008)
    cap.release()
    # 15 frames a second, 75 frames: the frame on screen at 1.21 s is still frame 18, but one frame later is the next
    # frame; 4.93 s is the last one; 9 s is past the end
    assert [None if f is None else F.number_of(f) for f in frames] == [0, 15, 18, 18, 30, 31, 69, 74, None]
    assert worst == pytest.approx(0.01, abs=1e-6) and again is False
    assert frames[0].shape == (360, 640, 3)


def test_read_frames_shrinks_to_the_followers_size(tmp_path):
    p = tmp_path / "made_up.mp4"
    F.numbered(p)
    cap = cv2.VideoCapture(str(p))
    frames, _, _ = F.read_frames(cap, [2.0], 320)
    cap.release()
    assert frames[0].shape == (180, 320, 3) and F.number_of(frames[0]) == 30


class LateSeek:
    """A video whose seek by time lands ``late`` frames (tenths of a second) too late; a seek to frame 0 works."""
    late = 15

    def __init__(self):
        self.k = -1

    def get(self, prop):
        return 10.0 if prop == cv2.CAP_PROP_FPS else self.k * 100.0

    def set(self, prop, v):
        self.k = (round(v / 100) + self.late if prop == cv2.CAP_PROP_POS_MSEC else 0) - 1

    def grab(self):
        self.k += 1
        return self.k < 100

    def retrieve(self):
        return True, np.full((4, 4, 3), self.k, np.uint8)


def test_read_frames_reads_again_from_the_start_when_the_seek_lands_too_late():
    # the seek aims a second before the first wanted moment: 1.5 s late lands past it, 0.3 s late does not
    frames, worst, again = F.read_frames(LateSeek(), [5.0, 5.2], 1008)
    assert [int(f[0, 0, 0]) for f in frames] == [50, 52] and again is True and worst == 0.0
    cap = LateSeek()
    cap.late = 3
    frames, worst, again = F.read_frames(cap, [5.0, 5.2], 1008)
    assert [int(f[0, 0, 0]) for f in frames] == [50, 52] and again is False


def test_a_clip_holds_exactly_the_frames_given_in_their_order(tmp_path):
    frames, _, _ = F.drawn(n=7)
    for order in (frames, frames[::-1]):
        F.write_clip(tmp_path / "clip.avi", order)
        cap = cv2.VideoCapture(str(tmp_path / "clip.avi"))
        got = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            got.append(im)
        cap.release()
        assert len(got) == 7
        assert all(np.abs(a.astype(int) - b.astype(int)).mean() < 4 for a, b in zip(got, order))
        assert np.abs(got[0].astype(int) - order[-1].astype(int)).mean() > 4   # not the same picture throughout


def test_download_keeps_nothing_over_the_size_limit(tmp_path, recording):
    size = recording.stat().st_size
    assert F.download(lambda u, r: Served(recording), "u", tmp_path / "rec.mp4", size) == size
    assert (tmp_path / "rec.mp4").read_bytes() == recording.read_bytes()
    assert F.download(lambda u, r: Served(recording, {"Content-Length": str(size)}), "u", tmp_path / "a.mp4", size - 1) is None
    assert not (tmp_path / "a.mp4").exists()   # the size was announced: nothing was written
    assert F.download(lambda u, r: Served(recording), "u", tmp_path / "b.mp4", size - 1) is None   # not announced: cut off

    class Refused(Served):
        status = 403

    with pytest.raises(OSError):
        F.download(lambda u, r: Refused(recording), "u", tmp_path / "c.mp4", size)
    # the connection dropped: fewer bytes came than were announced
    with pytest.raises(OSError, match="arrived short"):
        F.download(lambda u, r: Served(recording, {"Content-Length": str(size + 1)}), "u", tmp_path / "d.mp4", size + 10)
    assert F.download(lambda u, r: Served(recording, {"Content-Length": str(size)}), "u", tmp_path / "e.mp4", size) == size


# ------------------------------------------------------------------------------------ the data --
def test_load_day_cuts_each_activity_as_the_builder_does_and_reads_the_labels():
    more = [activity(6, "PF", 30, 20), {"did": DID, "start": "soon"},                      # no usable times, twice
            {**activity(7, "PG", 10, 20), "tracks": []},                                    # lists no track
            {**activity(8, "PH", 10, 20, (1, 11)), "did": "99"},                            # a board with no recording
            activity(9, "PI", 3, 8, (9, 4))]   # lists track 9 as seen at 4 s, but the 9 of this file is born at 80 s
    n = Counter()
    files = {URL + ".tracks.jsonl.gz": tracks_file()}
    parts = F.load_day(act, Client(ACTS + more), lambda u: files[u], 5, DAY, n)
    assert n == {"activities": 10, "activities with no usable times": 2, "activities that list no track": 1,
                 "activities with no recording at their start": 1, "track-box files read": 1}
    assert [(a["activity_id"], lo - S, hi - S, lo_open) for a, _, _, lo, hi, lo_open in parts] == [
        ("1", 0, 60, False), ("2", 5, 115, False), ("3", 60, 120, False), ("4", 65, 105, False), ("5", 95, 115, False),
        ("9", -2, 13, False)]
    rec = parts[0][1]
    assert all(r is rec for _, r, *_ in parts)                 # the file was read once
    assert (rec.day, rec.did, rec.start, rec.tr.w, rec.tr.h) == (DAY, DID, S, W, H)
    # who lists what: 9 is listed by D only (the track activity 9 saw at 4 s is not the 9 on screen from 80 s)
    assert dict(rec.listers) == {1: {"p:PA"}, 2: {"p:PA", "p:PE"}, 5: {"p:PB"}, 7: {"p:PC"}, 9: {"p:PD"}}
    assert {k: v for k, v in rec.names.items()} == {1: {"PA"}, 2: {"PA"}, 3: {"PA"}, 4: {"PQ"}, 5: {"PB"}, 7: {"PC"}}
    assert rec.vt[:3] == [0.0, 0.1, 0.2] and rec.by_vt[1200] == (120.0, 1200)
    assert rec.line_at(20.04) == 200 and rec.line_at(20.06) == 201 and rec.line_at(130.0) is None
    assert rec.line_at(120.1) == 1200 and rec.line_at(120.13) is None


def test_load_day_takes_a_tracks_earliest_seen_time_and_carries_on_into_the_next_recording():
    media = []
    files = {}
    for session, start, end in (("a", 0, 60), ("b", 60, 120)):
        url = f"{IMAGE_PREFIX}evidence/{DID}/{DAY}/{session}"
        media += [{"did": DID, "kind": "footage", "camera": "wide", "url": url + ".mp4", "session_id": session,
                   "start_ts_wall": S + start, "end_ts_wall": S + end},
                  {"did": DID, "kind": "tracks", "camera": "wide", "url": url + ".tracks.jsonl.gz", "session_id": session}]
        files[url + ".tracks.jsonl.gz"] = tracks_file()
    a = activity(1, "PA", 50, 70, (1, 16), (1, 6), (1, 11))
    parts = F.load_day(act, Client([a], media), lambda u: files[u], 5, DAY, Counter())
    # the second part carries on where the first stopped, and that moment belongs to the first
    assert [(r.start - S, lo - S, hi - S, lo_open) for _, r, _, lo, hi, lo_open in parts] == [(0, 45, 60, False), (60, 60, 75, True)]
    assert parts[0][2] == {1: S + 6}


def test_a_track_file_that_cannot_be_read_is_counted_and_its_activities_have_no_part():
    n = Counter()

    def fetch(url):
        raise OSError("https://secret.example refused")

    assert F.load_day(act, Client(), fetch, 5, DAY, n) == []
    assert n["track-box files not readable (OSError)"] == 1 and n["activities"] == 5


def test_a_stop_signal_is_not_counted_as_a_file_that_cannot_be_read():
    def fetch(url):
        raise F.Stop()

    with pytest.raises(F.Stop):
        F.load_day(act, Client(), fetch, 5, DAY, Counter())


# ------------------------------------------------------------------------- choosing the stretches --
def rec_of(spec, names=(), end=100, listers=None, holes=()):
    """A recording with 10 frame lines a second, none inside ``holes``; spec = (track id, from, to, box[, guessed from])."""
    frames = []
    for k in range(end * 10 + 1):
        t = k / 10
        if any(h0 < t < h1 for h0, h1 in holes):
            continue
        frames.append({"ts": S + t, "t": t, "people": [
            {"track_id": x[0], "box": list(x[3]), "missed": 1 if len(x) > 4 and t >= x[4] else 0}
            for x in spec if x[1] <= t < x[2]]})
    tr = L.Tracks(frames, W, H)
    vt = [f["t"] for f in tr.frames]
    r = F.Rec(DAY, DID, "url", S, tr, {tid: {pid} for tid, pid in names}, vt, sorted((v, i) for i, v in enumerate(vt)))
    for tid, who in (listers or {}).items():
        r.listers[tid] |= set(who)
    return r


def part(rec, start, last, *tracks, person="PA"):
    a = activity(1, person, start, last, *tracks)
    return (a, rec, {t: S + s for t, s in tracks}, S + start - 5, S + last + 5, False)


def test_a_real_gap_starts_from_the_measured_red_boxes_at_its_two_ends():
    rec = rec_of([(1, 0, 20, BOX), (2, 40, 60, RIGHT_SIDE)])
    T = F.Tally()
    (c,) = F.gap_cands(part(rec, 5, 55, (1, 6), (2, 41)), 60.0, T)
    assert (c.kind, c.label, c.near) == (F.GAP, "10-30 s", False)
    assert (c.ta, c.tid_a, c.box_a) == (19.9, 1, BOX) and (c.tb, c.tid_b, c.box_b) == (40.0, 2, RIGHT_SIDE)
    assert (c.u0, c.u1) == (pytest.approx(20.4), 39.5) and (c.me, c.person, c.what) == ("p:PA", "PA", "activity 1")
    assert T.pop == {(F.BETWEEN, "10-30 s", False): 1, (F.BETWEEN, "10-30 s", False, "s"): pytest.approx(19.1)}


def test_a_gap_whose_edge_box_is_only_guessed_starts_from_the_last_measured_one():
    # track 1 is guessed (not measured) from 18.5 s on; track 2 from its birth until 41 s
    rec = rec_of([(1, 0, 20, BOX, 18.5), (2, 40, 41, RIGHT_SIDE, 40), (2, 41, 60, RIGHT_SIDE)])
    (c,) = F.gap_cands(part(rec, 5, 55, (1, 6), (2, 41)), 60.0, F.Tally())
    assert (c.ta, c.tb) == (18.4, 41.0) and (c.u0, c.u1) == (pytest.approx(20.4), 39.5)


def test_a_gap_with_no_measured_red_box_within_two_seconds_is_counted_and_not_tried():
    rec = rec_of([(1, 0, 20, BOX, 17.8), (2, 40, 60, RIGHT_SIDE)])
    T = F.Tally()
    assert F.gap_cands(part(rec, 5, 55, (1, 6), (2, 41)), 60.0, T) == []
    assert T.pop[(F.BETWEEN, "10-30 s", "no measured red box at an end")] == 1
    # 17.9 is within 2 s of 19.9: tried
    rec = rec_of([(1, 0, 20, BOX, 18.0), (2, 40, 60, RIGHT_SIDE)])
    assert len(F.gap_cands(part(rec, 5, 55, (1, 6), (2, 41)), 60.0, F.Tally())) == 1
    # the same at the far end: track 2 is guessed from its birth at 40 s until 42.1 s, then until 42.0 s
    rec = rec_of([(1, 0, 20, BOX), (2, 40, 42.1, RIGHT_SIDE, 40), (2, 42.1, 60, RIGHT_SIDE)])
    T = F.Tally()
    assert F.gap_cands(part(rec, 5, 55, (1, 6), (2, 41)), 60.0, T) == []
    assert T.n["real gaps not tried: no measured red box within 2 s of an end"] == 1
    rec = rec_of([(1, 0, 20, BOX), (2, 40, 42.0, RIGHT_SIDE, 40), (2, 42.0, 60, RIGHT_SIDE)])
    (c,) = F.gap_cands(part(rec, 5, 55, (1, 6), (2, 41)), 60.0, F.Tally())
    assert c.tb == 42.0


def test_gaps_under_a_second_or_over_the_limit_are_counted_and_not_tried():
    # red until 20, again 21.4 to 30 (0.5 s with no box), again from 95 (64.1 s with no box)
    rec = rec_of([(1, 0, 20, BOX), (2, 21.4, 30, BOX), (3, 95, 100, BOX)])
    T = F.Tally()
    assert F.gap_cands(part(rec, 5, 97, (1, 6), (2, 22), (3, 96)), 60.0, T) == []
    assert T.pop[(F.BETWEEN, F.UNDER)] == 1 and T.pop[(F.BETWEEN, F.UNDER, "s")] == pytest.approx(0.5)
    assert T.pop[(F.BETWEEN, "60-120 s")] == 1 and T.pop[(F.BETWEEN, "60-120 s", "s")] == pytest.approx(64.1)
    # with a limit of 70 s the long one is tried, in the group of 60 to 120 s
    (c,) = F.gap_cands(part(rec, 5, 97, (1, 6), (2, 22), (3, 96)), 70.0, F.Tally())
    assert c.label == "60-120 s"


def test_gaps_shorter_than_wanted_are_counted_and_not_tried():
    rec = rec_of([(1, 0, 20, BOX), (2, 25, 30, BOX), (3, 95, 100, BOX)])     # 4.1 s and 64.1 s with no red box
    T = F.Tally()
    (c,) = F.gap_cands(part(rec, 5, 97, (1, 6), (2, 26), (3, 96)), 300.0, T, 60.0)
    assert c.label == "60-120 s"
    assert T.pop[(F.BETWEEN, "3-10 s")] == 1 and T.pop[(F.BETWEEN, "3-10 s", "s")] == pytest.approx(4.1)
    assert T.pop[(F.BETWEEN, "60-120 s", False)] == 1
    # a gap of exactly the shortest length wanted is tried
    assert len(F.gap_cands(part(rec, 5, 97, (1, 6), (2, 26), (3, 96)), 300.0, F.Tally(), T.pop[(F.BETWEEN, "3-10 s", "s")])) == 2
    # no floor lets a gap under a second in
    rec = rec_of([(1, 0, 20, BOX), (2, 21.4, 30, BOX)])
    assert F.gap_cands(part(rec, 5, 28, (1, 6), (2, 22)), 60.0, F.Tally(), 0.0) == []


def test_a_gap_carries_the_boxes_the_base_rules_would_draw_in_it():
    # red until 20 s; track 9 is born in the same place 0.4 s later and lasts until 26 s; red again from 30 s
    spec = [(1, 0, 20, BOX), (9, 20.4, 26, BOX), (2, 30, 40, BOX)]

    def rules(**kw):
        (c,) = F.gap_cands(part(rec_of(spec, **kw), 5, 38, (1, 6), (2, 31)), 60.0, F.Tally())
        assert c.label == "3-10 s"
        return c.rules, c.rec

    got, rec = rules()
    assert sorted(rec.vt[i] for i in got) == [round(20.4 + 0.1 * k, 1) for k in range(56)] and set(got.values()) == {BOX}
    # a track another person's activity lists is not joined, nor one the board named as someone else
    assert rules(listers={9: {"p:PZ"}})[0] == {}
    assert rules(names=[(9, "PQ")])[0] == {}
    # the person's own activities and the person's own name take nothing away
    assert len(rules(listers={9: {"p:PA"}})[0]) == 56 and len(rules(names=[(9, "PA")])[0]) == 56


def test_before_after_and_no_red_box_are_counted_by_kind():
    rec = rec_of([(9, 80, 90, BOX), (2, 40, 60, BOX)])
    T = F.Tally()
    assert F.gap_cands(part(rec, 70, 100, (9, 81)), 60.0, T) == []
    assert F.gap_cands(part(rec, 5, 15, (2, 41)), 60.0, T) == []
    assert {k: round(v, 3) for k, v in T.pop.items()} == {
        (F.BEFORE, "3-10 s"): 1, (F.BEFORE, "3-10 s", "s"): 9.5, (F.AFTER, "3-10 s"): 1, (F.AFTER, "3-10 s", "s"): 9.6,
        (F.NONE, "10-30 s"): 1, (F.NONE, "10-30 s", "s"): 10.0}


def test_someone_overlapping_a_starting_box_makes_the_gap_near_but_the_persons_own_track_does_not():
    over = (250, 200, 450, 600)   # overlaps BOX by 50 x 400 of 140000: 0.14
    base = [(1, 0, 20, BOX), (2, 40, 60, RIGHT_SIDE)]
    (c,) = F.gap_cands(part(rec_of(base + [(8, 19, 21, over)]), 5, 55, (1, 6), (2, 41)), 60.0, F.Tally())
    assert c.near is True
    (c,) = F.gap_cands(part(rec_of(base + [(8, 10, 19.9, over)]), 5, 55, (1, 6), (2, 41)), 60.0, F.Tally())
    assert c.near is False        # gone one frame line before the starting box
    (c,) = F.gap_cands(part(rec_of(base + [(8, 39, 41, (850, 200, 1050, 600))]), 5, 55, (1, 6), (2, 41)), 60.0, F.Tally())
    assert c.near is True         # at the box after the gap
    # the activity's own second listed track beside the starting box is the person, not someone
    rec = rec_of(base + [(8, 19, 19.95, over)])
    T = F.Tally()
    (c,) = F.gap_cands(part(rec, 5, 55, (1, 6), (2, 41), (8, 19.5)), 60.0, T)
    assert c.near is False


def test_hidden_stretches_are_cut_from_runs_measured_without_a_break():
    # track 1: 20 s unbroken. track 2: 12 s, then a hole of 0.6 s, then 7.4 s. track 3: 30 s but guessed from 6 s on.
    rec = rec_of([(1, 0, 20, BOX), (2, 30, 42, BOX), (2, 42.6, 50, BOX), (3, 60, 90, BOX, 66)],
                 listers={1: {"p:A"}, 2: {"p:B"}, 3: {"p:C"}})
    got = F.hidden_cands(rec, random.Random(1))
    by = Counter((c.tid_a, c.label) for c in got)
    # 1: 5 and 15 fit (19.9 s). 2: only 5 fits, in either piece (11.9 s and 7.3 s). 3: its measured run is 5.9 s: nothing
    assert by == {(1, "5 s"): 1, (1, "15 s"): 1, (2, "5 s"): 1}
    for c in got:
        length = float(c.label.split()[0])
        assert c.kind == F.HIDDEN and c.tid_b == c.tid_a and c.tb - c.ta == pytest.approx(length)
        lo, hi = (0, 19.9) if c.tid_a == 1 else (30, 41.9) if c.ta < 42 else (42.6, 49.9)
        assert lo + 1 - 0.051 <= c.ta and c.tb <= hi - 1 + 0.051     # a second from the run's ends
        assert c.near is False and c.what == f"track {c.tid_a}"
    # other lengths can be asked for: only track 1's run holds 17 s and a second at each end
    (c,) = F.hidden_cands(rec, random.Random(1), (17.0, 40.0))
    assert (c.tid_a, c.label) == (1, "17 s") and c.tb - c.ta == pytest.approx(17.0)


def test_two_frame_lines_with_one_video_time_do_not_stop_the_search():
    frames = [{"ts": S + k / 10, "t": (49 if k == 50 else k) / 10, "people": [{"track_id": 1, "box": list(BOX), "missed": 0}]}
              for k in range(101)]
    tr = L.Tracks(frames, W, H)
    vt = [f["t"] for f in tr.frames]
    rec = F.Rec(DAY, DID, "url", S, tr, {}, vt, sorted((v, i) for i, v in enumerate(vt)))
    rec.listers[1].add("p:A")
    assert [c.label for c in F.hidden_cands(rec, random.Random(1))] == ["5 s"]


def test_a_guessed_box_is_not_part_of_a_run():
    # guessed until 1 s, measured 1.0 .. 7.9 s: 6.9 s, a tenth short of the 7 s a 5 s stretch needs
    rec = rec_of([(1, 0, 1, BOX, 0), (1, 1, 8, BOX)], listers={1: {"p:A"}})
    assert F.hidden_cands(rec, random.Random(1)) == []
    rec = rec_of([(1, 0, 1, BOX, 0), (1, 1, 8.1, BOX)], listers={1: {"p:A"}})
    assert len(F.hidden_cands(rec, random.Random(1))) == 1


def test_a_track_no_activity_lists_gives_no_hidden_stretch():
    rec = rec_of([(1, 0, 20, BOX)])
    assert F.hidden_cands(rec, random.Random(1)) == []


def test_a_hidden_stretch_is_near_when_someone_overlaps_the_person_inside_it():
    over = (250, 200, 450, 600)
    rec = rec_of([(1, 0, 8, BOX), (8, 0, 8, over)], listers={1: {"p:A"}})
    (c,) = F.hidden_cands(rec, random.Random(1))
    assert c.label == "5 s" and c.near is True
    rec = rec_of([(1, 0, 8, BOX), (8, 0, 8, RIGHT_SIDE)], listers={1: {"p:A"}})
    assert F.hidden_cands(rec, random.Random(1))[0].near is False


def cand(rec, kind=F.GAP, label="3-10 s", near=False):
    return F.Cand(kind, rec, label, near, 0.0, 0, 1, BOX, 1.0, 10, 1, BOX)


def test_choose_takes_up_to_a_quota_of_each_group_and_of_each_recording():
    recs = [rec_of([], end=1) for _ in range(5)]
    cands = [cand(r) for r in recs for _ in range(4)] + [cand(recs[0], label="30-60 s"), cand(recs[1], F.HIDDEN, "5 s", True)]
    out = F.choose(cands, 6, 3, random.Random(2))
    flat = [c for g in out for c in g]
    by = Counter((c.kind, c.label) for c in flat)
    assert by == {(F.GAP, "3-10 s"): 6, (F.GAP, "30-60 s"): 1, (F.HIDDEN, "5 s"): 1}
    assert all(len(g) <= 3 and len({id(c.rec) for c in g}) == 1 for g in out)
    assert len({id(g[0].rec) for g in out}) == len(out)            # a recording comes once
    # the rare groups are taken first: recording 0's one long gap is not crowded out by its four common ones
    assert any(c.label == "30-60 s" for c in flat)
    assert F.choose(cands, 0, 3, random.Random(2)) == []
    # hidden stretches can have a quota of their own
    six = [rec_of([], end=1) for _ in range(6)]
    both = [cand(r) for r in six] + [cand(r, F.HIDDEN, "5 s") for r in six]
    kinds = lambda got: Counter(c.kind for g in got for c in g)
    assert kinds(F.choose(both, 4, 5, random.Random(2))) == {F.GAP: 4, F.HIDDEN: 4}
    assert kinds(F.choose(both, 4, 5, random.Random(2), 2)) == {F.GAP: 4, F.HIDDEN: 2}
    assert kinds(F.choose(both, 4, 5, random.Random(2), 0)) == {F.GAP: 4}
    # within a recording the short stretches come first
    r = recs[0]
    mixed = [F.Cand(F.GAP, r, f"g{n}", False, 0.0, 0, 1, BOX, float(n), 10, 1, BOX) for n in (30, 5, 50, 12)]
    (group,) = F.choose(mixed, 5, 5, random.Random(3))
    assert [c.tb for c in group] == [5.0, 12.0, 30.0, 50.0]


# ------------------------------------------------------------------------------------- scoring --
def small(box):
    """A track-file box as a mask of a clip a tenth of the size."""
    return mask([round(v / 10) for v in box])


def tenfold(b):
    return None if b is None else tuple(v * 10 for v in b)


FAR = (900, 100, 1100, 500)
NEARBY = (180, 200, 380, 600)      # overlaps BOX by 120 of 280 wide: 0.43
HALF = (100, 200, 200, 600)        # the left half of BOX: overlap 0.5


def hidden_setup(n=6):
    rec = rec_of([(1, 0, 10, BOX)], listers={1: {"p:PA"}})
    times = [(round(0.2 * k, 3), 2 * k) for k in range(n)]
    c = F.Cand(F.HIDDEN, rec, "5 s", False, 0.0, 0, 1, BOX, times[-1][0], times[-1][1], 1, BOX, what="track 1")
    return rec, c, times


def test_a_hidden_stretch_is_scored_frame_by_frame_against_the_hidden_box():
    rec, c, times = hidden_setup()
    ok = small(BOX)
    #        start  right both   forward nearby      both elsewhere  forward nothing  end
    fwd = [ok, ok, small(NEARBY), small(FAR), None, ok]
    bwd = [ok, ok, ok, small(FAR), ok, ok]
    T = F.Tally()
    F.score(c, times, fwd, bwd, tenfold, T)
    row = ("5 s", "nobody near")
    assert T.hid[(row, "stretches")] == 1 and T.hid[(row, "frames")] == 4          # the two starting frames are not judged
    assert {v: T.hid[(row, "forward", v)] for v in F.VERDICTS} == {F.RIGHT: 1, F.PARTLY: 1, F.ELSEWHERE: 1, F.NOTHING: 1}
    assert {v: T.hid[(row, "backward", v)] for v in F.VERDICTS} == {F.RIGHT: 3, F.PARTLY: 0, F.ELSEWHERE: 1, F.NOTHING: 0}
    # the shapes overlap 1, 0.43, 1, 0. At 0.3 the nearby frame agrees: the offered box is around what BOTH take, the 120
    # of 200 wide that the two share (overlap 0.6 with the truth)
    assert {v: T.hid[(row, 0.3, v)] for v in F.VERDICTS[:3] + [F.APART]} == {F.RIGHT: 2, F.PARTLY: 0, F.ELSEWHERE: 1, F.APART: 1}
    assert {v: T.hid[(row, 0.5, v)] for v in F.VERDICTS[:3] + [F.APART]} == {F.RIGHT: 1, F.PARTLY: 0, F.ELSEWHERE: 1, F.APART: 2}
    assert T.hid[(row, 0.7, F.APART)] == 2
    assert T.n["starting frames: the followed box is " + F.RIGHT] == 2
    assert len(T.cases) == 1 and "the two runs agree on a place that is not the hidden box at 0.6 s" in T.cases[0]
    assert f"{DAY} board {DID} track 1" in T.cases[0]
    # table R: agreed frames and, of them, the ones somewhere else (not the ones partly on the person)
    partly = F.Tally()
    near = [ok, small(NEARBY), small(NEARBY), ok, ok, ok]      # both runs partly on the person at 0.2 and 0.4 s
    F.score(c, times, near, near, tenfold, partly)
    assert partly.hid[(row, 0.5, F.PARTLY)] == 2
    for tally, want in ((T, [["0.3", "3", "1"], ["0.5", "2", "1"], ["0.7", "2", "1"]]),
                        (partly, [["0.3", "4", "0"], ["0.5", "4", "0"], ["0.7", "4", "0"]])):
        text = text_of(tally)
        r = text.index(next(line for line in text if line.startswith("R. The two numbers")))
        assert [line.split()[:3] for line in text[r + 3:r + 6]] == want


def test_a_frame_with_no_frame_line_or_with_a_guessed_box_has_no_known_answer():
    # guessed from 1.0 s on; no frame line between 0.25 and 0.75 s
    rec = rec_of([(1, 0, 1.0, BOX), (1, 1.0, 10, BOX, 1.0)], listers={1: {"p:PA"}}, holes=[(0.25, 0.75)])
    at = lambda t: rec.line_at(t, 0.001)
    times = [(0.0, at(0.0)), (0.2, at(0.2)), (0.5, None), (0.84, None), (1.0, at(1.0)), (1.2, at(1.2))]
    c = F.Cand(F.HIDDEN, rec, "5 s", True, 0.0, 0, 1, BOX, 1.2, at(1.2), 1, BOX)
    T = F.Tally()
    F.score(c, times, [small(BOX)] * 6, [small(BOX)] * 6, tenfold, T)
    # 0.2 s is judged. 0.5 s has no line within 0.12 s. 0.84 s was fed to fill the hole but sits 0.04 s from the line at
    # 0.8 s: judged. 1.0 s is a guessed box
    assert T.hid[(("5 s", "someone near"), "frames")] == 2


def test_the_starting_frames_show_when_the_yardstick_does_not_fit():
    rec, c, times = hidden_setup(3)
    T = F.Tally()
    F.score(c, times, [small(HALF)] * 3, [None] * 3, tenfold, T)
    assert T.n["starting frames: the followed box is " + F.RIGHT] == 1      # the forward run's first frame: overlap 0.5
    assert T.n["starting frames: the followed box is " + F.NOTHING] == 1    # the backward run's first frame (the last one)
    # the backward run's starting frame is the LAST one, judged against the box after the stretch
    T = F.Tally()
    F.score(c, times, [small(BOX)] * 3, [small(BOX), small(BOX), small(NEARBY)], tenfold, T)
    assert T.n["starting frames: the followed box is " + F.RIGHT] == 1 and T.n["starting frames: the followed box is " + F.PARTLY] == 1


def moving(t):
    return (100 + 60 * t, 200, 300 + 60 * t, 600)


def test_in_step_is_measured_only_where_the_person_moves_and_the_follower_sees_them():
    frames = [{"ts": S + k / 10, "t": k / 10,
               "people": [{"track_id": 1, "box": list(moving(k / 10) if k < 50 else moving(5.0)), "missed": 0}]} for k in range(101)]
    tr = L.Tracks(frames, W, H)
    vt = [f["t"] for f in tr.frames]
    rec = F.Rec(DAY, DID, "url", S, tr, {}, vt, sorted((v, i) for i, v in enumerate(vt)))
    times = [(round(0.2 * k, 3), 2 * k) for k in range(41)]             # 0 .. 8 s
    c = F.Cand(F.HIDDEN, rec, "5 s", False, 0.0, 0, 1, moving(0), 8.0, 80, 1, moving(5.0))
    # the follower is 0.2 s behind the track file while the person walks
    fwd = [small(moving(max(0.0, t - 0.2)) if t < 5 else moving(5.0)) for t, _ in times]
    fwd[3] = None                                                        # 0.6 s: nothing followed, so nothing to compare
    exact = [small(moving(t) if t < 5 else moving(5.0)) for t, _ in times]  # the backward run is not what is measured
    T = F.Tally()
    F.score(c, times, fwd, exact, tenfold, T)
    # moving = the boxes 0.4 s before and after overlap under 0.7: frames 0.4 .. 4.8 s (0.2 has no line 0.4 s before it;
    # at 5.0 s the +0.4 s box is the stopped one: 24 px apart, overlap 0.79). 23 frames, less the one with nothing followed
    assert T.n["in step: frames where the person was moving"] == 22
    means = {d: T.shift[d] / 22 for d in F.SHIFTS}
    assert max(means, key=means.get) == -0.2 and means[-0.2] > 0.95 and means[0.0] < 0.9
    out = []
    F.report("x", T, out=out.append)
    assert any(line.strip().startswith("too few moving frames") for line in out)      # 22 < 30


def gap_setup(extra=(), names=(), listers=None, n=12, holes=()):
    rec = rec_of([(1, 0, 1.05, BOX), (2, 3, 10, BOX)] + list(extra), names=names, listers=listers, holes=holes)
    times = [(t, rec.line_at(t, 0.001)) for t in (round(1.0 + 0.2 * k, 3) for k in range(n))]    # 1.0 .. 3.2 s
    c = F.Cand(F.GAP, rec, "1-3 s", False, 1.0, times[0][1], 1, BOX, 3.2, times[-1][1], 2, BOX, u0=1.5, u1=2.5, me="p:PA",
               person="PA", what="activity 7")
    return rec, c, times


def test_a_real_gap_is_scored_at_its_far_end_and_inside_the_stretch_with_no_red_box():
    rec, c, times = gap_setup()
    ok, far = small(BOX), small(FAR)
    fwd = [ok] * 11 + [far]            # the forward run ends away from the red box after the gap
    bwd = [small(NEARBY)] + [ok] * 11  # the backward run ends only partly on the red box before it
    fwd[3], fwd[4], bwd[5] = None, None, None   # 1.6 and 1.8 s: forward follows nothing; 2.0 s: backward follows nothing
    fwd[6], bwd[6] = None, None                 # 2.2 s: neither does
    T = F.Tally()
    F.score(c, times, fwd, bwd, tenfold, T)
    row = ("1-3 s", "nobody near")
    assert T.end[(row, "gaps")] == 1 and T.end[(row, "forward", F.ELSEWHERE)] == 1 and T.end[(row, "backward", F.PARTLY)] == 1
    assert T.end[(row, "both land")] == 0
    # inside 1.5 .. 2.5 s: the frames at 1.6, 1.8, 2.0, 2.2, 2.4
    assert T.mid[(row, "frames")] == 5
    assert T.mid[(row, "forward follows something")] == 2 and T.mid[(row, "backward follows something")] == 3
    assert T.mid[(row, "neither follows anything")] == 1
    assert [T.mid[(row, thr, "agreed")] for thr in F.AGREE] == [1, 1, 1]
    assert [T.mid[(row, thr, "kept")] for thr in F.AGREE] == [1, 1, 1]
    assert T.place[(0.5, F.NO_TRACK)] == 1
    assert len(T.cases) == 1 and "the forward run ends away from the red box after the gap at 3.2 s" in T.cases[0]
    assert "activity 7" in T.cases[0]


def test_both_runs_landing_is_counted():
    rec, c, times = gap_setup()
    T = F.Tally()
    F.score(c, times, [small(BOX)] * 12, [small(BOX)] * 12, tenfold, T)
    row = ("1-3 s", "nobody near")
    assert T.end[(row, "both land")] == 1 and T.end[(row, "forward", F.RIGHT)] == 1 and T.end[(row, "backward", F.RIGHT)] == 1
    assert T.cases == []
    # one run landing is not both
    T = F.Tally()
    F.score(c, times, [small(BOX)] * 12, [small(FAR)] + [small(BOX)] * 11, tenfold, T)
    assert T.end[(row, "forward", F.RIGHT)] == 1 and T.end[(row, "backward", F.ELSEWHERE)] == 1 and T.end[(row, "both land")] == 0
    assert len(T.cases) == 1 and "the backward run ends away from the red box before the gap at 1.0 s" in T.cases[0]


@pytest.mark.parametrize("extra,names,listers,want,kept", [
    ([(5, 1.1, 3, BOX)], [(5, "PA")], None, F.NAMED_ME, 5),
    ([(5, 1.1, 3, BOX)], [(5, "PQ")], None, F.NAMED_OTHERS, 0),
    ([(5, 1.1, 3, BOX)], [(5, "PA"), (5, "PQ")], None, F.NAMED_MIXED, 5),
    ([(5, 1.1, 3, BOX)], [], None, F.UNNAMED, 5),
    ([(5, 1.1, 3, BOX)], [(5, "PA")], {5: {"p:PZ"}}, F.OTHERS_LIST, 0),      # the list is looked at before the name
    ([(5, 1.1, 3, BOX)], [(5, "PQ")], {5: {"p:PA"}}, F.OWN, 5),
    ([(5, 1.1, 3, BOX)], [(5, "PQ")], {5: {"p:PA", "p:PZ"}}, F.OWN, 5),
    ([(5, 1.1, 3, NEARBY)], [(5, "PQ")], None, F.NO_TRACK, 5),               # overlap 0.43: not on that track
    ([(5, 1.1, 3, FAR)], [(5, "PQ")], None, F.NO_TRACK, 5),
])
def test_the_place_the_two_runs_agree_on_is_read_from_the_labels(extra, names, listers, want, kept):
    rec, c, times = gap_setup(extra, [(tid, pid) for tid, pid in names], listers)
    rec.names = {}
    for tid, pid in names:
        rec.names.setdefault(tid, set()).add(pid)
    T = F.Tally()
    F.score(c, times, [small(BOX)] * 12, [small(BOX)] * 12, tenfold, T)
    row = ("1-3 s", "nobody near")
    assert {p: v for (thr, p), v in T.place.items() if thr == 0.5 and v} == {want: 5}
    assert T.mid[(row, 0.5, "agreed")] == 5 and T.mid[(row, 0.5, "kept")] == kept
    assert len(T.cases) == (1 if want in F.SOMEONE_ELSE else 0)
    if T.cases:
        assert f"the two runs agree on {want} at 1.6 s" in T.cases[0]


def test_a_person_with_no_id_is_never_named_right_or_wrong():
    rec, c, times = gap_setup([(5, 1.1, 3, BOX)])
    rec.names, c.person = {5: {"PQ"}}, None
    T = F.Tally()
    F.score(c, times, [small(BOX)] * 12, [small(BOX)] * 12, tenfold, T)
    assert T.place[(0.5, F.UNNAMED)] == 5


def test_an_agreed_box_holding_two_board_tracks_is_not_kept():
    wide = (100, 200, 700, 600)
    rec, c, times = gap_setup([(5, 1.1, 3, BOX), (6, 1.1, 2.05, (480, 200, 700, 600)), (7, 2.1, 3, (480, 200, 900, 600))])
    T = F.Tally()
    F.score(c, times, [small(wide)] * 12, [small(wide)] * 12, tenfold, T)
    row = ("1-3 s", "nobody near")
    # 1.6, 1.8, 2.0 s: tracks 5 and 6 are both wholly inside the followed box. 2.2, 2.4 s: 5 is, and track 7 is 0.52 inside
    assert T.place[(0.5, "holds two board tracks")] == 3
    assert T.mid[(row, 0.5, "agreed")] == 5 and T.mid[(row, 0.5, "kept")] == 2
    assert T.place[(0.5, F.NO_TRACK)] == 5    # it overlaps no single track by half


def both_of(*boxes):
    m = small(boxes[0])
    for b in boxes[1:]:
        m = m | small(b)
    return m


def test_where_the_runs_agree_the_box_is_around_what_both_take():
    row, clean = ("1-3 s", "nobody near"), F.Tally()
    rec, c, times = gap_setup([(5, 1.1, 3, BOX)], names=[(5, "PA")])
    F.score(c, times, [small(BOX)] * 12, [small(BOX)] * 12, tenfold, clean)
    assert clean.mid[(row, 0.5, "kept")] == 5 and clean.place[(0.5, F.NAMED_ME)] == 5
    # the forward run also takes a piece half the person's size, far away (the shapes then overlap 0.67: agreed at 0.3 and
    # 0.5, not at 0.7); the backward run does not. What both take is the person: the same box as with two clean runs, kept
    T = F.Tally()
    F.score(c, times, [both_of(BOX, (900, 100, 1000, 500))] * 12, [small(BOX)] * 12, tenfold, T)
    for thr in (0.3, 0.5):
        assert T.mid[(row, thr, "agreed")] == 5 and T.mid[(row, thr, "kept")] == 5 and T.place[(thr, F.NAMED_ME)] == 5
        assert T.place[(thr, "holds two board tracks")] == 0
    assert T.mid[(row, 0.7, "agreed")] == 0 and T.end == clean.end
    # stray pixels in one run only: the same again
    speck = small(BOX)
    speck[2:4, 100:103] = True
    T = F.Tally()
    F.score(c, times, [speck] * 12, [small(BOX)] * 12, tenfold, T)
    assert T.mid == clean.mid and T.place == clean.place
    assert T.n["followed shapes: all"] == 24 and T.n["followed shapes: with pixels outside their largest piece"] == 12
    assert T.n["followed shapes: where a box around every pixel would overlap the drawn box under 0.5"] == 12
    assert clean.n["followed shapes: all"] == 24 and clean.n["followed shapes: with pixels outside their largest piece"] == 0
    # a stray pixel right beside the person is counted as a stray, but a box around every pixel would hardly differ
    beside = small(BOX)
    beside[30, 32] = True                              # the person's shape ends at column 29
    assert F.box_of(beside) == (10.0, 20.0, 33.0, 60.0) and F.seen_box(beside) == (10.0, 20.0, 30.0, 60.0)
    T = F.Tally()
    F.score(c, times, [beside] * 12, [beside] * 12, tenfold, T)
    assert T.n["followed shapes: with pixels outside their largest piece"] == 24
    assert T.n["followed shapes: where a box around every pixel would overlap the drawn box under 0.5"] == 0


def test_a_shape_that_both_runs_spread_over_two_tracked_people_is_not_kept_although_its_pieces_do_not_touch():
    other = (480, 200, 700, 600)
    rec, c, times = gap_setup([(5, 1.1, 3, BOX), (6, 1.1, 3, other)], names=[(5, "PA")])
    T, row = F.Tally(), ("1-3 s", "nobody near")
    F.score(c, times, [both_of(BOX, other)] * 12, [both_of(BOX, other)] * 12, tenfold, T)
    # the box that would be drawn is around the larger piece (the other person's, 220 wide against 200): an unnamed track
    assert T.mid[(row, 0.5, "agreed")] == 5 and T.place[(0.5, F.UNNAMED)] == 5
    # and the pixels both runs take hold two board tracks, so no frame is kept
    assert T.place[(0.5, "holds two board tracks")] == 5 and T.mid[(row, 0.5, "kept")] == 0
    # when only ONE run spreads over the two (the shapes then overlap 200 / 420, agreed at 0.3 only), what both take is the
    # person alone: the box is on the person's own track, it holds one track, and the frames are kept
    T = F.Tally()
    F.score(c, times, [both_of(BOX, other)] * 12, [small(BOX)] * 12, tenfold, T)
    assert T.mid[(row, 0.3, "agreed")] == 5 and T.mid[(row, 0.5, "agreed")] == 0
    assert T.place[(0.3, F.NAMED_ME)] == 5 and T.place[(0.3, "holds two board tracks")] == 0 and T.mid[(row, 0.3, "kept")] == 5


def test_a_frame_with_no_frame_line_is_agreed_but_its_place_is_unknown():
    # no frame line from 1.65 to 2.15 s: 1.8 s has none within 0.12 s; 2.04 s has (2.1 s is 0.06 s away... the line at 2.15)
    rec, c, times = gap_setup([(5, 1.1, 3, BOX)], holes=[(1.65, 2.15)])
    rec.names = {5: {"PQ"}}
    assert [i is None for _, i in times][3:7] == [False, True, True, False]      # 1.6, 1.8, 2.0, 2.2 s
    times[5] = (2.1, None)                                                       # fed to fill the hole, beside the line at 2.2
    T = F.Tally()
    F.score(c, times, [small(BOX)] * 12, [small(BOX)] * 12, tenfold, T)
    # 1.8 s: no line, so nothing says whose place it is, and it is kept. The other four are on the track named PQ
    assert T.place[(0.5, F.NO_LINE)] == 1 and T.place[(0.5, F.NAMED_OTHERS)] == 4
    assert T.mid[(("1-3 s", "nobody near"), 0.5, "agreed")] == 5 and T.mid[(("1-3 s", "nobody near"), 0.5, "kept")] == 1


# --------------------------------------------------------------------------- the made-up stage --
def test_the_drawn_clip_without_the_blue_block_and_mirrored():
    frames, reds, blue = F.drawn()
    assert reds[0] == (40.0, 60.0, 100.0, 210.0) and reds[39] == (274.0, 60.0, 334.0, 210.0)
    assert blue == (430.0, 150.0, 490.0, 300.0)
    seen = ByColour().follow(frames, blue)
    assert F.box_of(seen[0]) == (430.0, 150.0, 491.0, 301.0)             # the corner pixels are both drawn
    alone, reds_a, _ = F.drawn(other=False)
    assert reds_a == reds
    assert not (np.abs(alone[0].astype(int) - np.array(BLUE)).sum(axis=2) < 90).any()      # no blue block
    assert (np.abs(frames[0].astype(int) - np.array(BLUE)).sum(axis=2) < 90).sum() == 61 * 151
    mirrored, reds_m, blue_m = F.drawn(mirror=True)
    assert reds_m[0] == (539.0, 60.0, 599.0, 210.0) and reds_m[39] == (305.0, 60.0, 365.0, 210.0)   # it walks left
    assert blue_m == (149.0, 150.0, 209.0, 300.0)
    assert all(np.array_equal(m, f[:, ::-1]) for m, f in zip(mirrored, frames))
    red = ByColour().follow(mirrored, reds_m[0])
    assert [F.box_of(m) for m in red] == [(b[0], b[1], b[2] + 1, b[3] + 1) for b in reds_m]   # the boxes are the block
    assert F.box_of(ByColour().follow(mirrored, blue_m)[7]) == (149.0, 150.0, 210.0, 301.0)
    assert mirrored[0].flags["C_CONTIGUOUS"]                             # the video writer needs it


REVERSED_FIRST = "fed the frames reversed as the very first clip, it follows the block back to the first frame"
REVERSED_LATER = "fed the frames reversed after a forward clip, it follows the block back to the first frame"
WALKS = "it follows the walking block to the last frame"
LATER_CLIP = "a later clip on the same loaded model follows its own box, the blue block (the state was emptied)"
NO_BLUE = "the reversed clip without the blue block"
MIRRORED = "the picture mirrored and fed forward (the red block walks left, towards the blue one)"
MIRRORED_BACK = "the picture mirrored and fed reversed (the red block starts beside the blue one and walks right)"


def test_the_made_up_stage_passes_with_a_follower_that_follows(tmp_path):
    rows = F.made_up(ByColour(), tmp_path, 1008)
    assert [ok for _, ok, _ in rows] == [True, True, True, True, True, None, None, None, True, None, None, True]
    assert [what for what, _, _ in rows[1:9]] == [
        REVERSED_FIRST, "the box given on the first frame is the shape followed there", WALKS, REVERSED_LATER, NO_BLUE,
        MIRRORED, MIRRORED_BACK, LATER_CLIP]
    assert "frames [15, 18, 21, 30, 45, 69]" in rows[0][2]
    # a block of 61 x 151 pixels against its box of 60 x 150: 9000 / 9211
    clean = ("lowest overlap 0.98 at frame 0 of 0-39; on frame {g}, where the box was given, 0.98; frames under 0.5: none; "
             "nothing followed on 0; at frame 0 the box is {b}, the shape has 9211 pixels, 100% of them in the block{o}; "
             "no pixel outside the largest piece")
    both = ", 0% in the other block"
    assert rows[1][2] == clean.format(g=39, b="(40, 60, 101, 211)", o=both)
    assert rows[3][2] == clean.format(g=0, b="(40, 60, 101, 211)", o=both)
    assert rows[4][2] == rows[1][2]
    assert rows[5][2] == clean.format(g=39, b="(40, 60, 101, 211)", o="")         # no other block to speak of
    assert rows[6][2] == clean.format(g=0, b="(539, 60, 600, 211)", o=both)
    assert rows[7][2] == clean.format(g=39, b="(539, 60, 600, 211)", o=both)
    assert rows[9][2] == "overlap with the new box 0.98 to 0.98, with the block of the clip before 0.00 to 0.00"
    assert rows[10][2].startswith("20 of 20 frames after it left; 0 of 20 before")
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_the_made_up_stage_fails_when_the_reader_gives_another_frame(tmp_path, monkeypatch):
    real = F.read_frames
    monkeypatch.setattr(F, "read_frames", lambda cap, times, size: real(cap, [t + 1 / 15 for t in times], size))
    rows = F.made_up(ByColour(), tmp_path, 1008)
    assert rows[0][1] is False and "frames [16, 19, 22, 31, 46, 70]" in rows[0][2]


def test_the_made_up_stage_feeds_each_clip_as_it_says(tmp_path):
    frames, reds, blue = F.drawn()
    alone = F.drawn(other=False)[0]
    mirrored, reds_m, _ = F.drawn(mirror=True)
    gone = F.drawn(gone_from=20)[0]

    class Spy(ByColour):
        calls = []

        def follow(self, frames, box, reset=True):
            Spy.calls.append((frames, tuple(box), reset))
            return super().follow(frames, box, reset)

    F.made_up(Spy(), tmp_path, 1008)

    def same(k, clip, box):
        fed, given, _ = Spy.calls[k]
        return len(fed) == len(clip) and all(np.array_equal(a, b) for a, b in zip(fed, clip)) and given == box

    assert same(0, frames[::-1], reds[-1])          # reversed, before anything else: the box of the LAST drawn frame
    assert same(1, frames, reds[0])
    assert same(2, frames[::-1], reds[-1])          # reversed again, now after a forward clip
    assert same(3, alone[::-1], reds[-1])
    assert same(4, mirrored, reds_m[0])
    assert same(5, mirrored[::-1], reds_m[-1])
    assert same(6, frames, blue)
    assert same(7, frames, reds[0]) and same(8, frames, blue) and same(9, gone, reds[0])
    assert [c[2] for c in Spy.calls] == [True] * 8 + [False, True]       # only the note's clip keeps the state


class Stuck(ByColour):
    """A follower that keeps following the first box it was ever given."""
    first = None

    def follow(self, frames, box, reset=True):
        Stuck.first = Stuck.first or box
        return super().follow(frames, Stuck.first)


def test_the_made_up_stage_fails_when_a_later_clip_does_not_follow_its_own_box(tmp_path):
    Stuck.first = None
    rows = dict((what, ok) for what, ok, _ in F.made_up(Stuck(), tmp_path, 1008))
    assert rows[LATER_CLIP] is False
    assert rows[REVERSED_FIRST] is True      # the first clip: its own box


class Blind:
    seconds, frames = 0.0, 0

    def follow(self, frames, box, reset=True):
        return [None] * len(frames)


def test_the_made_up_stage_fails_when_nothing_is_followed_and_when_the_library_leaves_a_file(tmp_path):
    (tmp_path / "runs").mkdir()
    rows = F.made_up(Blind(), tmp_path, 1008)
    assert [ok for _, ok, _ in rows] == [True, False, False, False, False, None, None, None, False, None, None, False]
    assert rows[1][2] == ("lowest overlap 0.00 at frame 0 of 0-39; on frame 39, where the box was given, 0.00; "
                          "frames under 0.5: 0-39; nothing followed on 40")      # and not a word about pieces
    assert rows[-1][2] == "1 found"
    out = []
    assert F.checks("t", rows, out.append) is False and sum(line.startswith("  FAIL") for line in out) == 6
    assert F.checks("t", [("a", True, ""), ("b", None, "x")], out.append) is True


class Nth(ByColour):
    """Follows, except that its n-th clip comes back with nothing followed."""

    def __init__(self, n):
        self.n, self.k = n, 0

    def follow(self, frames, box, reset=True):
        self.k += 1
        return [None] * len(frames) if self.k == self.n else super().follow(frames, box, reset)


def test_each_reversed_clip_is_judged_on_its_own_run(tmp_path):
    rows = dict((what, ok) for what, ok, _ in F.made_up(Nth(1), tmp_path, 1008))
    assert rows[REVERSED_FIRST] is False and rows[WALKS] is True and rows[REVERSED_LATER] is True
    rows = dict((what, ok) for what, ok, _ in F.made_up(Nth(3), tmp_path, 1008))
    assert rows[REVERSED_FIRST] is True and rows[WALKS] is True and rows[REVERSED_LATER] is False
    rows = dict((what, ok) for what, ok, _ in F.made_up(Nth(2), tmp_path, 1008))
    assert rows[REVERSED_FIRST] is True and rows[WALKS] is False and rows[REVERSED_LATER] is True


class Both(ByColour):
    """On the frame its box is given on, it takes the blue block and only the upper half of its own, when the box starts
    beside the blue block."""

    def follow(self, frames, box, reset=True):
        out = super().follow(frames, box, reset)
        if 200 <= box[0] <= 320:
            out[0] = out[0].copy()
            out[0][136:] = False
            out[0] |= np.abs(frames[0].astype(int) - np.array(BLUE)).sum(axis=2) < 90
        return out


def test_the_made_up_stage_says_where_a_run_went_wrong_and_what_the_mask_was_there(tmp_path):
    rows = F.made_up(Both(), tmp_path, 1008)
    by = dict((what, (ok, said)) for what, ok, said in rows)
    # what gpu-ubun printed on 2026-11-30 was this lowest overlap; this stand-in shows what such a line would say
    # the largest piece is the blue block (61 x 151 pixels against 61 x 76 of the red one), so the box is not on the red one
    wrong = ("lowest overlap 0.00 at frame 39 of 0-39; on frame 39, where the box was given, 0.00; frames under 0.5: 39; "
             "nothing followed on 0; at frame 39 the box is (430, 150, 491, 301), the shape has 13847 pixels, 33% of them in "
             "the block, 66% in the other block; pixels outside the largest piece: on 1 of 40 frames, at most 4636 at "
             "frame 39, where a box around every pixel would overlap 0.17")
    assert by[REVERSED_FIRST] == (False, wrong) and by[REVERSED_LATER] == (False, wrong)
    assert by[WALKS][0] is True and "frames under 0.5: none" in by[WALKS][1]
    assert "frames under 0.5: none" in by[NO_BLUE][1] and "other block" not in by[NO_BLUE][1]
    assert "lowest overlap 0.00 at frame 39 of 0-39" in by[MIRRORED_BACK][1]
    assert "frames under 0.5: none" in by[MIRRORED][1]


class Strays(ByColour):
    """On the frame it is fed 30th it also takes a hundred stray pixels of floor, far from both blocks: what SAM 3 did at
    half precision on gpu-ubun on 2026-11-30 (one frame of a reversed clip, the box around every pixel overlapped 0.18)."""

    def follow(self, frames, box, reset=True):
        out = super().follow(frames, box, reset)
        if out[29] is not None:
            out[29] = out[29].copy()
            out[29][330:340, 300:310] = True
        return out


def test_stray_pixels_on_one_frame_do_not_fail_the_made_up_stage_and_are_told(tmp_path):
    rows = F.made_up(Strays(), tmp_path, 1008)
    assert [ok for _, ok, _ in rows] == [True, True, True, True, True, None, None, None, True, None, None, True]
    by = dict((what, said) for what, _, said in rows)
    # fed 30th in a reversed clip is drawn frame 10: the block at 100..160, the strays down at 300..309 x 330..339
    assert by[REVERSED_FIRST] == (
        "lowest overlap 0.98 at frame 0 of 0-39; on frame 39, where the box was given, 0.98; frames under 0.5: none; "
        "nothing followed on 0; at frame 0 the box is (40, 60, 101, 211), the shape has 9211 pixels, 100% of them in the "
        "block, 0% in the other block; pixels outside the largest piece: on 1 of 40 frames, at most 100 at frame 10, "
        "where a box around every pixel would overlap 0.15")
    assert "at most 100 at frame 29, where a box around every pixel would overlap" in by[WALKS]


class Stays(ByColour):
    """Takes the right shape on the first frame it is fed and then never moves."""

    def follow(self, frames, box, reset=True):
        return [super().follow(frames[:1], box, reset)[0]] * len(frames)


def test_a_follower_that_stays_behind_is_told_by_the_range_of_frames(tmp_path):
    by = dict((what, (ok, said)) for what, ok, said in F.made_up(Stays(), tmp_path, 1008))
    # a block 61 wide that is d pixels away overlaps (61 - d) x 151 / (9211 + 9000 - that): under 0.5 from 4 frames (24 px) on
    assert by[REVERSED_FIRST][0] is False
    assert by[REVERSED_FIRST][1].startswith("lowest overlap 0.00 at frame 0 of 0-39; on frame 39, where the box was given, "
                                            "0.98; frames under 0.5: 0-35; nothing followed on 0; at frame 0 the box is "
                                            "(274, 60, 335, 211), the shape has 9211 pixels, 0% of them in the block, 0% in "
                                            "the other block; no pixel outside the largest piece")
    assert by[WALKS][0] is False and "frames under 0.5: 4-39" in by[WALKS][1]
    assert by["the box given on the first frame is the shape followed there"][0] is True


# -------------------------------------------------------------------- the adapter around SAM 3 --
class FakeTensor:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeMasks:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)


class FakeResult:
    def __init__(self, masks):
        self.masks = masks


class FakePredictor:
    """What the library's predictor is driven with, and a mask per frame of the clip it is given: the box's own pixels on
    even frames, an empty mask on frame 1, no mask object on frame 3, none at all (``masks`` empty) on frame 5."""
    made = []

    def __init__(self, overrides):
        self.overrides, self.inference_state, self.calls, self.built = overrides, {"left": "from the last clip"}, [], []
        self.offline = __import__("os").environ.get("YOLO_OFFLINE")
        self.shape, self.drop = None, 0
        FakePredictor.made.append(self)

    def setup_model(self, model, verbose=True):
        self.built.append((model, verbose))

    def __call__(self, source, bboxes, stream):
        cap, k = cv2.VideoCapture(source), 0
        frames = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            frames.append(im)
        cap.release()
        self.calls.append({"source": source, "bboxes": bboxes, "stream": stream, "state": dict(self.inference_state),
                           "frames": len(frames), "first": frames[0]})
        self.inference_state["left"] = "from this clip"
        (x1, y1, x2, y2), = [[round(v) for v in b] for b in bboxes]
        for k, im in enumerate(frames[:len(frames) - self.drop]):
            m = np.zeros(self.shape or im.shape[:2], np.uint8)
            m[y1:y2, x1:x2] = 1
            yield FakeResult(None if k == 3 else FakeMasks([]) if k == 5 else
                             FakeMasks([FakeTensor(m * 0 if k == 1 else m)]))


@pytest.fixture
def sam3(monkeypatch, tmp_path):
    import sys
    import types
    cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None,
                                 max_memory_allocated=lambda: 5 << 30, max_memory_reserved=lambda: 6 << 30)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    for name in ("ultralytics", "ultralytics.models"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sam = types.ModuleType("ultralytics.models.sam")
    sam.SAM3VideoPredictor = lambda overrides: FakePredictor(overrides)
    monkeypatch.setitem(sys.modules, "ultralytics.models.sam", sam)
    monkeypatch.delenv("YOLO_OFFLINE", raising=False)
    FakePredictor.made = []
    return F.Sam3Follower("/models/sam3.pt", 1008, True, tmp_path), tmp_path


def test_the_adapter_drives_the_library_as_read_in_its_source(sam3):
    follower, scratch = sam3
    (p,) = FakePredictor.made
    assert p.offline == "true"                                   # set before the library is imported
    # compile=None: the library's own default (False) makes its SAM 3 builder compile the backbone
    assert p.overrides == dict(conf=0.25, task="segment", mode="predict", model="/models/sam3.pt", imgsz=1008, save=False,
                               save_txt=False, save_crop=False, show=False, verbose=False, compile=None, quantize=16)
    assert "compile" in p.overrides and p.overrides["compile"] is None
    assert p.built == [(None, False)] and p.calls == []         # the model is built when the follower is made
    frames, reds, _ = F.drawn(n=8)
    out = follower.follow(frames, (40.4, 60.0, 100.0, 210.0))
    (call,) = p.calls
    assert call["state"] == {}                                   # the last clip's state was emptied first
    assert (call["source"], call["bboxes"], call["stream"]) == (str(scratch / "clip.avi"), [[40.4, 60.0, 100.0, 210.0]], True)
    assert call["frames"] == 8 and np.abs(call["first"].astype(int) - frames[0].astype(int)).mean() < 4
    assert not (scratch / "clip.avi").exists()                   # the clip is deleted once it has been used
    # a mask per frame, of the frame's size; nothing followed on frames 1 (empty), 3 (no masks) and 5 (none in the list)
    assert [m is None for m in out] == [False, True, False, True, False, True, False, False]
    assert out[0].dtype == bool and out[0].shape == (360, 640) and F.box_of(out[0]) == (40.0, 60.0, 100.0, 210.0)
    assert follower.frames == 8 and follower.seconds > 0 and follower.peak_mib() == (5 << 10, 6 << 10)
    # the backward run: the same frames reversed
    follower.follow(frames[::-1], reds[-1])
    assert np.abs(p.calls[1]["first"].astype(int) - frames[-1].astype(int)).mean() < 4 and p.calls[1]["state"] == {}
    # only the made-up stage's check leaves the state as it is
    follower.follow(frames, reds[0], reset=False)
    assert p.calls[2]["state"] == {"left": "from this clip"}


def test_the_adapter_refuses_results_that_do_not_match_the_frames(sam3):
    follower, scratch = sam3
    (p,) = FakePredictor.made
    frames, reds, _ = F.drawn(n=8)
    p.drop = 1
    with pytest.raises(RuntimeError, match="7 results for 8 frames"):
        follower.follow(frames, reds[0])
    assert not (scratch / "clip.avi").exists()
    p.drop, p.shape = 0, (180, 320)
    with pytest.raises(RuntimeError, match="a mask of"):
        follower.follow(frames, reds[0])


def test_full_precision_leaves_the_librarys_default(monkeypatch, tmp_path, sam3):
    FakePredictor.made = []
    F.Sam3Follower("/models/sam3.pt", 644, False, tmp_path)
    assert "quantize" not in FakePredictor.made[0].overrides and FakePredictor.made[0].overrides["imgsz"] == 644


# ------------------------------------------------------------------------------------ end to end --
class Specked(ByColour):
    """Follows by colour, and on every frame also takes nine stray pixels in the picture's top-left corner."""

    def follow(self, frames, box, reset=True):
        out = super().follow(frames, box, reset)
        for m in out:
            if m is not None:
                m[2:5, 2:5] = True
        return out


def test_stray_pixels_far_from_the_person_do_not_move_the_box_and_are_counted(recording, tmp_path):
    clean, T = run_trial(recording, tmp_path), run_trial(recording, tmp_path, follower=Specked())
    assert T.hid == clean.hid and T.end == clean.end and T.mid == clean.mid and T.place == clean.place
    assert T.how == clean.how and T.far == clean.far and T.wit == clean.wit and sum(T.wit.values()) == 95
    assert T.cases == clean.cases and T.shift == clean.shift
    ALL, STRAY = "followed shapes: all", "followed shapes: with pixels outside their largest piece"
    MOVED = "followed shapes: where a box around every pixel would overlap the drawn box under 0.5"
    assert {k: v for k, v in T.n.items() if k not in (STRAY, MOVED)} == {k: v for k, v in clean.n.items() if k not in (STRAY, MOVED)}
    assert clean.n[ALL] > 1000 and clean.n[STRAY] == 0 and clean.n[MOVED] == 0
    assert T.n[ALL] == clean.n[ALL] and T.n[STRAY] == T.n[ALL]
    # X at its first place, 50..150 x 100..300 in the recording: a box from the corner (2, 2) overlaps it 20000 / 44104, under
    # 0.5, and every other place in the drawn world is further from the corner
    assert T.n[MOVED] == T.n[ALL]
    assert any(line.strip().startswith("followed shapes: all") for line in text_of(T))


def test_the_trial_end_to_end_on_the_drawn_recording(recording, tmp_path):
    T = run_trial(recording, tmp_path)
    n = T.n
    assert n["activities"] == 5 and n["track-box files read"] == 1
    assert n["real gaps that could be tried"] == 1 and n["hidden stretches that could be tried"] == 11
    assert n["stretches chosen"] == 12 and n["recordings they are in"] == 1
    assert n["real gaps followed"] == 1 and n["hidden stretches followed"] == 11
    # every stretch with no red box, by where it sits: activity 1, 4 (before and after), 5
    assert {k: round(v, 3) for k, v in T.pop.items()} == {
        (F.BETWEEN, "10-30 s", False): 1, (F.BETWEEN, "10-30 s", False, "s"): 19.1,
        (F.BEFORE, "3-10 s"): 1, (F.BEFORE, "3-10 s", "s"): 9.5, (F.AFTER, "3-10 s"): 1, (F.AFTER, "3-10 s", "s"): 9.6,
        (F.NONE, "10-30 s"): 1, (F.NONE, "10-30 s", "s"): 10.0}
    # hidden: tracks 1 and 2 give 5 and 15 s; 5 and 7 give 5, 15 and 30 s; 9 gives 5 s. Between the two starting frames:
    # 24, 74 and 149 frames
    frames = {"5 s": 5 * 24, "15 s": 4 * 74, "30 s": 2 * 149}
    for label, k in frames.items():
        row = (label, "nobody near")
        assert T.hid[(row, "frames")] == k
        assert T.hid[(row, "forward", F.RIGHT)] == k and T.hid[(row, "backward", F.RIGHT)] == k
        assert [T.hid[(row, thr, F.RIGHT)] for thr in F.AGREE] == [k, k, k]
    assert sum(v for (row, *rest), v in T.hid.items() if rest == ["stretches"]) == 11
    assert n["starting frames: the followed box is " + F.RIGHT] == 24
    # the gap: both runs land; 95 frames inside 20.4 .. 39.5 s; tracks 3 (named PA) and 4 (named PQ) are on X for 25 each
    row = ("10-30 s", "nobody near")
    assert T.end[(row, "gaps")] == 1 and T.end[(row, "both land")] == 1
    assert T.mid[(row, "frames")] == 95 and T.mid[(row, "forward follows something")] == 95
    assert [T.mid[(row, thr, "agreed")] for thr in F.AGREE] == [95, 95, 95]
    assert [T.mid[(row, thr, "kept")] for thr in F.AGREE] == [70, 70, 70]
    assert {p: v for (thr, p), v in T.place.items() if thr == 0.5 and v} == {F.NAMED_ME: 25, F.NAMED_OTHERS: 25, F.NO_TRACK: 45}
    assert len(T.cases) == 1 and "at 30.1 s into the 2026-11-27 board 73 activity 1, recording that began" in T.cases[0]
    # the second run's tables. Both runs hold in all 12 stretches. The base rules join track 3 (named as this person) and
    # not track 4 (named as someone else): on track 3's 25 frames the rule box and the runs' box are one place, on track
    # 4's 25 the runs' box is not kept and there is no rule box, on the other 45 only the runs speak
    assert {k: v for k, v in T.how.items() if k[2] == "stretches"} == {
        (F.HIDDEN, F.BOTH_HOLD, "stretches"): 11, (F.GAP, F.BOTH_HOLD, "stretches"): 1}
    assert T.how[(F.HIDDEN, F.BOTH_HOLD, F.RIGHT)] == 714 and T.how[(F.GAP, F.BOTH_HOLD, "frames")] == 95
    assert [T.how[(F.GAP, F.BOTH_HOLD, x)] for x in ("agreed", "kept", "on someone else", "holding two tracks")] == [95, 70, 25, 0]
    assert +T.wit == {F.W_SAME: 25, F.W_NOTHING: 25, F.W_RUNS: 45} and not T.far
    assert [T.mid[(row, x)] for x in ("kept, both runs hold", "rule box", "two witnesses")] == [70, 25, 70]
    assert n["stretches that could be tried on board 73"] == 12 and n["stretches followed on board 73"] == 12
    # the video and the track file are in step: where Z walks, the same-time box fits best
    moving = n["in step: frames where the person was moving"]
    assert moving >= 100
    means = {d: T.shift[d] / moving for d in F.SHIFTS}
    assert max(means, key=means.get) == 0.0 and means[0.0] > 0.95 and means[0.2] < 0.92 and means[-0.2] < 0.92
    assert T.video == {(640, 360, 10.0, "1280x720"): 1}
    assert T.cost["frames fed"] == 2 * (101 + 5 * 26 + 4 * 76 + 2 * 151) and T.cost["recordings downloaded"] == 1
    assert T.cost["download bytes"] == recording.stat().st_size and T.worst < 0.051
    assert list(tmp_path.iterdir()) == []      # the recording was deleted

    text = text_of(T)
    joined = "\n".join(text)
    assert not re.search(r"\bP[A-Z]\b|https://|evidence/|p:P", joined)     # no person id, no link
    assert any(line.startswith("  PASS  the same-time column fits best") for line in text)
    r = text.index(next(line for line in text if line.startswith("R. The two numbers")))
    # at each overlap: hidden 714 agreed, 0 somewhere else; gap 95 agreed, 25 on someone else, 0 holding two;
    # 19.1 s x 70 / 95 = 14 s back = 73.7% of the 19.1 s between red boxes = 29.2% of all 48.2 s; no group untried
    assert [line.split() for line in text[r + 3:r + 6]] == [
        [thr, "714", "0", "95", "25", "0", "14", "73.7%", "29.2%", "0"] for thr in ("0.3", "0.5", "0.7")]
    # table L: 19.1 s x 70 / 95 = 14 s by the runs, x 25 / 95 = 5 s by the rules alone
    l = text.index(next(line for line in text if line.startswith("L. By gap length")))
    cells = [re.split(r"\s{2,}", line.strip()) for line in text[l + 3:l + 12]]
    assert cells[3] == ["10-30 s", "1 / 19", "1", "14", "14", "5", "14"]
    assert cells[2] == ["3-10 s", "0 / 0", "0", "-", "-", "-", "-"]
    assert cells[-1] == ["all lengths", "1 / 19", "1", "14 (73.7%)", "14 (73.7%)", "5 (26.3%)", "14 (73.7%)"]


def test_the_trial_takes_a_shortest_gap_and_a_quota_for_hidden_stretches(recording, tmp_path):
    T = run_trial(recording, tmp_path, hidden_per_group=0)
    assert T.n["hidden stretches followed"] == 0 and T.n["real gaps followed"] == 1
    assert T.n["hidden stretches that could be tried"] == 11
    T = run_trial(recording, tmp_path, hidden_per_group=1)
    assert T.n["hidden stretches followed"] == 3      # one each of 5, 15 and 30 s
    T = run_trial(recording, tmp_path, min_gap=19.2)  # the one gap is 19.1 s
    assert T.n["real gaps that could be tried"] == 0 and T.n["real gaps followed"] == 0
    assert T.pop[(F.BETWEEN, "10-30 s")] == 1
    assert run_trial(recording, tmp_path, min_gap=19.0).n["real gaps followed"] == 1
    # other hidden lengths: only track 5, measured for 120 s without a break, holds 60 s and a second at each end
    T = run_trial(recording, tmp_path, hide_lengths=(60.0,))
    assert T.n["hidden stretches that could be tried"] == 1 and T.hid[(("60 s", "nobody near"), "stretches")] == 1
    assert T.hid[(("60 s", "nobody near"), "frames")] == 299


def test_a_track_file_out_of_step_with_the_video_is_caught(recording, tmp_path):
    # the file's times are 0.3 s later than the pictures: the box the file gives 0.3 s LATER is where the person is now
    T = run_trial(recording, tmp_path, tracks=tracks_file(shift=0.3))
    moving = T.n["in step: frames where the person was moving"]
    means = {d: T.shift[d] / moving for d in F.SHIFTS}
    assert moving >= 100 and max(means, key=means.get) in (0.2, 0.4) and means[0.0] < max(means.values()) - 0.01
    assert any(line.startswith("  FAIL  another time fits better") for line in text_of(T))


def test_a_recording_of_another_shape_than_the_track_file_is_not_used(recording, tmp_path):
    T = run_trial(recording, tmp_path, tracks=tracks_file(w=1280, h=960))
    assert T.n["recordings whose picture is not the shape the track-box file says"] == 1
    assert T.cost["frames fed"] == 0 and list(tmp_path.iterdir()) == []


def test_the_time_allowed_and_a_busy_gpu_stop_the_trial_before_a_download(recording, tmp_path):
    T = run_trial(recording, tmp_path, minutes=-1)
    assert T.n["STOPPED EARLY: the time allowed ran out"] == 1 and T.cost["recordings downloaded"] == 0
    T = run_trial(recording, tmp_path, busy=lambda: True)
    assert T.n["STOPPED EARLY: another program began using the GPU"] == 1 and T.cost["recordings downloaded"] == 0
    assert any("STOPPED EARLY" in line for line in text_of(T))
    T = run_trial(recording, tmp_path, max_total_bytes=0)
    assert T.n["STOPPED EARLY: the limit on all downloads was reached"] == 1 and T.cost["recordings downloaded"] == 0
    T = run_trial(recording, tmp_path, max_total_bytes=1, max_recordings=0)
    assert T.n["stretches chosen"] == 0 and T.cost["recordings downloaded"] == 0
    T = run_trial(recording, tmp_path, max_total_bytes=1)       # the limit is looked at before a recording, not inside one
    assert T.cost["recordings downloaded"] == 1 and "STOPPED EARLY: the limit on all downloads was reached" not in T.n
    assert not any("STOPPED EARLY" in line for line in text_of(T))


def test_a_recording_that_cannot_be_downloaded_or_is_too_large_is_counted_and_nothing_is_kept(recording, tmp_path):
    T = F.Tally()
    files = {URL + ".tracks.jsonl.gz": tracks_file()}

    def refuse(url, r):
        raise OSError("https://secret.example/evidence/x.mp4 refused")

    kw = dict(facility=5, days=[DAY], minutes=30, per_group=12, per_recording=20, max_gap=60.0, imgsz=1008, seed=1,
              log=lambda *_: None)
    F.trial(act, Client(), lambda u: files[u], refuse, ByColour(), tmp_path, T, max_bytes=1 << 30, **kw)
    assert T.n["recordings not downloaded (OSError)"] == 1 and list(tmp_path.iterdir()) == []
    assert "secret" not in "\n".join(text_of(T))
    T = F.Tally()
    F.trial(act, Client(), lambda u: files[u], lambda u, r: Served(recording), ByColour(), tmp_path, T, max_bytes=1000, **kw)
    assert T.n["recordings over the size limit"] == 1 and list(tmp_path.iterdir()) == []


def test_the_follower_failing_leaves_no_recording_behind(recording, tmp_path):
    class Broken(ByColour):
        def follow(self, frames, box, reset=True):
            raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        run_trial(recording, tmp_path, follower=Broken())
    assert list(tmp_path.iterdir()) == []


def test_table_r_counts_a_group_over_60_s_when_it_was_tried_and_names_the_groups_that_were_not():
    T = F.Tally()
    T.pop.update({(F.BETWEEN, F.OVER, False): 2, (F.BETWEEN, F.OVER, False, "s"): 160.0,     # tried: 25 of 100 frames kept
                  (F.BETWEEN, F.OVER): 1, (F.BETWEEN, F.OVER, "s"): 200.0,                     # over the limit: not tried
                  (F.BETWEEN, "3-10 s", True): 3, (F.BETWEEN, "3-10 s", True, "s"): 20.0,      # could be, never reached
                  (F.BETWEEN, "1-3 s", "no measured red box at an end"): 4, (F.BETWEEN, "1-3 s", "no measured red box at an end", "s"): 8.0,
                  (F.AFTER, "10-30 s"): 1, (F.AFTER, "10-30 s", "s"): 12.0})
    row = (F.OVER, "nobody near")
    T.mid.update({(row, "frames"): 100, (row, 0.5, "agreed"): 50, (row, 0.5, "kept"): 25})
    text = text_of(T)
    r = text.index(next(line for line in text if line.startswith("R. The two numbers")))
    # 160 s x 25 / 100 = 40 s back, of 388 s between red boxes and 400 s in all; 3 gaps sit in a group never tried
    assert text[r + 4].split() == ["0.5", "0", "0", "50", "0", "0", "40", "10.3%", "10.0%", "3"]
    assert text[r + 3].split()[6:] == ["0", "0.0%", "0.0%", "3"]


# ------------------------------------------------------------------------------ the second run --
def test_how_a_box_off_the_known_box_sits_against_it():
    truth = (0, 0, 100, 100)
    assert F.lies((200, 0, 300, 100), truth) == "apart from the hidden box"
    assert F.lies((100, 0, 200, 100), truth) == "apart from the hidden box"                  # touching is not sharing
    assert F.lies((0, 150, 100, 250), truth) == "apart from the hidden box"                  # below it
    assert F.lies((0, 0, 100, 29), truth) == "inside the hidden box (a part of it)"
    assert F.lies((30, 0, 130, 100), truth) == "inside the hidden box (a part of it)"         # 0.7 of it exactly
    assert F.lies((31, 0, 131, 29), truth) == "beside the hidden box, overlapping it"         # 69 of 100
    assert F.lies((0, 0, 400, 100), truth) == "around the hidden box (it holds more)"
    assert F.lies((30, 0, 400, 100), truth) == "around the hidden box (it holds more)"        # holds 0.7 of it exactly
    assert F.lies((31, 0, 400, 100), truth) == "beside the hidden box, overlapping it"
    assert F.lies((0, 71, 400, 400), truth) == "beside the hidden box, overlapping it"        # 0.29 of its height


def test_a_run_holds_when_it_starts_on_its_box_and_ends_on_the_other():
    rec, c, times = gap_setup()
    ok, far, near, row = small(BOX), small(FAR), small(NEARBY), ("1-3 s", "nobody near")

    def how(fwd, bwd):
        T = F.Tally()
        F.score(c, times, fwd, bwd, tenfold, T)
        (h,) = [k[1] for k, v in T.how.items() if k[2] == "stretches" and v]
        assert T.how[(F.GAP, h, "stretches")] == 1 and T.how[(F.GAP, h, "frames")] == 5 == T.mid[(row, "frames")]
        assert not any(v for k, v in T.how.items() if k[:2] != (F.GAP, h))
        return h

    assert how([ok] * 12, [ok] * 12) == F.BOTH_HOLD
    assert how([ok] * 11 + [far], [ok] * 12) == F.BWD_HOLDS             # the forward run ends away
    assert how([ok] * 12, [far] + [ok] * 11) == F.FWD_HOLDS             # the backward run ends away
    assert how([ok] * 11 + [far], [far] + [ok] * 11) == F.NONE_HOLDS
    # a run that ends only partly on the other box, or with nothing followed, does not hold
    assert how([ok] * 11 + [near], [ok] * 12) == F.BWD_HOLDS
    assert how([ok] * 12, [None] + [ok] * 11) == F.FWD_HOLDS
    # a run that does not start on the box it was given does not hold, wherever it ends
    assert how([near] + [ok] * 11, [ok] * 12) == F.BWD_HOLDS
    assert how([ok] * 12, [ok] * 11 + [near]) == F.FWD_HOLDS


def test_inside_a_gap_the_agreed_frames_are_counted_by_how_the_runs_ended():
    # track 5 is another person's, standing where this person stands until 2.05 s
    rec, c, times = gap_setup([(5, 1.1, 2.05, BOX)], listers={5: {"p:PZ"}})
    ok, far, row = small(BOX), small(FAR), ("1-3 s", "nobody near")
    keys = ("stretches", "frames", "agreed", "kept", "on someone else", "holding two tracks")
    T = F.Tally()
    F.score(c, times, [ok] * 11 + [far], [ok] * 12, tenfold, T)          # only the backward run holds
    # inside: 1.6, 1.8 and 2.0 s on track 5, 2.2 and 2.4 s on no track
    assert [T.how[(F.GAP, F.BWD_HOLDS, x)] for x in keys] == [1, 5, 5, 2, 3, 0]
    assert T.mid[(row, 0.5, "kept")] == 2 and T.mid[(row, "kept, both runs hold")] == 0
    T = F.Tally()
    F.score(c, times, [ok] * 12, [ok] * 12, tenfold, T)                  # the same shapes, both runs holding
    assert [T.how[(F.GAP, F.BOTH_HOLD, x)] for x in keys] == [1, 5, 5, 2, 3, 0]
    assert T.mid[(row, "kept, both runs hold")] == 2
    # a frame where the shapes overlap 0.43 is agreed at 0.3 only: it is not in the counts by how the runs ended
    T = F.Tally()
    fwd = [ok] * 12
    fwd[7] = small(NEARBY)                                               # 2.4 s
    F.score(c, times, fwd, [ok] * 12, tenfold, T)
    assert T.mid[(row, 0.3, "agreed")] == 5 and [T.how[(F.GAP, F.BOTH_HOLD, x)] for x in keys] == [1, 5, 4, 1, 3, 0]
    assert T.mid[(row, "kept, both runs hold")] == 1
    # two board tracks held
    wide = (100, 200, 700, 600)
    rec, c, times = gap_setup([(5, 1.1, 3, BOX), (6, 1.1, 2.05, (480, 200, 700, 600))])
    T = F.Tally()
    F.score(c, times, [small(wide)] * 12, [small(wide)] * 12, tenfold, T)   # the wide shape starts only partly on its box
    assert [T.how[(F.GAP, F.NONE_HOLDS, x)] for x in keys] == [1, 5, 5, 2, 0, 3]


def test_a_hidden_stretch_is_counted_by_how_the_runs_ended():
    rec, c, times = hidden_setup()
    ok, far, near = small(BOX), small(FAR), small(NEARBY)
    keys = ("stretches", F.RIGHT, F.PARTLY, F.ELSEWHERE, F.APART)
    T = F.Tally()
    #                  start right both partly both elsewhere apart end
    F.score(c, times, [ok, ok, near, far, far, ok], [ok, ok, near, far, ok, ok], tenfold, T)
    assert [T.how[(F.HIDDEN, F.BOTH_HOLD, x)] for x in keys] == [1, 1, 1, 1, 1]
    assert T.n["hidden, agreed at 0.5, partly on the person: the agreed box is beside the hidden box, overlapping it"] == 1
    assert T.n["hidden, agreed at 0.5, somewhere else: the agreed box is apart from the hidden box"] == 1
    assert sum(v for k, v in T.n.items() if k.startswith("hidden, agreed at 0.5")) == 2
    assert T.cases[0].endswith(f"({F.BOTH_HOLD})")
    # the forward run ends away from the box after the stretch: only the backward run holds
    T = F.Tally()
    F.score(c, times, [ok] * 5 + [far], [ok] * 6, tenfold, T)
    assert [T.how[(F.HIDDEN, F.BWD_HOLDS, x)] for x in keys] == [1, 4, 0, 0, 0]
    assert not any(v for k, v in T.how.items() if k[:2] != (F.HIDDEN, F.BWD_HOLDS))
    # a frame agreed at 0.3 only counts as not agreed here
    T = F.Tally()
    F.score(c, times, [ok, ok, near, ok, ok, ok], [ok] * 6, tenfold, T)
    assert T.hid[(("5 s", "nobody near"), 0.3, F.RIGHT)] == 4 and [T.how[(F.HIDDEN, F.BOTH_HOLD, x)] for x in keys] == [1, 3, 0, 0, 1]
    assert not any(k.startswith("hidden, agreed at 0.5") for k in T.n)
    # what is told is the AGREED box: the forward run takes the person and more (its own box is around the hidden one), the
    # backward run only the right part of that; what both take overlaps the hidden box by a fifth of it
    T = F.Tally()
    more, right_part = small((100, 200, 500, 600)), small((260, 200, 500, 600))
    F.score(c, times, [ok, more, ok, ok, ok, ok], [ok, right_part, ok, ok, ok, ok], tenfold, T)
    assert T.n["hidden, agreed at 0.5, somewhere else: the agreed box is beside the hidden box, overlapping it"] == 1
    assert sum(v for k, v in T.n.items() if k.startswith("hidden, agreed at 0.5")) == 1


def test_where_a_run_that_ends_away_ends_is_read_from_the_labels():
    # track 8, someone else's, stands at FAR from 3 s on; nothing is tracked at FAR at 1.0 s
    rec, c, times = gap_setup([(8, 3, 10, FAR)], listers={8: {"p:PZ"}})
    ok, far = small(BOX), small(FAR)
    T = F.Tally()
    F.score(c, times, [ok] * 11 + [far], [ok] * 12, tenfold, T)
    assert +T.far == {F.OTHERS_LIST: 1}                       # the forward run's last box, at 3.2 s
    T = F.Tally()
    F.score(c, times, [ok] * 12, [far] + [ok] * 11, tenfold, T)
    assert +T.far == {F.NO_TRACK: 1}                          # the backward run's last box, at 1.0 s
    # a run that ends partly on the red box, or with nothing followed, is not counted here
    T = F.Tally()
    F.score(c, times, [ok] * 11 + [small(NEARBY)], [None] + [ok] * 11, tenfold, T)
    assert not +T.far


def test_the_rules_box_and_the_runs_are_compared_frame_by_frame():
    rec, c, times = gap_setup()
    ok, far, row = small(BOX), small(FAR), ("1-3 s", "nobody near")
    line = dict(times)
    # inside the gap: 1.6, 1.8, 2.0, 2.2 and 2.4 s
    c.rules = {line[1.6]: BOX, line[1.8]: BOX, line[2.0]: FAR, line[2.2]: BOX}
    fwd, bwd = [ok] * 12, [ok] * 12
    fwd[4] = far                    # 1.8 s: the runs do not agree; the backward run is on the rule box
    fwd[6], bwd[6] = None, far      # 2.2 s: the runs do not agree; no run is on the rule box
    T = F.Tally()                   # 1.6 s: one place. 2.0 s: the runs agree on BOX, the rule box is at FAR. 2.4 s: no rule box
    F.score(c, times, fwd, bwd, tenfold, T)
    assert +T.wit == {F.W_SAME: 1, F.W_ONE: 1, F.W_CLASH: 1, F.W_NEITHER: 1, F.W_RUNS: 1}
    assert T.mid[(row, "rule box")] == 4 and T.mid[(row, "two witnesses")] == 3 and T.mid[(row, "kept, both runs hold")] == 3
    assert len(T.cases) == 1
    assert "the runs' kept box is not where the base rules put their box at 2.0 s" in T.cases[0]
    assert T.cases[0].endswith(f"({F.BOTH_HOLD})")
    # the forward run alone on the rule box counts as well; a rule box overlapping a run by 0.43 does not
    T = F.Tally()
    c.rules = {line[1.6]: BOX, line[1.8]: NEARBY}
    fwd, bwd = [ok] * 12, [ok] * 12
    bwd[3], bwd[4] = far, far
    F.score(c, times, fwd, bwd, tenfold, T)
    assert +T.wit == {F.W_ONE: 1, F.W_NEITHER: 1, F.W_RUNS: 3}
    # the agreed box 0.43 on the rule box is a clash; with no rule box and no agreement there is nothing
    T = F.Tally()
    c.rules = {line[1.6]: NEARBY}
    fwd = [ok] * 12
    fwd[4] = None
    F.score(c, times, fwd, [ok] * 12, tenfold, T)
    assert +T.wit == {F.W_CLASH: 1, F.W_NOTHING: 1, F.W_RUNS: 3} and T.mid[(row, "two witnesses")] == 3
    # an overlap of exactly 0.5 is the same place, for the agreed box and for one run
    T = F.Tally()
    c.rules = {line[1.6]: HALF, line[1.8]: HALF}
    bwd = [ok] * 12
    bwd[4] = far
    F.score(c, times, [ok] * 12, bwd, tenfold, T)
    assert +T.wit == {F.W_SAME: 1, F.W_ONE: 1, F.W_RUNS: 3} and T.cases == []
    # shapes that overlap 0.43 do not agree: the run on the rule box is one witness, not a refused place
    T = F.Tally()
    c.rules = {line[1.6]: BOX}
    fwd = [ok] * 12
    fwd[3] = small(NEARBY)
    F.score(c, times, fwd, [ok] * 12, tenfold, T)
    assert +T.wit == {F.W_ONE: 1, F.W_RUNS: 4}
    # only the first clash of a gap is listed
    T = F.Tally()
    c.rules = {line[1.6]: FAR, line[1.8]: FAR}
    F.score(c, times, [ok] * 12, [ok] * 12, tenfold, T)
    assert T.wit[F.W_CLASH] == 2 and len(T.cases) == 1 and " at 1.6 s " in T.cases[0]


def test_an_agreed_box_that_is_not_kept_is_no_witness():
    # the runs agree on a track another person's activity lists; the rule box is at the same place
    rec, c, times = gap_setup([(5, 1.1, 3, BOX)], listers={5: {"p:PZ"}})
    c.rules = {dict(times)[1.6]: BOX}
    T = F.Tally()
    F.score(c, times, [small(BOX)] * 12, [small(BOX)] * 12, tenfold, T)
    assert +T.wit == {F.W_REFUSED: 1, F.W_NOTHING: 4} and T.mid[(("1-3 s", "nobody near"), "two witnesses")] == 0
    assert T.mid[(("1-3 s", "nobody near"), "kept, both runs hold")] == 0


def test_a_box_on_a_wrong_place_is_listed_before_the_runs_that_ended_away():
    rec, c, times = gap_setup([(5, 1.1, 3, BOX)], listers={5: {"p:PZ"}})
    ok, far = small(BOX), small(FAR)
    T = F.Tally()
    for _ in range(2):              # each time: the forward run ends away, then the runs agree on someone else's track
        F.score(c, times, [ok] * 11 + [far], [ok] * 12, tenfold, T)
    assert ["the two runs agree on" in x for x in T.cases] == [True, True, False, False]
    assert T.cases[0].endswith(f"({F.BWD_HOLDS})") and not T.cases[2].endswith(")")
    hid_rec, hid_c, hid_times = hidden_setup()
    F.score(hid_c, hid_times, [ok, far, ok, ok, ok, ok], [ok, far, ok, ok, ok, ok], tenfold, T)
    assert ["agree on" in x for x in T.cases] == [True, True, True, False, False] and "hidden box" in T.cases[2]


def test_the_tables_of_the_second_run():
    T = F.Tally()
    T.how.update({(F.HIDDEN, F.BOTH_HOLD, "stretches"): 3, (F.HIDDEN, F.BOTH_HOLD, F.RIGHT): 40,
                  (F.HIDDEN, F.BOTH_HOLD, F.PARTLY): 5, (F.HIDDEN, F.BOTH_HOLD, F.ELSEWHERE): 1,
                  (F.HIDDEN, F.BOTH_HOLD, F.APART): 4, (F.HIDDEN, F.FWD_HOLDS, "stretches"): 1,
                  (F.HIDDEN, F.FWD_HOLDS, F.ELSEWHERE): 7, (F.GAP, F.BWD_HOLDS, "stretches"): 2,
                  (F.GAP, F.BWD_HOLDS, "frames"): 30, (F.GAP, F.BWD_HOLDS, "agreed"): 12, (F.GAP, F.BWD_HOLDS, "kept"): 9,
                  (F.GAP, F.BWD_HOLDS, "on someone else"): 2, (F.GAP, F.BWD_HOLDS, "holding two tracks"): 1})
    T.far.update({F.NO_TRACK: 3, F.OTHERS_LIST: 1})
    T.wit.update({F.W_SAME: 10, F.W_ONE: 5, F.W_CLASH: 1, F.W_NEITHER: 4, F.W_RUNS: 20, F.W_NOTHING: 60})
    text = text_of(T)
    cells = [re.split(r"\s{2,}", line.strip()) for line in text]
    b = text.index(next(line for line in text if line.startswith("B. By how the two runs ended")))
    w = text.index(next(line for line in text if line.startswith("W. Two witnesses")))
    r = text.index(next(line for line in text if line.startswith("R. The two numbers")))
    assert b < w < r
    # hidden: stretches, frames, agreed, on, partly, somewhere else
    assert cells[b + 3:b + 7] == [[F.BOTH_HOLD, "3", "50", "46", "40", "5", "1"], [F.FWD_HOLDS, "1", "7", "7", "0", "0", "7"],
                                  [F.BWD_HOLDS, "0", "0", "0", "0", "0", "0"], [F.NONE_HOLDS, "0", "0", "0", "0", "0", "0"]]
    # gaps: gaps, frames, agreed, kept, on someone else, holding two tracks
    assert cells[b + 8:b + 12] == [[F.BOTH_HOLD] + ["0"] * 6, [F.FWD_HOLDS] + ["0"] * 6,
                                   [F.BWD_HOLDS, "2", "30", "12", "9", "2", "1"], [F.NONE_HOLDS] + ["0"] * 6]
    assert text[b + 12].strip().startswith("where a run that ends away from the red box ends")
    assert cells[b + 14:b + 22] == [[p, {F.NO_TRACK: "3", F.OTHERS_LIST: "1"}.get(p, "0")] for p in F.PLACES]
    assert cells[w + 3:w + 10] == [[F.W_SAME, "10", "10.0%"], [F.W_ONE, "5", "5.0%"], [F.W_CLASH, "1", "1.0%"],
                                   [F.W_NEITHER, "4", "4.0%"], [F.W_REFUSED, "0", "0.0%"], [F.W_RUNS, "20", "20.0%"],
                                   [F.W_NOTHING, "60", "60.0%"]]


def test_table_l_gives_the_seconds_back_by_length_under_each_way_of_drawing():
    T = F.Tally()
    T.pop.update({(F.BETWEEN, "3-10 s", False): 4, (F.BETWEEN, "3-10 s", False, "s"): 20.0,
                  (F.BETWEEN, "3-10 s", True): 2, (F.BETWEEN, "3-10 s", True, "s"): 10.0,
                  (F.BETWEEN, "60-120 s", False): 1, (F.BETWEEN, "60-120 s", False, "s"): 80.0,    # could be tried, was not
                  (F.BETWEEN, F.OVER): 1, (F.BETWEEN, F.OVER, "s"): 400.0,                         # over the limit
                  (F.AFTER, "3-10 s"): 1, (F.AFTER, "3-10 s", "s"): 5.0})
    a, b = ("3-10 s", "nobody near"), ("3-10 s", "someone near")
    T.end.update({(a, "gaps"): 2, (b, "gaps"): 1})
    T.mid.update({(a, "frames"): 40, (a, 0.5, "kept"): 20, (a, 0.3, "kept"): 30, (a, "kept, both runs hold"): 10,
                  (a, "rule box"): 8, (a, "two witnesses"): 30,
                  (b, "frames"): 10, (b, 0.5, "kept"): 10, (b, "kept, both runs hold"): 0, (b, "rule box"): 5,
                  (b, "two witnesses"): 10})
    text = text_of(T)
    l = text.index(next(line for line in text if line.startswith("L. By gap length")))
    assert l > text.index(next(line for line in text if line.startswith("R. The two numbers")))
    rows = {x[0]: x[1:] for x in (re.split(r"\s{2,}", line.strip()) for line in text[l + 3:l + 12])}
    assert list(rows) == [F.UNDER, "1-3 s", "3-10 s", "10-30 s", "30-60 s", "60-120 s", "120-300 s", F.OVER, "all lengths"]
    # nobody near: 20 s x 20/40, 10/40, 8/40, 30/40. Someone near: 10 s x 10/10, 0/10, 5/10, 10/10
    assert rows["3-10 s"] == ["6 / 30", "3", "20", "5", "9", "25"]
    assert rows["60-120 s"] == ["1 / 80", "0", "-", "-", "-", "-"] and rows[F.OVER] == ["1 / 400", "0", "-", "-", "-", "-"]
    assert rows["all lengths"] == ["8 / 510", "3", "20 (3.9%)", "5 (1.0%)", "9 (1.8%)", "25 (4.9%)"]


# ------------------------------------------------------------------------- the same-moment test --
def test_under_is_the_board_track_a_followed_box_sits_on():
    rec = rec_of([(5, 0, 3, BOX), (6, 0, 3, FAR)])
    i = rec.line_at(1.0, 0.001)
    assert F.under(rec, i, BOX) == 5 and F.under(rec, i, FAR) == 6
    assert F.under(rec, i, HALF) == 5              # overlap exactly 0.5
    assert F.under(rec, i, NEARBY) is None         # 0.43
    assert F.under(rec, None, BOX) is None and F.under(rec_of([]), 0, BOX) is None


def test_a_track_measured_beside_a_red_track_is_another_body():
    # 1 is the red track, at BOX for 3 s. At the same time 5 stands at FAR and 9 overlaps it by 0.2; 6 overlaps it by 0.43
    # (not apart); 7 is at FAR only as the tracker's guess; 8 comes when the red track has gone
    rec = rec_of([(1, 0, 3, BOX), (5, 1, 2, FAR), (6, 1, 2, NEARBY), (7, 1, 2, FAR, 0), (8, 4, 5, FAR),
                  (9, 1, 2, (100, 200, 300, 280))])
    red = frozenset({1})
    assert F.another_body(rec, 5, red) is True and F.another_body(rec, 9, red) is True
    assert [F.another_body(rec, t, red) for t in (6, 7, 8)] == [False, False, False]
    assert F.another_body(rec, 1, red) is False            # the red track itself
    assert F.another_body(rec, None, red) is False         # no board track under the box
    assert F.another_body(rec, 5, frozenset()) is False    # no red track to stand beside
    assert F.another_body(rec, 5, frozenset({8})) is False  # a red track of another moment
    assert F.another_body(rec, 1, frozenset({1, 5})) is False   # two red tracks in two places: neither is "another" body
    # the red track is only guessed at that moment: nothing is known
    rec = rec_of([(1, 0, 3, BOX, 0.95), (5, 1, 2, FAR)])
    assert F.another_body(rec, 5, frozenset({1})) is False


def beside_setup(extra=(), **kw):
    rec, c, times = gap_setup(extra, **kw)
    c.red = frozenset({1, 2})
    return rec, c, times


def scored(c, times, fwd=None, bwd=None, keep=None):
    T = F.Tally()
    F.score(c, times, fwd or [small(BOX)] * 12, bwd or [small(BOX)] * 12, tenfold, T, keep)
    return T


def test_inside_a_gap_the_track_under_the_agreed_box_is_tested_for_another_body():
    row = ("1-3 s", "nobody near")
    # track 5 is under the agreed box in the gap; before the gap it stood at FAR while the red track 1 was at BOX
    rec, c, times = beside_setup([(5, 0.2, 0.9, FAR), (5, 1.1, 3, BOX)])
    T = scored(c, times)
    assert T.mid[(row, 0.5, "kept")] == 5 and T.mid[(row, "kept, both runs hold")] == 5   # what was counted before stays
    assert T.same[(F.UNNAMED, "frames")] == 5 and T.same[(F.UNNAMED, "another body")] == 5
    assert T.same[(F.UNNAMED, F.BOTH_HOLD, "frames")] == 5 and T.same[(F.UNNAMED, F.BOTH_HOLD, "another body")] == 5
    assert T.same[("kept", "frames")] == 5 and T.same[("kept", "another body")] == 5
    assert T.same[("kept", F.BOTH_HOLD, "frames")] == 5 and T.same[("kept", F.BOTH_HOLD, "another body")] == 5
    assert T.same[(row, "one body")] == 0
    assert len(T.beside) == 1 and T.cases == []
    assert "real gap, 1-3 s: a kept box sits on a track measured beside this activity's red box at 1.6 s into" in T.beside[0]
    assert "activity 7" in T.beside[0] and T.beside[0].endswith(f"({F.BOTH_HOLD})")
    # the control: the same track, never on screen beside the red one
    rec, c, times = beside_setup([(5, 1.1, 3, BOX)])
    T = scored(c, times)
    assert T.same[(F.UNNAMED, "frames")] == 5 and T.same[(F.UNNAMED, "another body")] == 0
    assert T.same[("kept", F.BOTH_HOLD, "frames")] == 5 and T.same[("kept", F.BOTH_HOLD, "another body")] == 0
    assert T.same[(row, "one body")] == 5 and T.beside == []
    # no board track under the agreed box: the test cannot speak, and the frame stays drawn
    rec, c, times = beside_setup([(5, 0.2, 0.9, FAR)])
    T = scored(c, times)
    assert T.same[(F.NO_TRACK, "frames")] == 5 and T.same[(F.NO_TRACK, "another body")] == 0 and T.same[(row, "one body")] == 5
    # a run that does not hold: counted under how the runs ended, and not as drawn
    rec, c, times = beside_setup([(5, 1.1, 3, BOX)])
    T = scored(c, times, bwd=[small(FAR)] + [small(BOX)] * 11)
    assert T.same[(F.UNNAMED, F.FWD_HOLDS, "frames")] == 5 and T.same[(F.UNNAMED, F.BOTH_HOLD, "frames")] == 0
    assert T.same[("kept", F.FWD_HOLDS, "frames")] == 5 and T.same[(row, "one body")] == 0
    # a track of the activity that is not one of its red tracks here does not count as a red track
    rec, c, times = beside_setup([(5, 0.2, 0.9, FAR), (5, 1.1, 3, BOX)])
    c.red = frozenset({2})
    assert scored(c, times).same[(F.UNNAMED, "another body")] == 0


def test_the_track_tested_is_the_one_under_the_agreed_box_not_under_one_runs_box():
    wide = (100, 200, 450, 600)
    # in the gap, track 5 stands at BOX and track 6 fills the wider place; 6 stood beside the red box earlier, 5 never did
    rec, c, times = beside_setup([(5, 1.1, 3, BOX), (6, 0.2, 0.9, FAR), (6, 1.1, 3, wide)])
    # the forward run takes the wider shape (its own box fits track 6); what BOTH runs take is BOX, which fits track 5
    fwd = [small(BOX)] * 3 + [small(wide)] * 5 + [small(BOX)] * 4
    T = scored(c, times, fwd)
    assert T.mid[(("1-3 s", "nobody near"), 0.5, "agreed")] == 5 and T.place[(0.5, F.UNNAMED)] == 5
    assert T.same[(F.UNNAMED, "frames")] == 5 and T.same[(F.UNNAMED, "another body")] == 0 and T.beside == []


def test_a_frame_that_is_not_kept_is_tested_too_but_listed_nowhere():
    # the track under the agreed box is listed by another person's activity AND stood beside the red box
    rec, c, times = beside_setup([(5, 0.2, 0.9, FAR), (5, 1.1, 3, BOX)], listers={5: {"p:PZ"}})
    T = scored(c, times)
    assert T.same[(F.OTHERS_LIST, "frames")] == 5 and T.same[(F.OTHERS_LIST, "another body")] == 5
    assert T.same[("kept", "frames")] == 0 and T.same[("kept", "another body")] == 0 and T.beside == []
    assert len(T.cases) == 1 and "the two runs agree on" in T.cases[0]


def test_the_same_moment_test_reads_the_frames_agreed_at_one_half_only():
    rec, c, times = beside_setup([(5, 0.2, 0.9, FAR), (5, 1.1, 3, BOX)])
    # the two shapes overlap by 0.43: agreed at 0.3 only
    T = scored(c, times, bwd=[small(BOX)] + [small(NEARBY)] * 10 + [small(BOX)])
    assert T.mid[(("1-3 s", "nobody near"), 0.3, "agreed")] == 5 and T.mid[(("1-3 s", "nobody near"), 0.5, "agreed")] == 0
    assert sum(T.same.values()) == 0 and T.beside == []


def test_a_track_listed_under_another_key_of_the_same_person_is_counted():
    def run(resolved, person="PA", listers=("p:PZ",)):
        rec, c, times = beside_setup([(5, 1.1, 3, BOX)], listers={5: set(listers)})
        rec.resolved[5] |= set(resolved)
        c.person = person
        return scored(c, times)

    T = run({("p:PZ", "PA")})               # the activity under the other key is now taken for PA too
    assert T.place[(0.5, F.OTHERS_LIST)] == 5 and T.mid[(("1-3 s", "nobody near"), 0.5, "kept")] == 0    # as before: not kept
    assert T.same[("same person", "frames")] == 5 and T.same[("same person", F.BOTH_HOLD, "frames")] == 5
    assert T.same[(("1-3 s", "nobody near"), "one body")] == 0      # a frame that is not kept is not drawn, whatever its body
    # another person; two other listers, one of them someone else; this activity's person unknown; the other's unknown;
    # both unknown; nothing known about who lists it
    for T in (run({("p:PZ", "PZ")}), run({("p:PZ", "PA"), ("p:PY", "PY")}, listers=("p:PZ", "p:PY")),
              run({("p:PZ", "PA")}, person=None), run({("p:PZ", None)}), run({("p:PZ", None)}, person=None), run(set())):
        assert T.place[(0.5, F.OTHERS_LIST)] == 5 and T.same[("same person", "frames")] == 0
    # a track this person's own activity lists as well is not "another person's": it is not counted here
    T = run({("p:PZ", "PA"), ("p:PA", "PA")}, listers=("p:PZ", "p:PA"))
    assert T.place[(0.5, F.OWN)] == 5 and T.same[("same person", "frames")] == 0
    # this activity's own key is not one of the others
    T = run({("p:PZ", "PA"), ("p:PA", "PQ")})
    assert T.same[("same person", "frames")] == 5
    # only one run holds: counted under that
    rec, c, times = beside_setup([(5, 1.1, 3, BOX)], listers={5: {"p:PZ"}})
    rec.resolved[5] |= {("p:PZ", "PA")}
    T = scored(c, times, bwd=[small(FAR)] + [small(BOX)] * 11)
    assert T.same[("same person", "frames")] == 5 and T.same[("same person", F.BOTH_HOLD, "frames")] == 0
    assert T.same[("same person", F.FWD_HOLDS, "frames")] == 5


def test_load_day_keeps_who_each_listing_activity_is_now_taken_for():
    acts = ACTS[:4] + [{**activity(5, "PE", 100, 110, (2, 41)), "person_id": "PA"},    # another key, now taken for PA
                       {**activity(6, "PF", 62, 70, (7, 66)), "person_id": None}]      # nobody registered
    files = {URL + ".tracks.jsonl.gz": tracks_file()}
    parts = F.load_day(act, Client(acts), lambda u: files[u], 5, DAY, Counter())
    rec = parts[0][1]
    assert dict(rec.resolved) == {1: {("p:PA", "PA")}, 2: {("p:PA", "PA"), ("p:PE", "PA")}, 5: {("p:PB", "PB")},
                                  7: {("p:PC", "PC"), ("p:PF", None)}, 9: {("p:PD", "PD")}}
    assert {t: set(k for k, _ in who) for t, who in rec.resolved.items()} == dict(rec.listers)


def test_a_gap_carries_its_red_tracks_and_the_red_boxes_around_it():
    # red on track 1 until 20 s and on track 2 from 40 s; track 3 is listed by nobody
    rec = rec_of([(1, 0, 20, BOX), (2, 40, 60, RIGHT_SIDE), (3, 25, 30, FAR)])
    (c,) = F.gap_cands(part(rec, 5, 55, (1, 6), (2, 41)), 60.0, F.Tally())
    assert c.red == frozenset({1, 2})
    # the gap is 20.4 .. 39.5 s: red boxes from 5 s before it to 5 s after it, at most 5 a second
    # (track 1's last frame line is at 19.9 s)
    assert [t for t, _ in c.around] == [round(15.4 + 0.2 * k, 1) for k in range(23)] + [round(40.0 + 0.2 * k, 1) for k in range(23)]
    assert {b for t, b in c.around if t < 30} == {BOX} and {b for t, b in c.around if t > 30} == {RIGHT_SIDE}
    # a listed track that today's page does not draw here is not a red track
    (c,) = F.gap_cands(part(rec, 5, 55, (1, 6), (2, 41), (3, 99)), 60.0, F.Tally())
    assert c.red == frozenset({1, 2})


def test_thin_keeps_at_most_five_boxes_a_second():
    pairs = [(round(0.1 * k, 1), k) for k in range(11)] + [(1.09, "x"), (1.3, "y")]
    assert F.thin(sorted(pairs)) == [(0.0, 0), (0.2, 2), (0.4, 4), (0.6, 6), (0.8, 8), (1.0, 10), (1.3, "y")]
    assert F.thin([]) == []
    assert F.thin([(0.0, "a"), (0.2, "b")]) == [(0.0, "a"), (0.2, "b")]      # exactly a step apart: both


# ---------------------------------------------------------------------------- the saved numbers --
def test_a_followed_gap_is_saved_as_numbers_without_a_person():
    rec, c, times = beside_setup([(5, 0.2, 0.9, FAR), (5, 1.1, 1.9, BOX), (6, 0.2, 0.9, FAR), (6, 1.95, 2.3, BOX),
                                  (8, 2.35, 3, BOX)], listers={6: {"p:PZ"}})
    c.around = [(0.6, BOX), (0.8, BOX), (3.0, BOX)]
    c.rules = {times[4][1]: NEARBY}                  # the base rules would draw a box at 1.8 s
    fwd = [small(BOX)] * 12
    bwd = [small(BOX)] * 12
    fwd[3], bwd[5] = None, small(FAR)                # 1.6 s: forward follows nothing; 2.0 s: backward is somewhere else
    bwd[8] = small(NEARBY)                           # 2.6 s, after the gap: the two shapes overlap by 0.43
    fwd[7] = small((100, 200, 450, 600))             # 2.4 s: the forward shape is wider; the two overlap by 0.57
    keep = []
    scored(c, times, fwd, bwd, keep)
    (g,) = keep
    assert {k: g[k] for k in ("day", "did", "what", "rec_start", "group", "near", "how")} == {
        "day": DAY, "did": DID, "what": "activity 7", "rec_start": S, "group": "1-3 s", "near": False, "how": F.BOTH_HOLD}
    assert (g["u0"], g["u1"], g["ta"], g["tb"]) == (1.5, 2.5, 1.0, 3.2) and (g["frame_w"], g["frame_h"]) == (W, H)
    assert g["box_a"] == list(BOX) and g["box_b"] == list(BOX) and g["red"] == [[0.6, *BOX], [0.8, *BOX], [3.0, *BOX]]
    f = g["frames"]
    assert [x["t"] for x in f] == [t for t, _ in times] and [x["in"] for x in f] == [False] * 3 + [True] * 5 + [False] * 4
    assert f[0] == {"t": 1.0, "in": False, "f": list(BOX), "b": list(BOX), "a": list(BOX), "iou": 1.0}
    # 1.6 s: the forward run follows nothing, so nothing is agreed
    assert f[3] == {"t": 1.6, "in": True, "f": None, "b": list(BOX), "a": None, "iou": 0.0}
    # 1.8 s: agreed on track 5, which stood beside the red box; the rules' box is somewhere else
    assert f[4] == {"t": 1.8, "in": True, "f": list(BOX), "b": list(BOX), "a": list(BOX), "iou": 1.0,
                    "place": F.UNNAMED, "kept": True, "body": True, "rule": list(NEARBY)}
    # 2.0 s: the runs are in two places
    assert f[5] == {"t": 2.0, "in": True, "f": list(BOX), "b": list(FAR), "a": None, "iou": 0.0}
    # 2.2 s: agreed on track 6, which another person's activity lists and which stood beside the red box too
    assert f[6] == {"t": 2.2, "in": True, "f": list(BOX), "b": list(BOX), "a": list(BOX), "iou": 1.0,
                    "place": F.OTHERS_LIST, "kept": False, "body": True}
    # 2.4 s: agreed on track 8, which nobody named and which was never on screen with a red track
    # (the agreed box is around what BOTH runs take, not the forward run's wider box)
    assert f[7] == {"t": 2.4, "in": True, "f": [100, 200, 450, 600], "b": list(BOX), "a": list(BOX), "iou": 0.571,
                    "place": F.UNNAMED, "kept": True, "body": False}
    # 2.6 s: the shapes share pixels but overlap by less than half: no agreed box
    assert f[8] == {"t": 2.6, "in": False, "f": list(BOX), "b": list(NEARBY), "a": None, "iou": 0.429}
    text = json.dumps(keep)
    assert not re.search(r"\bP[A-Z]\b|p:P|https://|evidence/|url", text)      # no person, no key, no link
    # nothing is saved unless asked, and a hidden stretch is never saved
    scored(c, times, fwd, bwd)
    rec, c, times = hidden_setup()
    keep = []
    scored(c, times, [small(BOX)] * 6, [small(BOX)] * 6, keep)
    assert keep == []


def test_a_saved_box_is_in_the_track_files_picture_and_rounded():
    rec, c, times = beside_setup()
    keep = []
    T = F.Tally()
    m = mask((10, 20, 30, 60))
    F.score(c, times, [m] * 12, [m] * 12, lambda b: None if b is None else tuple(v * 10.04 for v in b), T, keep)
    assert keep[0]["frames"][4]["a"] == [100.4, 200.8, 301.2, 602.4] and keep[0]["frames"][4]["f"] == [100.4, 200.8, 301.2, 602.4]


def test_the_trial_saves_one_entry_for_each_followed_gap_and_follows_the_same_stretches(recording, tmp_path):
    keep = []
    T = run_trial(recording, tmp_path, keep=keep)
    (g,) = keep
    assert (g["what"], g["group"], g["how"], len(g["frames"])) == ("activity 1", "10-30 s", F.BOTH_HOLD, 101)
    assert sum(x["in"] for x in g["frames"]) == 95 and sum(x.get("kept", False) for x in g["frames"]) == 70
    assert Counter(x.get("place") for x in g["frames"] if x["in"]) == {F.NAMED_ME: 25, F.NAMED_OTHERS: 25, F.NO_TRACK: 45}
    assert g["red"][0][0] == 15.4 and g["red"][-1][0] == 44.4 and len(g["red"]) == 46 and g["red"][22][0] == 19.8
    assert g["box_a"] == list(BOX) and g["box_b"] == list(RIGHT_SIDE) and (g["ta"], g["tb"]) == (19.9, 40.0)
    # tracks 3 and 4 are never on screen with the red tracks 1 and 2: nothing is another body, all 70 kept frames stay
    assert T.same[("kept", F.BOTH_HOLD, "frames")] == 70 and T.same[("kept", F.BOTH_HOLD, "another body")] == 0
    assert T.same[(("10-30 s", "nobody near"), "one body")] == 70 and T.beside == []
    assert T.same[(F.NAMED_ME, "frames")] == 25 and T.same[(F.NAMED_OTHERS, "frames")] == 25
    # saving changes nothing that is counted
    plain = run_trial(recording, tmp_path)
    for name in ("n", "pop", "hid", "end", "mid", "place", "how", "far", "wit", "same"):
        assert getattr(T, name) == getattr(plain, name), name
    assert T.cases == plain.cases


def test_a_gap_beside_a_person_who_was_on_screen_with_the_red_track_is_caught_end_to_end(recording, tmp_path):
    # track 3 (on X inside the gap) is given a past: it stood at Y's place while the red track 1 was on X
    tracks = [t for t in TRACKS] + [(3, 10, 12, lambda t: Y_BOX, BLUE)]
    T = run_trial(recording, tmp_path, tracks=tracks_file(tracks=tracks), hidden_per_group=0)
    row = ("10-30 s", "nobody near")
    assert T.mid[(row, 0.5, "kept")] == 70 and T.mid[(row, "kept, both runs hold")] == 70
    assert T.same[(F.NAMED_ME, "another body")] == 25 and T.same[("kept", F.BOTH_HOLD, "another body")] == 25
    assert T.same[(row, "one body")] == 45 and len(T.beside) == 1 and "at 25.1 s into" in T.beside[0]


def test_table_s_gives_the_same_moment_test_and_the_seconds_without_another_body():
    T = F.Tally()
    T.pop.update({(F.BETWEEN, "3-10 s", False): 4, (F.BETWEEN, "3-10 s", False, "s"): 20.0,
                  (F.BETWEEN, "3-10 s", True): 2, (F.BETWEEN, "3-10 s", True, "s"): 10.0})
    a, b = ("3-10 s", "nobody near"), ("3-10 s", "someone near")
    T.end.update({(a, "gaps"): 2, (b, "gaps"): 1})
    T.mid.update({(a, "frames"): 40, (a, "kept, both runs hold"): 10, (b, "frames"): 10, (b, "kept, both runs hold"): 10})
    T.same.update({(a, "one body"): 8, (b, "one body"): 5,
                   (F.UNNAMED, "frames"): 30, (F.UNNAMED, "another body"): 4, (F.UNNAMED, F.BOTH_HOLD, "frames"): 20,
                   (F.UNNAMED, F.BOTH_HOLD, "another body"): 3, (F.OTHERS_LIST, "frames"): 9, (F.OTHERS_LIST, "another body"): 6,
                   (F.OTHERS_LIST, F.BOTH_HOLD, "frames"): 7, (F.OTHERS_LIST, F.BOTH_HOLD, "another body"): 5,
                   (F.NO_TRACK, "frames"): 50, (F.NO_TRACK, F.BOTH_HOLD, "frames"): 40,
                   ("kept", "frames"): 60, ("kept", "another body"): 4, ("kept", F.BOTH_HOLD, "frames"): 45,
                   ("kept", F.BOTH_HOLD, "another body"): 3, ("same person", "frames"): 2, ("same person", F.BOTH_HOLD, "frames"): 1})
    T.beside = [f"line {k}" for k in range(25)]
    text = text_of(T)
    s = text.index(next(line for line in text if line.startswith("S. The same-moment test")))
    assert text.index(next(line for line in text if line.startswith("L. By gap length"))) < s
    assert s < text.index(next(line for line in text if line.startswith("C. Cost")))
    cells = [re.split(r"\s{2,}", line.strip()) for line in text]
    head = next(k for k in range(s, len(text)) if cells[k][0] == "the agreed box sits on")
    assert cells[head][1:] == ["frames", "on another body", "both runs hold: frames", "both runs hold: on another body"]
    rows = {c[0]: c[1:] for c in cells[head + 1:head + 9]}
    assert list(rows) == [F.OWN, F.NAMED_ME, F.UNNAMED, F.NAMED_MIXED, F.OTHERS_LIST, F.NAMED_OTHERS, F.NO_TRACK,
                          "kept (a box would be drawn)"]
    assert rows[F.UNNAMED] == ["30", "4", "20", "3"] and rows[F.OTHERS_LIST] == ["9", "6", "7", "5"]
    assert rows[F.NO_TRACK] == ["50", "-", "40", "-"] and rows[F.OWN] == ["0", "0", "0", "0"]
    assert rows["kept (a box would be drawn)"] == ["60", "4", "45", "3"]
    same = next(line for line in text[s:] if "is now taken for this same person" in line)
    assert same.strip().endswith(": 2 (both runs hold: 1)")
    # seconds by length: nobody near 20 s x 10/40 and 8/40; someone near 10 s x 10/10 and 5/10
    by = next(k for k in range(s, len(text)) if cells[k][0] == "no red box for" and k > head)
    assert cells[by][1:] == ["only where both runs hold (as in L)", "and the track under the box is not another body"]
    rows = {c[0]: c[1:] for c in cells[by + 1:by + 10]}
    assert rows["3-10 s"] == ["15", "9"] and rows["1-3 s"] == ["-", "-"] and rows["all lengths"] == ["15 (50.0%)", "9 (30.0%)"]
    i = next(k for k in range(s, len(text)) if text[k].strip().startswith("gaps where a kept box sits on another body"))
    assert "(25; the first 20)" in text[i] and [x.strip() for x in text[i + 1:i + 21]] == [f"line {k}" for k in range(20)]
    assert text[i + 21].strip() == "" and text[i + 22].startswith("C. Cost")


def test_the_tables_before_s_do_not_change_with_the_new_counts():
    """The rerun is compared with the first run line by line: nothing the same-moment test counts may reach an older table."""
    T = F.Tally()
    before = text_of(T)
    T.same.update({(F.UNNAMED, "frames"): 30, (("3-10 s", "nobody near"), "one body"): 8, ("kept", "frames"): 5})
    T.beside = ["a line"]
    after = text_of(T)
    cut = lambda text: text[:text.index(next(line for line in text if line.startswith("S. The same-moment test")))]
    assert cut(before) == cut(after)
    x = lambda text: text[text.index(next(line for line in text if line.startswith("X. Cases"))):]
    assert x(before) == x(after)


# ----------------------------------------------------------------------- --save-boxes on the command line --
def test_save_boxes_is_refused_before_anything_is_made(tmp_path, capsys, monkeypatch):
    tok = tmp_path / "tok"
    tok.write_text("w" * 24)
    base = ["--token-file", str(tok), "--days", "2026-11-23", "--scratch", str(tmp_path / "s")]
    (tmp_path / "there.json").write_text("{}")
    (tmp_path / "half.json.part").write_text("{}")
    (tmp_path / "s2").mkdir()
    for path, more, said in ((tmp_path / "nowhere" / "b.json", [], "the folder for --save-boxes is not there"),
                             (tmp_path / "there.json", [], "is already there"),
                             (tmp_path / "half.json", [], "is already there"),
                             (tmp_path / "s" / "b.json", [], "inside the scratch directory"),
                             (tmp_path / "b.json", ["--stage", "made-up"], "--save-boxes goes with the trial stage")):
        with pytest.raises(SystemExit) as e:
            F.main(base + ["--save-boxes", str(path)] + more)
        assert e.value.code == 2 and said in capsys.readouterr().err, said
    # the scratch directory itself, when it exists and holds the wanted file's folder
    with pytest.raises(SystemExit):
        F.main(["--token-file", str(tok), "--days", "2026-11-23", "--scratch", str(tmp_path / "s2"),
                "--save-boxes", str(tmp_path / "s2" / "b.json")])
    assert "inside the scratch directory" in capsys.readouterr().err
    assert not (tmp_path / "s").exists() and (tmp_path / "there.json").read_text() == "{}"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["half.json.part", "s2", "there.json", "tok"]
    # both given from where the run was started
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        F.main(["--token-file", str(tok), "--days", "2026-11-23", "--scratch", "s2", "--save-boxes", "s2/b.json"])
    assert "inside the scratch directory" in capsys.readouterr().err
    # a run that stops at the facts of the box has followed nothing: no file
    monkeypatch.setattr(F, "facts", lambda args, scratch: [("a made-up fact", False, "")])
    assert F.main(base + ["--save-boxes", str(tmp_path / "ok.json")]) == 3
    assert "the numbers of" not in capsys.readouterr().out and not (tmp_path / "ok.json").exists()


def test_write_boxes_writes_a_private_file_once(tmp_path):
    import os
    import stat
    path = tmp_path / "b.json"
    size = F.write_boxes(path, {"format": F.BOXES_FORMAT, "stretches": [{"what": "activity 7"}]})
    assert json.loads(path.read_text()) == {"format": "follow_boxes 1", "stretches": [{"what": "activity 7"}]}
    assert size == path.stat().st_size and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b.json"]          # no half-written file stays
    with pytest.raises(FileExistsError):                                     # never over a file that is there
        F.write_boxes(path, {"format": F.BOXES_FORMAT, "stretches": []})
    assert json.loads(path.read_text())["stretches"] == [{"what": "activity 7"}]
    (tmp_path / "c.json.part").write_text("left by a run that was killed")
    with pytest.raises(FileExistsError):
        F.write_boxes(tmp_path / "c.json", {"stretches": []})
    assert not (tmp_path / "c.json").exists() and (tmp_path / "c.json.part").read_text() == "left by a run that was killed"
    old = os.umask(0o277)    # the mode does not come from the caller's mask
    try:
        F.write_boxes(tmp_path / "d.json", {"stretches": []})
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "d.json").stat().st_mode) == 0o600


def test_write_boxes_still_writes_where_hard_links_are_not_allowed(tmp_path, monkeypatch):
    import os

    def no_links(a, b):
        raise PermissionError("no hard links on this disk")

    monkeypatch.setattr(os, "link", no_links)
    F.write_boxes(tmp_path / "b.json", {"stretches": [1]})
    assert json.loads((tmp_path / "b.json").read_text()) == {"stretches": [1]}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b.json"]
    # and still never over a file that came meanwhile
    real = os.open

    def opened(path, *a, **k):
        fd = real(path, *a, **k)
        (tmp_path / "c.json").write_text("someone else's")
        return fd

    monkeypatch.setattr(os, "open", opened)
    with pytest.raises(FileExistsError):
        F.write_boxes(tmp_path / "c.json", {"stretches": [2]})
    assert (tmp_path / "c.json").read_text() == "someone else's" and not (tmp_path / "c.json.part").exists()


def test_main_writes_the_saved_numbers_after_the_report(tmp_path, monkeypatch, capsys):
    tok = tmp_path / "tok"
    tok.write_text("w" * 24)
    (tmp_path / "out").mkdir()
    seen = {}

    def fake_trial(*a, keep=None, **kw):
        seen["keep"] = keep
        if keep is not None:
            keep.append({"what": "activity 7"})

    monkeypatch.setattr(F, "trial", fake_trial)
    monkeypatch.chdir(tmp_path)
    args = ["--token-file", str(tok), "--days", "2026-11-23,2026-11-25", "--scratch", str(tmp_path / "s"), "--seed", "2",
            "--min-gap", "60", "--hide-lengths", "60,120"]
    follower = lambda scratch: ByColour()
    # a path given from where the run was started still means that place
    assert F.main(args + ["--save-boxes", "out/b.json"], make_follower=follower) == 0
    out = capsys.readouterr().out.strip().splitlines()
    data = json.loads((tmp_path / "out" / "b.json").read_text())
    assert out[-1] == "follow_trial: done (trial)"
    assert out[-3] == f"follow_trial: the numbers of 1 real gaps were written to b.json ({(tmp_path / 'out' / 'b.json').stat().st_size} bytes)"
    assert (data["format"], data["days"], data["seed"], data["facility"], data["exit_code"]) == (
        "follow_boxes 1", ["2026-11-23", "2026-11-25"], "2", 5, 0)
    assert data["flags"]["min_gap"] == 60.0 and data["flags"]["hide_lengths"] == [60.0, 120.0] and data["flags"]["fp32"] is False
    assert data["stretches"] == [{"what": "activity 7"}] and re.fullmatch(r"[0-9a-f]{32}", data["script_md5"])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["b.json"] and not (tmp_path / "s").exists()
    # not asked for: nothing is kept and nothing is written
    assert F.main(args, make_follower=follower) == 0
    assert seen["keep"] is None and "the numbers of" not in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["b.json"]
    # stopped by a signal in the middle: what was followed until then is written, with the run's exit code
    def stopped(*a, keep=None, **kw):
        keep.append({"what": "activity 8"})
        raise F.Stop()

    monkeypatch.setattr(F, "trial", stopped)
    assert F.main(args + ["--save-boxes", "out/f.json"], make_follower=follower) == 124
    out = capsys.readouterr().out
    data = json.loads((tmp_path / "out" / "f.json").read_text())
    assert data["exit_code"] == 124 and data["stretches"] == [{"what": "activity 8"}]
    assert "the numbers of 1 real gaps were written to f.json" in out and "follow_trial: done" not in out
    (tmp_path / "out" / "f.json").unlink()
    monkeypatch.setattr(F, "trial", fake_trial)
    # the file cannot be written: said, and the run does not end as done
    def no_room(path, data):
        raise OSError("no room")

    monkeypatch.setattr(F, "write_boxes", no_room)
    assert F.main(args + ["--save-boxes", "out/c.json"], make_follower=follower) == 7
    out = capsys.readouterr().out
    assert "the numbers of the real gaps could NOT be written (OSError)" in out and "follow_trial: done" not in out
    # something in the numbers that cannot be written as JSON: the same, and no half-written file stays
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(F, "trial", lambda *a, keep=None, **kw: keep.append({"what": {1, 2}}))
    assert F.main(args + ["--save-boxes", "out/d.json"], make_follower=follower) == 7
    assert "could NOT be written (TypeError)" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["b.json"]
    # the checksum is of the script that began the run: it is read at the start, not when the run ends
    def replaced_meanwhile(*a, keep=None, **kw):
        (tmp_path / "follow_trial_copy.py").write_text("x = 2\n")

    monkeypatch.setattr(F, "trial", replaced_meanwhile)
    monkeypatch.setattr(F, "__file__", "follow_trial_copy.py")
    (tmp_path / "follow_trial_copy.py").write_text("x = 1\n")
    assert F.main(args + ["--save-boxes", "out/e.json"], make_follower=follower) == 0
    import hashlib
    assert json.loads((tmp_path / "out" / "e.json").read_text())["script_md5"] == hashlib.md5(b"x = 1\n").hexdigest()



# ------------------------------------------------------------------------------- the command line --
def test_the_facts_stage_alone_checks_the_box_and_downloads_nothing(tmp_path, monkeypatch, capsys):
    import sys
    import types
    cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "a GPU")
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda, __version__="2.0"))
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(__version__="8.4.89"))
    monkeypatch.setitem(sys.modules, "timm", types.SimpleNamespace(__version__="1.0"))
    monkeypatch.setattr(F, "gpu_others", lambda floor: (0, 0))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tok").write_text("w" * 24)
    (tmp_path / "sam3.pt").write_bytes(b"x" * (3 << 20))
    args = ["--token-file", "tok", "--days", "2026-11-23", "--scratch", str(tmp_path / "s"), "--stage", "facts",
            "--min-free-gb", "0"]
    # a weights path given from where the run was started still means that file
    assert F.main(args + ["--weights", "sam3.pt"]) == 0
    out = capsys.readouterr().out
    assert "PASS  the SAM 3 weights file is there (3 MiB)" in out and out.strip().endswith("follow_trial: done (facts)")
    assert "PASS  torch, Ultralytics and timm import (2.0, 8.4.89, 1.0)" in out
    assert not (tmp_path / "s").exists() and __import__("os").getcwd() == str(tmp_path.resolve())
    # a busy GPU, a GPU that cannot be asked, and a missing weights file each stop the run there
    for change, said in ((lambda: monkeypatch.setattr(F, "gpu_others", lambda floor: (1, 9000)), "1 programs holding 9000 MiB"),
                         (lambda: monkeypatch.setattr(F, "gpu_others", lambda floor: None), "nvidia-smi could not say")):
        change()
        assert F.main(args + ["--weights", "sam3.pt"]) == 3
        out = capsys.readouterr().out
        assert f"FAIL  no other program is using the GPU ({said})" in out and "follow_trial: done" not in out
    monkeypatch.setattr(F, "gpu_others", lambda floor: (0, 0))
    assert F.main(args + ["--weights", "missing.pt"]) == 3
    assert "FAIL  the SAM 3 weights file is there" in capsys.readouterr().out
    monkeypatch.delitem(sys.modules, "timm")
    monkeypatch.setitem(sys.modules, "timm", None)             # an import of it now fails
    assert F.main(args + ["--weights", "sam3.pt"]) == 3
    assert "FAIL  torch, Ultralytics and timm import (ModuleNotFoundError)" in capsys.readouterr().out
    assert not (tmp_path / "s").exists()


def test_days_kept_for_the_final_reading_are_refused(tmp_path, capsys):
    tok = tmp_path / "tok"
    tok.write_text("w" * 24)
    for days in ("2026-11-29", "2026-11-23,2026-12-01"):
        with pytest.raises(SystemExit) as e:
            F.main(["--token-file", str(tok), "--days", days, "--scratch", str(tmp_path / "s")])
        assert e.value.code == 2
    assert "kept unread for the final reading" in capsys.readouterr().err
    assert not (tmp_path / "s").exists()


def test_a_scratch_directory_holding_a_strangers_file_is_left_alone(tmp_path, capsys):
    tok = tmp_path / "tok"
    tok.write_text("w" * 24)
    s = tmp_path / "s"
    s.mkdir()
    (s / "rec.mp4").write_bytes(b"left by a run that was killed")
    (s / "notes.txt").write_text("someone's")
    assert F.main(["--token-file", str(tok), "--days", "2026-11-23", "--scratch", str(s)]) == 5
    assert sorted(p.name for p in s.iterdir()) == ["notes.txt"]      # our own leftover is removed, the stranger's is not
    assert "1 files the trial did not write" in capsys.readouterr().out


def test_gpu_others_counts_other_programs_over_the_floor(monkeypatch):
    import os
    import subprocess

    def smi(out):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out, stderr=""))

    smi(f"111, 4000\n{os.getpid()}, 9000\n222, 300\n333, 600\n")
    assert F.gpu_others(500) == (2, 4600)
    smi("")
    assert F.gpu_others(500) == (0, 0)

    def gone(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", gone)
    assert F.gpu_others(500) is None
