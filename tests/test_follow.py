"""``follow`` (#80): the blue boxes keep exactly what the trial kept, only inside gaps, only for units nobody has answered, and
the page shows them only when they were written before the first answer. Made-up tracks and drawn pictures only: no real
person is here, and SAM 3 is not run (a follower that goes by colour stands in for it)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from vbb_reid_server import act, cli
from vbb_reid_server import follow as FW
from vbb_reid_server import link as L

import test_follow_trial as TT   # the trial's made-up world: the same recording, tracks and activities
from test_follow_trial import ACTS, DAY, S, URL, ByColour, Client, Served, recording  # noqa: F401 (recording: a fixture)

UNIT = f"5_{DAY}_73"
TRACKS_URL = URL + ".tracks.jsonl.gz"


# ------------------------------------------------------------------------------ the world --
def drawn_unit(root, acts=ACTS):
    """The activity check's unit for the made-up day, drawn by act-build itself."""
    act.build(Client(acts), root, 5, DAY, fetch={TRACKS_URL: TT.tracks_file()}.get, today=date(2026, 12, 10),
              log=lambda *_: None)
    return json.loads((Path(root) / "act" / UNIT / "frozen.json").read_text(encoding="utf-8"))


def run_build(root, recording, tmp_path, follower=None, tracks=None, acts=ACTS, open_video=None, days=(DAY,), **kw):
    logs = []
    files = {TRACKS_URL: tracks or TT.tracks_file()}
    written = FW.build(Client(acts), root, 5, list(days), kw.pop("make_follower", lambda s: follower or ByColour()),
                       fetch=files.get, open_video=open_video or (lambda u, r: Served(recording)), scratch=tmp_path / "scr",
                       log=logs.append, **kw)
    return written, logs


def follow_json(root):
    return json.loads((Path(root) / "act" / UNIT / FW.FILE).read_text(encoding="utf-8"))


def item_of(fz, activity_id):
    return next(it["i"] for it in fz["items"] if it["activity"]["activity_id"] == activity_id)


# ------------------------------------------------------------------------------ the build against the trial --
def test_the_build_keeps_exactly_the_boxes_the_trial_kept(recording, tmp_path):
    keep = []
    (tmp_path / "trial").mkdir()
    TT.run_trial(recording, tmp_path / "trial", keep=keep)
    (g,) = keep   # the trial's one gap: activity 1, 10-30 s, both runs hold, 70 boxes kept of 95 inside
    assert g["how"] == TT.F.BOTH_HOLD and sum(f.get("kept", False) for f in g["frames"]) == 70
    root = tmp_path / "verify"
    fz = drawn_unit(root)
    written, _ = run_build(root, recording, tmp_path)
    assert written == [root / "act" / UNIT / FW.FILE]
    data = follow_json(root)
    i = item_of(fz, "1")
    assert list(data["items"]) == [str(i)] and list(data["items"][str(i)]) == ["0"]
    entries = data["items"][str(i)]["0"]
    assert [e[0] for e in entries] == [f["t"] for f in g["frames"]]                      # every moment fed, in order
    assert {e[0]: e[1:] for e in entries if len(e) == 5} == {f["t"]: f["a"] for f in g["frames"] if f.get("kept") is True}
    assert data["counts"]["blue boxes"] == 70 and data["counts"]["gaps where both runs hold"] == 1
    assert data["counts"]["agreed boxes refused: on someone else's track"] == 25
    assert os.stat(root / "act" / UNIT / FW.FILE).st_mode & 0o777 == 0o444
    assert data["format"] == act.FOLLOW_FORMAT and data["settings"]["min_gap_s"] == 1.0 and data["settings"]["max_gap_s"] == 180.0
    assert sorted(p.name for p in (tmp_path / "scr").iterdir()) == []   # the recording is gone


def test_no_blue_box_is_ever_outside_a_gap(recording, tmp_path):
    root = tmp_path / "verify"
    fz = drawn_unit(root)
    run_build(root, recording, tmp_path)
    for i, parts in follow_json(root)["items"].items():
        for j, entries in parts.items():
            red = [b[0] for b in fz["items"][int(i)]["parts"][int(j)]["boxes"]]
            for e in entries:
                if len(e) == 5:
                    assert min(abs(e[0] - t) for t in red) > act.BOX_NEAR_S, e[0]   # no red box within 0.5 s: inside a gap


def test_the_page_draws_the_blue_boxes_of_a_unit_nobody_has_answered(recording, tmp_path):
    root = tmp_path / "verify"
    fz = drawn_unit(root)
    run_build(root, recording, tmp_path)
    A = act.ActStore(root)
    data = act.page_data(UNIT, fz, False, A.blue(UNIT))
    part = data["items"][item_of(fz, "1")]["parts"][0]
    assert data["has_blue"] is True and sum(len(e) == 5 for e in part["blue"]) == 70


# ------------------------------------------------------------------------------ which units --
def test_a_unit_already_answered_is_never_given_blue_boxes(recording, tmp_path):
    root = tmp_path / "verify"
    fz = drawn_unit(root)
    act.ActStore(root).save(UNIT, fz, {"i": 0, "answer": ["holding"], "list": act.ANSWER_LIST})
    written, logs = run_build(root, recording, tmp_path, make_follower=lambda s: pytest.fail("no follower is needed"))
    assert written == [] and not (root / "act" / UNIT / FW.FILE).exists()
    assert any("units already answered" in x for x in logs)


def test_a_unit_answered_and_then_unticked_still_counts_as_answered(recording, tmp_path):
    root = tmp_path / "verify"
    fz = drawn_unit(root)
    A = act.ActStore(root)
    A.save(UNIT, fz, {"i": 0, "answer": ["holding"], "list": act.ANSWER_LIST})
    A.save(UNIT, fz, {"i": 0, "answer": [], "list": act.ANSWER_LIST})  # the last tick taken back: no answer is left, but someone has answered
    written, logs = run_build(root, recording, tmp_path, make_follower=lambda s: pytest.fail("no follower is needed"))
    assert written == [] and any("units already answered" in x for x in logs)


def test_a_unit_answered_while_it_was_followed_gets_no_file(recording, tmp_path):
    root = tmp_path / "verify"
    fz = drawn_unit(root)

    class AnswersFirst(ByColour):
        calls = 0

        def follow(self, frames, box, reset=True):
            AnswersFirst.calls += 1
            if AnswersFirst.calls == 3:   # the self-test makes two calls; this is the first recording's
                act.ActStore(root).save(UNIT, fz, {"i": 0, "answer": ["holding"], "list": act.ANSWER_LIST})
            return super().follow(frames, box)

    written, logs = run_build(root, recording, tmp_path, follower=AnswersFirst())
    assert written == [] and not (root / "act" / UNIT / FW.FILE).exists() and any("answered meanwhile" in x for x in logs)


def test_a_unit_with_a_follow_file_is_not_followed_again(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)
    run_build(root, recording, tmp_path)
    written, logs = run_build(root, recording, tmp_path, make_follower=lambda s: pytest.fail("no follower is needed"))
    assert written == [] and any("nothing to follow" in x for x in logs)


def test_only_the_facility_and_days_asked_are_followed(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)
    for facility, days in ((3, [DAY]), (5, ["2026-11-26"])):
        written = FW.build(Client(), root, facility, days, lambda s: pytest.fail("no follower is needed"), log=lambda *_: None)
        assert written == []


# ------------------------------------------------------------------------------ what can go wrong --
def test_red_boxes_that_changed_since_the_draw_get_no_blue_box(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)
    written, _ = run_build(root, recording, tmp_path, tracks=TT.tracks_file(shift=0.05))   # the track file is not the drawn one
    data = follow_json(root)
    assert written and data["items"] == {} and data["counts"]["clip parts whose red boxes changed since the draw (no blue box)"] >= 1


def test_a_follower_that_fails_its_self_test_follows_nothing(recording, tmp_path):
    class Lost:
        def follow(self, frames, box):
            return [None] * len(frames)

    root = tmp_path / "verify"
    drawn_unit(root)
    with pytest.raises(RuntimeError, match="self-test"):
        run_build(root, recording, tmp_path, follower=Lost(), open_video=lambda u, r: pytest.fail("nothing is downloaded"))
    assert not (root / "act" / UNIT / FW.FILE).exists()


def test_a_scratch_folder_holding_strangers_stops_the_run(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)
    (tmp_path / "scr").mkdir()
    (tmp_path / "scr" / "notes.txt").write_text("x")
    with pytest.raises(RuntimeError, match="did not write"):
        run_build(root, recording, tmp_path, make_follower=lambda s: pytest.fail("no follower is made"))
    assert (tmp_path / "scr" / "notes.txt").exists()


def test_a_busy_gpu_follows_nothing_makes_no_follower_and_says_failed(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)
    with pytest.raises(RuntimeError, match="another program is using the GPU, or that cannot be told"):
        run_build(root, recording, tmp_path, busy=lambda: True, make_follower=lambda s: pytest.fail("no follower is made"))
    assert not (root / "act" / UNIT / FW.FILE).exists()


def test_out_of_time_leaves_the_unit_for_the_next_run(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)
    written, logs = run_build(root, recording, tmp_path, minutes=0)
    assert written == [] and any("out of time" in x for x in logs)
    written, _ = run_build(root, recording, tmp_path)   # the next run
    assert written


def test_a_recording_that_cannot_be_fetched_leaves_the_unit_for_the_next_run_and_says_failed(recording, tmp_path):
    def refuse(url, rng):
        raise OSError("https://secret.example refused")

    root = tmp_path / "verify"
    drawn_unit(root)
    logs = []
    with pytest.raises(RuntimeError, match=rf"1 units failed while being followed \({UNIT}\)") as e:
        FW.build(Client(), root, 5, [DAY], lambda s: ByColour(), fetch={TRACKS_URL: TT.tracks_file()}.get,
                 open_video=refuse, scratch=tmp_path / "scr", log=logs.append)
    assert not (root / "act" / UNIT / FW.FILE).exists() and any("could not be fetched (OSError)" in x for x in logs)
    assert not any("secret.example" in x for x in logs + [str(e.value)])
    written, _ = run_build(root, recording, tmp_path)   # the next run, with the recording served
    assert written


def test_a_recording_that_cannot_be_opened_leaves_the_unit_for_the_next_run_and_says_failed(recording, tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video" * 1000)
    root = tmp_path / "verify"
    drawn_unit(root)
    logs = []
    with pytest.raises(RuntimeError, match=rf"1 units failed while being followed \({UNIT}\)"):
        FW.build(Client(), root, 5, [DAY], lambda s: ByColour(), fetch={TRACKS_URL: TT.tracks_file()}.get,
                 open_video=lambda u, r: Served(junk), scratch=tmp_path / "scr", log=logs.append)
    assert not (root / "act" / UNIT / FW.FILE).exists() and any("could not be opened" in x for x in logs)


def test_a_day_whose_records_cannot_be_read_does_not_stop_the_other_units_but_says_failed(recording, tmp_path):
    acts = two_units(tmp_path / "verify")

    class C(Client):
        def pull_activities(self, facility, day):
            if day == DAY2:
                raise OSError("the backend is down for this day")
            return super().pull_activities(facility, day)

    logs = []
    with pytest.raises(RuntimeError, match=rf"1 units failed while being followed \({UNIT2}\)"):
        FW.build(C(), tmp_path / "verify", 5, [DAY, DAY2], lambda s: ByColour(), fetch={TRACKS_URL: TT.tracks_file()}.get,
                 open_video=lambda u, r: Served(recording), scratch=tmp_path / "scr", log=logs.append)
    assert (acts / UNIT / FW.FILE).exists() and not (acts / UNIT2 / FW.FILE).exists()
    assert not any("the backend is down" in x for x in logs)   # the kind of error only: a message may carry a link


def test_a_unit_drawn_before_first_visits_were_noted_is_never_given_blue_boxes(recording, tmp_path):
    root = tmp_path / "verify"
    fz = drawn_unit(root)
    assert fz["first_visit_noted"] is True   # what act-build draws now
    f = root / "act" / UNIT / "frozen.json"
    os.chmod(f, 0o644)
    f.write_text(json.dumps({k: v for k, v in fz.items() if k != "first_visit_noted"}), encoding="utf-8")   # an older draw
    written, logs = run_build(root, recording, tmp_path, make_follower=lambda s: pytest.fail("nothing to follow"))
    assert written == [] and any("units drawn before first visits were noted (never given blue boxes)" in x for x in logs)


def test_the_scratch_folder_is_closed_to_everyone_else(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)
    (tmp_path / "scr").mkdir(mode=0o755)
    os.chmod(tmp_path / "scr", 0o755)
    written, _ = run_build(root, recording, tmp_path)
    assert written and (tmp_path / "scr").stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("where", ["a link", "inside the root"])
def test_a_scratch_folder_that_is_a_link_or_inside_the_root_stops_the_run(recording, tmp_path, where):
    root = tmp_path / "verify"
    drawn_unit(root)
    if where == "a link":
        (tmp_path / "real").mkdir(mode=0o700)
        (tmp_path / "scr").symlink_to(tmp_path / "real")
        scratch = tmp_path / "scr"
    else:
        scratch = root / "scr"
    with pytest.raises(RuntimeError, match="the scratch folder is refused"):
        FW.build(Client(), root, 5, [DAY], lambda s: pytest.fail("no follower is made"),
                 fetch={TRACKS_URL: TT.tracks_file()}.get, open_video=lambda u, r: Served(recording), scratch=scratch,
                 log=lambda *_: None)


def test_a_second_run_on_the_same_scratch_folder_stops(recording, tmp_path):
    import fcntl
    root = tmp_path / "verify"
    drawn_unit(root)
    (tmp_path / "scr").mkdir(mode=0o700)
    held = os.open(tmp_path / "scr", os.O_RDONLY)
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)   # another follow-build
    try:
        with pytest.raises(RuntimeError, match="another follow-build is using the scratch folder"):
            run_build(root, recording, tmp_path, make_follower=lambda s: pytest.fail("no follower is made"))
    finally:
        os.close(held)
    written, _ = run_build(root, recording, tmp_path)   # the control: once it is let go, the run goes ahead
    assert written


def test_bytes_of_a_recording_left_out_for_its_size_count_toward_the_allowance(recording, tmp_path):
    acts = two_units(tmp_path / "verify")
    logs = []
    written = FW.build(Client(), tmp_path / "verify", 5, [DAY, DAY2], lambda s: ByColour(),
                       fetch={TRACKS_URL: TT.tracks_file()}.get, open_video=lambda u, r: Served(recording),   # no length
                       scratch=tmp_path / "scr", log=logs.append, max_file_bytes=1000, max_total_bytes=2000)
    assert (acts / UNIT2 / FW.FILE).exists() and not (acts / UNIT / FW.FILE).exists() and len(written) == 1
    assert any("out of download allowance: 1 units left" in x for x in logs)


def test_the_download_allowance_is_kept(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)
    written, logs = run_build(root, recording, tmp_path, max_total_bytes=0)
    assert written == [] and any("download allowance" in x for x in logs)


# ------------------------------------------------------------------------------ the decision, one rule at a time --
W2, H2 = 200, 100
A_BOX, M_BOX, B_BOX = (10, 10, 40, 90), (80, 10, 110, 90), (150, 10, 180, 90)


def m(box):
    k = np.zeros((H2, W2), bool)
    k[box[1]:box[3], box[0]:box[2]] = True
    return k


def rec_with(tracks=None, names=(), listers=None, lines=11):
    """Frame lines every 0.2 s; ``tracks``: track id -> its box on every line."""
    frames = [{"ts": S + k * 0.2, "t": round(k * 0.2, 3),
               "people": [{"track_id": tid, "box": list(b), "missed": 0} for tid, b in (tracks or {}).items()]}
              for k in range(lines)]
    tr = L.Tracks(frames, W2, H2)
    vt = [f["t"] for f in tr.frames]
    r = FW.Rec("73", "u", S, {"frames": frames, "w": W2, "h": H2}, tr, {t: set(p) for t, p in names}, vt,
               sorted((v, i) for i, v in enumerate(vt)))
    for tid, who in (listers or {}).items():
        r.listers[tid] |= set(who)
    return r


TIMES = [(round(k * 0.2, 3), k) for k in range(11)]


def gap(u0=0.1, u1=1.9, person="PA"):
    return FW.Gap(0, 0, u0, u1, 0.0, 0, A_BOX, 2.0, 10, B_BOX, "p:PA", person)


def runs(mid=M_BOX, bmid=None, f0=A_BOX, flast=B_BOX, b0=A_BOX, blast=B_BOX):
    fwd = [m(f0) if f0 else None] + [m(mid)] * 9 + [m(flast) if flast else None]
    bwd = [m(b0) if b0 else None] + [m(bmid or mid)] * 9 + [m(blast) if blast else None]
    return fwd, bwd


def decide(rec=None, g=None, **kw):
    n = Counter()
    fwd, bwd = runs(**kw)
    return FW.decide(rec or rec_with(), g or gap(), TIMES, fwd, bwd, lambda b: b, n), n


def boxed(entries):
    return {e[0]: tuple(e[1:]) for e in entries if len(e) == 5}


def test_both_runs_holding_keep_the_agreed_box_inside_the_gap():
    out, n = decide()
    assert [e[0] for e in out] == [t for t, _ in TIMES]
    assert boxed(out) == {t: tuple(float(v) for v in M_BOX) for t, _ in TIMES[1:-1]}
    assert len(out[0]) == 1 and len(out[-1]) == 1   # the starting boxes are not blue
    assert n["blue boxes"] == 9 and n["gaps where both runs hold"] == 1


@pytest.mark.parametrize("which", [dict(f0=B_BOX), dict(flast=A_BOX), dict(blast=A_BOX), dict(b0=B_BOX), dict(flast=None)])
def test_a_run_that_does_not_start_on_its_box_or_end_on_the_other_gives_nothing(which):
    out, n = decide(**which)
    assert out == [] and n["gaps where a run does not hold (no blue box)"] == 1 and n["blue boxes"] == 0


def test_the_runs_must_agree_at_half():
    out, _ = decide(bmid=(91, 10, 121, 90))   # 19 of 41 columns shared: 0.46
    assert boxed(out) == {}
    out, _ = decide(bmid=(90, 10, 120, 90))   # 20 of 40: 0.5, kept, around the shared pixels
    assert set(boxed(out).values()) == {(90.0, 10.0, 110.0, 90.0)}


def test_only_moments_strictly_inside_the_gap_are_blue():
    out, _ = decide(g=gap(u0=0.4, u1=1.6))
    assert sorted(boxed(out)) == [0.6, 0.8, 1.0, 1.2, 1.4]


def test_a_box_on_a_track_another_persons_activity_lists_is_refused_unless_this_person_lists_it_too():
    out, n = decide(rec=rec_with({7: M_BOX}, listers={7: {"p:PB"}}))
    assert boxed(out) == {} and n["agreed boxes refused: on someone else's track"] == 9
    out, _ = decide(rec=rec_with({7: M_BOX}, listers={7: {"p:PB", "p:PA"}}))
    assert len(boxed(out)) == 9


def test_a_box_on_a_track_the_board_named_only_as_others_is_refused():
    out, _ = decide(rec=rec_with({7: M_BOX}, names=[(7, {"PB"})]))
    assert boxed(out) == {}
    for names, person in (([(7, {"PB", "PA"})], "PA"), ([(7, {"PA"})], "PA"), ([(7, {"PB"})], None), ([], "PA")):
        out, _ = decide(rec=rec_with({7: M_BOX}, names=names), g=gap(person=person))
        assert len(boxed(out)) == 9, (names, person)


def test_a_track_counts_as_under_the_box_only_at_half_overlap():
    out, _ = decide(rec=rec_with({7: (95, 10, 125, 90)}, listers={7: {"p:PB"}}))   # overlap 15 of 45 columns
    assert len(boxed(out)) == 9


def test_a_box_over_two_board_tracks_is_refused():
    big = (60, 10, 140, 90)
    out, n = decide(mid=big, rec=rec_with({7: (62, 12, 95, 88), 8: (105, 12, 138, 88)}))
    assert boxed(out) == {} and n["agreed boxes refused: over two board tracks"] == 9
    out, _ = decide(mid=big, rec=rec_with({7: (62, 12, 95, 88), 8: (125, 12, 158, 88)}))   # one is half outside
    assert len(boxed(out)) == 9


def test_a_stray_speck_does_not_stretch_the_box():
    fwd, bwd = runs()
    speck = m(M_BOX)
    speck[5, 195] = True
    fwd[5], bwd[5] = speck, speck
    n = Counter()
    out = FW.decide(rec_with(), gap(), TIMES, fwd, bwd, lambda b: b, n)
    assert boxed(out)[TIMES[5][0]] == tuple(float(v) for v in M_BOX)


# ------------------------------------------------------------------------------ the gaps --
def part_rec(spec, end=20):
    """A recording's track file, 10 lines a second: spec = (track id, from, to, box[, predicted from[, predicted until]])."""
    def missed(x, t):
        return 1 if (len(x) > 4 and x[4] is not None and t >= x[4]) or (len(x) > 5 and t < x[5]) else 0

    frames = [{"ts": S + k / 10, "t": round(k / 10, 3), "people": [
        {"track_id": x[0], "box": list(x[3]), "missed": missed(x, k / 10)}
        for x in spec if x[1] <= k / 10 < x[2]]} for k in range(end * 10 + 1)]
    raw = {"frames": frames, "w": 1280, "h": 720}
    tr = L.Tracks(frames, 1280, 720)
    vt = [f["t"] for f in tr.frames]
    return FW.Rec("73", "u", S, raw, tr, {}, vt, sorted((v, i) for i, v in enumerate(vt)))


def gaps_of(rec, last, tracks, frozen=None):
    a = {"start": S + 1, "last": S + last, "actor_key": "p:PA", "person_id": "PA"}
    seen = {t: S + s for t, s in tracks}
    lo, hi = S - 4, S + last + 5
    boxes = act._boxes(rec.raw, rec.start, seen, lo, hi) if frozen is None else frozen
    n = Counter()
    return FW.part_gaps(a, rec, seen, lo, hi, False, boxes, n, 0, 0), n


@pytest.mark.parametrize("second_from, followed", [(11.8, False), (12.0, True), (190.8, True), (191.1, False)])
def test_gaps_of_1_to_180_seconds_are_followed(second_from, followed):
    """Owner 2026-12-16: "fill gaps up to 3 min". The gap is ``second_from`` - 10.9 s: the last red box before it is at
    9.9 s, and a red box covers the page's 0.5 s on each side."""
    rec = part_rec([(1, 0, 10, (100, 200, 300, 600)), (2, second_from, second_from + 5, (100, 200, 300, 600))],
                   end=int(second_from) + 6)
    gaps, n = gaps_of(rec, second_from + 4, [(1, 1), (2, second_from)])
    assert len(gaps) == (1 if followed else 0), [g.u1 - g.u0 for g in gaps]
    if not followed:
        assert n["gaps under 1 s or over 180 s (not followed)"] == 1


@pytest.mark.parametrize("predicted_from, followed", [(8.5, True), (7.0, False)])
def test_a_gap_starts_only_from_a_measured_red_box_at_most_2_seconds_before_it(predicted_from, followed):
    rec = part_rec([(1, 0, 10, (100, 200, 300, 600), predicted_from), (2, 15, 20, (100, 200, 300, 600))])
    gaps, n = gaps_of(rec, 19, [(1, 1), (2, 15)])
    assert len(gaps) == (1 if followed else 0)
    if followed:
        assert gaps[0].ta == 8.4 and gaps[0].tb == 15.0
    else:
        assert n["gaps with no measured red box within 2 s of an end (not followed)"] == 1


def test_a_part_whose_red_boxes_differ_from_the_frozen_ones_has_no_gap():
    rec = part_rec([(1, 0, 10, (100, 200, 300, 600)), (2, 15, 20, (100, 200, 300, 600))])
    frozen = act._boxes(rec.raw, rec.start, {1: S + 1, 2: S + 15}, S - 4, S + 24)
    frozen[3] = [frozen[3][0], 101, 200, 300, 600]
    gaps, n = gaps_of(rec, 19, [(1, 1), (2, 15)], frozen=frozen)
    assert gaps is None and n["clip parts whose red boxes changed since the draw (no blue box)"] == 1


# ------------------------------------------------------------------------------ the page --
def unit_on_disk(root, follow=None, log_lines=None, marks=None):
    d = Path(root) / "act" / UNIT
    d.mkdir(parents=True)
    (d / "frozen.json").write_text(json.dumps({"day": DAY, "items": []}), encoding="utf-8")
    if follow is not None:
        (d / FW.FILE).write_text(json.dumps(follow), encoding="utf-8")
    if marks is not None:
        (d / "act_marks.json").write_text(json.dumps(marks), encoding="utf-8")
    if log_lines is not None:
        (d / "act_marks.log").write_text("".join(json.dumps(x) + "\n" for x in log_lines), encoding="utf-8")
    return act.ActStore(root)


BLUE = {"format": act.FOLLOW_FORMAT, "written_at": 1000, "items": {"0": {"0": [[1.0, 1, 2, 3, 4]]}}}


def test_blue_boxes_are_shown_only_when_written_before_the_first_answer(tmp_path):
    cases = [(None, None, True),                                                          # nobody has answered
             ([{"at": 1001, "i": 0, "answer": "holding"}], {"answers": {"0": "holding"}}, True),
             ([{"at": 999, "i": 0, "answer": "holding"}, {"at": 1005, "done": True}], {"answers": {"0": "holding"}}, False),
             ([{"at": 1000, "i": 0, "answer": "holding"}], {"answers": {"0": "holding"}}, False),   # the same second
             (None, {"answers": {"0": "holding"}}, False),                                # answers with no log
             (["not json"], {"answers": {"0": "holding"}}, False)]                         # a log with no time in it
    for k, (log, marks, shown) in enumerate(cases):
        A = unit_on_disk(tmp_path / str(k), BLUE, log, marks)
        assert (A.blue(UNIT) is not None) is shown, k


@pytest.mark.parametrize("bad", [{"format": "act_follow 2"}, {"written_at": "1000"}, {"items": []}])
def test_a_follow_file_of_another_shape_is_not_shown(tmp_path, bad):
    A = unit_on_disk(tmp_path, {**BLUE, **bad})
    assert A.blue(UNIT) is None


def test_the_page_takes_only_well_formed_blue_entries():
    fz = {"day": DAY, "items": [{"i": 0, "parts": [{"clip_from": 0, "clip_to": 9, "boxes": [], "video_url": "x"}]}]}
    blue = {"0": {"0": [[1.0], [1.2, 1, 2, 3, 4], [1.4, 1, 2, 3], ["1.6"], "x", [1.8, 1, 2, 3, True]]}}
    d = act.page_data(UNIT, fz, False, blue)
    assert d["items"][0]["parts"][0]["blue"] == [[1.0], [1.2, 1, 2, 3, 4]] and d["has_blue"] is True
    assert act.page_data(UNIT, fz, False, {"0": {"0": [[1.0]]}})["has_blue"] is False


def test_the_results_say_whether_blue_boxes_were_shown(tmp_path):
    fz = {"day": DAY, "did": "73", "items": []}
    mk = {"answers": {}, "done": True}
    assert "shown on this unit" in act.results_html(UNIT, fz, mk, True)
    assert "not shown on this unit" in act.results_html(UNIT, fz, mk, False)


PLAYER_NODE = shutil.which("node")
needs_node = pytest.mark.skipif(PLAYER_NODE is None, reason="node is not installed")


def _player(tmp_path, blue, probes):
    fz = {"day": DAY, "items": [{"i": 0, "parts": [{"video_url": "v", "clip_from": 95, "clip_to": 120, "frame_w": 1920,
                                                    "frame_h": 1080, "no_box": False,
                                                    "boxes": [[99.5, 1, 2, 3, 4], [115.5, 5, 6, 7, 8]]}]}]}
    data = act.page_data(UNIT, fz, False, blue)
    script = tmp_path / "player.js"
    script.write_text(act.night_html(data).split("<script>", 1)[1].rsplit("</script>", 1)[0], encoding="utf-8")
    out = subprocess.run([PLAYER_NODE, str(Path(__file__).with_name("player_harness.js")), str(script), "boxes",
                          json.dumps(probes)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@needs_node
def test_the_player_draws_the_blue_box_only_near_a_kept_moment(tmp_path):
    blue = {"0": {"0": [[99.9], [100.1, 50, 20, 150, 220], [100.3], [101.0, 10, 20, 110, 220]]}}
    probes = ["99.5", "99.85", "100.1", "100.25", "100.65", "101.29", "101.31", "110"]
    out = _player(tmp_path, blue, probes)
    colours = {t: sorted({c for c, _ in out["at_" + t]}) for t in probes}
    assert colours["99.85"] == ["#ef4444", "rgba(0,0,0,0.85)"]   # red shows; the nearest blue moment, 99.9, keeps nothing
    assert colours["99.5"] == ["#ef4444", "rgba(0,0,0,0.85)"]                 # red, with its dark edge; no blue (99.9 is bare)
    assert "#3b82f6" in colours["100.1"]
    assert "#3b82f6" not in colours["100.25"]                                  # nearest is 100.3, which keeps nothing
    assert colours["100.65"] == [] and "#3b82f6" in colours["101.29"]         # 101.0 is 0.29 s away
    assert colours["101.31"] == [] and colours["110"] == []                    # over 0.3 s from a kept moment, over 0.5 from red
    assert out["bluenote_hidden"] is False


@needs_node
def test_the_blue_note_stays_hidden_without_blue_boxes(tmp_path):
    out = _player(tmp_path, None, ["99.5"])
    assert out["bluenote_hidden"] is True and "#ef4444" in {c for c, _ in out["at_99.5"]}


# ------------------------------------------------------------------------------ the command --
def _args(tmp_path, *more):
    tok = tmp_path / "tok"
    tok.write_text("w" * 24)
    return cli.build_parser().parse_args(["follow-build", "--backend", "https://b/api", "--token-file", str(tok),
                                          "--facility", "5", "--day", DAY, "--root", str(tmp_path / "verify"),
                                          "--scratch", str(tmp_path / "scr"), *more])


@pytest.fixture
def no_network(monkeypatch, recording):
    class C(Client):
        def __init__(self, backend, token):
            super().__init__()

        def redact(self, s):
            return s.replace("w" * 24, "***")

    monkeypatch.setattr("vbb_reid_server.api.BackendClient", C)
    monkeypatch.setattr(act, "default_fetch", {TRACKS_URL: TT.tracks_file()}.get)
    monkeypatch.setattr(act, "default_open_video", lambda u, r: Served(recording))


def test_follow_build_writes_the_units_of_the_day_asked(tmp_path, no_network):
    drawn_unit(tmp_path / "verify")
    cli.cmd_follow_build(_args(tmp_path), make_follower=lambda s: ByColour(), busy=lambda: False)
    assert (tmp_path / "verify" / "act" / UNIT / FW.FILE).exists()


def test_follow_build_says_failed_when_the_self_test_fails(tmp_path, no_network):
    class Lost:
        def follow(self, frames, box):
            return [None] * len(frames)

    drawn_unit(tmp_path / "verify")
    with pytest.raises(SystemExit, match=r"^\[follow-build\] FAILED: RuntimeError: the follower failed its self-test"):
        cli.cmd_follow_build(_args(tmp_path), make_follower=lambda s: Lost(), busy=lambda: False)


def test_follow_build_stopped_by_a_signal_cleans_up_and_says_so(tmp_path, no_network):
    class Stops(ByColour):
        calls = 0

        def follow(self, frames, box, reset=True):
            Stops.calls += 1
            if Stops.calls == 3:
                raise FW.Stop()
            return super().follow(frames, box)

    drawn_unit(tmp_path / "verify")
    with pytest.raises(SystemExit, match="stopped by a signal"):
        cli.cmd_follow_build(_args(tmp_path), make_follower=lambda s: Stops(), busy=lambda: False)
    assert list((tmp_path / "scr").iterdir()) == [] and not (tmp_path / "verify" / "act" / UNIT / FW.FILE).exists()


def test_back_goes_only_with_auto(tmp_path, no_network):
    with pytest.raises(SystemExit, match="--back goes with --day auto"):
        cli.cmd_follow_build(_args(tmp_path, "--back", "3"), make_follower=lambda s: ByColour(), busy=lambda: False)


def test_follow_build_makes_the_trials_follower_by_default(tmp_path, no_network, monkeypatch):
    """Without a stand-in, the command follows with the trial's follower (Ultralytics' SAM 3, owner 2026-12-09), given the
    command's weights and picture size, half precision and the scratch folder."""
    from vbb_reid_server import follow_trial
    made, got = [], []
    monkeypatch.setattr(follow_trial, "Sam3Follower", lambda *a: made.append(a) or "the trial's follower")
    monkeypatch.setattr(FW, "build", lambda client, root, facility, days, make_follower, **kw:
                        got.append(make_follower(kw["scratch"])))
    args = _args(tmp_path)
    cli.cmd_follow_build(args, busy=lambda: False)
    assert got == ["the trial's follower"]
    assert made == [(args.weights, args.imgsz, True, tmp_path / "scr")]


# ------------------------------------------------------------------------------ through the page's own route --
class _H:
    """Stands in for the page server's request handler."""

    def __init__(self):
        self.code = self.body = None

    def _send(self, code, body, ctype):
        self.code, self.body = code, body

    def _json(self, code, obj):
        self.code, self.body = code, json.dumps(obj).encode()


def test_the_unit_page_and_its_results_carry_the_blue_boxes_shown(recording, tmp_path):
    root = tmp_path / "verify"
    fz = drawn_unit(root)
    run_build(root, recording, tmp_path, now=1_000_000)   # written well before anyone answers (a tie would hide them)
    A = act.ActStore(root)
    h = _H()
    act.handle_get(h, A, ["act", UNIT])
    data = json.loads(h.body.decode().split("const D = ", 1)[1].split(";\n", 1)[0])
    assert data["has_blue"] is True
    assert sum(len(e) == 5 for p in data["items"][item_of(fz, "1")]["parts"] for e in p["blue"]) == 70
    A.save(UNIT, fz, {"done": True})
    h = _H()
    act.handle_get(h, A, ["act", UNIT, "results"])
    assert h.code == 200 and b"Blue boxes (SAM 3 following the person where the red box is missing): shown on this unit" in h.body


# ------------------------------------------------------------------------------ the board's names over a tracker run --
def _two_recordings(run_b):
    import gzip

    def tf(run, with_name):
        lines = [{"kind": "header", "frame_w": 1280, "frame_h": 720, "tracker_run": run}]
        lines += [{"kind": "frame", "ts": S + k, "t": float(k), "people": [{"track_id": 7, "box": [1, 2, 30, 40], "missed": 0}]}
                  for k in range(10)]
        if with_name:
            lines.append({"kind": "identity", "track_id": 7, "identity_state": "known", "person_id": "PB"})
        return gzip.compress("\n".join(json.dumps(x) for x in lines).encode())

    base = f"{act.IMAGE_PREFIX}evidence/73/{DAY}/"
    media = [{"did": "73", "kind": "footage", "camera": "wide", "url": base + f"{s}.mp4", "session_id": s,
              "start_ts_wall": S, "end_ts_wall": S + 10} for s in ("a", "b")]
    media += [{"did": "73", "kind": "tracks", "camera": "wide", "url": base + f"{s}.tracks.jsonl.gz", "session_id": s}
              for s in ("a", "b")]
    files = {base + "a.tracks.jsonl.gz": tf("run1", True), base + "b.tracks.jsonl.gz": tf(run_b, False)}
    acts = [{"activity_id": "1", "did": "73", "camera": "wide", "actor_key": "p:PA", "person_id": "PA", "start": S + 1,
             "last": S + 8, "tracks": [[7, S + 1]]}]

    class C:
        def pull_activities(self, f, d):
            return acts

        def pull_media(self, f, d):
            return media

    day = FW.Day(C(), 5, DAY, files.get, log=lambda *_: None)
    # the activity is played from one of the two; read the other through the day as follow-build does
    return day, {s: day.rec("73", day.meta("73", base + f"{s}.mp4")) for s in ("a", "b")}


def test_the_boards_names_count_over_its_whole_tracker_run_as_in_the_trial():
    _, recs = _two_recordings("run1")
    assert recs["b"].names.get(7) == {"PB"}            # named in recording a, same tracker run
    _, recs = _two_recordings("run2")
    assert not recs["b"].names.get(7)                  # another run: track 7 there is another track


# ------------------------------------------------------------------------------ review 2026-12-06 --
DAY2 = "2026-11-28"
UNIT2 = f"5_{DAY2}_73"


def two_units(root):
    """The made-up day drawn twice, as two units (the fake backend serves the same recording for any day)."""
    for d in (DAY, DAY2):
        act.build(Client(), root, 5, d, fetch={TRACKS_URL: TT.tracks_file()}.get, today=date(2026, 12, 10),
                  log=lambda *_: None)
    return Path(root) / "act"


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_a_listed_track_the_trial_left_out_gives_its_part_no_blue_box():
    # track 3 is listed as seen at 2 s but is on screen only from 8 s: link refuses it (refusal 6), the page draws it
    rec = part_rec([(1, 0, 5, (100, 200, 300, 600)), (3, 8, 9, (700, 200, 900, 600)), (2, 15, 20, (100, 200, 300, 600))])
    gaps, n = gaps_of(rec, 19, [(1, 1), (3, 2), (2, 15)])
    assert gaps is None and n["clip parts where the page draws a listed track the trial left out (no blue box)"] == 1
    gaps, _ = gaps_of(rec, 19, [(1, 1), (3, 8), (2, 15)])    # the control: listed when it was on screen
    assert gaps is not None


def test_opening_a_units_page_notes_it_once_and_blue_boxes_written_later_are_never_shown(recording, tmp_path):
    root = tmp_path / "verify"
    fz = drawn_unit(root)
    A = act.ActStore(root)
    act.handle_get(_H(), A, ["act", UNIT])                   # opened before any blue box exists
    first = A.opened_at(UNIT)
    act.handle_get(_H(), A, ["act", UNIT])
    assert first is not None and A.opened_at(UNIT) == first and A.first_answer_at(UNIT) is None
    written, logs = run_build(root, recording, tmp_path, make_follower=lambda s: pytest.fail("no follower is needed"))
    assert written == [] and any("units already opened" in x for x in logs)
    # a file that turned up anyway (written by hand, say) is not shown either
    (root / "act" / UNIT / FW.FILE).write_text(json.dumps({**BLUE, "written_at": first + 5}), encoding="utf-8")
    assert A.blue(UNIT) is None
    (root / "act" / UNIT / FW.FILE).chmod(0o644)
    (root / "act" / UNIT / FW.FILE).write_text(json.dumps({**BLUE, "written_at": first - 5}), encoding="utf-8")
    assert A.blue(UNIT) is not None                          # the control: written before the first visit
    assert fz


def test_a_unit_opened_while_it_was_followed_gets_no_file(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)

    class OpensFirst(ByColour):
        calls = 0

        def follow(self, frames, box, reset=True):
            OpensFirst.calls += 1
            if OpensFirst.calls == 3:
                act.ActStore(root).mark_opened(UNIT)
            return super().follow(frames, box)

    written, logs = run_build(root, recording, tmp_path, follower=OpensFirst())
    assert written == [] and any("opened meanwhile" in x for x in logs)


def test_an_allowance_nearly_used_still_finishes_the_recording_begun(recording, tmp_path):
    root = tmp_path / "verify"
    drawn_unit(root)
    written, _ = run_build(root, recording, tmp_path, max_total_bytes=1000)
    assert written and follow_json(root)["counts"]["blue boxes"] == 70


def test_the_runs_first_unit_keeps_what_was_followed_when_time_runs_out(recording, tmp_path):
    acts = two_units(tmp_path / "verify")
    clock = Clock()
    files = {TRACKS_URL: TT.tracks_file()}

    def fetch(url):   # reading the first unit's day takes the whole hour
        clock.t = 10 ** 6
        return files[url]

    logs = []
    written = FW.build(Client(), tmp_path / "verify", 5, [DAY, DAY2], lambda s: ByColour(), fetch=fetch,
                       open_video=lambda u, r: Served(recording), scratch=tmp_path / "scr", log=logs.append, clock=clock)
    assert written == [acts / UNIT2 / FW.FILE] and not (acts / UNIT / FW.FILE).exists()
    data = json.loads((acts / UNIT2 / FW.FILE).read_text(encoding="utf-8"))
    assert data["items"] == {} and data["counts"]["gaps not followed: out of time (the run's first unit keeps what was followed)"] == 1


def test_a_later_unit_out_of_time_is_left_for_the_next_run(recording, tmp_path):
    acts = two_units(tmp_path / "verify")
    clock = Clock()
    files = {TRACKS_URL: TT.tracks_file()}
    days_read = []

    def fetch(url):   # the second unit's day is read after the hour has gone
        days_read.append(url)
        if len(days_read) > 1:
            clock.t = 10 ** 6
        return files[url]

    written = FW.build(Client(), tmp_path / "verify", 5, [DAY, DAY2], lambda s: ByColour(), fetch=fetch,
                       open_video=lambda u, r: Served(recording), scratch=tmp_path / "scr", log=lambda *_: None, clock=clock)
    assert written == [acts / UNIT2 / FW.FILE] and not (acts / UNIT / FW.FILE).exists()
    assert json.loads((acts / UNIT2 / FW.FILE).read_text(encoding="utf-8"))["counts"]["blue boxes"] == 70


def test_the_deadline_is_kept_between_gaps(recording, tmp_path):
    fz = drawn_unit(tmp_path / "verify")
    day = FW.Day(Client(), 5, DAY, {TRACKS_URL: TT.tracks_file()}.get)
    it = fz["items"][item_of(fz, "1")]
    a = it["activity"]
    (rec_m, lo, hi, lo_open), = act._spans(a, [day.meta("73", it["parts"][0]["video_url"])])
    rec = day.rec("73", rec_m)
    gaps = FW.part_gaps(a, rec, act._seen(a), lo, hi, lo_open, it["parts"][0]["boxes"], Counter(), it["i"], 0)
    assert len(gaps) == 1
    clock = Clock()

    class Slow(ByColour):   # each run takes the whole hour
        def follow(self, frames, box, reset=True):
            clock.t += 3600
            return super().follow(frames, box)

    handled, blue = [], {}
    state = FW.follow_recording(rec, gaps * 2, recording, Slow(), 1008, Counter(), blue, 3600.0, clock, handled)
    assert state == "time" and handled == gaps and len(blue) == 1   # the first gap followed, the second never begun


def test_one_units_error_does_not_stop_the_others_but_the_run_says_failed(recording, tmp_path):
    acts = two_units(tmp_path / "verify")

    class FailsOnce(ByColour):
        calls = 0

        def follow(self, frames, box, reset=True):
            FailsOnce.calls += 1
            if FailsOnce.calls == 3:   # the first unit's first gap
                raise RuntimeError("out of memory")
            return super().follow(frames, box)

    with pytest.raises(RuntimeError, match=r"1 units failed while being followed \(5_2026-11-28_73\)"):
        run_build(tmp_path / "verify", recording, tmp_path, follower=FailsOnce(), days=(DAY, DAY2))
    assert (acts / UNIT / FW.FILE).exists() and not (acts / UNIT2 / FW.FILE).exists()


def test_a_gpu_taken_mid_run_keeps_what_was_written_and_says_failed(recording, tmp_path):
    acts = two_units(tmp_path / "verify")
    calls = []

    def busy():
        calls.append(1)
        return len(calls) >= 3   # free at the start and for the first unit, taken for the second

    with pytest.raises(RuntimeError, match="another program started using the GPU"):
        run_build(tmp_path / "verify", recording, tmp_path, busy=busy, days=(DAY, DAY2))
    assert (acts / UNIT2 / FW.FILE).exists() and not (acts / UNIT / FW.FILE).exists()


def test_results_say_shown_only_when_a_blue_box_would_be_drawn():
    assert act.has_blue({"0": {"0": [[1.0, 1, 2, 3, 4]]}}) is True
    assert act.has_blue({"0": {"0": [[1.0], [1.2]]}}) is False and act.has_blue({}) is False and act.has_blue(None) is False


# ------------------------------------------------------------------------------ break-test gaps, 2026-12-06 --
@pytest.mark.parametrize("measured_from, followed", [(16.5, True), (17.5, False)])
def test_a_gap_ends_only_on_a_measured_red_box_at_most_2_seconds_after_it(measured_from, followed):
    rec = part_rec([(1, 0, 10, (100, 200, 300, 600)), (2, 15, 20, (100, 200, 300, 600), None, measured_from)])
    gaps, n = gaps_of(rec, 19, [(1, 1), (2, 15)])
    assert len(gaps) == (1 if followed else 0)
    if followed:
        assert gaps[0].tb == measured_from
    else:
        assert n["gaps with no measured red box within 2 s of an end (not followed)"] == 1


def test_a_run_ending_a_third_on_the_other_red_box_has_not_arrived():
    out, n = decide(flast=(160, 10, 190, 90))   # 20 of 40 columns shared with the red box after the gap: 0.5
    assert len(boxed(out)) == 9
    out, n = decide(flast=(165, 10, 195, 90))   # 15 of 45: a third
    assert out == [] and n["gaps where a run does not hold (no blue box)"] == 1


def test_the_starting_boxes_are_never_blue_even_inside_wrong_gap_times():
    out, _ = decide(g=gap(u0=-1.0, u1=3.0))
    assert len(out[0]) == 1 and len(out[-1]) == 1 and len(boxed(out)) == 9


def test_who_lists_a_track_is_the_page_as_it_is_not_the_linking_rules():
    import gzip

    # another person's listed track 5 ends at 10 s; an unnamed track 6 starts at 10.5 s in the same place: the linking rules
    # would join it to that person, the page does not
    lines = [{"kind": "header", "frame_w": 1280, "frame_h": 720, "tracker_run": "r"}]
    lines += [{"kind": "frame", "ts": S + k / 10, "t": k / 10, "people": (
        [{"track_id": 5, "box": [500, 200, 700, 600], "missed": 0}] if k < 100 else
        [{"track_id": 6, "box": [500, 200, 700, 600], "missed": 0}] if k >= 105 else [])} for k in range(200)]
    url = f"{act.IMAGE_PREFIX}evidence/73/{DAY}/s.mp4"
    media = [{"did": "73", "kind": "footage", "camera": "wide", "url": url, "session_id": "s", "start_ts_wall": S,
              "end_ts_wall": S + 20},
             {"did": "73", "kind": "tracks", "camera": "wide", "url": url + ".tracks", "session_id": "s"}]
    acts = [{"activity_id": "2", "did": "73", "camera": "wide", "actor_key": "p:PB", "person_id": "PB", "start": S + 1,
             "last": S + 18, "tracks": [[5, S + 1]]}]

    class C:
        def pull_activities(self, f, d):
            return acts

        def pull_media(self, f, d):
            return media

    day = FW.Day(C(), 5, DAY, {url + ".tracks": gzip.compress("\n".join(json.dumps(x) for x in lines).encode())}.get)
    rec = day.rec("73", day.meta("73", url))
    assert 6 in L.link(rec.tr, {5: S + 1}, params=FW.P).members        # the control: the rules would join it
    assert dict(rec.listers) == {5: {"p:PB"}}


def test_the_results_route_says_not_shown_when_every_box_was_refused(tmp_path):
    A = unit_on_disk(tmp_path, {**BLUE, "items": {"0": {"0": [[1.0], [1.2]]}}}, [{"at": 2000, "done": True}],
                     {"answers": {}, "done": True})
    h = _H()
    act.handle_get(h, A, ["act", UNIT, "results"])
    assert h.code == 200 and b"not shown on this unit" in h.body


def test_no_second_recording_is_begun_once_the_allowance_is_used_and_the_first_unit_keeps_the_first(recording, tmp_path):
    import gzip
    import zlib

    # activity 11 is activity 1 again, 1000 s later, in a second recording of the same board: one unit, two recordings
    raw = zlib.decompressobj(31).decompress(TT.tracks_file()).decode()
    later = []
    for line in raw.splitlines():
        o = json.loads(line)
        if "ts" in o:
            o["ts"] += 1000
        if "start_ts_wall" in o:
            o["start_ts_wall"] += 1000
        later.append(json.dumps(o))
    url_b = URL.replace("/s1", "/s2")
    media = TT.MEDIA + [{**TT.MEDIA[0], "url": url_b + ".mp4", "session_id": "s2", "start_ts_wall": S + 1000,
                         "end_ts_wall": S + 1120},
                        {**TT.MEDIA[1], "url": url_b + ".tracks.jsonl.gz", "session_id": "s2"}]
    a1 = next(a for a in ACTS if a["activity_id"] == "1")
    acts = ACTS + [{**a1, "activity_id": "11", "start": a1["start"] + 1000, "last": a1["last"] + 1000,
                    "tracks": [[t, s + 1000] for t, s in a1["tracks"]]}]
    files = {TRACKS_URL: TT.tracks_file(), url_b + ".tracks.jsonl.gz": gzip.compress("\n".join(later).encode())}

    class C(Client):
        def pull_media(self, facility, day):
            return [dict(m) for m in media]

    root = tmp_path / "verify"
    act.build(C(acts), root, 5, DAY, fetch=files.get, today=date(2026, 12, 10), log=lambda *_: None)
    logs = []
    kw = dict(fetch=files.get, open_video=lambda u, r: Served(recording), scratch=tmp_path / "scr", log=logs.append)
    written = FW.build(C(acts), root, 5, [DAY], lambda s: ByColour(), max_total_bytes=1, **kw)
    data = follow_json(root)   # the run's first unit keeps what was followed, as when time runs out
    assert written and data["counts"]["blue boxes"] == 70 and data["counts"]["gaps followed"] == 1
    assert data["counts"]["gaps not followed: out of download allowance (the run's first unit keeps what was followed)"] == 1
    root2 = tmp_path / "verify2"   # the control: with room, both are followed
    act.build(C(acts), root2, 5, DAY, fetch=files.get, today=date(2026, 12, 10), log=lambda *_: None)
    written = FW.build(C(acts), root2, 5, [DAY], lambda s: ByColour(), **kw)
    data = follow_json(root2)
    assert written and data["counts"]["blue boxes"] == 140 and data["counts"]["gaps followed"] == 2


def test_a_later_unit_out_of_allowance_is_left_for_the_next_run(recording, tmp_path):
    acts = two_units(tmp_path / "verify")
    written, logs = run_build(tmp_path / "verify", recording, tmp_path, days=(DAY, DAY2), max_total_bytes=1)
    assert written == [acts / UNIT2 / FW.FILE] and any("out of download allowance: 1 units left" in x for x in logs)
