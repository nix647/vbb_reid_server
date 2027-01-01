"""The activity check page (#67): the daily draw of camera-seen activities (one unit per board and day), the clip and box a
reviewer sees, the blind answers, and the per-kind tally. Made-up ids only: no real person, picture or footage is here."""

from __future__ import annotations

import gzip
import html
import http.client
import json
import math
import os
import random
import shutil
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from vbb_reid_server import act
from vbb_reid_server.api import BackendClient
from vbb_reid_server.cli import main
from vbb_reid_server.metrics import cp_lower
from vbb_reid_server.verify import IMAGE_PREFIX, Store, make_handler

DAY = "2026-11-27"
UNIT = f"5_{DAY}_73"
TOKEN = "t" * 24
SOON = date(2026, 11, 28)   # the morning after DAY: footage may still be uploading
LATE = date(2026, 12, 31)   # long after: every board is drawn whatever has arrived


# ------------------------------------------------------------------------------ builders --
def vurl(did, name):
    return f"{IMAGE_PREFIX}evidence/{did}/{DAY}/{name}.mp4"


def turl(did, name):
    return f"{IMAGE_PREFIX}evidence/{did}/{DAY}/{name}.tracks.jsonl.gz"


def activity(i, did="73", kind="holding", start=1000, last=1100, tracks=((12, 1001.0),), **kw):
    row = {"activity_id": str(i), "did": did, "camera": "wide", "room_id": 9, "kind": kind, "actor_key": f"p:actor{i}",
           "person_id": f"person-{i}-secret", "start": start, "last": last, "windows": 3, "cont": False,
           "tracks": [[t, s] for t, s in tracks], "actions": {"holding": 3}, "away": {"chores": 1}, "prov": "m|p",
           "settled": "person"}
    row.update(kw)
    return row


def footage(did, session, start, end, camera="wide"):
    return {"did": did, "kind": "footage", "camera": camera, "url": vurl(did, session), "session_id": session,
            "start_ts_wall": start, "end_ts_wall": end, "file_size": 5, "tracks_frames": 9}


def tracks_row(did, session, url=None, camera="wide"):
    return {"did": did, "kind": "tracks", "camera": camera, "url": url or turl(did, session), "session_id": session,
            "start_ts_wall": None, "end_ts_wall": None, "file_size": 5, "tracks_frames": 9}


def tracks_file(frames, *, frame_w=1920, frame_h=1080, start=0.0):
    lines = [{"kind": "header", "v": 1, "session_id": "s", "camera_name": "wide", "frame_w": frame_w, "frame_h": frame_h,
              "start_ts_wall": start}]
    for f in frames:
        lines.append({"kind": "frame", **f})
    lines.append({"kind": "end", "frames": len(frames), "dropped": 0})
    return gzip.compress("\n".join(json.dumps(x) for x in lines).encode())


def frame(ts, ids=(12,), box=(100, 200, 300, 600), **kw):
    return {"ts": ts, "people": [{"track_id": i, "box": list(box)} for i in ids], **kw}


class FakeClient:
    def __init__(self, activities, media):
        self.activities, self.media, self.calls = activities, media, []

    def pull_activities(self, facility_id, day):
        self.calls.append(("activities", facility_id, day))
        return [dict(a) for a in self.activities]

    def pull_media(self, facility_id, day):
        self.calls.append(("media", facility_id, day))
        return [dict(m) for m in self.media]


class Files:
    """A fake CDN: url -> bytes. Records every url asked for; an unknown one is an OSError, as a dead link is."""

    def __init__(self, files=None):
        self.files, self.asked = dict(files or {}), []

    def __call__(self, url):
        self.asked.append(url)
        if url not in self.files:
            raise OSError("not found")
        return self.files[url]


class Log(list):
    def __call__(self, *a):
        self.append(" ".join(str(x) for x in a))


def build(tmp_path, activities, media, files=None, today=LATE, day=DAY, log=None, **kw):
    client = FakeClient(activities, media)
    fetch = files if isinstance(files, Files) else Files(files)
    paths = act.build(client, tmp_path / "verify", 5, day, fetch=fetch, log=log if log is not None else (lambda *_: None), today=today, **kw)
    return paths, client, fetch


def unit_dir(tmp_path, did="73", day=DAY):
    return tmp_path / "verify" / "act" / f"5_{day}_{did}"


def unit_of(tmp_path, did="73", day=DAY):
    f = unit_dir(tmp_path, did, day) / "frozen.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def one(tmp_path, a, media, files=None, **kw):
    """A day with this one activity: -> (its unit, its item or None). Drawn at once (the day is long past)."""
    build(tmp_path, [a], media, files, **kw)
    fz = unit_of(tmp_path, a["did"])
    return fz, next((it for it in fz["items"] if it["activity"]["activity_id"] == a["activity_id"]), None)


# ----------------------------------------------------------------------------- the draw --
def big_night():
    acts, i = [], 0
    for did, kinds in (("73", [("holding", 40), ("bathing", 25), ("feeding", 2), ("changing", 1), ("dressing", 1),
                               ("soothing", 2)]), ("74", [("nearby", 7)])):
        for kind, n in kinds:
            for _ in range(n):
                acts.append(activity(i, did=did, kind=kind, start=10000 + i * 100, last=10060 + i * 100))
                i += 1
    return acts, [footage("73", "S73", 0, 100000), footage("74", "S74", 0, 100000)]


def test_one_unit_per_board_and_day_with_its_own_folder(tmp_path):
    acts, media = big_night()
    paths, client, _ = build(tmp_path, acts, media)
    assert sorted(p.parent.name for p in paths) == [f"5_{DAY}_73", f"5_{DAY}_74"]
    assert [c[0] for c in client.calls] == ["activities", "media"]  # pulled once for the day, whatever the boards
    assert unit_of(tmp_path, "73")["did"] == "73" and unit_of(tmp_path, "74")["did"] == "74"


def test_a_board_gets_at_most_n_and_every_kind_gets_its_minimum_of_three(tmp_path):
    acts, media = big_night()
    for seed in range(1, 7):  # a lucky draw must not let a missing minimum pass
        build(tmp_path / str(seed), acts, media, seed=seed)
        items = unit_of(tmp_path / str(seed), "73")["items"]
        assert len(items) == 20 and len(unit_of(tmp_path / str(seed), "74")["items"]) == 7, seed
        kinds = Counter(it["kind"] for it in items)
        assert (kinds["feeding"], kinds["changing"], kinds["dressing"], kinds["soothing"]) == (2, 1, 1, 2), seed
        assert kinds["holding"] >= 3 and kinds["bathing"] >= 3, seed


def test_n_per_board_is_honoured(tmp_path):
    acts, media = big_night()
    build(tmp_path, acts, media, n_per_board=5)
    assert [len(unit_of(tmp_path, d)["items"]) for d in ("73", "74")] == [5, 5]


def test_the_draw_is_seeded_and_stable(tmp_path):
    acts, media = big_night()
    ids = lambda p: [it["activity"]["activity_id"] for it in unit_of(p)["items"]]  # noqa: E731
    build(tmp_path / "a", acts, media, seed=3)
    build(tmp_path / "b", acts, media, seed=3)
    build(tmp_path / "c", acts, media, seed=4)
    assert ids(tmp_path / "a") == ids(tmp_path / "b") and ids(tmp_path / "a") != ids(tmp_path / "c")
    assert [it["i"] for it in unit_of(tmp_path / "a")["items"]] == list(range(20))


def test_a_final_day_is_never_asked_about_again(tmp_path):
    acts, media = big_night()
    paths, client, _ = build(tmp_path, acts, media)  # a long-past day: drawn whatever has arrived
    before = {p: p.read_bytes() for p in paths}
    assert all(not os.access(p, os.W_OK) for p in paths)  # read-only, like the nightly page's frozen.json
    assert (tmp_path / "verify" / "act" / f"5_{DAY}.final").exists()
    again = FakeClient(acts[:3] + [activity(999, did="80")], media)  # the backend now says something else, and a new board
    out = act.build(again, tmp_path / "verify", 5, DAY, fetch=Files(), log=lambda *_: None, today=LATE, seed=99)
    assert out == [] and again.calls == []  # not even asked
    assert {p: p.read_bytes() for p in paths} == before


def test_the_counts_of_a_unit(tmp_path):
    acts = [activity(1, kind="holding"), activity(2, kind="burping", start=2000, last=2100),
            activity(3, kind="holding", start=500000, last=500100)]  # in no recording
    build(tmp_path, acts, [footage("73", "S", 0, 100000)])
    fz = unit_of(tmp_path)
    c = fz["counts"]
    assert (c["pulled"], c["candidates"], c["no_video"], c["truncated"], c["camera_unknown"]) == (3, 2, 1, 0, 0)
    assert (c["no_box"], c["drawn"]) == (2, 2)  # no tracks file: both drawn clips have no box
    assert c["pulled_by_kind"] == {"holding": 2, "burping": 1} and c["picked"] == {"holding": 1, "burping": 1}
    assert {it["kind"]: it["expected"] for it in fz["items"]} == {"holding": "holding", "burping": "burping"}
    assert fz["groups"] == act.GROUPS  # the grouping the unit was drawn and is scored under
    assert fz["drawn_at"] > 0 and (fz["did"], fz["day"], fz["facility_id"]) == ("73", DAY, "5")


# ----------------------------------------------------------------- strata by expected answer --
def test_names_that_mean_the_same_answer_are_one_group_and_the_rest_are_unscored():
    g = act.answer_group
    assert g("bathing") == g("supporting_in_water") == "bath"
    assert (g("feeding"), g("burping"), g("mealtime")) == ("feeding", "burping", "mealtime")  # owner 2026-12-17: two activities
    assert g("chores") == g("walking") == g("") == "unscored"


def test_the_draw_is_uniform_within_each_answer_group():
    cands, i = [], 0
    for kind, n in (("bathing", 30), ("supporting_in_water", 3), ("holding", 100), ("nearby", 100)):
        for _ in range(n):
            cands.append({"activity_id": str(i), "kind": kind})
            i += 1
    inc, rounds = Counter(), 2000
    for seed in range(rounds):
        for a in act._sample(cands, 20, random.Random(seed)):
            inc[a["kind"]] += 1
    p_bathing, p_supporting = inc["bathing"] / rounds / 30, inc["supporting_in_water"] / rounds / 3
    assert abs(p_bathing - p_supporting) < 0.03, (p_bathing, p_supporting)  # one 'bath' group: every member as likely


def test_eight_groups_get_up_to_three_each_while_there_is_room(tmp_path):
    kinds = ("holding", "changing", "feeding", "bathing", "dressing", "soothing", "nearby", "chores")  # 8 groups
    acts = [activity(i * 10 + k, kind=kind, start=10000 + (i * 10 + k) * 100, last=10060 + (i * 10 + k) * 100)
            for k, kind in enumerate(kinds) for i in range(6)]
    for seed in range(1, 5):
        build(tmp_path / str(seed), acts, [footage("73", "S", 0, 10 ** 6)], seed=seed)
        groups = Counter(act.answer_group(it["kind"]) for it in unit_of(tmp_path / str(seed))["items"])
        assert sum(groups.values()) == 20 and set(groups) == set(map(act.answer_group, kinds)), seed
        assert all(2 <= n <= 3 for n in groups.values()), (seed, groups)  # 8 x 3 = 24 > 20: not every group gets three


# --------------------------------------------------------------- when a board's day is ready --
T0 = 1_800_000_000
HOURS = 3600


def held_media(did="73", tracks=True, camera="wide"):
    """Recordings that hold both starts of ``two_starts()``, with their tracks files' rows."""
    m = [footage(did, "S1", 900, 2000, camera), footage(did, "S2", 2900, 4000, camera)]
    return m + ([tracks_row(did, "S1", camera=camera), tracks_row(did, "S2", camera=camera)] if tracks else [])


def two_starts(did="73"):
    return [activity(1, did=did, start=1000, last=1100), activity(2, did=did, start=3000, last=3100)]


def test_a_board_is_ready_when_every_start_is_held_and_has_its_tracks_file(tmp_path):
    paths, _, _ = build(tmp_path, two_starts(), held_media(), today=SOON, now=T0)
    assert [p.parent.name for p in paths] == [f"5_{DAY}_73"]


def test_a_missing_tracks_row_or_recording_or_camera_keeps_a_board_waiting(tmp_path):
    log = Log()
    for name, media in (("no_tracks", held_media(tracks=False)),
                        ("one_tracks", held_media()[:3]),                                    # S2's tracks row is not up
                        ("last_only", [footage("73", "S2", 2900, 4000), tracks_row("73", "S2")]),  # the small last one first
                        ("other_camera", held_media(camera="wide_door"))):
        paths, _, _ = build(tmp_path / name, two_starts(), media, today=SOON, now=T0, log=log)
        assert paths == [] and unit_of(tmp_path / name) is None, name
    assert any("waiting for 73's footage" in line for line in log)


def test_the_last_recording_being_up_does_not_make_a_board_ready(tmp_path):
    acts = [activity(k, start=1000 + k * 2000, last=1100 + k * 2000) for k in range(10)]  # one per 30-minute segment
    media = [footage("73", "last", 1000 + 9 * 2000 - 100, 1000 + 9 * 2000 + 1700), tracks_row("73", "last")]
    paths, _, _ = build(tmp_path, acts, media, today=SOON, now=T0)
    assert paths == [] and unit_of(tmp_path) is None
    # the rest arrives overnight; the board is then complete and is drawn with all of it
    full = media + [x for k in range(9) for x in (footage("73", f"s{k}", 900 + k * 2000, 2700 + k * 2000), tracks_row("73", f"s{k}"))]
    build(tmp_path, acts, full, today=date(2026, 11, 29), now=T0 + 86400)
    assert unit_of(tmp_path)["counts"]["no_video"] == 0


def test_a_board_whose_uploads_have_stopped_is_drawn_on_a_later_run(tmp_path):
    media = held_media(tracks=False)  # its tracks files never come
    day = tmp_path / "verify" / "act"
    paths, c1, _ = build(tmp_path, two_starts(), media, today=SOON, now=T0)
    assert paths == [] and json.loads((day / f"5_{DAY}.media.json").read_text())["73"]["n"] == 2  # the first run only records
    assert build(tmp_path, two_starts(), media, today=SOON, now=T0 + HOURS)[0] == []  # the same set, but only an hour on
    paths, _, _ = build(tmp_path, two_starts(), media, today=SOON, now=T0 + 20 * HOURS)  # unchanged since first seen
    assert [p.parent.name for p in paths] == [f"5_{DAY}_73"]


def test_a_changed_set_of_uploads_starts_the_wait_again(tmp_path):
    media = held_media(tracks=False)
    build(tmp_path, two_starts(), media, today=SOON, now=T0)
    more = media + [footage("73", "S3", 5000, 6000)]  # another file arrived
    assert build(tmp_path, two_starts(), more, today=SOON, now=T0 + 20 * HOURS)[0] == []
    assert build(tmp_path, two_starts(), more, today=SOON, now=T0 + 24 * HOURS)[0] == []  # only 4 h since the change
    assert len(build(tmp_path, two_starts(), more, today=SOON, now=T0 + 41 * HOURS)[0]) == 1


def test_a_board_with_no_uploads_at_all_is_not_taken_for_stable(tmp_path):
    for k in range(3):
        assert build(tmp_path, two_starts(), [], today=SOON, now=T0 + k * 24 * HOURS)[0] == []


def test_a_week_old_day_is_drawn_whatever_has_arrived(tmp_path):
    media = held_media(tracks=False)
    build(tmp_path / "six", two_starts(), media, today=date(2026, 12, 3), now=T0)   # 6 days after: still waiting
    assert unit_of(tmp_path / "six") is None
    build(tmp_path / "seven", two_starts(), [], today=date(2026, 12, 4), now=T0)    # 7 days after: draw, nothing to show
    fz = unit_of(tmp_path / "seven")
    assert fz["items"] == [] and fz["counts"]["pulled"] == 2 and fz["counts"]["no_video"] == 2  # frozen: no more retries


def test_the_other_boards_do_not_wait_for_a_late_one(tmp_path):
    acts = two_starts("73") + two_starts("74")
    paths, _, _ = build(tmp_path, acts, held_media("73"), today=SOON, now=T0)
    assert [p.parent.name for p in paths] == [f"5_{DAY}_73"] and unit_of(tmp_path, "74") is None


# -------------------------------------------------------------------------------- settling --
def test_a_young_day_asks_for_activities_every_time_and_for_footage_only_while_a_board_is_unfrozen(tmp_path):
    acts = two_starts()
    build(tmp_path, acts, held_media(), today=SOON, now=T0)
    again = FakeClient(acts, held_media())
    assert act.build(again, tmp_path / "verify", 5, DAY, fetch=Files(), log=lambda *_: None, today=SOON, now=T0) == []
    assert [c[0] for c in again.calls] == ["activities"]  # the day is open, so activities; every board is frozen: no media
    assert not (tmp_path / "verify" / "act" / f"5_{DAY}.final").exists()


def test_a_board_missing_from_the_first_pull_is_drawn_when_it_shows_up(tmp_path):
    media = held_media("73") + held_media("74")
    build(tmp_path, two_starts("73"), media, today=SOON, now=T0)  # 74's activities were not rebuilt yet
    assert unit_of(tmp_path, "74") is None
    paths, client, _ = build(tmp_path, two_starts("73") + two_starts("74"), media, today=date(2026, 11, 29), now=T0 + 86400)
    assert [p.parent.name for p in paths] == [f"5_{DAY}_74"] and [c[0] for c in client.calls] == ["activities", "media"]


def test_a_final_day_draws_what_is_drawable_then_is_closed(tmp_path):
    acts = two_starts("73") + two_starts("74")
    paths, client, _ = build(tmp_path, acts, held_media("73"), today=date(2026, 12, 4), now=T0)
    assert sorted(p.parent.name for p in paths) == [f"5_{DAY}_73", f"5_{DAY}_74"]
    assert (tmp_path / "verify" / "act" / f"5_{DAY}.final").exists()
    last = FakeClient(acts, held_media("73"))
    assert act.build(last, tmp_path / "verify", 5, DAY, fetch=Files(), log=lambda *_: None, today=date(2026, 12, 5)) == []
    assert last.calls == []


def test_a_final_day_with_nothing_is_closed_without_asking_for_footage(tmp_path):
    client = FakeClient([], [])
    assert act.build(client, tmp_path / "verify", 5, DAY, fetch=Files(), log=lambda *_: None, today=date(2026, 12, 4)) == []
    assert [c[0] for c in client.calls] == ["activities"] and (tmp_path / "verify" / "act" / f"5_{DAY}.final").exists()
    young = FakeClient([], [])
    for _ in range(2):
        act.build(young, tmp_path / "young", 5, DAY, fetch=Files(), log=lambda *_: None, today=SOON)
    assert [c[0] for c in young.calls] == ["activities", "activities"]  # an open day is asked again


# ------------------------------------------------------------------------ video matching --
def test_a_recording_that_began_five_seconds_earlier_beats_one_that_did_not(tmp_path):
    a = activity(1, start=1000, last=1100)
    media = [footage("73", "tight", 996, 1200), footage("73", "roomy", 990, 1106)]  # 'tight' began 4 s before
    fz, item = one(tmp_path, a, media)
    assert item["video_url"] == vurl("73", "roomy")
    assert (item["clip_from"], item["clip_to"]) == (5, 115)  # start-5 and last+5, seconds into the recording


def test_the_margin_edge_is_inclusive(tmp_path):
    a = activity(1, start=1000, last=1100)
    fz, item = one(tmp_path, a, [footage("73", "tight", 996, 1200), footage("73", "edge", 995, 1105)])
    assert item["video_url"] == vurl("73", "edge")


def test_a_recording_without_the_margin_is_still_taken(tmp_path):
    a = activity(1, start=1000, last=1100)
    fz, item = one(tmp_path, a, [footage("73", "tight", 996, 1200)])
    assert item["video_url"] == vurl("73", "tight")
    assert (item["clip_from"], item["clip_to"]) == (0, 109)  # the start is clamped to the recording's first second
    assert item["truncated"] is False and fz["counts"]["no_video"] == 0


def parts_of(item):
    return [(p["video_url"], p["clip_from"], p["clip_to"]) for p in item["parts"]]


def test_an_activity_crossing_into_the_next_recording_continues_into_it(tmp_path):
    a = activity(1, start=1000, last=1100)
    fz, item = one(tmp_path, a, [footage("73", "one", 0, 1050), footage("73", "two", 1050, 2000)])
    assert parts_of(item) == [(vurl("73", "one"), 995, 1050), (vurl("73", "two"), 0, 55)]  # on to last+5 = 1105
    assert item["truncated"] is False and fz["counts"]["truncated"] == 0 and fz["counts"]["no_video"] == 0
    assert (item["video_url"], item["clip_from"], item["clip_to"]) == (vurl("73", "one"), 995, 1050)  # the first part as before


def test_an_activity_running_over_three_recordings_has_three_parts(tmp_path):
    a = activity(1, start=1000, last=3000)
    media = [footage("73", "r1", 900, 1500), footage("73", "r2", 1503, 2200), footage("73", "r3", 2203, 4000)]
    fz, item = one(tmp_path, a, media)
    assert parts_of(item) == [(vurl("73", "r1"), 95, 600), (vurl("73", "r2"), 0, 697), (vurl("73", "r3"), 0, 802)]
    assert item["truncated"] is False


def test_the_next_part_is_not_taken_when_it_starts_more_than_five_seconds_after_the_end(tmp_path):
    a = activity(1, start=1000, last=1100)
    fz, item = one(tmp_path / "gap", a, [footage("73", "one", 0, 1050), footage("73", "two", 1056, 2000)])
    assert parts_of(item) == [(vurl("73", "one"), 995, 1050)] and item["truncated"] is True
    assert fz["counts"]["truncated"] == 1
    fz, item = one(tmp_path / "edge", a, [footage("73", "one", 0, 1050), footage("73", "two", 1055, 2000)])  # exactly 5 s
    assert len(item["parts"]) == 2 and item["truncated"] is False
    fz, item = one(tmp_path / "overlap", a, [footage("73", "one", 0, 1050), footage("73", "two", 1040, 2000)])
    assert parts_of(item)[1] == (vurl("73", "two"), 10, 65) and item["truncated"] is False  # skips what part 0 showed


def test_a_missing_part_in_the_middle_truncates(tmp_path):
    a = activity(1, start=1000, last=3000)
    fz, item = one(tmp_path, a, [footage("73", "r1", 900, 1500), footage("73", "r3", 2203, 4000)])
    assert len(item["parts"]) == 1 and item["truncated"] is True


def test_the_margin_alone_reaches_into_the_next_recording_when_there_is_one(tmp_path):
    a = activity(1, start=1000, last=1100)
    fz, item = one(tmp_path / "next", a, [footage("73", "one", 0, 1101), footage("73", "two", 1101, 2000)])
    assert len(item["parts"]) == 2 and item["truncated"] is False  # last+5 = 1105 is in the next one
    fz, item = one(tmp_path / "alone", a, [footage("73", "one", 0, 1101)])
    assert len(item["parts"]) == 1 and item["truncated"] is False  # nothing follows: only the margin is cut


def test_each_part_has_the_boxes_of_its_own_recording(tmp_path):
    a = activity(1, start=1000, last=3000, tracks=((12, 1001.0),))
    media = [footage("73", "r1", 900, 1500), tracks_row("73", "r1"), footage("73", "r2", 1503, 2200), tracks_row("73", "r2"),
             footage("73", "r3", 2203, 4000)]
    files = {turl("73", "r1"): tracks_file([frame(1100.0), frame(1500.0)], frame_w=1920, start=900.0),
             turl("73", "r2"): tracks_file([frame(1600.0)], frame_w=1280, frame_h=720, start=1503.0)}
    fz, item = one(tmp_path, a, media, files)
    p = item["parts"]
    assert [b[0] for b in p[0]["boxes"]] == [200.0, 600.0] and p[0]["frame_w"] == 1920 and p[0]["no_box"] is False
    assert [b[0] for b in p[1]["boxes"]] == [97.0] and p[1]["frame_w"] == 1280
    assert p[2]["boxes"] == [] and p[2]["no_box"] is True and p[2]["frame_w"] is None  # that recording has no tracks file


def test_only_an_activity_that_itself_runs_past_the_recording_is_truncated(tmp_path):
    a = activity(1, start=1000, last=1100)
    fz, item = one(tmp_path, a, [footage("73", "S", 900, 1101)])  # the activity fits; only its 5 s margin is cut
    assert item["truncated"] is False and item["clip_to"] == 201 and fz["counts"]["truncated"] == 0
    fz, item = one(tmp_path / "edge", a, [footage("73", "S", 900, 1100)])  # ends exactly at its last second
    assert item["truncated"] is False
    fz, item = one(tmp_path / "past", a, [footage("73", "S", 900, 1099)])
    assert item["truncated"] is True and fz["counts"]["truncated"] == 1


def test_a_recording_that_does_not_hold_the_start_is_no_video(tmp_path):
    a = activity(1, start=1000, last=1100)
    for name, media in (("late", [footage("73", "x", 1010, 2000)]),          # starts after the activity does
                        ("ended", [footage("73", "x", 0, 1000)])):           # ends exactly when it starts
        fz, item = one(tmp_path / name, a, media)
        assert item is None and fz["counts"]["no_video"] == 1, name


def test_the_recording_holding_the_start_with_the_longest_reach_is_taken(tmp_path):
    a = activity(1, start=1000, last=1100)
    fz, item = one(tmp_path, a, [footage("73", "short", 900, 1050), footage("73", "long", 950, 1300)])
    assert item["video_url"] == vurl("73", "long") and item["truncated"] is False


def test_truncation_is_kept_on_the_item_and_never_served(tmp_path):
    a = activity(1, start=1000, last=1100)
    media = [footage("73", "S", 900, 1099), tracks_row("73", "S")]
    files = {turl("73", "S"): tracks_file([frame(1098.0), frame(1100.0)], start=900.0)}
    fz, item = one(tmp_path, a, media, files)
    assert [b[0] for b in item["boxes"]] == [198.0]  # 1100 is past the recording's end (1099)
    assert "truncated" not in json.dumps(act.page_data("5_" + DAY + "_73", fz)) and item["truncated"] is True


def test_the_camera_must_match_or_be_unknown(tmp_path):
    a = activity(1, start=1000, last=1100)  # camera "wide"
    fz, item = one(tmp_path / "other", a, [footage("73", "S", 0, 100000, camera="wide_door")])
    assert item is None and fz["counts"]["no_video"] == 1  # the other camera's picture is never used
    fz, item = one(tmp_path / "same", a, [footage("73", "S", 0, 100000, camera="wide")])
    assert item["video_url"] == vurl("73", "S") and fz["counts"]["camera_unknown"] == 0
    fz, item = one(tmp_path / "unknown", a, [footage("73", "S", 0, 100000, camera=None)])
    assert item["video_url"] == vurl("73", "S") and fz["counts"]["camera_unknown"] == 1


def test_a_known_camera_comes_before_the_margin_before_the_reach(tmp_path):
    a = activity(1, start=1000, last=1100)
    # the unknown-camera recording has the margin and the reach; the known one has neither: known wins
    fz, item = one(tmp_path / "cam", a, [footage("73", "U", 0, 100000, camera=None), footage("73", "K", 999, 1200)])
    assert item["video_url"] == vurl("73", "K")
    # same camera knowledge: the margin wins over the reach
    fz, item = one(tmp_path / "margin", a, [footage("73", "long", 999, 5000), footage("73", "roomy", 990, 1200)])
    assert item["video_url"] == vurl("73", "roomy")
    # same camera knowledge and margin: the reach
    fz, item = one(tmp_path / "reach", a, [footage("73", "a", 900, 1200), footage("73", "b", 900, 1300)])
    assert item["video_url"] == vurl("73", "b")
    # then the link
    fz, item = one(tmp_path / "url", a, [footage("73", "b", 900, 1300), footage("73", "a", 900, 1300)])
    assert item["video_url"] == vurl("73", "a")


def test_another_boards_recording_is_never_used(tmp_path):
    a = activity(1, did="73", start=1000, last=1100)
    fz, item = one(tmp_path, a, [footage("74", "other", 0, 100000)])
    assert item is None and fz["counts"]["no_video"] == 1


def test_a_recording_that_cannot_be_played_through_the_video_route_is_not_used(tmp_path):
    a = activity(1, start=1000, last=1100)
    bad = footage("73", "x", 0, 100000) | {"url": "https://evil.example/evidence/73/x.mp4"}
    fz, item = one(tmp_path, a, [bad])
    assert item is None and fz["counts"]["no_video"] == 1


# ----------------------------------------------------------------------------------- boxes --
def box_night(tmp_path, frames, *, a=None):
    a = a or activity(1, start=1000, last=1100, tracks=((12, 1001.0),))
    media = [footage("73", "S", 900, 5000), tracks_row("73", "S")]
    return one(tmp_path, a, media, {turl("73", "S"): tracks_file(frames, start=900.0)})


def test_boxes_come_from_the_window_start_minus_5_to_last_plus_5(tmp_path):
    fz, item = box_night(tmp_path, [frame(994.9), frame(995.0), frame(1050.0), frame(1105.0), frame(1105.1)])
    assert [b[0] for b in item["boxes"]] == [95.0, 150.0, 205.0]  # video_t = ts - the recording's start (900)
    assert item["boxes"][0] == [95.0, 100, 200, 300, 600]
    assert (item["frame_w"], item["frame_h"], item["no_box"]) == (1920, 1080, False)


def test_only_the_activitys_own_track_ids_are_boxed(tmp_path):
    both = {"ts": 1020.0, "people": [{"track_id": 99, "box": [9, 9, 9, 9]}, {"track_id": 12, "box": [1, 2, 3, 4]}]}
    fz, item = box_night(tmp_path, [frame(1010.0, ids=(99,)), both, frame(1030.0, ids=(7, 8))])
    assert item["boxes"] == [[120.0, 1, 2, 3, 4]]


def test_of_two_of_the_activitys_tracks_in_a_frame_the_one_seen_latest_before_it_is_boxed(tmp_path):
    two = lambda ts: {"ts": ts, "people": [{"track_id": 13, "box": [900, 900, 950, 950]},  # noqa: E731
                                           {"track_id": 12, "box": [1, 2, 3, 4]}]}
    a = activity(1, start=1000, last=1100, tracks=((12, 1001.0), (13, 1060.0)))
    fz, item = box_night(tmp_path, [two(1020.0), two(1070.0)], a=a)
    # listed 13 first, but at 1020 only track 12 had been seen; at 1070 track 13 is the latest seen
    assert [b[1:] for b in item["boxes"]] == [[1, 2, 3, 4], [900, 900, 950, 950]]


def test_when_none_of_the_tracks_had_been_seen_yet_the_earliest_is_boxed(tmp_path):
    two = {"ts": 1010.0, "people": [{"track_id": 13, "box": [900, 900, 950, 950]}, {"track_id": 12, "box": [1, 2, 3, 4]}]}
    a = activity(1, start=1000, last=1100, tracks=((13, 1060.0), (12, 1050.0)))
    fz, item = box_night(tmp_path, [two], a=a)
    assert [b[1:] for b in item["boxes"]] == [[1, 2, 3, 4]]


def test_at_most_five_boxes_per_second(tmp_path):
    fz, item = box_night(tmp_path, [frame(1000.0 + k / 10) for k in range(100)])  # 10 a second for 10 s
    per_second = Counter(int(b[0]) for b in item["boxes"])
    assert max(per_second.values()) <= 5 and len(item["boxes"]) >= 40


def test_boxes_are_thinned_by_video_time_when_the_tracker_got_frames_in_bursts():
    frames = [frame(1000 + burst * 2.0 + k * 0.02, t=burst * 2.0 + k * 0.2) for burst in range(10) for k in range(10)]
    boxes = act._boxes(act._read_tracks(tracks_file(frames)), 1000.0, {12: 999.0}, 990, 1020)
    ts = [b[0] for b in boxes]
    assert len(boxes) == 100 and max(b - a for a, b in zip(ts, ts[1:])) < 0.25  # 5 a second all the way, no 2 s holes
    assert max(Counter(int(t) for t in ts).values()) <= 5


def test_the_exact_video_time_is_used_when_the_board_gave_one(tmp_path):
    fz, item = box_night(tmp_path, [frame(1010.0, t=111.5), frame(1020.0)])
    assert [b[0] for b in item["boxes"]] == [111.5, 120.0]  # exact `t` first, ts - start only when there is none


def test_a_tracks_file_is_downloaded_once_per_session(tmp_path):
    acts = [activity(1, start=1000, last=1100), activity(2, start=2000, last=2100, tracks=((13, 2001.0),))]
    media = [footage("73", "S", 900, 5000), tracks_row("73", "S")]
    files = Files({turl("73", "S"): tracks_file([frame(1010.0), frame(2010.0, ids=(13,))], start=900.0)})
    build(tmp_path, acts, media, files)
    assert files.asked.count(turl("73", "S")) == 1
    assert sorted(len(it["boxes"]) for it in unit_of(tmp_path)["items"]) == [1, 1]


def test_a_missing_or_empty_tracks_file_keeps_the_item_without_a_box(tmp_path):
    a = activity(1, start=1000, last=1100)
    fz, item = one(tmp_path, a, [footage("73", "S", 900, 5000)])  # no tracks row at all
    assert (item["boxes"], item["no_box"]) == ([], True)
    fz, item = one(tmp_path / "dead", a, [footage("73", "S", 900, 5000), tracks_row("73", "S")])  # the link is dead
    assert (item["boxes"], item["no_box"]) == ([], True)
    fz, item = box_night(tmp_path / "empty", [frame(1010.0, ids=(99,))])  # no frame has this activity's tracks
    assert (item["boxes"], item["no_box"]) == ([], True)


def test_a_tracks_link_off_the_picture_site_is_never_fetched(tmp_path):
    a = activity(1, start=1000, last=1100)
    evil = "https://evil.example/evidence/73/S.tracks.jsonl.gz"
    files = Files({evil: tracks_file([frame(1010.0)])})
    fz, item = one(tmp_path, a, [footage("73", "S", 900, 5000), tracks_row("73", "S", evil)], files)
    assert files.asked == [] and item["no_box"] is True


def test_tracks_of_another_session_are_not_used(tmp_path):
    a = activity(1, start=1000, last=1100)
    files = Files({turl("73", "OTHER"): tracks_file([frame(1010.0)])})
    fz, item = one(tmp_path, a, [footage("73", "S", 900, 5000), tracks_row("73", "OTHER")], files)
    assert item["no_box"] is True and files.asked == []


# ----------------------------------------------------------------------------------- answers --
def test_scored_groups():
    assert [act.scored_group(k) for k in ("holding", "changing", "feeding", "bathing", "supporting_in_water", "dressing",
                                             "drying", "soothing", "nearby", "burping", "mealtime", "chores", "")] == [
        "holding", "changing", "feeding", "bath", "bath", "dressing_drying", "dressing_drying", "soothing", "nearby",
        "burping", "mealtime", None, None]
    # owner 2026-12-17: feeding (喂奶) and burping (拍嗝) are two activities, mealtime (喂养) their category. The activity
    # record names them apart; its rows from before that joined them were renamed mealtime, which both answers agree with
    assert act.AGREES["mealtime"] == ("feeding", "burping")
    assert all(act.AGREES[g] == (g,) for g in act.AGREES if g != "mealtime")


def test_the_reviewers_options_and_their_order():
    assert [k for k, _ in act.KIND_OPTIONS] == ["holding", "changing", "feeding", "burping", "bath", "dressing_drying", "soothing",
                                                "massage", "play", "cleaning", "photo", "other",
                                                "nearby", "not_with_baby", "wrong_person", "cant_tell"]
    assert all(label and not any(c in label for c in "她他") for _, label in act.KIND_OPTIONS)
    labels = dict(act.KIND_OPTIONS)  # owner 2026-12-17: "按摩/抚触, 玩耍，清洁护理"
    assert (labels["massage"], labels["play"], labels["cleaning"]) == ("按摩 / 抚触", "玩耍", "清洁护理")
    assert (labels["feeding"], labels["burping"]) == ("喂奶", "拍嗝")  # owner 2026-12-17: two activities


def test_each_answer_has_its_own_key_and_the_keys_from_before_are_unchanged():
    assert {k: key for k, _, key in act.options_data()} == {
        "holding": "1", "changing": "2", "feeding": "3", "burping": "r", "bath": "4", "dressing_drying": "5", "soothing": "6",
        "massage": "q", "play": "w", "cleaning": "e", "photo": "t", "other": "y",
        "nearby": "7", "not_with_baby": "8", "wrong_person": "9", "cant_tell": "0"}
    assert [o[:2] for o in act.options_data()] == [list(o) for o in act.KIND_OPTIONS]  # the buttons' order and wording


def test_the_answers_the_system_has_no_name_for_are_the_ones_no_name_agrees_with():
    assert act.NO_NAME == ["massage", "play", "cleaning", "photo", "other"]
    named = {a for agree in act.AGREES.values() for a in agree}
    assert {act.scored_group(k) for k in act._GROUP} == set(act.AGREES)  # every scored group says which answers agree
    # every answer is exactly one of: one a system name agrees with, one about the box or the view, "not with the baby", or
    # one no system name agrees with
    for k in act.OPTION_KEYS:
        assert [k in named, k in act.NOT_SCORED, k == "not_with_baby", k in act.NO_NAME].count(True) == 1, k


def test_the_box_did_not_stay_on_one_person_option_says_what_it_means():
    labels = dict(act.KIND_OPTIONS)
    # owner 2026-12-06 (plan #49): the answer covers the blue box too
    assert labels["wrong_person"] == "框没有一直框住同一个人（红框或蓝框：空框、跟丢、跳到别人身上）"


# -------------------------------------------------------------------------------------- tally --
def _it(i, did, kind, expected="auto"):
    return {"i": i, "did": did, "kind": kind, "expected": act.scored_group(kind) if expected == "auto" else expected}


def _unit(did, items, pulled_by_kind, old=False):
    """A frozen unit; ``old``: drawn before feeding and burping were two groups (no ``groups`` key)."""
    return {"did": did, "day": DAY, "facility_id": "5", "items": items, "counts": {"pulled_by_kind": pulled_by_kind}} | (
        {} if old else {"groups": act.GROUPS})


def test_cant_tell_and_wrong_person_are_not_scored_but_not_with_baby_is_a_miss():
    items = [_it(0, "73", "holding"), _it(1, "73", "holding"), _it(2, "73", "holding"), _it(3, "73", "holding"),
             _it(4, "73", "holding"), _it(5, "73", "chores"), _it(6, "73", "holding")]
    marks = {"answers": {"0": "holding", "1": "feeding", "2": "cant_tell", "3": "wrong_person", "4": "not_with_baby",
                         "5": "holding"}}
    t = act.tally(_unit("73", items, {"holding": 10}), marks)
    assert t["per_kind"]["holding"]["agree"] == 1 and t["per_kind"]["holding"]["scored"] == 3
    assert (t["cant_tell"], t["wrong_person"], t["not_with_baby"], t["unscored"], t["unanswered"]) == (1, 1, 1, 1, 1)


def test_the_lower_bound_is_the_clopper_pearson_one_not_the_share():
    items = [_it(i, "73", "holding") for i in range(20)]
    t = act.tally(_unit("73", items, {"holding": 20}), {"answers": {str(i): "holding" for i in range(20)}})
    assert t["per_kind"]["holding"]["lower"] == cp_lower(20, 20) and t["per_kind"]["holding"]["lower"] < 0.9


def test_a_units_overall_share_weighs_each_kind_by_its_volume_and_has_no_bound():
    items = [_it(i, "73", "holding") for i in range(10)] + [_it(10 + i, "73", "bathing") for i in range(10)]
    answers = {str(i): ("holding" if i < 5 else "bath") for i in range(10)} | {str(10 + i): "bath" for i in range(10)}
    t = act.tally(_unit("73", items, {"holding": 90, "bathing": 6, "supporting_in_water": 4}), {"answers": answers})
    assert t["per_kind"]["holding"]["agree"] == 5 and t["per_kind"]["bath"]["agree"] == 10
    assert t["per_kind"]["holding"]["volume"] == 90 and t["per_kind"]["bath"]["volume"] == 10  # both names are bath
    assert t["overall"]["rate"] == pytest.approx(0.9 * 0.5 + 0.1 * 1.0)  # not the plain 15 / 20
    assert "weighted by volume, no bound" in t["overall"]["text"] and "lower" not in t["overall"]


def test_the_volume_with_no_scored_answer_is_reported():
    items = [_it(0, "73", "holding"), _it(1, "73", "feeding")]
    t = act.tally(_unit("73", items, {"holding": 50, "feeding": 50, "chores": 100}), {"answers": {"0": "holding"}})
    assert t["overall"]["rate"] == 1.0 and t["per_kind"]["feeding"]["scored"] == 0 and t["per_kind"]["feeding"]["lower"] is None
    assert (t["overall"]["covered"], t["overall"]["total"]) == (50, 200)
    assert "50 of 200" in t["overall"]["text"]



# ------------------------------------------------------------- several answers per clip (#87) --
def test_a_clip_agrees_when_the_systems_name_is_one_of_the_ticked_answers():
    # owner 2026-12-17: "as long as it matches one of them, it is correct"
    items = [_it(i, "73", "holding") for i in range(5)] + [_it(5, "73", "chores")]
    answers = {"0": ["holding", "feeding"], "1": ["feeding", "soothing"], "2": ["nearby", "not_with_baby"],
               "3": ["holding", "not_with_baby"], "4": ["holding"], "5": ["holding", "soothing"]}
    t = act.tally(_unit("73", items, {"holding": 10, "chores": 5}), {"answers": answers})
    assert (t["per_kind"]["holding"]["agree"], t["per_kind"]["holding"]["scored"]) == (3, 5)
    assert (t["not_with_baby"], t["unscored"], t["unanswered"]) == (2, 1, 0)  # not with the baby beside the name agrees
    # how much the agreement leans on several ticks: scored clips only (clip 5's name is not scored)
    assert t["ticks"] == {"scored": 5, "several": 4, "agree": 3, "agree_several": 2}


def test_an_old_single_answer_reads_as_one_tick_and_an_odd_one_as_unanswered():
    items = [_it(i, "73", "holding") for i in range(8)]
    answers = {"0": "holding", "1": [], "2": ["holding", "bogus"], "3": 5, "4": ["holding", "cant_tell"],
               "5": ["holding", "holding"], "6": ["cant_tell"], "7": "wrong_person"}
    t = act.tally(_unit("73", items, {"holding": 10}), {"answers": answers})
    assert (t["per_kind"]["holding"]["agree"], t["per_kind"]["holding"]["scored"]) == (1, 1)
    assert (t["unanswered"], t["cant_tell"], t["wrong_person"]) == (5, 1, 1)

def test_an_answer_the_system_has_no_name_for_counts_against_its_name_unless_that_name_is_ticked_too():
    items = [_it(i, "73", "holding") for i in range(4)] + [_it(4, "73", "feeding"), _it(5, "73", "chores"),
                                                           _it(6, "73", "holding"), _it(7, "73", "holding")]
    answers = {"0": ["massage"], "1": ["holding", "massage"], "2": ["play", "cleaning"], "3": ["holding"],
               "4": ["massage"], "5": ["play"], "6": ["cant_tell"]}  # clip 7 unanswered
    t = act.tally(_unit("73", items, {"holding": 10, "feeding": 2, "chores": 1}), {"answers": answers})
    assert (t["per_kind"]["holding"]["agree"], t["per_kind"]["holding"]["scored"]) == (2, 4)
    assert (t["per_kind"]["feeding"]["agree"], t["per_kind"]["feeding"]["scored"]) == (0, 1)
    # counted over every clip answered with what the person did, the unscored name's clip included
    assert t["no_name"] == {"counts": {"massage": 3, "play": 2, "cleaning": 1, "photo": 0, "other": 0}, "of": 6,
                            "since": {"photo": 0, "other": 0}}
    text = act.no_name_text(t["no_name"])
    assert "按摩 / 抚触 3 · 玩耍 2 · 清洁护理 1, of 6 answered clips" in text and "against the system's name" in text


def test_feeding_and_burping_score_apart_on_a_unit_drawn_after_the_split():
    # owner 2026-12-17: two activities. A clip the record named feeding agrees with 喂奶, one named burping with 拍嗝
    items = [_it(0, "73", "feeding"), _it(1, "73", "feeding"), _it(2, "73", "burping"), _it(3, "73", "burping")]
    ans = {"0": ["feeding"], "1": ["burping"], "2": ["burping"], "3": ["feeding", "burping"]}
    t = act.tally(_unit("73", items, {"feeding": 8, "burping": 2}), {"answers": ans})
    f, b = t["per_kind"]["feeding"], t["per_kind"]["burping"]
    assert (f["agree"], f["scored"], f["volume"]) == (1, 2, 8) and (b["agree"], b["scored"], b["volume"]) == (2, 2, 2)
    assert "mealtime" not in t["per_kind"]
    page = html.unescape(act.results_html("5_2026-12-18_73", _unit("73", items, {"feeding": 8, "burping": 2}),
                                          {"answers": ans}))
    assert "<td>2</td><td>feeding</td><td>burping</td>" in page  # a 拍嗝 tick on a feeding clip is a miss now


def test_mealtime_agrees_with_feeding_burping_or_both_and_old_units_pool_with_new_ones():
    # rows the record wrote before the split joined feeding and burping; they were renamed mealtime
    new = _unit("73", [_it(i, "73", "mealtime") for i in range(4)], {"mealtime": 8, "feeding": 2})
    ans_new = {"0": ["feeding"], "1": ["burping"], "2": ["feeding", "burping"], "3": ["holding"]}
    lists = {str(i): act.ANSWER_LIST for i in range(4)}
    t = act.tally(new, {"answers": ans_new, "lists": lists})
    m = t["per_kind"]["mealtime"]
    assert (m["agree"], m["scored"], m["volume"]) == (3, 4, 8)
    assert "feeding" not in t["per_kind"] and (t["overall"]["covered"], t["overall"]["total"]) == (8, 10)  # nothing drawn
    assert t["split"] == {"mealtime": {"of": 4, "counts": {"feeding": 2, "burping": 2}, "before": 0}}
    # a unit drawn before the split names the group "feeding" (before #92) or "mealtime" (#92), both mealtime, with that
    # day's volume of the names it then joined
    old = _unit("74", [_it(0, "74", "feeding", expected="feeding"), _it(1, "74", "burping", expected="mealtime")],
                {"feeding": 4, "burping": 1}, old=True)
    ans_old = {"0": "feeding", "1": ["feeding"]}  # saved while 喂奶 / 拍嗝 was one answer: no list number
    t_old = act.tally(old, {"answers": ans_old})
    m = t_old["per_kind"]["mealtime"]
    assert set(t_old["per_kind"]) == {"mealtime"} and (m["agree"], m["scored"], m["volume"]) == (2, 2, 5)  # 4 + 1
    assert t_old["overall"]["rate"] == 1.0
    assert t_old["split"] == {"mealtime": {"of": 0, "counts": {"feeding": 0, "burping": 0}, "before": 2}}
    p = act.pooled([(new, {"answers": ans_new, "lists": lists}), (old, {"answers": ans_old})])
    assert p["per_kind"]["mealtime"]["boards"] == 2
    assert p["split"] == {"mealtime": {"of": 4, "counts": {"feeding": 2, "burping": 2}, "before": 2}}
    text = act.split_text(p["split"])
    assert "Mealtime (喂养) clips, which 喂奶 and 拍嗝 both agree with: 喂奶 2 · 拍嗝 2, of 4 scored clips" in text
    assert "2 more were answered while 喂奶 / 拍嗝 was one answer" in text


def test_results_count_feeding_and_burping_and_a_burp_on_an_old_unit_is_no_miss():
    fz = _unit("74", [_it(0, "74", "feeding", expected="feeding"), _it(1, "74", "feeding", expected="feeding")],
               {"feeding": 5}, old=True)
    mk = {"answers": {"0": ["burping"], "1": ["holding"]}, "lists": {"0": act.ANSWER_LIST, "1": act.ANSWER_LIST}}
    page = html.unescape(act.results_html("5_2026-12-14_74", fz, mk))
    assert "<td>1</td><td>feeding</td>" not in page and "<td>2</td><td>feeding</td><td>holding</td>" in page
    assert "喂奶 0 · 拍嗝 1, of 2 scored clips" in page


def test_pooled_units_add_up_the_answers_the_system_has_no_name_for():
    a = (_unit("73", [_it(0, "73", "holding"), _it(1, "73", "holding")], {"holding": 5}),
         {"0": ["holding", "play"], "1": ["cant_tell"]})
    b = (_unit("74", [_it(0, "74", "bathing")], {"bathing": 5}), {"0": ["cleaning", "bath"]})
    assert _pool(a, b)["no_name"] == {"counts": {"massage": 0, "play": 1, "cleaning": 1, "photo": 0, "other": 0}, "of": 2,
                                      "since": {"photo": 0, "other": 0}}


def _pool(*units):
    return act.pooled([(fz, {"answers": ans}) for fz, ans in units])


def _answered(did, kind, scored, right, volume):
    items = [_it(i, did, kind) for i in range(scored)]
    exp = act.AGREES[act.scored_group(kind)][0]
    return _unit(did, items, {kind: volume}), {str(i): (exp if i < right else "soothing") for i in range(scored)}


def test_pooled_per_kind_is_weighted_by_each_boards_volume_not_by_how_many_were_drawn():
    p = _pool(_answered("73", "holding", 20, 20, 300), _answered("74", "holding", 10, 0, 10))
    assert p["per_kind"]["holding"]["rate"] == pytest.approx(300 / 310)  # about 96.8 %, not the plain 20 / 30 = 66.7 %
    assert p["overall"]["rate"] == pytest.approx(300 / 310)
    cells = {(c["did"], c["kind"]): c for c in p["cells"]}
    assert (cells[("73", "holding")]["agree"], cells[("73", "holding")]["scored"]) == (20, 20)
    assert cells[("73", "holding")]["rate"] == 1.0 and cells[("74", "holding")]["rate"] == 0.0
    assert "no bound" in p["overall"]["text"]


def test_a_pooled_number_never_has_a_bound():
    p = _pool(_answered("73", "holding", 20, 20, 300), _answered("74", "feeding", 10, 5, 10))
    assert all("lower" not in c for c in p["cells"]) and all("lower" not in r for r in p["per_kind"].values())
    assert "lower" not in p["overall"]


def test_days_are_weighted_by_each_days_pulled_volume_not_by_how_many_were_drawn():
    p = _pool(_answered("73", "holding", 3, 3, 3), _answered("73", "holding", 3, 0, 300))  # day 1: 3/3 of 3; day 2: 0/3 of 300
    cell = p["cells"][0]
    assert (cell["agree"], cell["scored"]) == (3, 6) and cell["rate"] == pytest.approx(3 / 303)  # about 1 %, not 50 %
    assert p["per_kind"]["holding"]["rate"] == pytest.approx(3 / 303) and p["overall"]["rate"] == pytest.approx(3 / 303)


def test_a_day_with_nothing_scored_does_not_count_for_its_cell():
    silent = (_unit("73", [_it(0, "73", "holding")], {"holding": 500}), {})
    p = _pool(_answered("73", "holding", 10, 5, 100), silent)
    assert p["cells"][0]["rate"] == 0.5 and p["cells"][0]["volume"] == 100 and p["excluded"]["volume"] == 500


def test_a_kind_on_one_board_only_is_that_boards_rate():
    p = _pool(_answered("73", "holding", 10, 5, 100), _answered("74", "feeding", 10, 10, 50))
    assert p["per_kind"]["feeding"]["rate"] == 1.0 and p["per_kind"]["feeding"]["boards"] == 1
    assert p["per_kind"]["holding"]["rate"] == 0.5
    assert p["overall"]["rate"] == pytest.approx((100 * 0.5 + 50 * 1.0) / 150)


def test_a_cell_with_nothing_scored_is_left_out_and_reported():
    answered = _answered("73", "holding", 10, 5, 100)
    silent = (_unit("75", [_it(0, "75", "holding")], {"holding": 100}), {})  # drawn, never answered
    p = _pool(answered, silent)
    assert p["overall"]["rate"] == 0.5 and p["per_kind"]["holding"]["rate"] == 0.5 and p["per_kind"]["holding"]["boards"] == 1
    assert p["excluded"] == {"cells": 1, "volume": 100, "of": 200}
    assert "100 of 200" in p["overall"]["text"]


def test_pooled_cells_add_up_over_days():
    day2 = _answered("73", "holding", 10, 10, 300)
    day1 = _answered("73", "holding", 10, 0, 100)
    p = _pool(day1, day2)
    cell = next(c for c in p["cells"] if c["did"] == "73")
    assert (cell["agree"], cell["scored"], cell["volume"]) == (10, 20, 400) and cell["rate"] == pytest.approx(0.75)


# ------------------------------------------------------------- the name and its readings (#103) --
def _ita(i, did, kind, actions):
    """A drawn clip with the word counts of its activity's readings, as frozen with it."""
    return _it(i, did, kind) | {"activity": {"kind": kind, "actions": actions}}


def test_a_name_holds_when_its_readings_back_it_and_is_unsure_when_one_reading_stands_against_the_rest():
    # owner 2026-12-23: one activity is one known person's unbroken stay with a baby; its name is one field of it, shown
    # only when its readings support it
    s = lambda kind, actions: act.name_support(_ita(0, "73", kind, actions))  # noqa: E731
    assert s("soothing", {"other": 3, "soothing": 1}) == "unsure"   # one reading names two minutes of something else
    assert s("changing", {"idle": 1, "chores": 2, "changing": 1}) == "unsure"
    assert s("bathing", {"bathing": 1, "supervising": 1}) == "unsure"
    assert s("holding", {"holding": 1}) == "holds"                  # the activity's only reading
    assert s("holding", {"holding": 1, "chores": 0}) == "holds"
    assert s("holding", {"holding": 2}) == "holds"
    assert s("holding", {"holding": 2, "changing": 1}) == "holds"
    assert s("dressing", {"holding": 2, "dressing": 2}) == "holds"  # a tie: two readings still carry it
    assert s("soothing", {"other": 3, "soothing": 2}) == "holds"
    # two readings under one answer of the page back each other
    assert s("dressing", {"dressing": 1, "drying": 1}) == "holds"
    assert s("bathing", {"bathing": 1, "supporting_in_water": 1}) == "holds"
    assert s("feeding", {"feeding": 1}) == "holds" and s("burping", {"burping": 3}) == "holds"
    assert s("mealtime", {"feeding": 1, "burping": 1}) == "holds"   # the old joined name: both words carry it
    assert s("mealtime", {"feeding": 1, "chores": 1}) == "unsure"
    # no hands-on name: nothing to back
    assert s("nearby", {"chores": 1}) == "nearby" and s("nearby", {"other": 1, "walking": 1}) == "nearby"
    assert act.name_support(_it(0, "73", "nearby")) == "nearby"
    # no usable word counts, or none for the name: nothing can be said, so the clip is in none of the three groups
    for it in (_it(0, "73", "holding"), _ita(0, "73", "holding", None), _ita(0, "73", "holding", []),
               _ita(0, "73", "holding", {}), _ita(0, "73", "holding", {"chores": 2}),
               _ita(0, "73", "holding", {"holding": True, "chores": 1}), _ita(0, "73", "holding", {"holding": 1, "chores": -1}),
               _ita(0, "73", "holding", {"holding": 1, "chores": "2"}), _ita(0, "73", "holding", {"holding": 1.0, "chores": 1}),
               _it(0, "73", "holding") | {"activity": "x"}):
        assert act.name_support(it) == "unknown", it


def test_in_a_unit_drawn_while_feeding_and_burping_were_one_activity_a_burp_backs_the_name_feeding():
    it = _ita(0, "73", "feeding", {"feeding": 1, "burping": 1})
    old, new = _unit("73", [it], {"feeding": 1}, old=True), _unit("73", [it], {"feeding": 1})
    assert act.name_support(it, old) == "holds"       # the joined activity: two readings carry it
    assert act.name_support(it, new) == "unsure" and act.name_support(it) == "unsure"  # two activities: one reading against one
    assert act.tally(old, {"answers": {"0": ["burping"]}})["support"]["holds"] == {"agree": 1, "scored": 1}
    assert act.tally(new, {"answers": {"0": ["burping"]}})["support"]["unsure"] == {"agree": 0, "care": 1, "scored": 1}


def _support_unit(did="73"):
    """One unit with clips of every kind of support, and its answers."""
    items = [_ita(0, did, "holding", {"holding": 3}), _ita(1, did, "holding", {"holding": 2, "chores": 1}),
             _ita(2, did, "changing", {"changing": 1}),                                     # the name holds: 3 clips
             _ita(3, did, "soothing", {"other": 3, "soothing": 1}), _ita(4, did, "changing", {"chores": 2, "changing": 1}),
             _ita(5, did, "soothing", {"idle": 2, "soothing": 1}), _ita(6, did, "dressing", {"other": 1, "dressing": 1}),
             _ita(7, did, "nearby", {"chores": 1}), _ita(8, did, "nearby", {"other": 2}),    # no hands-on name: 2 clips
             _it(9, did, "holding"),                                                         # no word counts
             _ita(10, did, "soothing", {"other": 1, "soothing": 1}),                         # unsure, 看不清: not scored
             _ita(11, did, "soothing", {"other": 1, "soothing": 1}),                         # unsure, unanswered
             _ita(12, did, "chores", {"chores": 1, "holding": 1})]                           # a name the check does not score
    answers = {"0": ["holding"], "1": ["feeding"], "2": ["changing", "cleaning"],
               "3": ["cleaning"],           # unsure: an activity with the baby, not the name
               "4": ["changing"],           # unsure: the name itself
               "5": ["not_with_baby"],      # unsure: no activity with the baby
               "6": ["nearby"],             # unsure: only near
               "7": ["nearby"], "8": ["holding"], "9": ["holding"], "10": ["cant_tell"], "12": ["holding"]}
    return _unit(did, items, {"holding": 10, "changing": 4, "soothing": 4, "dressing": 2, "nearby": 5, "chores": 9}), answers


SUPPORT = {"holds": {"agree": 2, "scored": 3}, "unsure": {"agree": 1, "care": 2, "scored": 4},
           "nearby": {"agree": 1, "scored": 2}, "unknown": {"agree": 1, "scored": 1}}
SUPPORT_LINES = ["Name backed by its readings: 2 of 3 clips agree.",
                 "Name unsure (one reading carries it, the activity's other readings say something else): 4 clips; in 2 the "
                 "reviewer ticked an activity with the baby, in 1 the name itself.",
                 "No hands-on name (nearby): 1 of 2 clips agree."]


def test_the_tally_splits_the_scored_clips_by_how_far_the_readings_back_the_name():
    fz, answers = _support_unit()
    t = act.tally(fz, {"answers": answers})
    assert t["support"] == SUPPORT
    # the same clips as the plain count: nothing scored is lost or counted twice
    assert sum(g["scored"] for g in t["support"].values()) == t["ticks"]["scored"] == 10
    assert sum(g["agree"] for g in t["support"].values()) == t["ticks"]["agree"] == 5
    assert act.support_lines(t["support"]) == SUPPORT_LINES
    note = act.support_note(t["support"])
    assert "1 scored clip carries no word counts for its name and is left out" in note
    assert "not weighted by volume" in note and "no bound" in note


def test_the_three_lines_say_so_when_nothing_is_scored_and_the_note_is_silent_when_every_clip_has_counts():
    t = act.tally(_unit("73", [_ita(0, "73", "holding", {"holding": 2})], {"holding": 1}), {"answers": {}})
    assert act.support_lines(t["support"]) == ["Name backed by its readings: no scored clip.",
                                               "Name unsure (one reading carries it, the activity's other readings say "
                                               "something else): no scored clip.",
                                               "No hands-on name (nearby): no scored clip."]
    assert "left out" not in act.support_note(t["support"])


def test_pooled_units_add_up_the_split_by_support():
    a, b = _support_unit("73"), _support_unit("74")
    assert _pool(a, b)["support"] == {g: {k: 2 * n for k, n in c.items()} for g, c in SUPPORT.items()}
    assert _pool(a)["support"] == SUPPORT


def test_the_three_lines_head_a_units_results_and_the_list_and_count_finished_units_only(tmp_path):
    root = tmp_path / "verify"
    fz, answers = _support_unit()
    d = root / "act" / UNIT
    d.mkdir(parents=True)
    (d / "frozen.json").write_text(json.dumps(fz))
    (d / "act_marks.json").write_text(json.dumps({"answers": answers, "done": False, "reviewer": ""}))
    A = act.ActStore(root)
    page = html.unescape(act.index_html(A))  # the unit is still open: its answers are in no figure of the list
    assert "Name backed by its readings: no scored clip." in page and "2 of 3 clips agree" not in page
    (d / "act_marks.json").write_text(json.dumps({"answers": answers, "done": True, "reviewer": ""}))
    for text in (html.unescape(act.index_html(A)), html.unescape(act.results_html(UNIT, A.frozen(UNIT), A.marks(UNIT)))):
        for line in SUPPORT_LINES:
            assert line in text
        assert "1 scored clip carries no word counts for its name and is left out" in text
        assert text.index(SUPPORT_LINES[0]) < text.index(SUPPORT_LINES[1]) < text.index(SUPPORT_LINES[2]) \
            < text.index("Overall agreement")  # the three lines come first; the volume-weighted figure stays below them
        assert "<b>Overall agreement" not in text
    assert "at least" not in html.unescape(act.index_html(A))  # still no bound on a pooled number


# ------------------------------------------------------------- 拍照 and 其它 (#105, owner 2026-12-23) --
def test_photo_and_other_are_answers_the_system_has_no_name_for_counted_only_where_they_were_buttons():
    labels = dict(act.KIND_OPTIONS)  # owner 2026-12-17: "taking a photo of the baby, there was no such option"
    assert (labels["photo"], labels["other"]) == ("拍照", "其它") and act._ANSWER_SINCE == {"photo": 4, "other": 4}
    assert "photo" in act.CARE_ANSWERS and "other" not in act.CARE_ANSWERS and "photo" not in act.NOT_SCORED
    unsure = [_ita(i, "73", "soothing", {"other": 2, "soothing": 1}) for i in range(3)]
    s = act.tally(_unit("73", unsure, {"soothing": 3}), {"answers": {"0": ["other"], "1": ["photo"], "2": ["other", "play"]}})
    # 其它 can name anything ("sweeping"), so alone it is no proof of care; 拍照 is with the baby, and so is 玩耍 beside 其它
    assert s["support"]["unsure"] == {"agree": 0, "care": 2, "scored": 3}
    items = [_it(i, "73", "holding") for i in range(6)]
    marks = {"answers": {"0": ["photo"], "1": ["holding", "other"], "2": ["holding"], "3": ["play"], "4": ["cant_tell"],
                         "5": ["holding"]},
             "lists": {"0": 4, "1": 4, "2": 3, "4": 4, "5": True}}  # clip 2: the list before; clips 3 and 5: no usable number
    fz = _unit("73", items, {"holding": 9})
    t = act.tally(fz, marks)
    assert t["no_name"] == {"counts": {"massage": 0, "play": 1, "cleaning": 0, "photo": 1, "other": 1}, "of": 5,
                            "since": {"photo": 2, "other": 2}}  # 看不清 is in neither count
    assert (t["per_kind"]["holding"]["agree"], t["per_kind"]["holding"]["scored"]) == (3, 5)  # 拍照 alone: against the name
    text = act.no_name_text(t["no_name"])
    assert "按摩 / 抚触 0 · 玩耍 1 · 清洁护理 0, of 5 answered clips" in text
    assert "拍照 1 of 2 · 其它 1 of 2" in text and "since it became an answer" in text
    assert act.pooled([(fz, marks), (fz, marks)])["no_name"] == {
        "counts": {"massage": 0, "play": 2, "cleaning": 0, "photo": 2, "other": 2}, "of": 10, "since": {"photo": 4, "other": 4}}
    old = act.no_name_text(act.tally(fz, {"answers": {"0": ["holding"]}})["no_name"])  # answered before the two were buttons
    assert "拍照 0 of 0 · 其它 0 of 0" in old


# ---------------------------------------------------------- the second look (#104, owner 2026-12-17) --
# owner 2026-12-17: "show the model's verdict, so the reviewer can also mark if the model's verdict is correct or not".
# owner 2026-12-31, on a page that asked about the record's name for the stay: "What do I really need to judge?! your
# question or what the model said?!" So each word the model read in a clip is one judgement, and nothing else is asked.
def _words_unit():
    items = [_ita(0, "73", "nearby", {"chores": 1}), _ita(1, "73", "soothing", {"other": 2, "soothing": 1}),
             _ita(2, "73", "holding", {"holding": 3}), _it(3, "73", "holding"),
             _ita(4, "73", "holding", {"holding": 1, "chores": 1, "walking": 1, "idle": 1})]
    fz = _unit("73", [it | {"parts": []} for it in items], {"holding": 3})
    return fz, {"0": ["soothing"], "1": ["cleaning"], "2": ["holding"], "3": ["cant_tell"]}


def test_the_second_look_counts_each_word_the_model_read_as_one_judgement():
    fz, _ = _words_unit()
    assert [act.read_words(it) for it in fz["items"]] == [
        [("chores", 1)], [("other", 2), ("soothing", 1)], [("holding", 3)], [],
        [("chores", 1), ("holding", 1), ("idle", 1), ("walking", 1)]]     # most often first, then by the word
    sec = {"marks": {"0": {"chores": "right"}, "1": {"other": "wrong", "soothing": "cant_tell"}, "2": {"holding": "right"},
                     "4": {"holding": "wrong"}}}
    st = act.second_tally(fz, sec)
    assert st["pairs"] == 8 and st["marked"] == 5 and st["total"] == {"right": 2, "wrong": 2, "cant_tell": 1, "unmarked": 3}
    assert st["words"]["chores"] == {"right": 1, "wrong": 0, "cant_tell": 0, "unmarked": 1}
    assert st["words"]["holding"] == {"right": 1, "wrong": 1, "cant_tell": 0, "unmarked": 0}
    assert set(st["words"]) == {"chores", "other", "soothing", "holding", "idle", "walking"}
    assert act.second_lines(st) == [
        "Second look, the model's words judged one by one (not a blind score): 5 of 8 words marked.",
        "The model's word was right in 2 of 4 judged; 1 看不清, 3 not marked."]
    two = act.pooled_second([st, st])
    assert two["pairs"] == 16 and two["marked"] == 10 and two["words"]["holding"]["right"] == 2 and act.pooled_second([st]) == st
    none = ["Second look, the model's words judged one by one: no word marked yet."]
    assert act.second_lines(act.second_tally(fz, {"marks": {}})) == none and act.second_lines(act.pooled_second([])) == none
    # a mark for a word the model did not read there, a mark that is not one of the three, a mark in the shape of before
    # (one mark a clip, for the record's name), or for no clip of the unit: counts for nothing
    odd = {"marks": {"0": {"holding": "right", "chores": "yes"}, "1": "right", "2": ["right"], "99": {"chores": "right"}}}
    assert act.second_tally(fz, odd)["marked"] == 0
    assert "system" not in " ".join(act.second_lines(st) + none).lower()


def test_what_the_second_look_puts_up_for_a_clip_and_which_clips_come_first():
    fz, answers = _words_unit()
    d = act.second_data(UNIT, fz, {"answers": answers, "texts": {}})
    assert [it["i"] for it in d["items"]] == [0, 1, 3, 4, 2]   # the blind answer differed, was not scored, agreed
    assert d["done"] is False and d["options"] == [] and d["single"] == []
    assert d["text"] == {"answer": None, "label": "", "hint": "备注（可不填）"}
    assert set(d["second"]) == {"title", "intro"}  # the saved marks are read from the second look's own address
    assert "not a blind score" in d["second"]["intro"] and "differed come first" in d["second"]["intro"]
    by = {it["i"]: it["second"] for it in d["items"]}
    assert all(set(v) == {"head", "lines", "rows", "options"} for v in by.values())
    # the clip the owner asked about: the model said one thing, chores, and that is the one thing judged
    assert by[0] == {"head": "模型读到这个人在（约每 20 秒读一次）：", "lines": ["盲评时选的：安抚"], "rows": ["做杂务（chores） · 读到 1 次"],
                     "options": [["chores:right", "对", "1", 0], ["chores:wrong", "不对", "2", 0], ["chores:cant_tell", "看不清", "3", 0]]}
    assert by[1]["rows"] == ["其它（other） · 读到 2 次", "安抚（soothing） · 读到 1 次"]
    assert [o[0] for o in by[1]["options"]] == ["other:right", "other:wrong", "other:cant_tell",
                                                "soothing:right", "soothing:wrong", "soothing:cant_tell"]
    assert [o[2] for o in by[1]["options"]] == ["1", "2", "3", "4", "5", "6"] and [o[3] for o in by[1]["options"]] == [0, 0, 0, 1, 1, 1]
    assert [o[2] for o in by[4]["options"]] == ["1", "2", "3", "4", "5", "6", "7", "8", "9", "", "", ""]   # a fourth word: by click
    assert by[3] == {"head": "这段没有存下模型读到的动作，没有可判断的。", "lines": ["盲评时选的：看不清"], "rows": [], "options": []}
    assert by[4]["lines"] == ["盲评时没有作答"]
    # nothing the record made of the readings is put up: no name of the stay, no question, no "the system says"
    text = json.dumps(d, ensure_ascii=False)
    for word in ("只是在宝宝身边", "动手照护", "请判断", "系统", "记录", "名字", "nearby", '"q"', "？"):
        assert word not in text, word
    other = act.second_data(UNIT, fz, {"answers": {"1": ["other"]}, "texts": {"1": "在拍照"}})
    assert {it["i"]: it["second"]["lines"] for it in other["items"]}[1] == ["盲评时选的：其它：在拍照"]


# ------------------------------------------------------------------------------------ server --
class Resp:
    def __init__(self, status, headers, data):
        self.status, self.headers, self._d, self.sizes = status, headers, data, []

    def read(self, n=None):
        self.sizes.append(n)
        assert n is not None and n > 0, "the whole body must never be read at once"
        chunk, self._d = self._d[:n], self._d[n:]
        return chunk

    def close(self):
        pass


class Upstream:
    BODY = bytes(range(256)) * 2048  # 512 KiB

    def __init__(self):
        self.calls, self.resps = [], []

    def __call__(self, url, range_header):
        self.calls.append((url, range_header))
        total = len(self.BODY)
        if range_header:
            lo, hi = range_header.split("=")[1].split("-")
            lo, hi = int(lo), int(hi) if hi else total - 1
            data = self.BODY[lo:hi + 1]
            r = Resp(206, {"Content-Range": f"bytes {lo}-{hi}/{total}", "Content-Length": str(len(data))}, data)
        else:
            r = Resp(200, {"Content-Length": str(total)}, self.BODY)
        self.resps.append(r)
        return r


def _req(url, data=None, headers=None, method=None):
    r = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=5) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


REVIEW = {"Content-Type": "application/json", "X-Review": "1"}


def _answer(base, i=None, answer=None, unit=UNIT, **more):
    body = {k: v for k, v in (("i", i), ("answer", answer)) if v is not None}
    body = (body | {"list": act.ANSWER_LIST} if body else body) | more  # as the page sends it
    return _req(f"{base}/act/{unit}/marks", json.dumps(body).encode(), REVIEW, "POST")


SECRET_KINDS = ("supporting_in_water", "bathing", "chores")  # names that are not also an answer


def _serve(tmp_path, acts, media, files):
    build(tmp_path, acts, media, files)
    upstream = Upstream()
    root = tmp_path / "verify"
    store = Store(root, fetch=lambda u: b"JPEG", open_video=upstream)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, (f"http://127.0.0.1:{httpd.server_address[1]}", root, upstream, unit_of(tmp_path))


@pytest.fixture
def served(tmp_path):
    acts = [activity(1, kind="supporting_in_water", start=1000, last=1100, tracks=((12, 1001.0),)),
            activity(2, kind="bathing", start=2000, last=2100, tracks=((13, 2001.0),)),
            activity(3, kind="holding", start=3000, last=3100, tracks=((14, 3001.0),),
                     away={"chores": 2}, actions={"chores": 1, "holding": 1})]
    media = [footage("73", "S", 900, 5000), tracks_row("73", "S")]
    files = {turl("73", "S"): tracks_file([frame(1010.0), frame(2010.0, ids=(13,)), frame(3010.0, ids=(14,))], start=900.0)}
    httpd, args = _serve(tmp_path, acts, media, files)
    yield args
    httpd.shutdown()


@pytest.fixture
def served_meal(tmp_path):
    """A unit whose clips the record wrote before feeding and burping were two activities (renamed mealtime)."""
    acts = [activity(1, kind="mealtime", start=1000, last=1100, tracks=((12, 1001.0),)),
            activity(2, kind="mealtime", start=2000, last=2100, tracks=((13, 2001.0),))]
    media = [footage("73", "S", 900, 5000), tracks_row("73", "S")]
    files = {turl("73", "S"): tracks_file([frame(1010.0, ids=(12,)), frame(2010.0, ids=(13,))], start=900.0)}
    httpd, args = _serve(tmp_path, acts, media, files)
    yield args
    httpd.shutdown()


def test_feeding_and_burping_answered_on_the_page_are_counted_through_the_saved_file(served_meal):
    base, root, _, fz = served_meal
    assert {it["expected"] for it in fz["items"]} == {"mealtime"}
    a, b = fz["items"]
    assert _answer(base, a["i"], ["burping"])[0] == 200
    assert _answer(base, b["i"], ["feeding", "burping"])[0] == 200
    assert _answer(base, done=True)[0] == 200
    for path in (f"/act/{UNIT}/results", "/act"):
        text = html.unescape(_req(base + path)[1].decode())
        assert "喂奶 1 · 拍嗝 2, of 2 scored clips." in text, path  # none left out: both were answered on today's page


@pytest.fixture
def served_parts(tmp_path):
    """One activity over three recordings, and one with a single part."""
    acts = [activity(1, kind="holding", start=1000, last=3000), activity(2, kind="nearby", start=3500, last=3600)]
    media = [footage("73", "r1", 900, 1500), tracks_row("73", "r1"), footage("73", "r2", 1503, 2200),
             footage("73", "r3", 2203, 4000), tracks_row("73", "r3")]
    files = {turl("73", "r1"): tracks_file([frame(1100.0)], start=900.0), turl("73", "r3"): tracks_file([frame(2500.0), frame(3550.0)], start=2203.0)}
    httpd, args = _serve(tmp_path, acts, media, files)
    yield args
    httpd.shutdown()


def _data(page):
    return json.loads(page.split("const D = ", 1)[1].split(";\n", 1)[0])


def test_an_open_unit_answered_blind_serves_nothing_the_system_said(served):
    base, root, _, fz = served
    assert _answer(base, 1, ["holding"])[0] == 200   # answered blind: the unit keeps its blind page
    secrets = [*SECRET_KINDS, "actor", "person-", "secret", "m|p", "settled", '"kind"', '"expected"', '"activity"',
               '"actions"', '"away"', '"tracks"', '"prov"', "activity_id", "room_id", "windows", "truncated", "\"camera\"",
               IMAGE_PREFIX, "upvbbv", "evidence/", ".mp4"]  # and no link to the picture site: clips come through the unit's own route
    secrets += [it["activity"]["person_id"] for it in fz["items"]] + [it["activity"]["actor_key"] for it in fz["items"]]
    seen = []
    for method, path, body in (("GET", "/act", None), ("GET", f"/act/{UNIT}", None), ("GET", f"/act/{UNIT}/marks", None),
                               ("POST", f"/act/{UNIT}/marks", json.dumps({"i": 0, "answer": "holding"}).encode()),
                               ("GET", f"/act/{UNIT}/marks", None), ("GET", "/act", None),
                               ("GET", f"/act/{UNIT}/results", None)):
        code, data, headers = _req(base + path, body, REVIEW if body else None, method)
        seen.append((path, data.decode("utf-8", "replace") + json.dumps(headers)))
    for path, text in seen:
        for secret in secrets:
            if secret == "truncated" and path == "/act":
                continue  # the list's coverage table counts cut clips per unit; no clip is marked
            assert secret not in text, (path, secret)
    data = _data(next(t for p, t in seen if p == f"/act/{UNIT}"))
    assert set(data) == {"night", "day", "n", "done", "has_blue", "options", "single", "list", "text", "items"} \
        and data["n"] == 3 and data["done"] is False
    assert data["text"] == {"answer": "other", "label": "其它", "hint": "其它：这个人在做什么？（可不填）"}
    assert data["single"] == list(act.NOT_SCORED)  # which answers stand alone: the same on every unit
    assert data["has_blue"] is False   # no follow.json in this unit
    for it in data["items"]:
        assert set(it) == {"i", "parts"} and len(it["parts"]) == 1
        for j, part in enumerate(it["parts"]):
            assert set(part) == {"video", "clip_from", "clip_to", "boxes", "blue", "frame_w", "frame_h", "no_box"}
            assert part["blue"] == []
            assert part["video"] == f"/act/{UNIT}/video/{it['i']}/{j}"


def test_what_a_multi_part_clip_serves(served_parts):
    base, root, _, fz = served_parts
    page = _req(f"{base}/act/{UNIT}")[1].decode()
    data = _data(page)
    by_i = {it["i"]: it for it in data["items"]}
    long = next(it for it in fz["items"] if len(it["parts"]) == 3)
    served = by_i[long["i"]]
    assert [p["video"] for p in served["parts"]] == [f"/act/{UNIT}/video/{long['i']}/{j}" for j in range(3)]
    assert [(p["clip_from"], p["clip_to"]) for p in served["parts"]] == [(95, 600), (0, 697), (0, 802)]
    assert [len(p["boxes"]) for p in served["parts"]] == [1, 0, 1] and [p["no_box"] for p in served["parts"]] == [False, True, False]
    for text in (page, json.dumps(data)):
        for leak in ("truncated", IMAGE_PREFIX, "evidence/", ".mp4", "video_url"):
            assert leak not in text, leak
    short = next(it for it in fz["items"] if len(it["parts"]) == 1)
    assert len(by_i[short["i"]]["parts"]) == 1


def test_the_page_offers_every_option_and_each_clip(served):
    base, root, _, fz = served
    assert _answer(base, 1, ["holding"])[0] == 200   # answered blind: the unit keeps its blind page
    page = _req(f"{base}/act/{UNIT}")[1].decode()
    data = _data(page)
    assert [o[0] for o in data["options"]] == [k for k, _ in act.KIND_OPTIONS]
    assert data["options"] == act.options_data()  # each answer comes with the key that ticks it
    assert [it["i"] for it in data["items"]] == [0, 1, 2]
    assert [it["parts"][0]["video"] for it in data["items"]] == [f"/act/{UNIT}/video/{i}/0" for i in (0, 1, 2)]
    assert "<script src" not in page and "http://" not in page.replace("http://www.w3.org", "")  # nothing external


def test_the_page_says_what_to_answer_when_someone_else_does_the_care(served):
    base, *_ = served
    page = _req(f"{base}/act/{UNIT}")[1].decode()
    assert ("If the box stays on one person, answer by what THAT person is doing, even if someone else is doing the care"
            in page)


def test_the_list_shows_open_and_done_units_per_board(served):
    base, *_ = served
    page = _req(f"{base}/act")[1].decode()
    assert UNIT in page and "0 of 3" in page and "shown when done" in page and ">73<" in page
    _answer(base, 0, "holding")
    assert "1 of 3" in _req(f"{base}/act")[1].decode()


def test_an_answer_is_saved_atomically_and_a_later_one_replaces_it(served):
    base, root, _, _ = served
    unit = root / "act" / UNIT
    assert _answer(base, 1, "feeding", reviewer="me")[0] == 200
    assert _answer(base, 1, "bath", reviewer="me")[0] == 200
    assert _answer(base, 0, "cant_tell")[0] == 200
    saved = json.loads((unit / "act_marks.json").read_text())
    assert saved["answers"] == {"1": ["bath"], "0": ["cant_tell"]} and saved["reviewer"] == "me" and not saved.get("done")
    log = [json.loads(x) for x in (unit / "act_marks.log").read_text().splitlines()]
    assert [(r["i"], r["answer"]) for r in log] == [(1, ["feeding"]), (1, ["bath"]), (0, ["cant_tell"])]  # the log keeps both
    assert log[1]["replaced"] == ["feeding"] and log[0]["replaced"] is None
    assert not list(unit.glob("*.tmp"))
    assert json.loads(_req(f"{base}/act/{UNIT}/marks")[1])["answers"] == {"1": ["bath"], "0": ["cant_tell"]}


def test_only_valid_answers_from_the_page_itself_are_saved(served):
    base, root, _, _ = served
    ok = json.dumps({"i": 0, "answer": ["holding"], "list": act.ANSWER_LIST}).encode()
    assert _req(f"{base}/act/{UNIT}/marks", ok, {"Content-Type": "application/json"}, "POST")[0] == 403  # no X-Review
    assert _req(f"{base}/act/{UNIT}/marks", ok, REVIEW | {"Host": "evil.example"}, "POST")[0] == 403
    assert _answer(base, 0, "bathing")[0] == 400  # the system's word, not one of the choices
    assert _answer(base, 3, "holding")[0] == 400 and _answer(base, -1, "holding")[0] == 400
    assert _answer(base, "0", "holding")[0] == 400 and _answer(base, True, "holding")[0] == 400
    assert _req(f"{base}/act/{UNIT}/marks", b"[]", REVIEW, "POST")[0] == 400
    assert _req(f"{base}/act/9_2026-01-01_73/marks", ok, REVIEW, "POST")[0] == 404
    assert not (root / "act" / UNIT / "act_marks.json").exists()


def test_results_show_only_after_the_unit_is_marked_done(served):
    base, root, _, fz = served
    for it in fz["items"]:
        _answer(base, it["i"], it["expected"] if it["i"] < 2 else "feeding")
    assert _req(f"{base}/act/{UNIT}/results")[0] == 403
    assert "shown when done" in _req(f"{base}/act")[1].decode()
    assert _answer(base, done=True)[0] == 200
    code, body, _ = _req(f"{base}/act/{UNIT}/results")
    text = body.decode()
    assert code == 200 and "weighted by volume, no bound" in text and "agree" in text
    assert "uniform random subset" in text  # why the bound within one group of one board-day holds
    assert "up to 3" in text  # how the draw takes the groups
    assert "shown when done" not in _req(f"{base}/act")[1].decode()
    assert json.loads((root / "act" / UNIT / "act_marks.json").read_text())["done"] is True


def test_nothing_can_be_answered_once_the_unit_is_done(served):
    base, root, _, fz = served
    unit = root / "act" / UNIT
    for it in fz["items"]:
        _answer(base, it["i"], "soothing")  # every answer disagrees
    assert _answer(base, done=True)[0] == 200
    marks = (unit / "act_marks.json").read_bytes()
    log = (unit / "act_marks.log").read_bytes()
    t0 = act.tally(fz, json.loads(marks))
    code, body, _ = _answer(base, 0, fz["items"][0]["expected"])  # now that the results are known
    assert code == 400 and "this unit is done" in json.loads(body)["error"]
    assert (unit / "act_marks.json").read_bytes() == marks and (unit / "act_marks.log").read_bytes() == log
    assert act.tally(fz, json.loads((unit / "act_marks.json").read_text())) == t0
    assert _answer(base, done=True)[0] == 200  # done again is harmless
    assert _answer(base, 1, "holding", done=True)[0] == 400  # but an answer riding along is refused
    assert _data(_req(f"{base}/act/{UNIT}")[1].decode())["done"] is True  # and the page stops offering buttons



def test_ticks_save_as_one_set_in_the_buttons_order_and_unticking_the_last_clears_the_clip(served):
    base, root, _, _ = served
    unit = root / "act" / UNIT
    assert _answer(base, 0, ["feeding", "holding"], reviewer="me")[0] == 200
    assert json.loads((unit / "act_marks.json").read_text())["answers"] == {"0": ["holding", "feeding"]}
    assert "1 of 3" in _req(f"{base}/act")[1].decode()
    code, body, _ = _answer(base, 0, [])
    assert code == 200 and json.loads(body)["answers"] == {}
    assert json.loads((unit / "act_marks.json").read_text())["answers"] == {}
    assert "0 of 3" in _req(f"{base}/act")[1].decode()
    log = [json.loads(x) for x in (unit / "act_marks.log").read_text().splitlines()]
    assert [(r["i"], r["answer"], r["replaced"]) for r in log] == [(0, ["holding", "feeding"], None),
                                                                   (0, [], ["holding", "feeding"])]


def test_cant_tell_and_the_box_answer_stand_alone_and_odd_sets_are_refused(served):
    base, root, _, _ = served
    for bad in (["holding", "cant_tell"], ["wrong_person", "cant_tell"], ["soothing", "wrong_person"],
                ["holding", "bathing"], ["holding", "holding"], [1], {"holding": True}, 3, ""):
        assert _answer(base, 0, bad)[0] == 400, bad
    assert not (root / "act" / UNIT / "act_marks.json").exists()
    assert _answer(base, 0, ["cant_tell"])[0] == 200 and _answer(base, 1, ["wrong_person"])[0] == 200  # alone they save
    assert json.loads(_req(f"{base}/act/{UNIT}/marks")[1])["answers"] == {"0": ["cant_tell"], "1": ["wrong_person"]}


def test_an_answer_from_a_page_with_an_older_list_of_answers_is_refused_and_says_reload(served):
    base, root, _, _ = served
    unit = root / "act" / UNIT
    for old in ({"i": 0, "answer": "feeding"}, {"i": 0, "answer": ["feeding"]}, {"i": 0, "answer": ["feeding"], "list": 2}):
        code, body, _ = _req(f"{base}/act/{UNIT}/marks", json.dumps(old).encode(), REVIEW, "POST")
        assert code == 400 and "reload" in body.decode(), old
    assert not (unit / "act_marks.json").exists()
    assert _answer(base, 0, ["burping"])[0] == 200
    m = json.loads((unit / "act_marks.json").read_text())
    assert m["answers"] == {"0": ["burping"]} and m["lists"] == {"0": act.ANSWER_LIST}
    assert json.loads((unit / "act_marks.log").read_text().splitlines()[-1])["list"] == act.ANSWER_LIST
    assert _answer(base, 0, [])[0] == 200  # unticking the last clears the clip and its list number
    assert json.loads((unit / "act_marks.json").read_text())["lists"] == {}
    assert _answer(base, done=True)[0] == 200  # marking done needs no list: it changes no answer


def test_the_new_answers_save_like_the_others(served):
    base, root, _, _ = served
    assert _answer(base, 0, ["cleaning", "holding", "massage"])[0] == 200
    assert _answer(base, 1, ["play"])[0] == 200
    assert _answer(base, 2, ["play", "cant_tell"])[0] == 400  # 看不清 still stands alone
    assert json.loads(_req(f"{base}/act/{UNIT}/marks")[1])["answers"] == {"0": ["holding", "massage", "cleaning"],
                                                                          "1": ["play"]}


def test_saved_answers_are_read_as_sets_whatever_shape_they_were_saved_in(served):
    base, root, _, _ = served
    (root / "act" / UNIT / "act_marks.json").write_text(
        json.dumps({"answers": {"0": "holding", "1": [], "2": ["x"]}, "done": False, "reviewer": ""}))
    assert json.loads(_req(f"{base}/act/{UNIT}/marks")[1])["answers"] == {"0": ["holding"]}
    assert "1 of 3" in _req(f"{base}/act")[1].decode()


def test_results_say_how_often_several_answers_were_ticked_and_the_rule(served):
    base, _, _, fz = served
    a, b, c = fz["items"]
    assert _answer(base, a["i"], [a["expected"], "soothing"])[0] == 200            # agrees, two ticks
    assert _answer(base, b["i"], ["nearby", "soothing"])[0] == 200                 # differs, two ticks
    assert _answer(base, c["i"], [c["expected"]])[0] == 200                        # agrees, one tick
    assert _answer(base, done=True)[0] == 200
    text = html.unescape(_req(f"{base}/act/{UNIT}/results")[1].decode())
    assert "2 of 3 scored clips" in text and "1 of the 2 agreeing clips" in text
    assert "one of the answers ticked" in text
    assert "soothing + nearby" in text  # where the answer differed: every tick, in the buttons' order
    assert "unless an answer matching the system's name was ticked too" in text
    assert "on clips the system calls mealtime, 喂奶 and 拍嗝 both match" in text
    assert "按摩 / 抚触 0 · 玩耍 0 · 清洁护理 0, of 3 answered clips" in text
    page = html.unescape(_req(f"{base}/act")[1].decode())
    assert "2 of 3 scored clips" in page and "1 of the 2 agreeing clips" in page and "one of the answers ticked" in page
    assert "按摩 / 抚触 0 · 玩耍 0 · 清洁护理 0, of 3 answered clips" in page


def test_results_count_the_answers_the_system_has_no_name_for(served):
    base, _, _, fz = served
    a, b, c = fz["items"]
    assert _answer(base, a["i"], [a["expected"], "massage"])[0] == 200   # agrees: the system's name is ticked too
    assert _answer(base, b["i"], ["play"])[0] == 200                     # differs: only an answer the system has no name for
    assert _answer(base, c["i"], ["cant_tell"])[0] == 200
    assert _answer(base, done=True)[0] == 200
    text = html.unescape(_req(f"{base}/act/{UNIT}/results")[1].decode())
    assert "按摩 / 抚触 1 · 玩耍 1 · 清洁护理 0, of 2 answered clips" in text
    assert "<td>play</td>" in text  # where the answer differed
    page = html.unescape(_req(f"{base}/act")[1].decode())
    assert "按摩 / 抚触 1 · 玩耍 1 · 清洁护理 0, of 2 answered clips" in page


def test_the_text_of_other_is_optional_stays_while_other_is_ticked_and_goes_with_it(served):
    base, root, _, _ = served
    unit = root / "act" / UNIT
    marks = lambda: json.loads((unit / "act_marks.json").read_text())  # noqa: E731
    page = _req(f"{base}/act/{UNIT}")[1].decode()                         # the box cannot take more than the server keeps
    assert f'<input id="text" maxlength={act.TEXT_MAX} hidden' in page and act.TEXT_MAX == 200
    assert _answer(base, 0, ["other"])[0] == 200                         # no text: saved all the same
    assert json.loads(_req(f"{base}/act/{UNIT}/marks")[1])["texts"] == {}
    assert _answer(base, 0, ["other"], text="  给宝宝\n剪头发 <b> ")[0] == 200
    assert marks()["texts"] == {"0": "给宝宝 剪头发 <b>"}
    code, body, _ = _answer(base, 0, ["holding", "other"])                # another tick, no text sent: the text stays
    assert code == 200 and json.loads(body)["texts"] == {"0": "给宝宝 剪头发 <b>"}
    assert marks()["answers"] == {"0": ["holding", "other"]}
    log = [json.loads(x) for x in (unit / "act_marks.log").read_text().splitlines()]
    assert [r.get("text") for r in log] == [None, "给宝宝 剪头发 <b>", "给宝宝 剪头发 <b>"]
    assert _answer(base, 0, ["other"], text="")[0] == 200 and marks()["texts"] == {}   # an empty text clears it
    assert _answer(base, 0, ["other"], text="x")[0] == 200 and _answer(base, 0, ["holding"])[0] == 200
    assert marks()["texts"] == {}                                        # 其它 unticked: its text goes with it
    assert _answer(base, 1, ["holding"], text="not for this answer")[0] == 200 and marks()["texts"] == {}
    assert _answer(base, 1, ["other"], text="y")[0] == 200 and _answer(base, 1, [])[0] == 200 and marks()["texts"] == {}
    for bad in ("x" * 201, 5, ["a"], {"a": 1}, None):
        code, body, _ = _answer(base, 2, ["other"], **{"text": bad})
        assert code == 400 and "text" in json.loads(body)["error"], bad
    assert "2" not in marks()["answers"]
    assert _answer(base, 2, ["other"], text="x" * 200)[0] == 200         # the longest text that is taken
    (unit / "act_marks.json").write_text(json.dumps({"answers": {"0": ["holding"], "1": ["other"], "2": ["other"]},
                                                     "texts": {"0": "stray", "1": 5, "2": "ok", "9": "no clip"}}))
    assert json.loads(_req(f"{base}/act/{UNIT}/marks")[1])["texts"] == {"2": "ok"}  # read back: only a text of a ticked 其它


def test_results_list_what_was_written_for_other_and_never_as_markup(served):
    base, _, _, fz = served
    assert _answer(base, 0, ["other"], text="<script>x</script> 剪头发")[0] == 200
    assert _answer(base, 1, ["photo", "other"])[0] == 200
    assert _answer(base, 2, ["holding"])[0] == 200
    assert _answer(base, done=True)[0] == 200
    raw = _req(f"{base}/act/{UNIT}/results")[1].decode()
    assert "<script>x" not in raw
    text = html.unescape(raw)
    assert "拍照 1 of 3 · 其它 2 of 3" in text
    assert "其它 was ticked on 2 clips, 1 with a text" in text and "<td><script>x</script> 剪头发</td>" in text
    assert "拍照 1 of 3 · 其它 2 of 3" in html.unescape(_req(f"{base}/act")[1].decode())


def _second(base, i=None, mark=None, unit=UNIT, **more):
    """A clip's second-look marks as the page sends them: the clip's whole set of ``word:mark`` (a list, one, or none)."""
    body = ({"i": i, "answer": [] if mark is None else mark if isinstance(mark, list) else [mark]} if i is not None else {}) | more
    return _req(f"{base}/act/{unit}/second/marks", json.dumps(body).encode(), REVIEW, "POST")


def _finish(base, fz, answers):
    for it in fz["items"]:
        assert _answer(base, it["i"], answers[it["kind"]])[0] == 200
    assert _answer(base, done=True)[0] == 200


def test_the_second_look_is_refused_until_the_unit_is_done_and_leaves_nothing_behind(served):
    base, root, _, fz = served
    unit = root / "act" / UNIT
    assert _answer(base, 0, ["holding"])[0] == 200 and _answer(base, 1, ["bath"])[0] == 200  # answered, not done
    for code, body, _ in (_req(f"{base}/act/{UNIT}/second"), _req(f"{base}/act/{UNIT}/second/marks"),
                          _second(base, 0, "holding:right"), _second(base, 0, None, text="note"),
                          _req(f"{base}/act/{UNIT}/second/marks", b"{not json", REVIEW, "POST"),   # refused before it is read
                          _req(f"{base}/act/{UNIT}/second/marks", b"[]", REVIEW, "POST")):
        assert (code, body) == (403, b"the second look opens when the unit is marked done")
    with pytest.raises(act.NotDone):  # the store refuses on its own too, whoever calls it
        act.ActStore(root).save_second(UNIT, fz, {"i": 0, "answer": ["holding:right"]})
    assert sorted(p.name for p in unit.iterdir()) == ["act_marks.json", "act_marks.log", "frozen.json"]  # nothing written
    assert "second look" not in _req(f"{base}/act")[1].decode()       # the list links to it for done units only
    assert _req(f"{base}/act/9_2026-01-01_73/second")[0] == 404
    assert _answer(base, done=True)[0] == 200
    assert _req(f"{base}/act/{UNIT}/second")[0] == 200 and _req(f"{base}/act/{UNIT}/second/marks")[0] == 200
    assert f"/act/{UNIT}/second" in _req(f"{base}/act")[1].decode()


def test_the_second_look_shows_what_the_model_read_and_still_no_link_no_person_and_the_blind_page_nothing(served):
    base, root, _, fz = served
    kinds = {it["kind"]: it["i"] for it in fz["items"]}
    _finish(base, fz, {"supporting_in_water": ["bath"], "bathing": ["soothing"], "holding": ["cant_tell"]})
    code, body, headers = _req(f"{base}/act/{UNIT}/second")
    page = body.decode()
    data = _data(page)
    assert code == 200 and set(data) == {"night", "day", "n", "done", "has_blue", "options", "single", "list", "text",
                                         "items", "second"}
    assert [it["i"] for it in data["items"]] == [kinds["bathing"], kinds["holding"], kinds["supporting_in_water"]]
    by = {it["i"]: it["second"] for it in data["items"]}
    assert by[kinds["bathing"]]["rows"] == ["抱着宝宝（holding） · 读到 3 次"] and by[kinds["bathing"]]["lines"] == ["盲评时选的：安抚"]
    assert by[kinds["holding"]]["rows"] == ["做杂务（chores） · 读到 1 次", "抱着宝宝（holding） · 读到 1 次"]
    assert [o[0] for o in by[kinds["holding"]]["options"]][::3] == ["chores:right", "holding:right"]
    assert page.index('id="secondlines"') < page.index('id="secondq"') < page.index('id="choices"')
    for it in data["items"]:
        assert set(it) == {"i", "parts", "second"} and set(it["second"]) == {"head", "lines", "rows", "options"}
        assert it["parts"][0]["video"] == f"/act/{UNIT}/video/{it['i']}/0"
    # the record's name for the stay is not on the page (the bathing clip is not asked about bathing), nor any question
    for word in ("bathing", "supporting_in_water", "系统说", "请判断", "只是在宝宝身边"):
        assert word not in json.dumps([it["second"] for it in data["items"]], ensure_ascii=False), word
    # the footage still comes through the unit's own route, and who the person is stays in frozen.json
    hidden = ["actor", "person-", "secret", "m|p", "settled", '"activity"', '"tracks"', '"prov"', "activity_id", "room_id",
              "truncated", IMAGE_PREFIX, "upvbbv", "evidence/", ".mp4"]
    for path in (f"/act/{UNIT}/second", f"/act/{UNIT}/second/marks"):
        text = _req(base + path)[1].decode() + json.dumps(_req(base + path)[2])
        assert not [s for s in hidden if s in text], path
    blind = _req(f"{base}/act/{UNIT}")[1].decode()   # the unit's own page stays as it was: nothing the model read
    assert not [s for s in (*SECRET_KINDS, *hidden, '"second"', "系统", "模型") if s in blind]
    assert "second" not in _data(blind) and _data(blind)["done"] is True


def test_second_look_marks_save_apart_and_never_touch_the_blind_answers(served):
    base, root, _, fz = served
    unit = root / "act" / UNIT
    k = {it["kind"]: it["i"] for it in fz["items"]}
    two, one, other = k["holding"], k["bathing"], k["supporting_in_water"]   # two words (chores, holding); one word (holding)
    _finish(base, fz, {"supporting_in_water": ["bath"], "bathing": ["soothing"], "holding": ["cant_tell"]})
    before = {f: (unit / f).read_bytes() for f in ("act_marks.json", "act_marks.log", "frozen.json")}
    t0 = act.tally(fz, json.loads(before["act_marks.json"]))
    assert _second(base, two, "holding:right", reviewer="me")[0] == 200
    code, body, _ = _second(base, two, ["holding:wrong", "chores:right"], text="  在擦桌子，\n没抱 ")
    assert code == 200 and json.loads(body) == {"answers": {str(two): ["chores:right", "holding:wrong"]},   # the words' order
                                                "texts": {str(two): "在擦桌子， 没抱"}, "reviewer": "me"}
    assert _second(base, one, None, text="只有备注")[0] == 200            # a note on a clip without a mark
    assert _second(base, other, "holding:cant_tell")[0] == 200 and _second(base, other, None)[0] == 200   # marked, then unmarked
    saved = json.loads((unit / "act_second.json").read_text())
    assert saved["marks"] == {str(two): {"chores": "right", "holding": "wrong"}}
    assert saved["notes"] == {str(two): "在擦桌子， 没抱", str(one): "只有备注"}
    assert saved["reviewer"] == "me" and isinstance(saved["updated_at"], int)
    log = [json.loads(x) for x in (unit / "act_second.log").read_text().splitlines()]
    assert [(r["i"], r["marks"], r["replaced"]["marks"]) for r in log] == [
        (two, {"holding": "right"}, None), (two, {"chores": "right", "holding": "wrong"}, {"holding": "right"}),
        (one, None, None), (other, {"holding": "cant_tell"}, None), (other, None, {"holding": "cant_tell"})]
    assert log[1]["note"] == "在擦桌子， 没抱" and log[1]["replaced"]["note"] is None and log[0]["reviewer"] == "me"
    assert _second(base, two, ["chores:right", "holding:wrong"], text="")[0] == 200   # an empty note clears it; the marks stay
    assert json.loads(_req(f"{base}/act/{UNIT}/second/marks")[1]) == {
        "answers": {str(two): ["chores:right", "holding:wrong"]}, "texts": {str(one): "只有备注"}, "reviewer": "me"}
    state = (unit / "act_second.json").read_bytes()
    for bad in ({"i": two, "answer": ["right"]},                             # a mark with no word: the shape of before
                {"i": two, "answer": ["holding:yes"]}, {"i": two, "answer": ["holding:right", "holding:wrong"]},   # two marks, one word
                {"i": one, "answer": ["chores:right"]},                     # a word the model did not read in that clip
                {"i": two, "answer": ["bathing:right"]}, {"i": two, "answer": "holding:right"}, {"i": two, "answer": [5]},
                {"i": 3, "answer": ["holding:right"]}, {"i": "0", "answer": ["holding:right"]}, {"i": True, "answer": ["holding:right"]},
                {"i": two}, {"answer": ["holding:right"]}, {"i": two, "answer": ["holding:right"], "text": "x" * 201},
                {"i": two, "answer": ["holding:right"], "text": 5}, {"done": True}, []):
        assert _req(f"{base}/act/{UNIT}/second/marks", json.dumps(bad).encode(), REVIEW, "POST")[0] == 400, bad
    ok = json.dumps({"i": two, "answer": ["holding:right"]}).encode()
    assert _req(f"{base}/act/{UNIT}/second/marks", ok, {"Content-Type": "application/json"}, "POST")[0] == 403  # no X-Review
    assert _req(f"{base}/act/9_2026-01-01_73/second/marks", ok, REVIEW, "POST")[0] == 404
    assert _req(f"{base}/act/{UNIT}/second/other", ok, REVIEW, "POST")[0] in (403, 404)
    assert (unit / "act_second.json").read_bytes() == state and not list(unit.glob("*.tmp"))
    # the blind pass is exactly what it was: its file, its log, the draw, and so its score
    assert {f: (unit / f).read_bytes() for f in before} == before
    assert act.tally(fz, act.ActStore(root).marks(UNIT)) == t0
    # odd saved values read as nothing; so does a mark of before 2026-12-31 (one a clip, for the record's name): its note stays
    (unit / "act_second.json").write_text(json.dumps({"marks": {str(two): {"chores": "wrong", "bathing": "right", "holding": 5},
                                                                str(one): "right", str(other): ["right"], "7": {"holding": "right"}},
                                                      "notes": {str(two): 5, str(one): "ok"}}))
    assert json.loads(_req(f"{base}/act/{UNIT}/second/marks")[1]) == {"answers": {str(two): ["chores:wrong"]},
                                                                      "texts": {str(one): "ok"}, "reviewer": ""}
    # a damaged file of marks is shown as no marks, and is never written over: the marks in it may still be recovered
    cut = '{"marks": {"0": {"hol'
    (unit / "act_second.json").write_text(cut)
    code, body, _ = _second(base, one, "holding:right")
    assert code == 400 and "cannot be read" in json.loads(body)["error"] and (unit / "act_second.json").read_text() == cut
    assert json.loads(_req(f"{base}/act/{UNIT}/second/marks")[1])["answers"] == {}
    assert _req(f"{base}/act/{UNIT}/results")[0] == 200 and _req(f"{base}/act")[0] == 200 and _req(f"{base}/act/{UNIT}/second")[0] == 200


def test_results_and_the_list_show_the_second_look_beside_the_blind_score_and_its_notes(served):
    base, root, _, fz = served
    kinds = {it["kind"]: it["i"] for it in fz["items"]}
    _finish(base, fz, {"supporting_in_water": ["bath"], "bathing": ["soothing"], "holding": ["cant_tell"]})
    first = "Second look, the model's words judged one by one: no word marked yet."
    for path in (f"/act/{UNIT}/results", "/act"):
        assert first in html.unescape(_req(base + path)[1].decode())
    assert _second(base, kinds["bathing"], "holding:right", text="<i>先洗澡</i>后安抚")[0] == 200
    assert _second(base, kinds["holding"], ["chores:right", "holding:wrong"])[0] == 200
    assert _second(base, kinds["supporting_in_water"], None, text="只有备注")[0] == 200
    raw = _req(f"{base}/act/{UNIT}/results")[1].decode()
    assert "<i>先洗澡" not in raw
    text = html.unescape(raw)
    head = "Second look, the model's words judged one by one (not a blind score): 3 of 4 words marked."
    assert head in text and "The model's word was right in 2 of 3 judged; 1 not marked." in text
    assert "<tr><td>抱着宝宝（holding）</td><td>1</td><td>1</td><td>0</td><td>1</td></tr>" in text   # by word
    assert "<tr><td>做杂务（chores）</td><td>1</td><td>0</td><td>0</td><td>0</td></tr>" in text
    assert f"href='/act/{UNIT}/second'" in raw and "<td>抱着宝宝（holding） 对</td><td><i>先洗澡</i>后安抚</td>" in text
    assert "<td>做杂务（chores） 对 · 抱着宝宝（holding） 不对</td><td></td>" in text
    assert "<td></td><td>只有备注</td>" in text                               # a note without a mark is listed too
    assert text.index("Overall agreement") < text.index("Second look, the model's")  # below the blind figures, never among them
    assert head in html.unescape(_req(f"{base}/act")[1].decode())


def test_the_review_page_asks_for_every_answer_that_fits_but_not_how_they_are_scored(served):
    base, *_ = served
    assert _answer(base, 1, ["holding"])[0] == 200   # answered blind: the unit keeps its blind page
    page = html.unescape(_req(f"{base}/act/{UNIT}")[1].decode())
    assert "Tick every answer that fits" in page
    words = page.lower().replace("system-ui", "")  # the font's name
    assert "agree" not in words and "system" not in words and "one of the answers ticked" not in page
    assert "no name" not in words and "mealtime" not in words  # nor the category the system's name falls in
    assert "the key in front of an answer ticks or unticks it" in page
    assert _data(page)["single"] == ["cant_tell", "wrong_person"]


def test_the_review_page_of_a_unit_with_a_mealtime_clip_says_nothing_about_its_group():
    part = {"video_url": "v", "clip_from": 0, "clip_to": 10, "boxes": [], "frame_w": None, "frame_h": None, "no_box": True}
    fz = {"day": DAY, "items": [{"i": 0, "kind": "feeding", "expected": "mealtime", "parts": [part]},
                                {"i": 1, "kind": "burping", "expected": "feeding", "parts": [part]}]}
    data = act.page_data("5_2026-12-14_74", fz)
    for text in (json.dumps(data), act.night_html(data)):
        assert "mealtime" not in text and "喂养" not in text and '"expected"' not in text

def test_pages_refuse_a_foreign_host_name(served):
    base, *_ = served
    for path in ("/act", f"/act/{UNIT}", f"/act/{UNIT}/marks", f"/act/{UNIT}/results", f"/act/{UNIT}/video/0/0"):
        assert _req(base + path, headers={"Host": "evil.example"})[0] == 403, path


def test_the_existing_check_page_is_untouched_by_the_activity_unit(served):
    base, *_ = served
    code, body, _ = _req(base + "/")
    assert code == 200 and UNIT not in body.decode()  # an activity unit is not a name-check night
    assert _req(f"{base}/n/{UNIT}")[0] == 404


def test_the_list_pools_the_finished_units_by_volume(tmp_path):
    root = tmp_path / "verify"
    for did, scored, right, vol in (("73", 20, 20, 300), ("74", 10, 0, 10)):
        fz, ans = _answered(did, "holding", scored, right, vol)
        fz["counts"]["pulled"] = vol
        d = root / "act" / f"5_{DAY}_{did}"
        d.mkdir(parents=True)
        (d / "frozen.json").write_text(json.dumps(fz))
        (d / "act_marks.json").write_text(json.dumps({"answers": ans, "done": True, "reviewer": ""}))
    page = act.index_html(act.ActStore(root))
    assert "96.8%" in page and "66.7%" not in page and "weighted by volume, no bound" in page and "pooled over days" in page
    assert "at least" not in page and "97.5" not in page  # no bound on a pooled number
    assert "on a unit's own page" in html.unescape(page)


# --------------------------------------------------------------------------------- the clip route --
def _video(base, i, query="", j=0, **headers):
    return _req(f"{base}/act/{UNIT}/video/{i}/{j}{query}", headers=headers)


def test_a_clip_is_played_from_its_drawn_item_and_nothing_else(served):
    base, _, upstream, fz = served
    code, body, _ = _video(base, 1)
    assert code == 200 and body == Upstream.BODY
    assert upstream.calls == [(fz["items"][1]["parts"][0]["video_url"], None)]  # item 1's own link
    # a link in the request changes nothing: the route plays the item's clip, never the caller's
    _video(base, 2, "?u=" + urllib.parse.quote(vurl("73", "elsewhere"), safe=""))
    assert upstream.calls[-1] == (fz["items"][2]["parts"][0]["video_url"], None)
    assert all("elsewhere" not in u for u, _ in upstream.calls)


def test_every_part_of_a_clip_plays_its_own_recording(served_parts):
    base, _, upstream, fz = served_parts
    long = next(it for it in fz["items"] if len(it["parts"]) == 3)
    for j in range(3):
        assert _video(base, long["i"], j=j)[0] == 200
    assert [u for u, _ in upstream.calls] == [vurl("73", "r1"), vurl("73", "r2"), vurl("73", "r3")]
    assert _video(base, long["i"], j=3)[0] == 404


def test_the_free_form_video_route_is_gone(served):
    base, _, upstream, fz = served
    for url in (fz["items"][0]["parts"][0]["video_url"], "https://evil.example/evidence/73/a.mp4", ""):
        assert _req(base + "/video?u=" + urllib.parse.quote(url, safe=""))[0] == 404, url
    assert _req(base + "/video")[0] == 404
    assert upstream.calls == []


def test_a_bad_unit_or_clip_number_is_404(served):
    base, _, upstream, _ = served
    for path in (f"/act/{UNIT}/video/3/0", f"/act/{UNIT}/video/-1/0", f"/act/{UNIT}/video/x/0", f"/act/{UNIT}/video/",
                 f"/act/{UNIT}/video/0", f"/act/{UNIT}/video/0/1", f"/act/{UNIT}/video/0/-1", f"/act/{UNIT}/video/0/x",
                 f"/act/{UNIT}/video/00/0", f"/act/{UNIT}/video/0/00", f"/act/{UNIT}/video/0/0/1",
                 "/act/9_2026-01-01_73/video/0/0", "/act/..%2F..%2Fx/video/0/0", "/act/x/video/0/0", f"/act/5_{DAY}/video/0/0"):
        assert _req(base + path)[0] == 404, path
    assert upstream.calls == []


def test_a_hand_edited_link_off_the_picture_site_is_still_refused(served):
    base, root, upstream, _ = served
    f = root / "act" / UNIT / "frozen.json"
    data = json.loads(f.read_text())
    data["items"][0]["parts"][0]["video_url"] = "https://evil.example/evidence/73/a.mp4"
    data["items"][1]["parts"][0]["video_url"] = IMAGE_PREFIX + "images/73/a.mp4"
    os.chmod(f, 0o644)
    f.write_text(json.dumps(data))
    assert _video(base, 0)[0] == 403 and _video(base, 1)[0] == 403
    assert upstream.calls == []
    assert _video(base, 2)[0] == 200  # the control: an untouched item still plays


def test_the_video_link_check():
    refused = ["https://evil.example/evidence/73/a.mp4", "http://upvbbv.yuexingren.cn/evidence/73/a.mp4",
               "https://upvbbv.yuexingren.cn.evil.example/evidence/73/a.mp4", IMAGE_PREFIX + "images/73/a.jpg",
               IMAGE_PREFIX + "images/73/a.mp4", IMAGE_PREFIX + "evidence/73/a.txt", IMAGE_PREFIX + "evidence/73/a.mp4.txt",
               IMAGE_PREFIX + "evidence/73/a.mp4?x=1", IMAGE_PREFIX + "evidence/../images/a.mp4",
               IMAGE_PREFIX + "evidence/73/%2e%2e/a.mp4", "file:///etc/passwd", "", None]
    assert not any(act.video_url_ok(u) for u in refused)
    assert act.video_url_ok(vurl("73", "S"))


def test_the_browsers_range_goes_to_the_upstream_and_comes_back_as_206(served):
    base, _, upstream, fz = served
    code, body, headers = _video(base, 0, Range="bytes=1000-1999")
    assert code == 206 and body == Upstream.BODY[1000:2000]
    h = {k.lower(): v for k, v in headers.items()}
    assert h["content-range"] == f"bytes 1000-1999/{len(Upstream.BODY)}" and h["content-length"] == "1000"
    assert h["accept-ranges"] == "bytes" and h["content-type"] == "video/mp4"
    assert upstream.calls == [(fz["items"][0]["parts"][0]["video_url"], "bytes=1000-1999")]


def test_a_malformed_range_is_not_passed_on(served):
    base, _, upstream, _ = served
    code, body, _ = _video(base, 0, Range="bytes=0-1,5-9")
    assert code == 200 and upstream.calls[-1][1] is None


def test_the_video_is_streamed_in_chunks(served):
    base, _, upstream, _ = served
    code, body, headers = _video(base, 0)
    assert code == 200 and len(body) == len(Upstream.BODY)
    sizes = upstream.resps[-1].sizes
    assert len(sizes) >= 3 and max(s for s in sizes if s) <= 1 << 20  # never the whole file in one read
    assert {k.lower(): v for k, v in headers.items()}["accept-ranges"] == "bytes"


# ------------------------------------------------------------------------------ redirects --
def _site(handler):
    s = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


@pytest.fixture
def redirecting():
    hits = []

    class Inner(BaseHTTPRequestHandler):  # stands for a service inside the box's network
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits.append((self.path, self.headers.get("Range")))
            self.send_response(200)
            self.send_header("Content-Length", "8")
            self.end_headers()
            self.wfile.write(b"internal")

    inner = _site(Inner)
    target = f"http://127.0.0.1:{inner.server_address[1]}/admin/secret"

    class Cdn(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/ok":
                self.send_response(206)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(302)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()

    cdn = _site(Cdn)
    yield f"http://127.0.0.1:{cdn.server_address[1]}", hits
    cdn.shutdown()
    inner.shutdown()


def test_a_redirect_is_refused_before_it_is_followed_for_tracks_files(redirecting):
    cdn, hits = redirecting
    with pytest.raises(OSError, match="redirect"):
        act.default_fetch(cdn + "/evidence/73/x.tracks.jsonl.gz")
    assert hits == []  # no request reached the second server
    assert act.default_fetch(cdn + "/ok") == b"ok"  # the control: a plain answer is read


def test_a_redirect_is_refused_before_it_is_followed_for_footage(redirecting):
    cdn, hits = redirecting
    with pytest.raises(OSError, match="redirect"):
        act.default_open_video(cdn + "/evidence/73/x.mp4", "bytes=0-99")
    assert hits == []
    resp = act.default_open_video(cdn + "/ok", "bytes=0-1")  # the control
    assert resp.status == 206 and resp.read() == b"ok"
    resp.close()


# --------------------------------------------------------------------- backend client, CLI --
def _transport(pages, calls):
    def fake(url, body, headers, timeout):
        payload = json.loads(body)
        calls.append((url.split("/api/", 1)[1], payload))
        key = payload.get("cursor")
        return 200, json.dumps({"code": 200, "message": "", "data": pages[key]}).encode()
    return fake


def test_the_client_pages_the_activities_and_reads_the_media_once():
    calls = []
    pages = {None: {"activities": [{"activity_id": "1"}, {"activity_id": "2"}], "next_cursor": "2", "time_zone": "Asia/Shanghai"},
             "2": {"activities": [{"activity_id": "3"}], "next_cursor": None}}
    c = BackendClient("https://backend.example/api", TOKEN, transport=_transport(pages, calls), sleep=lambda s: None)
    assert [a["activity_id"] for a in c.pull_activities(5, DAY)] == ["1", "2", "3"]
    assert [p for p, _ in calls] == ["worker/activities/pull"] * 2
    assert calls[0][1]["facility_id"] == 5 and calls[0][1]["day"] == DAY and calls[1][1]["cursor"] == "2"
    calls.clear()
    c = BackendClient("https://backend.example/api", TOKEN,
                      transport=_transport({None: {"media": [{"did": "73"}]}}, calls), sleep=lambda s: None)
    assert c.pull_media(5, DAY) == [{"did": "73"}]
    assert calls == [("worker/media/pull", {"facility_id": 5, "day": DAY})]


def _act_build_args(tmp_path, *more):
    tok = tmp_path / "tok"
    tok.write_text(TOKEN + "\n")
    return ["act-build", "--facility", "5", "--root", str(tmp_path / "v"), "--backend", "https://backend.example/api",
            "--token-file", str(tok), *more]


def test_act_build_runs_the_draw_for_each_day(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(act, "build", lambda client, root, fac, day, **k: seen.append((client.base, root, fac, day, k)))
    main(_act_build_args(tmp_path, "--day", "2026-11-26..2026-11-27", "--n-per-board", "7"))
    assert [(s[2], s[3]) for s in seen] == [(5, "2026-11-26"), (5, "2026-11-27")]
    assert seen[0][0] == "https://backend.example/api" and seen[0][1] == tmp_path / "v" and seen[0][4]["n_per_board"] == 7


def test_act_build_has_a_default_of_twenty_per_board(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(act, "build", lambda client, root, fac, day, **k: seen.append(k))
    main(_act_build_args(tmp_path, "--day", DAY))
    assert seen[0]["n_per_board"] == 20


def test_act_build_back_goes_from_yesterday_to_that_many_days_before_it(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    seen = []
    monkeypatch.setattr(act, "build", lambda client, root, fac, day, **k: seen.append(day))
    main(_act_build_args(tmp_path, "--day", "auto", "--back", "7"))
    yesterday = datetime.now(ZoneInfo("Asia/Shanghai")).date() - timedelta(days=1)
    assert seen == [(yesterday - timedelta(days=k)).isoformat() for k in range(8)]


# ---------------------------------------------------------------------- Content-Length --
def _post_raw(base, path, headers, body=b""):
    host, port = base.replace("http://", "").split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=3)
    c.putrequest("POST", path, skip_accept_encoding=True)
    for k, v in headers.items():
        c.putheader(k, v)
    c.endheaders(body)
    r = c.getresponse()
    out = (r.status, r.read())
    c.close()
    return out


def test_an_answer_needs_a_plain_content_length(served):
    base, root, *_ = served
    base_headers = {"Content-Type": "application/json", "X-Review": "1"}
    path = f"/act/{UNIT}/marks"
    for bad in (None, "-5", "abc", "", "1e3", "0x10", " "):
        headers = dict(base_headers) | ({} if bad is None else {"Content-Length": bad})
        code, body = _post_raw(base, path, headers)  # a server that tried to read would wait for bytes that never come
        assert code == 400 and "Content-Length" in json.loads(body)["error"], bad
    assert not (root / "act" / UNIT / "act_marks.json").exists()
    ok = json.dumps({"i": 0, "answer": ["holding"], "list": act.ANSWER_LIST}).encode()
    assert _post_raw(base, path, base_headers | {"Content-Length": str(len(ok))}, ok)[0] == 200  # the control


# ----------------------------------------------------------------- the bound is rounded down --
def test_a_bound_is_shown_rounded_down_to_a_tenth_of_a_percent():
    assert [act._pct_down(x) for x in (0.8316, 0.99999, 1.0, 0.0, 0.12349, 0.5, None)] == [
        "83.1%", "99.9%", "100.0%", "0.0%", "12.3%", "50.0%", ""]
    cp = cp_lower(20, 20)
    assert f"{cp:.1%}" != act._pct_down(cp) and act._pct_down(cp) == f"{math.floor(cp * 1000) / 10:.1f}%"


def test_a_units_page_shows_the_bound_rounded_down(served):
    base, _, _, fz = served
    for it in fz["items"]:
        _answer(base, it["i"], it["expected"])
    _answer(base, done=True)
    text = _req(f"{base}/act/{UNIT}/results")[1].decode()
    assert act._pct_down(cp_lower(1, 1)) == "2.4%"  # one scored answer per group, all agreeing: 0.02499… is shown as 2.4 %
    assert "2.4%" in text and " 2.5%" not in text and ">2.5%" not in text


# ------------------------------------------------------------------------------ coverage --
def test_the_coverage_of_a_board_day_is_shown_on_the_list_and_on_the_results(tmp_path):
    acts = [activity(1, start=1000, last=1100, tracks=((12, 1001.0),)),            # with video and a box
            activity(2, start=2000, last=2100, tracks=((13, 2001.0),)),            # with video, no box
            activity(3, start=3000, last=3400, tracks=((14, 3001.0),)),            # runs past the recording: truncated
            activity(4, start=9000, last=9100), activity(5, start=9200, last=9300)]  # no recording at their start
    media = [footage("73", "S", 900, 3200), tracks_row("73", "S")]
    files = {turl("73", "S"): tracks_file([frame(1010.0)], start=900.0)}
    build(tmp_path, acts, media, files)
    fz = unit_of(tmp_path)
    assert act.coverage_row(fz) == {"pulled": 5, "with_video": 3, "no_video": 2, "truncated": 1, "no_box": 2, "drawn": 3,
                                    "drawn_by": "week_old"}
    store = act.ActStore(tmp_path / "verify")
    index = act.index_html(store)
    for head in ("pulled", "with video", "no video", "truncated", "no box", "drawn", "drawn by"):
        assert head in index
    assert "<td>5</td><td>3</td><td>2</td><td>1</td><td>2</td><td>3</td><td>week_old</td>" in index
    marks = {"answers": {}, "done": True, "reviewer": ""}
    results = act.results_html(UNIT, fz, marks)
    assert "<td>5</td><td>3</td><td>2</td><td>1</td><td>2</td><td>3</td><td>week_old</td>" in results


# =================================================================== round 4 ==================================
# ------------------------------------------------------------- I1: the whole chain, I2: 20 hours --
def test_a_board_is_complete_only_when_the_chain_of_every_activity_reaches_its_last_second(tmp_path):
    a = activity(1, start=1000, last=2500)                       # runs from R1 into R2
    r1 = [footage("73", "R1", 900, 1800), tracks_row("73", "R1")]
    r2 = [footage("73", "R2", 1800, 3600), tracks_row("73", "R2")]
    assert build(tmp_path / "r1", [a], r1, today=SOON, now=T0)[0] == []                       # R2 (the bigger) is not up yet
    assert build(tmp_path / "r2_no_tracks", [a], r1 + r2[:1], today=SOON, now=T0)[0] == []    # R2 is up, its tracks file is not
    paths, _, _ = build(tmp_path / "all", [a], r1 + r2, today=SOON, now=T0)
    it = unit_of(tmp_path / "all")["items"][0]
    assert len(paths) == 1 and len(it["parts"]) == 2 and it["truncated"] is False
    assert unit_of(tmp_path / "all")["counts"]["drawn_by"] == "complete"


def test_a_clip_with_a_missing_continuation_waits_instead_of_freezing_cut(tmp_path):
    a = activity(1, start=1000, last=2500, tracks=((12, 1001.0),))
    media = [footage("73", "R1", 900, 1800), tracks_row("73", "R1"), footage("73", "R2", 1800, 3600)]  # R2's tracks row missing
    paths, _, _ = build(tmp_path, [a], media, today=SOON, now=T0)
    assert paths == [] and unit_of(tmp_path) is None


def test_a_board_whose_activity_outlasts_every_recording_is_drawn_by_the_other_rules(tmp_path):
    a = activity(1, start=1000, last=2500)
    media = [footage("73", "R1", 900, 1800), tracks_row("73", "R1")]   # nothing carries on, ever
    assert build(tmp_path, [a], media, today=SOON, now=T0)[0] == []
    paths, _, _ = build(tmp_path, [a], media, today=SOON, now=T0 + 20 * HOURS)
    fz = unit_of(tmp_path)
    assert len(paths) == 1 and fz["counts"]["drawn_by"] == "stable" and fz["items"][0]["truncated"] is True


def test_twelve_hours_of_an_unchanged_set_is_not_taken_for_stopped_uploads(tmp_path):
    partial = [footage("73", "S1", 900, 2000), tracks_row("73", "S1")]  # S2, which holds activity 2, comes tonight
    assert build(tmp_path, two_starts(), partial, today=SOON, now=T0)[0] == []                  # 08:00: waiting
    assert build(tmp_path, two_starts(), partial, today=SOON, now=T0 + 12 * HOURS)[0] == []     # a 20:00 run by hand: still waiting
    assert build(tmp_path, two_starts(), partial, today=SOON, now=T0 + 19 * HOURS)[0] == []
    paths, _, _ = build(tmp_path, two_starts(), partial, today=SOON, now=T0 + 20 * HOURS)       # the whole 18 h gap has passed
    assert len(paths) == 1 and unit_of(tmp_path)["counts"]["drawn_by"] == "stable"


def test_the_unit_says_which_rule_drew_it(tmp_path):
    build(tmp_path / "week", two_starts(), [], today=date(2026, 12, 4), now=T0)
    assert unit_of(tmp_path / "week")["counts"]["drawn_by"] == "week_old"
    build(tmp_path / "complete", two_starts(), held_media(), today=SOON, now=T0)
    assert unit_of(tmp_path / "complete")["counts"]["drawn_by"] == "complete"


# ------------------------------------------------------------------------- I3: a durable write --
def test_frozen_json_is_written_with_the_same_fsynced_atomic_write(tmp_path, monkeypatch):
    synced = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(fd) or real(fd))
    build(tmp_path, two_starts(), held_media(), today=SOON, now=T0)
    # media.json and frozen.json are each written through _atomic_json: two syncs for one unit
    assert len(synced) >= 2
    assert not list((tmp_path / "verify" / "act").rglob("*.tmp"))
    assert not os.access(unit_dir(tmp_path) / "frozen.json", os.W_OK)


def _unreadable(tmp_path, with_marks=False, did="73"):
    u = unit_dir(tmp_path, did)
    u.mkdir(parents=True)
    (u / "frozen.json").write_text("")  # what a power cut after a rename without a sync can leave
    if with_marks:
        (u / "act_marks.json").write_text(json.dumps({"answers": {"0": "holding"}, "done": False, "reviewer": ""}))
    return u


def test_the_list_shows_an_unreadable_unit_and_still_works(tmp_path):
    good, _, _ = build(tmp_path / "ok", two_starts("74"), held_media("74"), today=SOON, now=T0)
    root = tmp_path / "ok" / "verify"
    u = root / "act" / f"5_{DAY}_73"
    u.mkdir(parents=True)
    (u / "frozen.json").write_text("{not json")
    page = act.index_html(act.ActStore(root))
    assert "unreadable" in page and f"5_{DAY}_73" in page and f"5_{DAY}_74" in page


def test_an_unreadable_unit_without_answers_is_drawn_again(tmp_path):
    _unreadable(tmp_path)
    log = Log()
    paths, _, _ = build(tmp_path, two_starts(), held_media(), today=SOON, now=T0, log=log)
    assert [p.parent.name for p in paths] == [f"5_{DAY}_73"] and unit_of(tmp_path)["items"]
    assert any("unreadable" in line for line in log)


def test_an_unreadable_unit_with_answers_is_never_redrawn(tmp_path):
    u = _unreadable(tmp_path, with_marks=True)
    log = Log()
    paths, client, _ = build(tmp_path, two_starts(), held_media(), today=SOON, now=T0, log=log)
    assert paths == [] and (u / "frozen.json").read_text() == "" and (u / "act_marks.json").exists()
    assert any("unreadable" in line and "answers" in line for line in log)


def test_an_unreadable_unit_the_check_page_has_marks_for_is_never_redrawn(tmp_path):
    """Until it is marked done a unit checked on the check page has no act_marks.json: its marks are in act_check.json, and
    they refer to the unit's clips, words and readings by number just as blind answers do."""
    u = _unreadable(tmp_path)
    (u / act.CHECK_FILE).write_text(json.dumps({"marks": {"0": {"holding": "right"}}, "reviewer": ""}))
    log = Log()
    paths, client, _ = build(tmp_path, two_starts(), held_media(), today=SOON, now=T0, log=log)
    assert paths == [] and (u / "frozen.json").read_text() == "" and (u / act.CHECK_FILE).exists()
    assert any("unreadable" in line and "left as it is" in line for line in log)


# ---------------------------------------------------------------------- I4: one board's failure --
def test_a_cut_download_of_one_boards_tracks_does_not_stop_the_others(tmp_path):
    acts = two_starts("73") + two_starts("74")
    media = held_media("73") + held_media("74")

    class Cut(Files):
        def __call__(self, url):
            raise http.client.IncompleteRead(b"x", 10)

    paths, _, _ = build(tmp_path, acts, media, Cut(), today=SOON, now=T0)
    assert sorted(p.parent.name for p in paths) == [f"5_{DAY}_73", f"5_{DAY}_74"]
    assert all(it["no_box"] for it in unit_of(tmp_path, "74")["items"])


def test_an_unexpected_error_on_one_board_skips_it_and_keeps_the_day_open(tmp_path, monkeypatch):
    acts = two_starts("73") + two_starts("74")
    media = held_media("73") + held_media("74")
    real, calls = act._sample, []

    def boom(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("a bug on the first board")
        return real(*a, **k)

    monkeypatch.setattr(act, "_sample", boom)
    log = Log()
    paths, _, _ = build(tmp_path, acts, media, today=date(2026, 12, 4), now=T0, log=log)  # a final day
    assert [p.parent.name for p in paths] == [f"5_{DAY}_74"] and unit_of(tmp_path, "73") is None
    assert any("73" in line and "RuntimeError" in line for line in log)
    assert not (tmp_path / "verify" / "act" / f"5_{DAY}.final").exists()  # a board failed: the day stays open
    monkeypatch.setattr(act, "_sample", real)
    paths, _, _ = build(tmp_path, acts, media, today=date(2026, 12, 5), now=T0)
    assert [p.parent.name for p in paths] == [f"5_{DAY}_73"]
    assert (tmp_path / "verify" / "act" / f"5_{DAY}.final").exists()


# -------------------------------------------------------------------- I8: what the weight is --
def test_a_pooled_cell_shows_all_the_volume_pulled_and_the_volume_that_weighs(tmp_path):
    scored = _answered("73", "holding", 5, 5, 10)
    not_scored = (_unit("73", [_it(0, "73", "holding")], {"holding": 90}), {"0": "cant_tell"})
    p = _pool(scored, not_scored)
    cell = p["cells"][0]
    assert (cell["pulled"], cell["volume"]) == (100, 10) and p["excluded"]["volume"] == 90
    root = tmp_path / "verify"
    for k, (fz, ans) in enumerate((scored, not_scored)):
        fz = fz | {"day": f"2026-11-2{k}", "facility_id": "5"}
        d = root / "act" / f"5_2026-11-2{k}_73"
        d.mkdir(parents=True)
        (d / "frozen.json").write_text(json.dumps(fz))
        (d / "act_marks.json").write_text(json.dumps({"answers": ans, "done": True, "reviewer": ""}))
    page = act.index_html(act.ActStore(root))
    assert "pulled (all days)" in page and "pulled on days with a scored answer (the weight)" in page
    assert "<td>100</td><td>10</td>" in page


# ------------------------------------------------------------ the check page (#115, owner 2027-01-01) --
# owner 2027-01-01: "The purpose of this review page is to judge the correctness of the model, right? ... show what the
# model read, the reviewer judge its correctness, just like the second look page. Add the 'how close the person was to the
# baby' reading; after that (below), allow the reviewer to add more activity labels and comments; add a scrub line on the
# clip". And for the closeness: "Just a closeness number, and 1 small button": 距离:1 on the left, 错 on the right.
READINGS = [[1000, "holding", 1], [1020, "soothing", 2], [1040, "holding", None]]


@pytest.fixture
def served_check(tmp_path):
    """A unit nobody answered blind: one clip whose stay kept its readings (two words, three 距离 readings, the last
    without a level), one from before the readings were kept."""
    acts = [activity(1, kind="bathing", start=1000, last=1100, tracks=((12, 1001.0),), actions={"holding": 2, "soothing": 1},
                     readings=READINGS),
            activity(2, kind="nearby", start=2000, last=2100, tracks=((13, 2001.0),), actions={"chores": 1})]
    media = [footage("73", "S", 900, 5000), tracks_row("73", "S")]
    files = {turl("73", "S"): tracks_file([frame(1010.0), frame(2010.0, ids=(13,))], start=900.0)}
    httpd, args = _serve(tmp_path, acts, media, files)
    yield args
    httpd.shutdown()


def _check(base, i=None, answer=None, unit=UNIT, **more):
    """A clip's check answer as the page sends it: the clip's whole set of tokens."""
    body = ({"i": i, "answer": [] if answer is None else answer} if i is not None else {}) | more
    return _req(f"{base}/act/{unit}/check/marks", json.dumps(body).encode(), REVIEW, "POST")


def test_the_draw_keeps_where_each_closeness_reading_falls_in_the_footage(tmp_path):
    media = [footage("73", "S", 900, 5000), tracks_row("73", "S")]
    files = {turl("73", "S"): tracks_file([frame(1010.0)], start=900.0)}
    odd = [[990, "holding", 1], [1000, "holding", 1], [1040, "chores", None], [1020, "soothing", 2], [1060, "x", 7],
           [1080, "x", True], [1105, "holding", 3], [1106, "holding", 3], "junk", [None, "x", 1], [1090, "x"]]
    fz, it = one(tmp_path, activity(1, readings=odd), media, files)
    # in time order, from 5 s before the start to 5 s after the last second; a level that is not 1..5 is kept without one
    assert it["parts"][0]["prox"] == [[100.0, 1], [120.0, 2], [140.0, None], [160.0, None], [180.0, None], [205.0, 3]]
    assert it["activity"]["readings"] == odd                      # the stay as it was pulled stays in the draw
    assert act.prox_readings(it) == [(0, 0, 100.0, 1), (1, 0, 120.0, 2), (2, 0, 140.0, None), (3, 0, 160.0, None),
                                     (4, 0, 180.0, None), (5, 0, 205.0, 3)]


def test_a_stay_pulled_without_readings_freezes_no_closeness(tmp_path):
    media = [footage("73", "S", 900, 5000), tracks_row("73", "S")]
    fz, it = one(tmp_path, activity(1), media, {turl("73", "S"): tracks_file([frame(1010.0)], start=900.0)})
    assert "prox" not in it["parts"][0] and act.prox_readings(it) == []
    fz, it = one(tmp_path / "b", activity(1, readings="no"), media, {turl("73", "S"): tracks_file([frame(1010.0)], start=900.0)})
    assert "prox" not in it["parts"][0]
    fz, it = one(tmp_path / "c", activity(1, readings=[]), media, {turl("73", "S"): tracks_file([frame(1010.0)], start=900.0)})
    assert it["parts"][0]["prox"] == []                           # readings were sent, and none fell in the clip


def test_each_part_of_a_clip_gets_the_readings_of_its_own_recording_and_opens_with_the_one_in_force(tmp_path):
    media = [footage("73", "r1", 900, 1500), tracks_row("73", "r1"), footage("73", "r2", 1503, 2200),
             footage("73", "r3", 2203, 4000), tracks_row("73", "r3")]
    files = {turl("73", "r1"): tracks_file([frame(1100.0)], start=900.0), turl("73", "r3"): tracks_file([frame(2500.0)], start=2203.0)}
    rd = [[1000, "holding", 1], [1500, "holding", 2], [2200, "holding", 3], [2300, "holding", 4], [3010, "holding", 5]]
    fz, it = one(tmp_path, activity(1, start=1000, last=3000, readings=rd), media, files)
    # the moment a part stops belongs to it, not to the next one; past the clip's end nothing is kept
    assert [p["prox"] for p in it["parts"]] == [[[100.0, 1], [600.0, 2]], [[697.0, 3]], [[97.0, 4]]]
    d = act.check_data(UNIT, fz)
    served = next(x for x in d["items"] if x["i"] == it["i"])
    assert [p["prox"] for p in served["parts"]] == [[[100.0, 1, 0], [600.0, 2, 1]],
                                                    [[0, 2, 1], [697.0, 3, 2]],      # opens with the reading still in force
                                                    [[0, 3, 2], [97.0, 4, 3]]]
    assert served["prox"] == [0, 1, 2, 3]


def test_a_unit_nobody_answered_blind_shows_the_models_words_and_still_not_the_name_the_person_or_a_link(served_check):
    base, root, _, fz = served_check
    k = {it["kind"]: it["i"] for it in fz["items"]}
    secrets = ["bathing", "nearby", "actor", "person-", "secret", "m|p", "settled", '"kind"', '"expected"', '"activity"',
               '"actions"', '"away"', '"tracks"', '"prov"', '"readings"', "activity_id", "room_id", "windows", "truncated",
               "\"camera\"", IMAGE_PREFIX, "upvbbv", "evidence/", ".mp4", "系统说", "请判断", "只是在宝宝身边"]
    secrets += [it["activity"]["person_id"] for it in fz["items"]] + [it["activity"]["actor_key"] for it in fz["items"]]
    seen = []
    for method, path, body in (("GET", f"/act/{UNIT}", None), ("GET", f"/act/{UNIT}/check/marks", None),
                               ("POST", f"/act/{UNIT}/check/marks", json.dumps({"i": k["bathing"], "answer": ["holding:right"]}).encode()),
                               ("GET", f"/act/{UNIT}/check/marks", None), ("GET", f"/act/{UNIT}/results", None)):
        code, data, headers = _req(base + path, body, REVIEW if body else None, method)
        seen.append((path, data.decode("utf-8", "replace") + json.dumps(headers)))
    for path, text in seen:
        assert not [x for x in secrets if x in text], path
    # the list counts cut clips per unit and explains the blind figures' "nearby" group: neither says anything of a clip
    assert not [x for x in secrets if x in _req(f"{base}/act")[1].decode() and x not in ("truncated", "nearby")]
    page = next(t for p, t in seen if p == f"/act/{UNIT}")
    data = _data(page)
    assert set(data) == {"night", "day", "n", "done", "has_blue", "options", "single", "list", "text", "items", "second", "check"}
    assert data["options"] == [] and data["single"] == [] and data["done"] is False and "links" not in data
    assert data["text"] == {"answer": None, "label": "其它", "ask": "+other", "hint": "备注（可不填；选了「其它」请写这个人在做什么）"}
    assert data["second"]["title"] == "" and "距离" in data["second"]["intro"] and "blind" not in data["second"]["intro"]
    assert [it["i"] for it in data["items"]] == [0, 1]              # in their own order: no blind answer to sort by
    for it in data["items"]:
        assert set(it) == {"i", "parts", "second", "prox"} and set(it["second"]) == {"head", "lines", "rows", "options"}
        assert set(it["parts"][0]) == {"video", "clip_from", "clip_to", "boxes", "blue", "frame_w", "frame_h", "no_box", "prox"}
        assert it["second"]["lines"] == [] and it["parts"][0]["video"] == f"/act/{UNIT}/video/{it['i']}/0"
    kept, bare = (next(it for it in data["items"] if it["i"] == k[x]) for x in ("bathing", "nearby"))
    assert kept["second"]["head"] == "① 模型读到这个人在（约每 20 秒读一次）："
    assert kept["second"]["rows"] == ["抱着宝宝（holding） · 读到 2 次", "安抚（soothing） · 读到 1 次"]
    assert kept["second"]["options"] == [["holding:right", "对", "1", 0], ["holding:wrong", "不对", "2", 0],
                                         ["holding:cant_tell", "看不清", "3", 0], ["soothing:right", "对", "4", 1],
                                         ["soothing:wrong", "不对", "5", 1], ["soothing:cant_tell", "看不清", "6", 1]]
    assert kept["parts"][0]["prox"] == [[100.0, 1, 0], [120.0, 2, 1], [140.0, None, 2]] and kept["prox"] == [0, 1]
    assert bare["second"]["rows"] == ["做杂务（chores） · 读到 1 次"] and bare["parts"][0]["prox"] == [] and bare["prox"] == []


def test_what_the_check_page_offers_to_add_the_box_answers_and_the_closeness_texts():
    fz = {"day": DAY, "items": []}
    d = act.check_data(UNIT, fz)["check"]
    # every activity may be added; "only near" and "not with the baby" are closeness, which 距离 on the box covers
    assert d["adds"] == [["+holding", "抱着宝宝", "q"], ["+changing", "换尿布", "w"], ["+feeding", "喂奶", "e"], ["+burping", "拍嗝", "r"],
                         ["+bath", "洗澡 / 水中扶抱", "a"], ["+dressing_drying", "穿衣 / 擦干", "s"], ["+soothing", "安抚", "d"],
                         ["+massage", "按摩 / 抚触", "f"], ["+play", "玩耍", "g"], ["+cleaning", "清洁护理", "h"],
                         ["+photo", "拍照", "t"], ["+other", "其它", "y"]]
    assert d["box"] == [["!wrong_person", dict(act.KIND_OPTIONS)["wrong_person"], "z"], ["!cant_tell", "看不清", "c"]]
    assert d["prox"] == {"key": "x", "label": "距离:", "wrong": "错"} and d["adds_head"].startswith("② 模型没说到")
    keys = [o[2] for o in d["adds"] + d["box"]] + [d["prox"]["key"]]
    assert len(set(keys)) == len(keys) and not set(keys) & set("123456789")   # no key twice, none a word's mark


def test_check_marks_save_as_one_set_per_clip_and_refuse_what_the_clip_does_not_hold(served_check):
    base, root, _, fz = served_check
    unit = root / "act" / UNIT
    k = {it["kind"]: it["i"] for it in fz["items"]}
    kept, bare = k["bathing"], k["nearby"]
    A = act.ActStore(root)
    assert A.first_answer_at(UNIT) is None
    assert json.loads(_req(f"{base}/act/{UNIT}/check/marks")[1]) == {"answers": {}, "texts": {}, "reviewer": ""}
    code, body, _ = _check(base, kept, ["~1", "!wrong_person", "+cleaning", "soothing:wrong", "+holding", "holding:right"],
                           text="  在剪指甲，\n不是换尿布 ", reviewer="me")
    want = ["holding:right", "soothing:wrong", "+holding", "+cleaning", "!wrong_person", "~1"]    # the tokens' own order
    assert code == 200 and json.loads(body) == {"answers": {str(kept): want}, "texts": {str(kept): "在剪指甲， 不是换尿布"},
                                                "reviewer": "me"}
    assert _check(base, bare, None, text="只有备注")[0] == 200                # a note on a clip without a mark
    saved = json.loads((unit / "act_check.json").read_text())
    assert saved["marks"] == {str(kept): {"holding": "right", "soothing": "wrong"}}
    assert saved["adds"] == {str(kept): ["holding", "cleaning"]} and saved["box"] == {str(kept): ["wrong_person"]}
    assert saved["prox"] == {str(kept): [1]} and saved["notes"] == {str(kept): "在剪指甲， 不是换尿布", str(bare): "只有备注"}
    assert saved["reviewer"] == "me" and isinstance(saved["updated_at"], int)
    assert isinstance(A.first_answer_at(UNIT), int) and A.first_answer_at(UNIT) > 0   # blue boxes written later are not shown
    assert _check(base, kept, ["holding:right"])[0] == 200                    # a later set replaces the earlier one; the note stays
    log = [json.loads(x) for x in (unit / "act_check.log").read_text().splitlines()]
    assert [(r["i"], r["marks"], r["adds"], r["box"], r["prox"], r["note"]) for r in log] == [
        (kept, {"holding": "right", "soothing": "wrong"}, ["holding", "cleaning"], ["wrong_person"], [1], "在剪指甲， 不是换尿布"),
        (bare, None, None, None, None, "只有备注"), (kept, {"holding": "right"}, None, None, None, "在剪指甲， 不是换尿布")]
    assert log[2]["replaced"] == {"marks": {"holding": "right", "soothing": "wrong"}, "adds": ["holding", "cleaning"],
                                  "box": ["wrong_person"], "prox": [1], "note": "在剪指甲， 不是换尿布"}
    state = (unit / "act_check.json").read_bytes()
    for bad in ({"i": kept, "answer": ["holding:right", "holding:wrong"]},   # two marks, one word
                {"i": kept, "answer": ["holding:yes"]}, {"i": kept, "answer": ["right"]}, {"i": kept, "answer": ["chores:right"]},
                {"i": bare, "answer": ["holding:right"]},                    # a word the model did not read in that clip
                {"i": kept, "answer": ["~2"]},                               # a reading without a level
                {"i": kept, "answer": ["~3"]}, {"i": bare, "answer": ["~0"]},   # no such reading; a clip that kept none
                {"i": kept, "answer": ["+nearby"]}, {"i": kept, "answer": ["+not_with_baby"]}, {"i": kept, "answer": ["+cant_tell"]},
                {"i": kept, "answer": ["!holding"]}, {"i": kept, "answer": ["holding"]}, {"i": kept, "answer": ["bathing:right"]},
                {"i": kept, "answer": ["+holding", "+holding"]}, {"i": kept, "answer": "holding:right"}, {"i": kept, "answer": [5]},
                {"i": 2, "answer": []}, {"i": "0", "answer": []}, {"i": True, "answer": []}, {"i": kept}, {"answer": []},
                {"i": kept, "answer": [], "text": "x" * 201}, {"i": kept, "answer": [], "text": 5}, {}, []):
        assert _req(f"{base}/act/{UNIT}/check/marks", json.dumps(bad).encode(), REVIEW, "POST")[0] == 400, bad
    ok = json.dumps({"i": kept, "answer": ["holding:right"]}).encode()
    assert _req(f"{base}/act/{UNIT}/check/marks", ok, {"Content-Type": "application/json"}, "POST")[0] == 403   # no X-Review
    assert _req(f"{base}/act/9_2026-01-01_73/check/marks", ok, REVIEW, "POST")[0] == 404
    assert (unit / "act_check.json").read_bytes() == state and not list(unit.glob("*.tmp"))
    # odd saved values read as nothing
    (unit / "act_check.json").write_text(json.dumps({
        "marks": {str(kept): {"holding": "wrong", "chores": "right", "soothing": 5}, str(bare): "right", "7": {"holding": "right"}},
        "adds": {str(kept): ["cleaning", "nearby", 5, "holding"], str(bare): "holding"}, "box": {str(kept): ["holding", "cant_tell"]},
        "prox": {str(kept): [2, 0, "1", True, 9]}, "notes": {str(kept): 5, str(bare): "ok", "7": "x"}}))
    assert json.loads(_req(f"{base}/act/{UNIT}/check/marks")[1]) == {
        "answers": {str(kept): ["holding:wrong", "+holding", "+cleaning", "!cant_tell", "~0"]}, "texts": {str(bare): "ok"}, "reviewer": ""}
    # a damaged file is shown as no marks, and is never written over
    cut = '{"marks": {"0": {"hol'
    (unit / "act_check.json").write_text(cut)
    code, body, _ = _check(base, kept, ["holding:right"])
    assert code == 400 and "cannot be read" in json.loads(body)["error"] and (unit / "act_check.json").read_text() == cut
    assert json.loads(_req(f"{base}/act/{UNIT}/check/marks")[1])["answers"] == {}
    assert _req(f"{base}/act/{UNIT}")[0] == 200 and _req(f"{base}/act")[0] == 200


def test_the_two_ways_of_checking_a_unit_never_mix(served_check):
    base, root, _, fz = served_check
    unit = root / "act" / UNIT
    k = {it["kind"]: it["i"] for it in fz["items"]}
    assert _check(base, k["bathing"], ["holding:right"])[0] == 200
    code, body, _ = _answer(base, k["bathing"], ["holding"])               # a blind answer on a unit the check page began
    assert code == 400 and "checked on its own page" in json.loads(body)["error"] and not (unit / "act_marks.json").exists()
    for path in (f"/act/{UNIT}/second", f"/act/{UNIT}/second/marks"):        # no second look (once it is done: see the done test)
        assert _req(base + path)[:2] == (404, act.NO_SECOND)
    assert _second(base, k["bathing"], "holding:right")[:2] == (404, act.NO_SECOND)
    assert "second look" not in _req(f"{base}/act/{UNIT}")[1].decode().lower()   # nor any word of one on its page


def test_a_unit_answered_blind_has_no_check_marks(served):
    base, root, _, fz = served
    assert _answer(base, 0, ["holding"])[0] == 200
    assert _req(f"{base}/act/{UNIT}/check/marks")[0] == 404
    code, body, _ = _check(base, 0, [])
    assert code == 400 and "answered blind" in json.loads(body)["error"]
    assert _check(base, done=True)[0] == 400 and act.ActStore(root).marks(UNIT)["done"] is False
    assert not (root / "act" / UNIT / "act_check.json").exists()
    assert "check" not in _data(_req(f"{base}/act/{UNIT}")[1].decode())     # and it keeps its blind page


def test_a_page_left_open_from_before_the_check_page_must_be_reloaded(served):
    base, root, _, _ = served
    code, body, _ = _req(f"{base}/act/{UNIT}/marks", json.dumps({"i": 0, "answer": ["holding"], "list": 4}).encode(), REVIEW, "POST")
    assert code == 400 and "reload" in json.loads(body)["error"] and act.ANSWER_LIST == 5
    assert not (root / "act" / UNIT / "act_marks.json").exists()


def test_a_checked_unit_is_marked_done_takes_no_more_and_shows_its_own_results(served_check):
    base, root, _, fz = served_check
    k = {it["kind"]: it["i"] for it in fz["items"]}
    kept, bare = k["bathing"], k["nearby"]
    assert _req(f"{base}/act/{UNIT}/results")[0] == 403
    assert _check(base, kept, ["holding:right", "soothing:wrong", "+cleaning", "+other", "~1"], text="<i>剪指甲</i>")[0] == 200
    assert _check(base, bare, ["!wrong_person"], reviewer="Made Up Reviewer")[0] == 200
    listing = html.unescape(_req(f"{base}/act")[1].decode())
    assert "2 of 2 answered" in listing and "shown when done" in listing
    assert "<td class=muted>Made Up Reviewer</td>" in listing               # who is on it shows before it is done too
    assert _check(base, done=True, reviewer="me")[0] == 200
    assert act.ActStore(root).marks(UNIT)["done"] is True
    for path in (f"/act/{UNIT}/second", f"/act/{UNIT}/second/marks"):        # done or not, such a unit has no second look
        assert _req(base + path)[:2] == (404, act.NO_SECOND)
    assert _second(base, kept, "holding:right")[:2] == (404, act.NO_SECOND)
    assert not (root / "act" / UNIT / "act_second.json").exists()
    # the list keeps it out of the blind figures: no row in the blind table, no pulled volume, no second-look sum
    listing = html.unescape(_req(f"{base}/act")[1].decode())
    assert "no finished units yet" in listing and "Second look, the model's words" not in listing
    assert "Units checked with the model's words in sight" in listing and f"/act/{UNIT}/second" not in listing
    # and done, nothing it serves names what the record made of a stay, the person, or a link to the pictures
    secrets = ["bathing", "actor", "person-", "secret", "m|p", "settled", '"kind"', '"expected"', '"activity"', '"actions"', '"away"',
               '"tracks"', '"prov"', '"readings"', "activity_id", "room_id", "windows", '"camera"', IMAGE_PREFIX, "upvbbv",
               "evidence/", ".mp4", "系统说", "只是在宝宝身边"]
    secrets += [it["activity"]["person_id"] for it in fz["items"]] + [it["activity"]["actor_key"] for it in fz["items"]]
    for path in (f"/act/{UNIT}", f"/act/{UNIT}/check/marks", f"/act/{UNIT}/marks", f"/act/{UNIT}/results"):
        code, data, headers = _req(base + path)
        assert code == 200 and not [x for x in secrets if x in data.decode("utf-8", "replace") + json.dumps(headers)], path
    code, body, _ = _check(base, kept, ["holding:wrong"])
    assert code == 400 and "done" in json.loads(body)["error"]
    data = _data(_req(f"{base}/act/{UNIT}")[1].decode())
    assert data["done"] is True and data["links"] == [["results", f"/act/{UNIT}/results"]]   # no second look to go to
    raw = _req(f"{base}/act/{UNIT}/results")[1].decode()
    text = html.unescape(raw)
    assert "<i>剪指甲" not in raw
    assert "Check page, the model's words judged one by one (not a blind score): 2 of 3 words marked." in text
    assert "The model's word was right in 1 of 2 judged; 1 not marked." in text
    assert "The reviewer added an activity the model did not say on 1 of 2 clips: 清洁护理 1 · 其它 1." in text
    assert "距离 (how close the model read the person to the baby): marked wrong in 1 of 2 readings, on the 1 clips that kept them." in text
    assert "About the box: 框没有一直框住同一个人 1 · 看不清 0 (clips)." in text
    assert "<tr><td>抱着宝宝（holding）</td><td>1</td><td>0</td><td>0</td><td>0</td></tr>" in text
    assert "<tr><td>做杂务（chores）</td><td>0</td><td>0</td><td>0</td><td>1</td></tr>" in text
    assert "<tr><td>清洁护理</td><td>1</td></tr>" in text
    assert (f"<tr><td>{kept + 1}</td><td>抱着宝宝（holding） 对 · 安抚（soothing） 不对</td><td>清洁护理 · 其它</td><td>距离:2 错</td>"
            f"<td></td><td><i>剪指甲</i></td></tr>") in text
    assert f"<tr><td>{bare + 1}</td><td></td><td></td><td></td><td>框没有一直框住同一个人</td><td></td></tr>" in text
    for gone in ("Overall agreement", "Name backed by its readings", "Second look", "system said", "bathing", "nearby",
                 f"/act/{UNIT}/second"):
        assert gone not in text, gone                       # no blind figure, no second look to go to, not the record's name
    listing = html.unescape(_req(f"{base}/act")[1].decode())
    assert f"href='/act/{UNIT}/results'>results</a></td>" in listing and f"/act/{UNIT}/second" not in listing
    assert "Units checked with the model's words in sight" in listing and "The model's word was right in 1 of 2 judged" in listing
    assert "Overall agreement: nothing scored yet" in listing               # the blind figures count none of it


def test_the_check_counts_add_up_over_units():
    part = {"video_url": "v", "clip_from": 0, "clip_to": 50, "boxes": [], "frame_w": None, "frame_h": None, "no_box": True}
    items = [{"i": 0, "kind": "holding", "activity": {"actions": {"holding": 2, "chores": 1}},
              "parts": [part | {"prox": [[5, 1], [25, None], [45, 2]]}]},
             {"i": 1, "kind": "nearby", "activity": {"actions": {"chores": 1}}, "parts": [part]}]
    fz = {"day": DAY, "did": "73", "items": items}
    ck = {"marks": {"0": {"holding": "right", "chores": "cant_tell"}}, "adds": {"0": ["photo"], "1": ["photo", "other"]},
          "box": {"1": ["cant_tell"]}, "prox": {"0": [2, 1], "1": [0]}, "notes": {}}
    t = act.check_tally(fz, ck)
    assert t["words"]["total"] == {"right": 1, "wrong": 0, "cant_tell": 1, "unmarked": 1} and t["words"]["pairs"] == 3
    assert t["adds"]["clips"] == 2 and t["adds"]["of"] == 2 and t["adds"]["counts"]["photo"] == 2 and t["adds"]["counts"]["other"] == 1
    assert t["box"] == {"wrong_person": 0, "cant_tell": 1}
    assert t["prox"] == {"readings": 2, "wrong": 1, "clips": 1}             # a reading without a level is not one to judge
    p = act.pooled_check([t, t])
    assert p["words"]["pairs"] == 6 and p["adds"]["clips"] == 4 and p["adds"]["of"] == 4 and p["adds"]["counts"]["photo"] == 4
    assert p["box"]["cant_tell"] == 2 and p["prox"] == {"readings": 4, "wrong": 2, "clips": 2}
    none = act.check_lines(act.check_tally({"day": DAY, "items": [items[1]]}, {"marks": {}, "adds": {}, "box": {}, "prox": {}, "notes": {}}))
    assert none[0] == "Check page, the model's words judged one by one: no word marked yet."
    assert "on 0 of 1 clips." in none[1] and none[2] == "距离: no clip kept the model's closeness readings."


# ------------------------------------------------------------------ the player, under node --
PLAYER_NODE = shutil.which("node")
HARNESS = Path(__file__).with_name("player_harness.js")


def _player(tmp_path, scenario, parts, n_items=1, second=False, done=False, check=False):
    """Run the page's own script against the fake video of ``player_harness.js``; -> its JSON answer. ``second``: the
    second look's page of the same clips; ``check``: the check page's, the first clip with a red box at 1001 s of its
    footage and three 距离 readings, the last without a level."""
    fz = {"day": DAY, "items": [{"i": i, "kind": "holding", "expected": "holding", "parts": [
        {"video_url": f"v{j}", "clip_from": a, "clip_to": b, "boxes": [], "frame_w": None, "frame_h": None, "no_box": True}
        for j, (a, b) in enumerate(parts)]} for i in range(n_items)]}
    if second or check:   # the words the model read: two in the first clip, one in the next
        for it in fz["items"]:
            it["activity"] = {"kind": "holding", "actions": {"holding": 2, "chores": 1} if it["i"] == 0 else {"other": 1}}
    if check:
        fz["items"][0]["parts"][0] |= {"boxes": [[1001, 100, 200, 300, 600]], "frame_w": 1920, "frame_h": 1080, "no_box": False,
                                       "prox": [[1000, 1], [1020, 2], [1040, None]]}
    data = act.second_data("5_2026-11-27_73", fz, {"answers": {}, "texts": {}}) if second \
        else act.check_data("5_2026-11-27_73", fz, done) if check else act.page_data("5_2026-11-27_73", fz, done)
    page = act.night_html(data)
    script = tmp_path / "player.js"
    script.write_text(page.split("<script>", 1)[1].rsplit("</script>", 1)[0], encoding="utf-8")
    out = subprocess.run([PLAYER_NODE, str(HARNESS), str(script), scenario], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(PLAYER_NODE is None, reason="node is not installed: run tests/player_harness.js by hand")


@needs_node
def test_a_clip_whose_last_file_is_shorter_than_its_end_stops_there_and_replays_from_the_clips_start(tmp_path):
    out = _player(tmp_path, "ended_early", [(995, 1800)])  # the mp4 is 0.6 s shorter than the clip's nominal end
    assert "start of the clip" in out["toggle_after_end"]
    assert out["plays"][-1]["t"] == 995  # never 0:00 of the recording


@needs_node
def test_a_part_that_cannot_be_played_says_so_and_leaves_the_answers_usable(tmp_path):
    out = _player(tmp_path, "error", [(995, 1800), (0, 705)])
    assert out["src"].endswith("/video/0/1")
    assert "这一段录像打不开" in out["note"] and "看不清" in out["note"] and out["note_hidden"] is False
    assert out["toggle"] == "Play" and out["answer_posted"] is True
    assert out["note_after_load_hidden"] is True  # the next load clears the note


@needs_node
def test_the_player_still_goes_on_from_part_to_part_and_replays(tmp_path):
    out = _player(tmp_path, "switch", [(995, 1800), (0, 705)])
    assert out["start"] == 995 and out["src"].endswith("/video/0/1") and out["part2_start"] == 0
    assert out["stopped"] is True and "start of the clip" in out["toggle"]
    assert out["plays"][-1]["t"] == 995 and out["plays"][-1]["src"].endswith("/video/0/0")  # replay: part 0, its clip_from


@needs_node
def test_ticks_save_one_at_a_time_as_whole_sets_and_the_clip_stays_until_the_reviewer_moves_on(tmp_path):
    out = _player(tmp_path, "ticks", [(995, 1800)], n_items=2)
    assert out["posted_while_first_waits"] == 1  # the second tick waits for the first save: they cannot arrive out of order
    assert out["bodies"] == [["holding"], ["holding", "feeding"], ["wrong_person"], ["holding"], [], ["holding"]]
    assert out["src"].endswith("/video/0/0")  # ticking never jumps to the next clip
    assert out["done_waits"] is True and out["last_post"] == {"done": True}  # "Mark done" waits for the tick before it
    assert "Marking this unit done" in out["late_status"]  # a tick after "Mark done" is refused in sight, never lost
    assert out["after_next"].endswith("/video/1/0")  # the right-arrow key moves on


@needs_node
def test_each_button_shows_its_key_and_letters_tick_the_new_answers_but_browser_shortcuts_do_not(tmp_path):
    out = _player(tmp_path, "keys", [(995, 1800)])
    assert out["lists"] and set(out["lists"]) == {act.ANSWER_LIST}  # every answer carries the page's list number
    assert out["labels"] == ["1. 抱着宝宝", "2. 换尿布", "3. 喂奶", "R. 拍嗝", "4. 洗澡 / 水中扶抱", "5. 穿衣 / 擦干", "6. 安抚",
                             "Q. 按摩 / 抚触", "W. 玩耍", "E. 清洁护理", "T. 拍照", "Y. 其它", "7. 只是在宝宝身边",
                             "8. 没有和宝宝在一起",
                             "9. " + dict(act.KIND_OPTIONS)["wrong_person"], "0. 看不清"]
    assert out["bodies"] == [["massage"], ["massage", "play"], ["massage", "play", "cleaning"],
                             ["holding", "massage", "play", "cleaning"],  # Ctrl+W, Cmd+1, Alt+E and a name typed: nothing
                             ["holding", "burping", "massage", "play", "cleaning"],
                             ["holding", "burping", "massage", "play", "cleaning", "nearby"],
                             ["holding", "burping", "massage", "play", "cleaning", "nearby", "not_with_baby"],
                             ["wrong_person"], ["cant_tell"]]


@needs_node
def test_a_save_that_fails_stays_in_sight_holds_up_done_and_a_re_read_keeps_newer_ticks(tmp_path):
    out = _player(tmp_path, "fail", [(995, 1800)], n_items=2)
    assert "Not saved" in out["after_fail"] and "clip 1" in out["after_fail"]
    assert "Not saved" in out["after_other_save"] and "clip 1" in out["after_other_save"]  # a later save elsewhere hides nothing
    assert out["done_refused"] is True and "clip 1" in out["after_done"]  # the unit is not closed over a change that did not save
    assert out["after_fix"] == "Saved"
    assert out["bodies"] == [[0, ["holding"]], [0, ["holding", "feeding"]], [1, ["changing"]], [0, ["holding", "feeding"]],
                             [0, ["holding", "feeding", "soothing"]], [0, ["holding", "feeding", "soothing", "nearby"]],
                             [0, ["holding", "feeding", "dressing_drying", "soothing", "nearby"]]]  # nearby survived the re-read
    assert out["end"] == "Saved"


@needs_node
def test_the_text_box_shows_with_other_saves_on_its_own_and_done_reminds_of_an_other_without_text(tmp_path):
    out = _player(tmp_path, "other_text", [(995, 1800)], n_items=2)
    assert out["hidden_at_start"] is True and out["hidden_after_other"] is False and out["hint"] == "其它：这个人在做什么？（可不填）"
    # the tick, the text on its own, then another tick that carries no text (the saved text stays)
    assert out["posts"] == [[0, ["other"], None], [0, ["other"], "剪头发"], [0, ["holding", "other"], None], [1, ["other"], None]]
    assert out["hidden_on_next"] is True and out["value_on_next"] == "" and out["value_back"] == "剪头发"
    assert out["typed_while_other_is_not_ticked"] == 0  # a text is never sent for a clip without 其它
    assert out["confirms"] == ["1 clip(s) ticked 其它 have no text. Mark this unit done anyway? It takes no more answers "
                               "after that."]


@needs_node
def test_the_second_looks_page_marks_each_word_one_of_three_saves_to_its_own_address_and_cannot_mark_done(tmp_path):
    out = _player(tmp_path, "second", [(995, 1800)], n_items=2, second=True)
    assert out["rows"] == [["抱着宝宝（holding） · 读到 2 次", "1. 对", "2. 不对", "3. 看不清"],
                           ["做杂务（chores） · 读到 1 次", "4. 对", "5. 不对", "6. 看不清"]]
    assert out["head"] == "模型读到这个人在（约每 20 秒读一次）：" and out["title"].endswith(" · second look")
    assert out["done_hidden"] is True and "not a blind score" in out["howto"]
    assert out["text_hidden"] is False and out["hint"] == "备注（可不填）"
    addr = "/act/5_2026-11-27_73/second/marks"
    assert out["posts"] == [[addr, 0, ["holding:right"], None],                          # 1: the first word is right
                            [addr, 0, ["holding:wrong"], None],                          # 2: one mark a word
                            [addr, 0, ["holding:wrong", "chores:right"], None],          # 4: the second word, beside it
                            [addr, 0, ["chores:right"], None],                           # 2 again: unmarked
                            [addr, 0, ["chores:right"], "备注"]]
    assert out["gets"] == [addr]
    assert out["rows_of_the_next_clip"] == [["其它（other） · 读到 1 次", "1. 对", "2. 不对", "3. 看不清"]]   # redrawn for each clip
    assert out["next_post"] == [addr, 1, ["other:cant_tell"], None]


@needs_node
def test_words_whose_save_failed_stay_in_the_box_hold_up_done_and_go_with_the_next_save_of_their_clip(tmp_path):
    out = _player(tmp_path, "text_fail", [(995, 1800)], n_items=2)
    assert "Not saved" in out["after_fail"] and "clip 1" in out["after_fail"] and "kept in the box" in out["after_fail"]
    assert out["box_after_fail"] == "剪头发" and out["done_refused"] is True   # nothing typed is lost, nothing closed over it
    assert out["after_tick"] == "Saved" and out["box_after_tick"] == "剪头发" and out["saved_texts"] == {"0": "剪头发"}
    assert out["posts"] == [[0, ["other"], None], [0, ["other"], "剪头发"],              # the second one failed
                            [0, ["holding", "other"], "剪头发"],                        # so the next save carries the words
                            [0, ["holding", "other", "nearby"], None]]                  # and once saved they travel no more


@needs_node
def test_a_reply_that_comes_while_the_reviewer_types_does_not_overwrite_the_box(tmp_path):
    out = _player(tmp_path, "typing", [(995, 1800)])
    assert out["value_while_typing"] == "正在打字" and out["value_after_leaving"] == "正在打字"
    assert out["posts"] == [[0, ["other"], None], [0, ["other"], "正在打字"]]
    assert out["enter_blurs"] is True and out["enter_in_an_input_method_does_not"] is True


@needs_node
def test_words_typed_while_the_unit_is_being_marked_done_are_refused_in_sight_not_dropped_unseen(tmp_path):
    out = _player(tmp_path, "closing", [(995, 1800)])
    assert "Marking this unit done" in out["status"] and out["box"] == "" and out["texts_sent"] == 0


def test_a_finished_units_own_page_links_its_results_and_second_look_and_an_open_units_page_does_not():
    fz = {"day": DAY, "items": [{"i": 0, "kind": "holding", "expected": "holding", "parts": []}]}
    done, still = act.page_data(UNIT, fz, True), act.page_data(UNIT, fz, False)
    assert done["links"] == [["results", f"/act/{UNIT}/results"], ["second look", f"/act/{UNIT}/second"]]
    assert "links" not in still and "second look" not in act.night_html(still).lower() and "/results" not in act.night_html(still)
    assert "links" not in act.second_data(UNIT, fz, {"answers": {}, "texts": {}})


@needs_node
def test_the_done_note_of_a_finished_unit_carries_its_links(tmp_path):
    out = _player(tmp_path, "done_links", [(995, 1800)], done=True)
    assert out["links"] == [["results", "/act/5_2026-11-27_73/results"], ["second look", "/act/5_2026-11-27_73/second"]]
    assert _player(tmp_path, "done_links", [(995, 1800)])["links"] == []


@needs_node
def test_the_check_page_marks_the_models_words_adds_activities_and_saves_to_its_own_address(tmp_path):
    out = _player(tmp_path, "check", [(995, 1800)], n_items=2, check=True)
    assert out["choices"] == [["抱着宝宝（holding） · 读到 2 次", "1. 对", "2. 不对", "3. 看不清"],
                              ["做杂务（chores） · 读到 1 次", "4. 对", "5. 不对", "6. 看不清"],
                              "② 模型没说到、但这个人做了的（可多选，可不选）",
                              "Q. 抱着宝宝", "W. 换尿布", "E. 喂奶", "R. 拍嗝", "A. 洗澡 / 水中扶抱", "S. 穿衣 / 擦干", "D. 安抚",
                              "F. 按摩 / 抚触", "G. 玩耍", "H. 清洁护理", "T. 拍照", "Y. 其它"]
    assert out["boxline"] == ["框有问题：", "Z. " + dict(act.KIND_OPTIONS)["wrong_person"], "C. 看不清"] and out["boxline_hidden"] is False
    assert out["head"] == "① 模型读到这个人在（约每 20 秒读一次）：" and "距离" in out["howto"] and out["title"] == "Activity check " + DAY
    assert out["done_hidden"] is False and out["text_hidden"] is False and out["hint"].startswith("备注（可不填")
    addr = "/act/5_2026-11-27_73/check/marks"
    assert out["gets"] == [addr]
    assert out["posts"] == [[addr, 0, ["holding:right"], None],                                   # 1
                            [addr, 0, ["holding:right", "+cleaning"], None],                      # h: an added activity
                            [addr, 0, ["holding:right", "+holding", "+cleaning"], None],          # q: another, beside it
                            [addr, 0, ["holding:wrong", "+holding", "+cleaning"], None],          # 2: one mark a word, the adds stay
                            [addr, 0, ["holding:wrong", "+holding", "+cleaning", "!wrong_person"], None],   # z
                            [addr, 0, ["holding:wrong", "+cleaning", "!wrong_person"], None],     # q again: unticked
                            [addr, 0, ["holding:wrong", "+cleaning", "!wrong_person"], "剪指甲"]]
    # Mark done: clip 1 has a word without a mark and so has clip 2; then the unit is closed at the check page's address
    assert out["confirms"] == ["2 clip(s) have a word of the model's without a mark. Mark this unit done anyway? It takes no "
                               "more answers after that."]
    assert out["done_post"] == [addr, {"done": True, "reviewer": ""}]


@needs_node
def test_the_closeness_reading_rides_on_the_box_and_its_button_the_box_and_the_key_mark_it_wrong(tmp_path):
    out = _player(tmp_path, "prox", [(995, 1800)], n_items=2, check=True)
    assert out["label"] == "错"
    # nothing before the first reading; then the reading in force; nothing where the model gave no level
    assert out["at"] == {"996": [True, ""], "1001": [False, "距离:1"], "1019": [False, "距离:1"], "1021": [False, "距离:2"],
                         "1041": [True, "距离:2"]}
    assert out["on_the_box"] == {"left": "50px", "top": "70px", "minWidth": "110px"}   # above the red box, at least as wide
    assert out["off_the_box"] == {"left": "8px", "top": "8px", "minWidth": "110px"}    # no box drawn: the clip's corner
    assert out["posts"] == [[0, ["~1"]],                 # the button, at 1021 s: the second reading
                            [0, ["~0", "~1"]],           # the key, at 1001 s: the first
                            [0, ["~1"]],                 # a click on the box at 1001 s: taken back
                            [0, []]]                     # the button at 1021 s: taken back
    assert out["class_when_marked"] == "on" and out["class_after"] == ""
    assert out["a_click_beside_the_box"] == 0 and out["where_no_reading_is"] == 0
    assert out["on_the_next_clip"] == [True, 0]          # a clip that kept no readings: no 距离, and the key does nothing


@needs_node
def test_a_done_check_unit_still_shows_its_marks_and_note_and_takes_no_change(tmp_path):
    out = _player(tmp_path, "check_done", [(995, 1800)], n_items=2, check=True, done=True)
    assert out["text"] == [False, True, "made-up note"]              # the note shows, and cannot be typed into
    assert out["prox"] == [False, "距离:1", "on"]                     # the reading marked wrong still shows as marked
    assert out["posts"] == 0 and out["done_hidden"] is True          # keys, the 错 button and a click on the box save nothing
    assert out["text_on_a_clip_without_a_note"][0] is True           # no empty box where nothing was written


@needs_node
def test_the_time_bar_shows_the_clips_length_where_it_is_and_what_was_seen_and_moves_the_clip(tmp_path):
    out = _player(tmp_path, "timebar", [(100, 140), (0, 60)])
    assert out["at_load"] == "0:00 / 1:40"                          # the length of the whole clip, over both its parts
    assert out["after_ten_seconds"] == ["0:10 / 1:40", "10%", "seen 11%"]   # seconds 0 to 10 were on screen
    assert "var(--muted) 0%" in out["shaded"] and "var(--muted) 11%" in out["shaded"]
    assert out["seen_after_a_paused_drag"] == "seen 11%"            # paused, dragged on and left there: nothing more was seen
    assert out["moved_in_the_part"] == [125, "0:25 / 1:40", "25%"]   # a click a quarter along: 25 s into the clip
    assert out["moved_without_pressing"] == 125                     # the pointer passing over the bar moves nothing
    assert out["dragged"] == 130
    assert out["into_the_next_part"].endswith("/video/0/1") and out["starts_there_at"] == 30 and out["then"] == "1:10 / 1:40"
    assert out["after_release"] == 30
    assert out["seen_while_dragged"] == "seen 11%"                  # the seconds the drags passed over are not seen
    assert out["seen_after"] == "seen 12%"                          # released and playing: the second on screen is
    assert out["replay_starts_at"] == [100, True]                   # a replay is from the clip's start, never where the bar was

