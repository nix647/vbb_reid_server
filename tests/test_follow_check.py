"""The gap check (#69): the list built from follow_trial's saved boxes, the blind page, the answers and the reading. Made-up
ids and numbers only: no real person, picture or footage is here."""

from __future__ import annotations

import http.client
import io
import json
import os
import shutil
import stat
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from vbb_reid_server import follow_check as F
from vbb_reid_server.cli import main
from vbb_reid_server.verify import IMAGE_PREFIX, Store, make_handler

DAY = "2026-11-25"
NOBODY = "a track nobody named"
OTHERS = "a track ANOTHER person's activity lists"
NAMED_OTHERS = "a track the board named ONLY as other people"


# ------------------------------------------------------------------------------ builders --
def vurl(did, name, day=DAY):
    return f"{IMAGE_PREFIX}evidence/{did}/{day}/{name}.mp4"


def footage(did, name, start, end, day=DAY, url=None):
    return {"did": did, "kind": "footage", "camera": "wide", "url": url or vurl(did, name, day), "session_id": name,
            "start_ts_wall": start, "end_ts_wall": end}


def fr(t, a=(10, 20, 110, 220), inside=True, place=NOBODY, kept=True, body=False, rule=None, iou=0.9):
    """One fed frame as follow_trial saves it. ``a=None``: the runs do not agree there."""
    f = {"t": t, "in": inside, "f": [10, 20, 110, 220], "b": [10, 20, 110, 220], "a": list(a) if a else None, "iou": iou}
    if inside and a:
        f.update(place=place, kept=kept, body=body)
    if rule is not None:
        f["rule"] = list(rule)
    return f


def gap(what="activity 1", day=DAY, did="73", rec_start=1000.0, group="10-30 s", how=F.BOTH_HOLD, u0=100.0, u1=115.0,
        frames=None, red=None, **kw):
    s = {"day": day, "did": did, "what": what, "rec_start": rec_start, "group": group, "near": False, "how": how,
         "u0": u0, "u1": u1, "ta": u0 - 0.5, "tb": u1 + 0.5, "box_a": [10, 20, 110, 220], "box_b": [10, 20, 110, 220],
         "frame_w": 1920, "frame_h": 1080,
         "red": red if red is not None else [[u0 - 1.0, 10, 20, 110, 220], [u1 + 1.0, 12, 20, 112, 220]],
         "frames": frames if frames is not None else [fr(u0 - 0.5, inside=False), fr(u0 + 1.0), fr(u0 + 1.2, a=None),
                                                      fr(u1 + 0.5, inside=False)]}
    s.update(kw)
    return s


def boxes_file(folder, name, stretches, **over):
    data = {"format": F.IN_FORMAT, "script_md5": "0" * 32, "facility": 5, "days": [DAY], "seed": "1", "exit_code": 0,
            "flags": {}, "stretches": stretches}
    data.update(over)
    p = folder / name
    p.write_text(json.dumps(data), encoding="utf-8")
    os.chmod(p, 0o600)
    return p


def private(tmp_path, name="fc"):
    d = tmp_path / name
    d.mkdir()
    os.chmod(d, 0o700)
    return d


class FakeClient:
    def __init__(self, media):
        self.media, self.calls = media, []

    def pull_media(self, facility_id, day):
        self.calls.append((facility_id, day))
        return [dict(m) for m in self.media if m.get("_day", DAY) == day]


def built(tmp_path, stretches, media=None, seed=1, **kw):
    """-> (folder, list, client)."""
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_B.json", stretches)
    client = FakeClient(media if media is not None else [footage("73", "S", 1000.0, 2000.0)])
    F.build(client, d, 5, seed=seed, log=lambda *_: None, **kw)
    return d, json.loads((d / F.LIST_FILE).read_text(encoding="utf-8")), client


# ------------------------------------------------------------------------------ the input --
def test_a_file_of_another_format_a_failed_run_or_another_facility_is_refused(tmp_path):
    d = private(tmp_path)
    for over, words in [({"format": "follow_boxes 2"}, "not a file"), ({"exit_code": 124}, "did not end well"),
                        ({"exit_code": None}, "did not end well"), ({"facility": 3}, "facility")]:
        p = boxes_file(d, "follow_boxes_X.json", [gap()], **over)
        with pytest.raises(ValueError, match=words):
            F.read_input(p, 5)
    assert F.read_input(boxes_file(d, "follow_boxes_X.json", [gap()]), "5")["stretches"]  # the control


def test_a_day_kept_for_the_final_reading_is_refused(tmp_path):
    d = private(tmp_path)
    with pytest.raises(ValueError, match="final reading"):
        F.read_input(boxes_file(d, "follow_boxes_X.json", [gap(), gap(day="2026-11-29")]), 5)
    assert F.read_input(boxes_file(d, "follow_boxes_X.json", [gap(day="2026-11-28")]), 5)  # the day before is fine


@pytest.mark.parametrize("bad", [
    {"day": "11-25"}, {"did": "7a"}, {"did": 73}, {"group": "5-7 s"}, {"u1": 100.0}, {"u0": "100"}, {"frame_w": 0},
    {"red": [[1.0, 10, 20, 5, 220]]}, {"red": [[1.0, 10, 20, 110]]}, {"frames": [{"t": 1.0, "a": [1, 2, 3]}]},
    {"frames": [{"t": 1.0, "a": None, "rule": [5, 5, 1, 1]}]}, {"frames": None}, {"what": None},
])
def test_a_malformed_gap_is_refused(tmp_path, bad):
    d = private(tmp_path)
    broken = gap()
    broken.update(bad)
    with pytest.raises(ValueError, match="gap 1"):
        F.read_input(boxes_file(d, "follow_boxes_X.json", [gap(), broken]), 5)


# ------------------------------------------------------------------------------ the groups --
def test_why_a_gap_is_picked():
    assert F.group_of(gap(group="60-120 s")) == "long"
    assert F.group_of(gap(group="30-60 s")) == "random"
    assert F.group_of(gap(group="120-300 s", frames=[fr(101.0, place=OTHERS, kept=False)])) == "long"
    assert F.group_of(gap(frames=[fr(101.0, place=OTHERS, kept=False)])) == "label"
    assert F.group_of(gap(frames=[fr(101.0, place=NAMED_OTHERS, kept=False)])) == "label"
    assert F.group_of(gap(frames=[fr(101.0, rule=(500, 20, 600, 220))])) == "clash"
    assert F.group_of(gap(frames=[fr(101.0, body=True)])) == "beside"
    assert F.group_of(gap()) == "random"
    # the label comes first, then the clash, then the same-moment test
    assert F.group_of(gap(frames=[fr(101.0, body=True), fr(101.2, rule=(500, 20, 600, 220)),
                                  fr(101.4, place=OTHERS, kept=False)])) == "label"
    assert F.group_of(gap(frames=[fr(101.0, body=True), fr(101.2, rule=(500, 20, 600, 220))])) == "clash"


def test_a_clash_is_an_overlap_under_one_half():
    # the agreed box is 100 x 200; a rule box over it, 401 or 399 high: overlap 20000/40100 (0.4988) or 20000/39900 (0.5013)
    assert F.group_of(gap(frames=[fr(101.0, rule=(10, 20, 110, 421))])) == "clash"
    assert F.group_of(gap(frames=[fr(101.0, rule=(10, 20, 110, 419))])) == "random"
    assert F.iou([0, 0, 10, 10], [0, 0, 10, 20]) == 0.5 and F.iou([0, 0, 10, 20], [0, 0, 10, 10]) == 0.5


def test_nothing_to_check_writes_nothing(tmp_path):
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_B.json", [gap(how="neither run holds")])
    with pytest.raises(ValueError, match="nothing to check"):
        F.build(FakeClient([footage("73", "S", 1000.0, 2000.0)]), d, 5, log=lambda *_: None)
    assert not (d / F.LIST_FILE).exists()


@pytest.mark.parametrize("how", ["only the forward run holds", "only the backward run holds", "neither run holds"])
def test_a_gap_where_a_run_does_not_hold_is_never_on_the_list(how):
    for g in (gap(how=how), gap(how=how, group="60-120 s"), gap(how=how, frames=[fr(101.0, body=True)])):
        assert F.group_of(g) is None


def test_what_does_not_make_a_gap_flagged():
    # a rule box in the same place, a kept box not on another body, and anything outside the gap or where the runs disagree
    assert F.group_of(gap(frames=[fr(101.0, rule=(12, 20, 112, 220))])) == "random"
    assert F.group_of(gap(frames=[fr(101.0, rule=(500, 20, 600, 220), kept=False)])) == "random"
    assert F.group_of(gap(frames=[fr(101.0, body=True, kept=False)])) == "random"
    assert F.group_of(gap(frames=[fr(99.0, inside=False, place=OTHERS, body=True, rule=(500, 20, 600, 220))])) == "random"
    out = fr(99.0, inside=False)
    out.update(place=OTHERS, kept=True, body=True)
    assert F.group_of(gap(frames=[out])) == "random"
    nothing = fr(101.0, a=None, rule=(500, 20, 600, 220))
    nothing.update(place=OTHERS, kept=True, body=True)
    assert F.group_of(gap(frames=[nothing])) == "random"


def test_the_fixed_groups_go_whole_and_twelve_more_are_drawn_seeded():
    fixed = [gap(what="activity 1", group="60-120 s"), gap(what="activity 2", frames=[fr(101.0, place=OTHERS, kept=False)]),
             gap(what="activity 3", frames=[fr(101.0, rule=(500, 20, 600, 220))]),
             gap(what="activity 4", frames=[fr(101.0, body=True)])]
    pool = [gap(what=f"activity {100 + k}") for k in range(30)]
    never = [gap(what="activity 9", how="neither run holds")]
    picks = F.pick(fixed + pool + never, seed=1)
    groups = [g for g, _ in picks]
    assert sorted(groups) == sorted(["long", "label", "clash", "beside"] + ["random"] * 12)
    assert "activity 9" not in [s["what"] for _, s in picks]
    again = F.pick(list(reversed(fixed + pool + never)), seed=1)
    assert [s["what"] for _, s in again] == [s["what"] for _, s in picks]  # the input's order does not matter
    other = F.pick(fixed + pool + never, seed=2)
    assert [s["what"] for _, s in other] != [s["what"] for _, s in picks]
    assert len(F.pick(fixed + pool[:5], seed=1)) == 4 + 5  # a pool smaller than twelve goes whole


def test_a_gap_saved_twice_counts_once():
    assert len(F.pick([gap(), gap(), gap(what="activity 2")], seed=1)) == 2


def test_the_order_is_mixed_not_grouped():
    fixed = [gap(what=f"activity {k}", group="60-120 s") for k in range(6)]
    pool = [gap(what=f"activity {100 + k}") for k in range(12)]
    groups = [g for g, _ in F.pick(fixed + pool, seed=1)]
    assert groups != sorted(groups, key=lambda g: g != "long") and groups != sorted(groups, key=lambda g: g == "long")


# ------------------------------------------------------------------------------ the build --
def test_the_list_holds_what_the_page_needs(tmp_path):
    g = gap(u0=100.0, u1=115.0, frames=[fr(99.5, inside=False), fr(101.0), fr(101.2, a=None), fr(115.5, inside=False)])
    d, fl, client = built(tmp_path, [g])
    assert fl["format"] == F.LIST_FORMAT and fl["counts"]["random"] == 1
    it, = fl["items"]
    assert it["i"] == 0 and it["video_url"] == vurl("73", "S") and it["group"] == "random"
    assert (it["clip_from"], it["clip_to"], it["gap"]) == (95.0, 120.0, [100.0, 115.0])
    assert it["red"] == g["red"] and (it["frame_w"], it["frame_h"]) == (1920, 1080)
    # every frame fed; a box only inside the gap and where the runs agree, a bare time elsewhere
    assert it["blue"] == [[99.5], [101.0, 10, 20, 110, 220], [101.2], [115.5]]
    assert (it["day"], it["did"], it["what"], it["length"]) == (DAY, "73", "activity 1", "10-30 s")
    assert fl["inputs"][0]["name"] == "follow_boxes_B.json" and fl["inputs"][0]["gaps"] == 1
    assert client.calls == [(5, DAY)]


def test_a_clip_stays_inside_its_recording(tmp_path):
    _, fl, _ = built(tmp_path, [gap(u0=2.0, u1=997.0)])
    it, = fl["items"]
    assert (it["clip_from"], it["clip_to"]) == (0.0, 1000.0)  # the recording is 1000 s long; 997 + 5 would pass its end


def test_the_recording_is_the_boards_own_that_began_at_the_saved_start(tmp_path):
    media = [footage("74", "other_board", 1000.0, 2000.0), footage("73", "earlier", 999.95, 2000.0),
             footage("73", "S", 1000.0004, 2000.0), footage("73", "outside", 1000.0, 2000.0, url="https://elsewhere/x.mp4"),
             {**footage("73", "not_footage", 1000.0, 2000.0), "kind": "tracks"}]
    assert all(F.act.video_url_ok(m["url"]) for m in media if "elsewhere" not in m["url"])  # each row fails one rule only
    _, fl, _ = built(tmp_path, [gap()], media)
    assert [it["video_url"] for it in fl["items"]] == [vurl("73", "S")]


@pytest.mark.parametrize("media, why", [
    ([footage("73", "S", 1001.0, 2000.0)], "no recording began at the saved start"),
    ([footage("73", "S", 1000.0, 2000.0), footage("73", "T", 1000.0, 1900.0)], "more than one recording began then"),
])
def test_a_gap_whose_recording_is_not_found_once_stops_the_build(tmp_path, media, why):
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_B.json", [gap(what="activity 1"), gap(what="activity 2", did="74")])
    media = media + [footage("74", "S", 1000.0, 2000.0)]   # activity 2's recording is there
    with pytest.raises(ValueError, match=f"1 of 2 gaps have no single recording: {DAY} board 73 activity 1 [(]{why}[)]"):
        F.build(FakeClient(media), d, 5, log=lambda *_: None)
    assert not (d / F.LIST_FILE).exists()  # the list is built once: never without a gap


def test_the_footage_list_is_asked_once_per_day(tmp_path):
    other = "2026-11-26"
    stretches = [gap(what=f"activity {k}") for k in range(3)] + [gap(what="activity 9", day=other)]
    media = [footage("73", "S", 1000.0, 2000.0), {**footage("73", "S", 1000.0, 2000.0, day=other), "_day": other}]
    _, fl, client = built(tmp_path, stretches, media)
    assert len(fl["items"]) == 4 and sorted(client.calls) == [(5, DAY), (5, other)]


def test_the_list_is_written_once_readable_by_its_owner_only(tmp_path):
    d, fl, _ = built(tmp_path, [gap()])
    f = d / F.LIST_FILE
    assert stat.S_IMODE(f.stat().st_mode) == 0o400
    before = f.read_bytes()
    again = FakeClient([footage("73", "S", 1000.0, 2000.0)])
    with pytest.raises(ValueError, match="already there"):
        F.build(again, d, 5, log=lambda *_: None)
    assert f.read_bytes() == before and again.calls == []  # refused before asking the backend anything
    assert sorted(p.name for p in d.iterdir()) == ["follow_boxes_B.json", F.LIST_FILE]  # nothing left beside it


def test_the_list_is_private_whatever_the_mask(tmp_path):
    old = os.umask(0)
    try:
        d, _, _ = built(tmp_path, [gap()])
    finally:
        os.umask(old)
    assert stat.S_IMODE((d / F.LIST_FILE).stat().st_mode) == 0o400


def test_a_folder_open_to_others_or_inside_the_root_or_a_link_is_refused(tmp_path):
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_B.json", [gap()])
    client = FakeClient([footage("73", "S", 1000.0, 2000.0)])
    os.chmod(d, 0o750)
    with pytest.raises(ValueError, match="open to others"):
        F.build(client, d, 5, log=lambda *_: None)
    os.chmod(d, 0o700)
    with pytest.raises(ValueError, match="inside the page's root"):
        F.build(client, d, 5, root=tmp_path, log=lambda *_: None)
    with pytest.raises(ValueError, match="inside the page's root"):
        F.build(client, d, 5, root=d, log=lambda *_: None)
    link = tmp_path / "link"
    link.symlink_to(d)
    with pytest.raises(ValueError, match="not a folder"):
        F.build(client, link, 5, log=lambda *_: None)
    assert not (d / F.LIST_FILE).exists() and client.calls == []
    F.build(client, d, 5, root=tmp_path / "verify", log=lambda *_: None)  # the control: a root beside it
    assert (d / F.LIST_FILE).exists()


def test_a_folder_of_another_user_is_refused(tmp_path, monkeypatch):
    d = private(tmp_path)
    F.private_folder(d)  # the control
    monkeypatch.setattr(F.os, "getuid", lambda: os.stat(d).st_uid + 1)
    with pytest.raises(ValueError, match="another user"):
        F.private_folder(d)


def test_a_root_named_through_a_link_still_counts(tmp_path):
    root = tmp_path / "verify"
    root.mkdir()
    d = private(root)
    link = tmp_path / "root_link"
    link.symlink_to(root)
    with pytest.raises(ValueError, match="inside the page's root"):
        F.private_folder(d, link)
    with pytest.raises(ValueError, match="inside the page's root"):
        F.private_folder(link / "fc", tmp_path / "verify")


def test_a_failed_write_leaves_nothing_beside(tmp_path):
    d = private(tmp_path)
    with pytest.raises(TypeError):
        F._write_private(d / "x.json", {"x": object()})
    assert list(d.iterdir()) == []


def test_a_bad_input_writes_nothing_and_asks_nothing(tmp_path):
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_A.json", [gap()])
    boxes_file(d, "follow_boxes_B.json", [gap()], exit_code=1)
    client = FakeClient([footage("73", "S", 1000.0, 2000.0)])
    with pytest.raises(ValueError, match="did not end well"):
        F.build(client, d, 5, log=lambda *_: None)
    assert not (d / F.LIST_FILE).exists() and client.calls == []
    with pytest.raises(ValueError, match="no follow_boxes"):
        F.build(client, private(tmp_path, "empty"), 5, log=lambda *_: None)


def test_both_files_are_read(tmp_path):
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_A.json", [gap(what="activity 1", group="60-120 s", u1=170.0)])
    boxes_file(d, "follow_boxes_B.json", [gap(what="activity 2")])
    F.build(FakeClient([footage("73", "S", 1000.0, 2000.0)]), d, 5, log=lambda *_: None)
    fl = json.loads((d / F.LIST_FILE).read_text(encoding="utf-8"))
    assert sorted(it["group"] for it in fl["items"]) == ["long", "random"]
    assert [x["name"] for x in fl["inputs"]] == ["follow_boxes_A.json", "follow_boxes_B.json"]


# ------------------------------------------------------------------------------ the store --
def test_answers_are_checked_kept_logged_and_private(tmp_path):
    d, fl, _ = built(tmp_path, [gap(what=f"activity {k}") for k in range(3)])
    S = F.FollowStore(d)
    for body, words in [({"i": 3, "answer": "same"}, "bad clip"), ({"i": True, "answer": "same"}, "bad clip"),
                        ({"i": 0, "answer": "holding"}, "bad answer"), ({}, "nothing"), ([], "object")]:
        with pytest.raises(ValueError, match=words):
            S.save(fl, body)
    S.save(fl, {"i": 0, "answer": "same", "reviewer": "r"})
    S.save(fl, {"i": 0, "answer": "other"})
    m = S.save(fl, {"i": 1, "answer": "cant_tell"})
    assert m["answers"] == {"0": "other", "1": "cant_tell"} and m["reviewer"] == "r" and not m["done"]
    log = [json.loads(x) for x in (d / F.LOG_FILE).read_text(encoding="utf-8").splitlines()]
    assert [(x["i"], x["answer"], x["replaced"]) for x in log] == [(0, "same", None), (0, "other", "same"), (1, "cant_tell", None)]
    for name in (F.MARKS_FILE, F.LOG_FILE):
        assert stat.S_IMODE((d / name).stat().st_mode) == 0o600
    S.save(fl, {"done": True})
    with pytest.raises(ValueError, match="done"):
        S.save(fl, {"i": 2, "answer": "same"})
    assert S.marks()["answers"] == {"0": "other", "1": "cant_tell"} and S.marks()["done"] is True


def test_the_store_refuses_a_folder_that_is_not_private(tmp_path):
    d = private(tmp_path)
    os.chmod(d, 0o755)
    with pytest.raises(ValueError, match="open to others"):
        F.FollowStore(d)
    os.chmod(d, 0o700)
    with pytest.raises(ValueError, match="inside the page's root"):
        Store(tmp_path, follow_dir=d)
    assert Store(tmp_path / "verify", follow_dir=d).follow is not None


# ------------------------------------------------------------------------------ the reading --
def _fl(lengths):
    return {"items": [{"i": k, "group": "random", "day": DAY, "did": "73", "what": f"activity {k}", "length": n}
                      for k, n in enumerate(lengths)]}


def test_the_reading_fixed_before_the_runs():
    fl = _fl(["1-3 s"] * 3 + ["3-10 s"] * 3 + ["10-30 s"] * 3 + ["30-60 s"] * 3)
    ans = {"0": "same", "1": "same", "2": "other",                 # one other: ruled out
           "3": "same", "4": "cant_tell", "5": "cant_tell",       # two of three can't tell: undecided
           "6": "same", "7": "same", "8": "cant_tell",            # one of three: exactly a third is not over a third
           "9": "same", "10": "same"}                             # one unanswered counts as can't tell
    r = F.tally(fl, {"answers": ans})["reading"]
    assert r["1-3 s"].startswith("ruled out") and "1 of 3" in r["1-3 s"]
    assert r["3-10 s"].startswith("undecided")
    assert r["10-30 s"].startswith("no blue box on someone else") and "2 of 3" in r["10-30 s"]
    assert r["30-60 s"].startswith("no blue box on someone else")
    r = F.tally(fl, {"answers": {**ans, "9": "cant_tell"}})["reading"]
    assert r["30-60 s"].startswith("undecided")  # one can't tell and one unanswered: two of three
    r = F.tally(fl, {"answers": {**ans, "2": "same", "4": "other"}})["reading"]
    assert r["1-3 s"].startswith("no blue box") and r["3-10 s"].startswith("ruled out")  # other beats can't tell
    r = F.tally(fl, {"answers": {**ans, "0": "cant_tell", "1": "cant_tell"}})["reading"]
    assert r["1-3 s"].startswith("ruled out")  # also when the rest of that length is can't tell


def test_an_unknown_answer_counts_as_unanswered():
    t = F.tally(_fl(["1-3 s"]), {"answers": {"0": "holding"}})
    assert t["by_len"]["1-3 s"]["unanswered"] == 1 and t["reading"]["1-3 s"].startswith("undecided")


# ------------------------------------------------------------------------------ the server --
class Resp:
    def __init__(self, status, headers, body):
        self.status, self.headers, self._b = status, headers, io.BytesIO(body)

    def read(self, n=-1):
        return self._b.read(n)

    def close(self):
        pass


class Upstream:
    def __init__(self):
        self.calls = []

    def __call__(self, url, range_header):
        self.calls.append((url, range_header))
        return Resp(200, {"Content-Length": "4"}, b"MP4!")


def _req(url, data=None, headers=None, method=None):
    r = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


REVIEW = {"Content-Type": "application/json", "X-Review": "1"}
SECRET = ["activity 1", "activity 2", "activity 3", DAY, "2026-11-26", '"group"', '"length"', '"what"', '"did"', '"day"',
          "10-30 s", "60-120 s", "random", "long", "label", "clash", "beside", "rec_start", "video_url", IMAGE_PREFIX,
          "upvbbv", "evidence/", ".mp4"] + [why for _, why in F.GROUPS]


@pytest.fixture
def served(tmp_path):
    stretches = [gap(what="activity 1", group="60-120 s", u1=170.0), gap(what="activity 2", frames=[fr(101.0, body=True)]),
                 gap(what="activity 3", day="2026-11-26")]
    media = [footage("73", "S", 1000.0, 2000.0), {**footage("73", "S", 1000.0, 2000.0, day="2026-11-26"), "_day": "2026-11-26"}]
    d, fl, _ = built(tmp_path, stretches, media)
    up = Upstream()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(tmp_path / "verify", open_video=up, follow_dir=d)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", d, fl, up
    httpd.shutdown()


def _data(page):
    return json.loads(page.split("const D = ", 1)[1].split(";\n", 1)[0])


def test_the_open_list_serves_nothing_about_why_or_where(served):
    base, d, fl, _ = served
    code, page = _req(f"{base}/follow")
    assert code == 200
    text = page.decode()
    data = _data(text)
    assert data["n"] == 3 and [it["video"] for it in data["items"]] == ["/follow/video/0", "/follow/video/1", "/follow/video/2"]
    assert set(data["items"][0]) == {"i", "video", "clip_from", "clip_to", "gap", "red", "blue", "frame_w", "frame_h"}
    code, marks = _req(f"{base}/follow/marks")
    _req(f"{base}/follow/marks", json.dumps({"i": 0, "answer": "same"}).encode(), REVIEW, "POST")
    code2, marks2 = _req(f"{base}/follow/marks")
    for body in (json.dumps(data), marks.decode(), marks2.decode()):
        assert [s for s in SECRET if s in body] == []
    assert "Results" in text and _req(f"{base}/follow/results")[0] == 403  # the link is there, the results are not yet


def test_results_open_once_done_and_then_no_more_answers(served):
    base, d, fl, _ = served
    for i, a in enumerate(["same", "other", "cant_tell"]):
        assert _req(f"{base}/follow/marks", json.dumps({"i": i, "answer": a}).encode(), REVIEW, "POST")[0] == 200
    assert _req(f"{base}/follow/results")[0] == 403
    assert _req(f"{base}/follow/marks", json.dumps({"done": True}).encode(), REVIEW, "POST")[0] == 200
    code, page = _req(f"{base}/follow/results")
    assert code == 200 and "activity 2" in page.decode() and "ruled out" in page.decode()
    code, body = _req(f"{base}/follow/marks", json.dumps({"i": 0, "answer": "other"}).encode(), REVIEW, "POST")
    assert code == 400 and b"done" in body
    assert _data(_req(f"{base}/follow")[1].decode())["done"] is True


def test_an_answer_needs_the_review_header_and_json(served):
    base, d, *_ = served
    body = json.dumps({"i": 0, "answer": "same"}).encode()
    assert _req(f"{base}/follow/marks", body, {"Content-Type": "application/json"}, "POST")[0] == 403
    assert _req(f"{base}/follow/marks", body, {"X-Review": "1", "Content-Type": "text/plain"}, "POST")[0] == 403
    assert not (d / F.MARKS_FILE).exists()
    assert _req(f"{base}/follow/marks", body, REVIEW, "POST")[0] == 200  # the control


def test_a_clip_streams_only_its_own_recording(served):
    base, d, fl, up = served
    code, body = _req(f"{base}/follow/video/1")
    assert code == 200 and body == b"MP4!" and up.calls == [(fl["items"][1]["video_url"], None)]
    for bad in ("3", "01", "-1", "x"):
        assert _req(f"{base}/follow/video/{bad}")[0] == 404
    assert _req(f"{base}/follow/video")[0] == 404 and len(up.calls) == 1


def test_a_damaged_answers_file_is_said_not_dropped(served):
    base, d, *_ = served
    (d / F.MARKS_FILE).write_text("{not json", encoding="utf-8")
    for path in ("/follow", "/follow/marks", "/follow/results"):
        code, body = _req(base + path)
        assert code == 500 and b"cannot be read" in body
    assert _req(f"{base}/follow/video/0")[0] == 200  # the footage does not need the answers


def test_a_body_nested_too_deep_is_refused(served):
    base, d, *_ = served
    code, body = _req(f"{base}/follow/marks", b"[" * 100000, REVIEW, "POST")
    assert code == 400 and not (d / F.MARKS_FILE).exists()


@pytest.mark.parametrize("length", ["abc", "-1", "1e3", " "])
def test_an_odd_content_length_is_refused_before_reading(served, length):
    base, d, *_ = served
    conn = http.client.HTTPConnection(base.split("//")[1], timeout=5)
    conn.putrequest("POST", "/follow/marks")
    for k, v in (("Content-Type", "application/json"), ("X-Review", "1"), ("Content-Length", length)):
        conn.putheader(k, v)
    conn.endheaders()
    r = conn.getresponse()
    assert r.status == 400 and b"Content-Length" in r.read()
    conn.close()
    assert not (d / F.MARKS_FILE).exists()


def test_the_review_header_is_checked_for_the_gap_check_too(served):
    base, d, *_ = served
    for headers in ({"Content-Type": "application/json"}, {"Content-Type": "application/json", "X-Review": "0"},
                    {"Content-Type": "application/json", "X-Review": "1", "Host": "evil.example"}):
        assert _req(f"{base}/follow/marks", json.dumps({"i": 0, "answer": "same"}).encode(), headers, "POST")[0] == 403
    assert not (d / F.MARKS_FILE).exists()


def test_without_a_folder_the_gap_check_is_not_there(tmp_path):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(tmp_path / "verify", open_video=Upstream())))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        for path in ("/follow", "/follow/marks", "/follow/results", "/follow/video/0"):
            assert _req(base + path)[0] == 404
        assert _req(f"{base}/follow/marks", b"{}", REVIEW, "POST")[0] == 404
    finally:
        httpd.shutdown()


def test_a_folder_with_no_list_says_so(tmp_path):
    d = private(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(tmp_path / "verify", open_video=Upstream(), follow_dir=d)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        code, body = _req(f"{base}/follow")
        assert code == 404 and b"no gap list" in body
        assert _req(f"{base}/follow/marks", b"{}", REVIEW, "POST")[0] == 404
    finally:
        httpd.shutdown()


# ------------------------------------------------------------------------------ the commands --
def test_verify_serve_names_the_folder_only_when_given(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("vbb_reid_server.verify.serve", lambda root, port, **kw: calls.append((root, port, kw)))
    main(["verify-serve", "--root", str(tmp_path), "--port", "8771", "--bind", "192.168.0.107", "--follow-dir", "/x/fc"])
    main(["verify-serve", "--root", str(tmp_path)])
    assert calls == [(tmp_path, 8771, {"bind": "192.168.0.107", "follow_dir": Path("/x/fc")}),
                     (tmp_path, 8770, {"bind": "127.0.0.1"})]


def test_verify_serve_stops_on_a_folder_that_is_not_private(tmp_path):
    d = private(tmp_path)
    os.chmod(d, 0o755)
    with pytest.raises(SystemExit, match="open to others"):
        main(["verify-serve", "--root", str(tmp_path / "verify"), "--port", "0", "--follow-dir", str(d)])


def test_follow_check_build_from_the_command_line(monkeypatch, tmp_path):
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_B.json", [gap()])
    token = tmp_path / "token"
    token.write_text("t" * 24)
    made = []

    class Client(FakeClient):
        def __init__(self, backend, tok):
            super().__init__([footage("73", "S", 1000.0, 2000.0)])
            made.append((backend, tok))

        def redact(self, s):
            return s

    monkeypatch.setattr("vbb_reid_server.api.BackendClient", Client)
    args = ["follow-check-build", "--backend", "https://b/api", "--token-file", str(token), "--facility", "5", "--dir", str(d),
            "--root", str(tmp_path / "verify")]
    main(args)
    assert made == [("https://b/api", "t" * 24)] and (d / F.LIST_FILE).exists()
    with pytest.raises(SystemExit, match=r"^\[follow-check-build\] nothing written: follow_list.json is already there"):
        main(args)


def test_follow_check_build_refuses_a_folder_inside_the_root_it_is_given(monkeypatch, tmp_path):
    root = tmp_path / "verify"
    root.mkdir()
    d = private(root)
    boxes_file(d, "follow_boxes_B.json", [gap()])
    token = tmp_path / "token"
    token.write_text("t" * 24)

    class Client(FakeClient):
        def __init__(self, backend, tok):
            super().__init__([footage("73", "S", 1000.0, 2000.0)])

        def redact(self, s):
            return s

    monkeypatch.setattr("vbb_reid_server.api.BackendClient", Client)
    base = ["follow-check-build", "--backend", "https://b/api", "--token-file", str(token), "--facility", "5", "--dir", str(d)]
    with pytest.raises(SystemExit, match="nothing written: .*inside the page's root"):
        main(base + ["--root", str(root)])
    assert not (d / F.LIST_FILE).exists()
    main(base + ["--root", str(tmp_path / "other")])  # the control
    assert (d / F.LIST_FILE).exists()


# ------------------------------------------------------------------------------ the player, under node --
PLAYER_NODE = shutil.which("node")
HARNESS = Path(__file__).with_name("follow_harness.js")
needs_node = pytest.mark.skipif(PLAYER_NODE is None, reason="node is not installed: run tests/follow_harness.js by hand")


def _player(tmp_path, scenario):
    fl = {"items": [{"i": 0, "clip_from": 95.0, "clip_to": 120.0, "gap": [100.0, 115.0], "frame_w": 1920, "frame_h": 1080,
                     "red": [[99.5, 1, 2, 3, 4], [115.5, 5, 6, 7, 8]],
                     "blue": [[99.9], [100.1, 50, 20, 150, 220], [101.0, 10, 20, 110, 220], [101.2], [101.4, 30, 20, 130, 220]]}]}
    script = tmp_path / "player.js"
    script.write_text(F.list_html(F.page_data(fl)).split("<script>", 1)[1].rsplit("</script>", 1)[0], encoding="utf-8")
    out = subprocess.run([PLAYER_NODE, str(HARNESS), str(script), scenario], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@needs_node
def test_the_blue_box_is_the_nearest_fed_frames_and_none_where_the_runs_disagree(tmp_path):
    out = _player(tmp_path, "boxes")
    dark = "rgba(0,0,0,0.85)"             # under every box, so that it shows on clothes of its own colour
    red, blue = lambda x: [[dark, x], ["#ef4444", x]], lambda x: [[dark, x], ["#3b82f6", x]]
    assert out["at_101.0"] == blue(10)
    assert out["at_101.2"] == []          # the runs did not agree on the nearest frame fed: nothing, not a neighbour's box
    assert out["at_101.45"] == blue(30)
    assert out["at_101.69"] == blue(30)   # 0.29 s from a frame fed
    assert out["at_101.71"] == []         # 0.31 s: too far
    assert out["at_99.9"] == red(1)
    assert out["at_99.95"] == red(1)      # nearest frame fed is outside the gap: no blue box, though 100.1 has one
    assert out["at_100.05"] == blue(50)   # 0.55 s after the red box: it is gone
    assert out["at_99.05"] == red(1)      # 0.45 s before it: it is there
    assert out["at_110"] == []            # inside the gap, away from any box


@needs_node
def test_the_clip_stops_at_its_end_and_replays_from_its_start(tmp_path):
    out = _player(tmp_path, "ends")
    assert out["first_play"] == 95 and out["paused_at_end"] is True and "start of the clip" in out["toggle"]
    assert out["replay"] == 95


# ------------------------------------------------------------------------------ the final reading (#78, owner 2026-12-06) --
FINAL_DAY = "2026-11-30"


def test_the_final_reading_takes_only_the_days_kept_for_it(tmp_path):
    d = private(tmp_path)
    with pytest.raises(ValueError, match="gap 1: day 2026-11-28 is not one kept for the final reading"):
        F.read_input(boxes_file(d, "follow_boxes_X.json", [gap(day="2026-11-29"), gap(day="2026-11-28")]), 5, final=True)
    assert F.read_input(boxes_file(d, "follow_boxes_X.json", [gap(day="2026-11-29")]), 5, final=True)  # the control
    with pytest.raises(ValueError, match="final reading"):   # and the first check still refuses those days
        F.read_input(boxes_file(d, "follow_boxes_X.json", [gap(day="2026-11-29")]), 5)


def _kept(t=101.0, kept=True, place=NOBODY):
    return fr(t, kept=kept, place=place)


def test_the_final_draw_is_up_to_four_per_length_among_gaps_with_a_kept_box():
    sizes = {"1-3 s": 6, "3-10 s": 2, "10-30 s": 5, "30-60 s": 4, "60-120 s": 1, "120-300 s": 7}
    pool = [gap(what=f"activity {n}-{k}", day=FINAL_DAY, group=n, frames=[_kept()]) for n, m in sizes.items() for k in range(m)]
    # in a length with fewer gaps than the draw takes, so a gap let in wrongly would be drawn for certain
    never = [gap(what="activity no kept", day=FINAL_DAY, group="60-120 s", frames=[_kept(kept=False, place=OTHERS)]),
             gap(what="activity no agree", day=FINAL_DAY, group="60-120 s", frames=[fr(101.0, a=None)]),
             gap(what="activity outside", day=FINAL_DAY, group="60-120 s", frames=[fr(99.0, inside=False)]),
             gap(what="activity one run", day=FINAL_DAY, group="60-120 s", how="only the forward run holds", frames=[_kept()])]
    picks = F.pick_final(pool + never, seed=1)
    assert {g for g, _ in picks} == {"final"}
    got = {}
    for _, s in picks:
        got[s["group"]] = got.get(s["group"], 0) + 1
    assert got == {"1-3 s": 4, "3-10 s": 2, "10-30 s": 4, "30-60 s": 4, "60-120 s": 1, "120-300 s": 4}
    assert not {s["what"] for _, s in picks} & {s["what"] for s in never}
    again = F.pick_final(list(reversed(pool + never)), seed=1)
    assert [s["what"] for _, s in again] == [s["what"] for _, s in picks]   # the input's order does not matter
    assert [s["what"] for _, s in F.pick_final(pool, seed=2)] != [s["what"] for _, s in picks]
    lengths = [s["group"] for _, s in picks]
    assert lengths != sorted(lengths, key=F.LENGTHS.index)                   # mixed, not by length
    lone = next(s for s in pool if s["group"] == "60-120 s")                   # the only one of its length: always drawn
    assert len(F.pick_final(pool + [dict(lone)], seed=1)) == len(picks)      # a gap saved twice counts once


def test_the_final_list_shows_only_the_boxes_the_build_would_draw(tmp_path):
    g = gap(day=FINAL_DAY, u0=100.0, u1=115.0,
            frames=[fr(99.5, inside=False), _kept(101.0), _kept(101.2, kept=False, place=NAMED_OTHERS), fr(101.4, a=None),
                    fr(115.5, inside=False)])
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_B.json", [g])
    F.build(FakeClient([{**footage("73", "S", 1000.0, 2000.0, day=FINAL_DAY), "_day": FINAL_DAY}]), d, 5, log=lambda *_: None, final=True)
    fl = json.loads((d / F.LIST_FILE).read_text(encoding="utf-8"))
    it, = fl["items"]
    assert it["blue"] == [[99.5], [101.0, 10, 20, 110, 220], [101.2], [101.4], [115.5]]
    assert fl["mode"] == "final" and it["group"] == "final" and fl["counts"] == {"final": 1}
    res = F.results_html(fl, {"answers": {"0": "same"}, "done": True})
    assert "drawn at random, 4 per gap length" in res and "a gap of 60 s or more" not in res


def test_the_first_list_keeps_showing_every_agreed_box(tmp_path):
    g = gap(u0=100.0, u1=115.0, frames=[_kept(101.0), _kept(101.2, kept=False, place=NAMED_OTHERS)])
    _, fl, _ = built(tmp_path, [g])
    assert fl["items"][0]["blue"] == [[101.0, 10, 20, 110, 220], [101.2, 10, 20, 110, 220]] and fl["mode"] == "first"


def test_a_final_reading_with_no_gap_to_check_writes_nothing(tmp_path):
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_B.json", [gap(day=FINAL_DAY, frames=[_kept(kept=False, place=OTHERS)])])
    with pytest.raises(ValueError, match="no gap where both runs hold and a box is kept: nothing to check"):
        F.build(FakeClient([]), d, 5, log=lambda *_: None, final=True)
    assert not (d / F.LIST_FILE).exists()


def test_follow_check_build_passes_the_final_reading_flag(monkeypatch, tmp_path):
    d = private(tmp_path)
    boxes_file(d, "follow_boxes_B.json", [gap(day=FINAL_DAY, frames=[_kept()])])
    token = tmp_path / "token"
    token.write_text("t" * 24)

    class Client(FakeClient):
        def __init__(self, backend, tok):
            super().__init__([{**footage("73", "S", 1000.0, 2000.0, day=FINAL_DAY), "_day": FINAL_DAY}])

        def redact(self, s):
            return s

    monkeypatch.setattr("vbb_reid_server.api.BackendClient", Client)
    base = ["follow-check-build", "--backend", "https://b/api", "--token-file", str(token), "--facility", "5", "--dir", str(d),
            "--root", str(tmp_path / "verify")]
    with pytest.raises(SystemExit, match="kept for the final reading"):   # without the flag those days are refused
        main(base)
    main(base + ["--final-reading"])
    assert json.loads((d / F.LIST_FILE).read_text(encoding="utf-8"))["mode"] == "final"
