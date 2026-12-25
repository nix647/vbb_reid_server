"""The sorter's inputs and rows for one facility-night (docs/DESIGN_nightly_regroup.md, "Wiring", W2).

Small worlds on purpose: two people, eight confirmed pictures each on an earlier day, probes of the night on top. The
sorter runs with ``min_impostors=5`` so a group of eight can have a bar.
"""

from __future__ import annotations

import csv
import json
from dataclasses import fields, replace
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from helpers import FACE_ID, basis, near, sighting, unit, write_face_cache
from vbb_reid_server.data import Export, Person
from vbb_reid_server.embed import load_face
from vbb_reid_server.pipeline import RefPolicy, Workspace
from vbb_reid_server.quality import QualityPolicy
from vbb_reid_server.regroup import Params
from vbb_reid_server.regroup_inputs import EarlierPolicy
from vbb_reid_server.regroup_night import _Faces, build_items, regroup_night
from vbb_reid_server.verify import removed_path
from vbb_reid_server.vetting import Trusted, VetPolicy, load_trusted

TZ = ZoneInfo("Asia/Shanghai")
FAC, DAY, EARLY = "3", "2026-10-20", "2026-10-18"
PARAMS = Params(min_impostors=5)


def ms(y, mo, d, h=10):
    return int(datetime(y, mo, d, h, 0, tzinfo=TZ).timestamp() * 1000)


NOW = ms(2026, 10, 21, 2)  # the run's start: the label cutoff
BEFORE, AFTER = NOW - 3_600_000, NOW + 3_600_000


class World:
    """An export, a face cache and a runs folder for facility 3."""

    def __init__(self, tmp_path, *, aliases=None):
        self.tmp, self.rng = tmp_path, np.random.default_rng(5)
        self.emb, self.runs = tmp_path / "emb", tmp_path / "runs"
        self.emb.mkdir(parents=True, exist_ok=True)
        self.runs.mkdir(parents=True, exist_ok=True)
        self.sightings, self.faces, self.aliases = [], {}, aliases or {}
        self.people = {p: Person(p, FAC) for p in ("pA", "pB")}
        self.people["pZ"] = Person("pZ", "2")  # a person of another facility: not on this roster
        for who, axis in (("pA", 0), ("pB", 1)):  # eight confirmed pictures each, on an earlier day
            for i in range(8):
                self.add(f"c{who}{i}", EARLY, axis, human_state="known", human_pid=who, reviewed=True,
                         corrected_ts=BEFORE)

    def add(self, sid, day, axis, *, face=True, reviewed=False, **kw):
        s = sighting(sid, day=day, facility=kw.pop("facility", FAC), **kw)
        self.sightings.append(replace(s, human_reviewed=reviewed))
        if face:
            base = basis(axis) if axis is not None else -(basis(0) + basis(1)) / np.sqrt(2)  # None: unlike both
            self.faces.setdefault(day, []).append((sid, 0, near(base, 0.05, self.rng), 0.9, 80.0))
        return sid

    def build(self, **trusted_kw):
        for day, rows in self.faces.items():
            write_face_cache(self.emb, FAC, day, rows)
        if DAY not in self.faces:
            write_face_cache(self.emb, FAC, DAY, [])
        ex = Export(root=None, sightings=self.sightings, people=self.people, facility_tz={FAC: "Asia/Shanghai"},
                    facility_org={FAC: "brand"}, aliases=self.aliases)
        return Workspace(ex, self.emb, FACE_ID, None, QualityPolicy())

    def night(self, ws, trusted=None, overlays=None, earlier=EarlierPolicy(nights=0), **kw):
        params = kw.pop("params", PARAMS)
        return regroup_night(ws, FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy(), trusted=trusted,
                             runs_dir=self.runs, overlays=overlays or {}, earlier=earlier, params=params, **kw)


def answers(**by_sid):
    """A Trusted answer set: sid -> (person id or None, saved at ms)."""
    return Trusted({sid: p for sid, (p, at) in by_sid.items()},
                   info={sid: (FAC, DAY, at) for sid, (p, at) in by_sid.items()})


def by_sid(items):
    return {i.sid: i for i in items}


@pytest.fixture
def w(tmp_path):
    return World(tmp_path)


# anchors ----------------------------------------------------------------------------------------------------------


def test_an_answer_saved_before_the_cutoff_is_an_anchor_and_one_saved_after_is_not(w):
    w.add("before", DAY, 0, board_state="known", board_pid="pB")
    w.add("after", DAY, 0, board_state="known", board_pid="pB")
    ws = w.build()
    items, _ = build_items(ws, FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy(),
                           trusted=answers(before=("pA", BEFORE), after=("pA", AFTER)))
    got = by_sid(items)
    assert (got["before"].anchor, got["before"].weak) == ("pA", None)
    assert (got["after"].anchor, got["after"].weak) == (None, None)  # the run did not know that answer yet


def test_a_reviewed_staff_label_before_the_cutoff_is_an_anchor_an_unreviewed_one_is_nothing(w):
    w.add("reviewed", DAY, 0, human_state="known", human_pid="pA", reviewed=True, corrected_ts=BEFORE)
    w.add("late", DAY, 0, human_state="known", human_pid="pA", reviewed=True, corrected_ts=AFTER)
    w.add("unreviewed", DAY, 0, human_state="known", human_pid="pB", corrected_ts=BEFORE)
    w.add("untimed", DAY, 0, human_state="known", human_pid="pA", reviewed=True)  # no timestamp: not known to predate
    got = by_sid(build_items(w.build(), FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy())[0])
    assert (got["reviewed"].anchor, got["reviewed"].weak) == ("pA", None)
    assert got["late"].anchor is None and got["untimed"].anchor is None
    assert (got["unreviewed"].anchor, got["unreviewed"].weak) == (None, None)


def test_an_answer_of_not_on_the_list_gives_no_anchor_and_no_machine_row(w):
    w.add("nobody", DAY, 0)  # it looks exactly like pA, and a human said it is nobody on the list
    w.add("alien", DAY, 0)  # a human named someone of another facility
    w.add("plain", DAY, 0)
    ws = w.build()
    out = w.night(ws, trusted=answers(nobody=(None, BEFORE), alien=("pZ", BEFORE)))
    items = by_sid(build_items(ws, FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy(),
                               trusted=answers(nobody=(None, BEFORE), alien=("pZ", BEFORE)))[0])
    assert items["nobody"].anchor is None and items["alien"].anchor is None
    rows = {l.sighting_id for l in out["labels"]}
    assert "plain" in rows and "nobody" not in rows and "alien" not in rows  # the sorter is not asked to overrule


def test_an_answer_overrules_the_staff_label_it_covers(w):
    w.add("both", DAY, 0, human_state="known", human_pid="pB", reviewed=True, corrected_ts=BEFORE)
    got = by_sid(build_items(w.build(), FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy(),
                             trusted=answers(both=("pA", BEFORE)))[0])
    assert got["both"].anchor == "pA"


# unchecked names --------------------------------------------------------------------------------------------------


def test_a_name_nobody_checked_is_never_an_example(w):
    w.add("staff", DAY, 0, human_state="known", human_pid="pB")
    w.add("board", DAY, 0, board_state="known", board_pid="pA")
    w.add("both", DAY, 0, human_state="known", human_pid="pB", board_state="known", board_pid="pA")
    w.add("old", EARLY, 0, human_state="known", human_pid="pB", board_state="known", board_pid="pB")  # answered below
    got = by_sid(build_items(w.build(), FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy(),
                             trusted=Trusted({"old": "pA"}, info={"old": (FAC, EARLY, BEFORE)}))[0])
    for sid in ("staff", "board", "both"):
        assert got[sid].weak is None and got[sid].anchor is None, sid
    assert (got["old"].anchor, got["old"].weak) == ("pA", None)  # an earlier picture carries the check alone


@pytest.mark.parametrize("unchecked", [dict(board_state="known", board_pid="pC"),
                                       dict(human_state="known", human_pid="pC")], ids=["board", "unreviewed_staff"])
def test_a_person_with_only_unchecked_pictures_gets_no_face_group_and_names_nothing(w, unchecked):
    w.people["pC"] = Person("pC", FAC)
    for i in range(12):
        w.add(f"u{i}", DAY, 2, **unchecked)
    w.add("qa", DAY, 0)
    w.add("qb", DAY, 1)
    out = w.night(w.build())
    assert set(out["summary"]["face_groups"]) == {"pA", "pB"}
    assert {l.sighting_id: l.person_key for l in out["labels"]} == {"qa": "pA", "qb": "pB"}


def test_pictures_of_one_person_under_anothers_board_name_do_not_become_the_others_examples(w):
    look = unit(basis(0) + 0.3 * basis(5))  # pA tonight: close together, a little off pA's checked pictures
    for i in range(30):
        w.add(f"a{i}", DAY, 0, face=False, board_state="known", board_pid="pB")
        w.faces.setdefault(DAY, []).append((f"a{i}", 0, near(look, 0.01, w.rng), 0.9, 80.0))
    out = w.night(w.build())
    group = out["summary"]["face_groups"]["pB"]
    assert (group["members"], group["anchors"]) == (8, 8)  # pB's checked pictures and nothing else
    assert len(out["labels"]) > 20  # most clear the naming bar
    assert {(l.person_key, l.relation) for l in out["labels"]} == {("pA", "relabel")}


def test_a_night_where_nobody_checked_anything_names_nothing_and_does_not_raise(w):
    w.sightings.clear()
    w.faces.clear()  # a new site: no checked picture on any night
    for i in range(12):
        w.add(f"a{i}", DAY, 0, board_state="known", board_pid="pA")
        w.add(f"b{i}", DAY, 1, board_state="known", board_pid="pB")
    out = w.night(w.build())
    assert out["labels"] == [] and out["summary"]["face_groups"] == {} and out["summary"]["rows"] == 0
    assert out["summary"]["reasons"] == {"no_groups": 24}
    json.dumps(out["summary"], allow_nan=False)


def test_every_probe_is_an_item_with_its_face_norm_and_body(w):
    w.add("noface", DAY, 0, face=False)
    w.add("withface", DAY, 0)
    got = by_sid(build_items(w.build(), FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy())[0])
    assert got["noface"].probe and got["noface"].face is None and got["noface"].face_quality is None
    assert got["withface"].probe and got["withface"].face_quality == 20.0 and got["withface"].body is None


# earlier confirmed pictures ----------------------------------------------------------------------------------------


def test_earlier_confirmed_pictures_however_old_are_anchors_with_their_own_nights_faces(w):
    w.add("old", "2026-07-01", 0, human_state="known", human_pid="pA", reviewed=True, corrected_ts=BEFORE)  # months
    w.add("other_fac", EARLY, 0, facility="2", human_state="known", human_pid="pA", reviewed=True,
          corrected_ts=BEFORE)
    w.add("offroster", EARLY, 0, human_state="known", human_pid="pZ", reviewed=True, corrected_ts=BEFORE)
    w.add("late_label", EARLY, 0, human_state="known", human_pid="pA", reviewed=True, corrected_ts=AFTER)
    w.add("noface", EARLY, 0, face=False, human_state="known", human_pid="pA", reviewed=True, corrected_ts=BEFORE)
    w.add("answered", EARLY, 1)  # no staff label: only a check-page answer
    ghost = ("ghosted", 0, near(basis(0), 0.05, w.rng), 0.9, 80.0)  # answered, but not in the export
    w.faces.setdefault(EARLY, []).append(ghost)
    w.add("future", "2026-10-22", 0, human_state="known", human_pid="pA", reviewed=True, corrected_ts=BEFORE)
    ws = w.build()
    items, _ = build_items(ws, FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy(),
                           trusted=Trusted({"answered": "pB", "nobody": None, "ghosted": "pA"},
                                           info={"answered": (FAC, EARLY, BEFORE), "nobody": (FAC, EARLY, BEFORE),
                                                 "ghosted": (FAC, EARLY, BEFORE), "ghost": (FAC, EARLY, BEFORE)}))
    got = by_sid(items)
    earlier = {s: i for s, i in got.items() if not i.probe}
    assert sorted(earlier) == sorted([f"c{p}{i}" for p in ("pA", "pB") for i in range(8)]
                                     + ["answered", "ghosted", "old"])
    assert all(i.anchor is not None and i.body is None and i.face is not None for i in earlier.values())
    assert earlier["answered"].anchor == "pB" and earlier["cpA0"].anchor == "pA" and earlier["ghosted"].anchor == "pA"
    assert earlier["cpA0"].face_quality == 20.0 and earlier["old"].anchor == "pA"
    assert not any(i.probe for s, i in got.items() if s.startswith("c"))


# rows -------------------------------------------------------------------------------------------------------------


def test_a_named_probe_gets_a_row_with_the_right_relation_person_and_evidence(w):
    w.add("new", DAY, 0)  # board has no name: promote
    w.add("same", DAY, 0, board_state="known", board_pid="pA")  # agree
    w.add("other", DAY, 0, board_state="known", board_pid="pB")  # the board says B, the face is A's: relabel
    w.add("noone", DAY, None)  # a face like nobody: no row
    w.add("noface", DAY, 0, face=False)  # nothing to go on: no row
    out = w.night(w.build())
    rows = {l.sighting_id: l for l in out["labels"]}
    assert set(rows) == {"new", "same", "other"}
    assert [(rows[s].state, rows[s].relation, rows[s].person_key, rows[s].person_id, rows[s].via)
            for s in ("new", "same", "other")] == [("known", "promote", "pA", "pA", "face"),
                                                    ("known", "agree", "pA", "pA", "face"),
                                                    ("known", "relabel", "pA", "pA", "face")]
    r = rows["other"]
    assert r.confidence == r.face_sim and r.body_sim is None and r.margin is None and r.confidence > 0.5
    assert r.evidence["reason"] == "named" and r.evidence["others"] == [] and r.evidence["floor"] is not None
    json.dumps(out["summary"], allow_nan=False)
    assert out["summary"]["rows"] == 3 and out["summary"]["reasons"]["named"] >= 3
    assert {s.sighting_id for s in out["sightings"]} == {"new", "same", "other", "noone", "noface"}


def test_the_row_carries_the_facilitys_person_id_for_the_key(tmp_path):
    w = World(tmp_path, aliases={"pA": "H1", "pB": "H2"})  # the keys are alias names, the ids are the facility's own
    w.add("q", DAY, 0)
    (row,) = w.night(w.build())["labels"]
    assert (row.person_key, row.person_id) == ("H1", "pA")


def test_an_anchored_probe_gets_no_row_but_a_probe_with_an_overlay_does(w):
    w.add("anchored", DAY, 0, human_state="known", human_pid="pA", reviewed=True, corrected_ts=BEFORE)
    w.add("stranger", DAY, 0, human_state="stranger")  # an overlay: the run keeps its row out of the push, not here
    w.add("reset", DAY, 0, human_state="reset")
    out = w.night(w.build())
    rows = {l.sighting_id for l in out["labels"]}
    assert "anchored" not in rows and {"stranger", "reset"} <= rows
    assert all(s.has_overlay for s in out["sightings"] if s.sighting_id in ("stranger", "reset"))
    assert out["result"].names["anchored"].via == "anchor"


# earlier nights ---------------------------------------------------------------------------------------------------


def earlier_world(w, *, namer=None):
    """Night 10-19: the nightly job named 4 pictures of pA from the face. Tonight pA has the 8 confirmed ones only."""
    prior = "2026-10-19"
    for i in range(4):
        w.add(f"e{i}", prior, 0)
    (w.runs / f"run_{FAC}_{prior}_aaaa1111.json").write_text(json.dumps(
        {"run_id": "aaaa1111", "dry_run": False, "started_at": 1, **({"namer": namer} if namer else {})}))
    with (w.runs / f"labels_{FAC}_{prior}_aaaa1111.csv").open("w", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["sighting_id", "state", "via", "person_id"])
        cw.writerows([[f"e{i}", "known", "face", "pA"] for i in range(4)])
    return prior


def test_the_earlier_nights_top_up_a_thin_person_with_the_jobs_face_names(w):
    prior = earlier_world(w, namer="regroup")
    out = w.night(w.build(), overlays={prior: []}, earlier=EarlierPolicy(nights=1, top_up=12))
    rep = out["earlier"]
    assert [(n.day, n.status, n.added) for n in rep.nights] == [(prior, "used", 4)] and rep.added == {"pA": 4}
    assert out["summary"]["earlier"]["added"] == {"pA": 4}


def test_a_night_whose_overlays_could_not_be_pulled_is_skipped_and_a_missing_entry_counts_as_failed(w):
    prior = earlier_world(w)
    for overlays in ({prior: None}, {}):
        out = w.night(w.build(), overlays=overlays, earlier=EarlierPolicy(nights=1, top_up=12))
        assert [(n.status, n.added) for n in out["earlier"].nights] == [("no_overlays", 0)]


def test_a_picture_with_an_overlay_on_its_night_is_not_topped_up(w):
    prior = earlier_world(w)
    overlays = {prior: [{"sighting_id": "e0", "capture_ts": 5, "human_labeled": True, "human_state": "stranger"},
                        {"sighting_id": "e1", "capture_ts": 9, "human_labeled": False}]}
    out = w.night(w.build(), overlays=overlays, earlier=EarlierPolicy(nights=1, top_up=12))
    assert out["earlier"].nights[0].added == 3  # e0 was rejected by staff since; e1, e2, e3 may come back


def test_a_picture_answered_cant_tell_is_not_topped_up(w, tmp_path):
    prior = earlier_world(w)
    trusted = Trusted(cant_tell={"e2"})
    out = w.night(w.build(), trusted=trusted, overlays={prior: []}, earlier=EarlierPolicy(nights=1, top_up=12))
    assert out["earlier"].nights[0].added == 3


def test_load_trusted_remembers_the_pictures_answered_cant_tell(tmp_path):
    night = tmp_path / "3_2026-10-20"
    night.mkdir()
    (night / "frozen.json").write_text(json.dumps({
        "facility_id": "3", "day": "2026-10-20", "people": [{"key": "k1", "person_id": "pA"}],
        "items": [{"sighting_id": "s0"}, {"sighting_id": "s1"}, {"sighting_id": "s2"}]}))
    (night / "marks.json").write_text(json.dumps({"submitted": True, "updated_at": 5,
                                                  "answers": {"0": "k1", "1": "cant_tell", "2": "other"}}))
    t = load_trusted(tmp_path)
    assert t == {"s0": "pA", "s2": None} and t.cant_tell == {"s1"}


def test_load_trusted_remembers_the_correction_lists_cant_tell_answers_too(tmp_path):
    from vbb_reid_server.corrections import answers_path
    path = answers_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"answers": {
        "s1": {"verdict": "cant_tell", "person_id": None, "facility_id": "3", "day": DAY, "at": 5},
        "s2": {"verdict": "right", "person_id": "pA", "facility_id": "3", "day": DAY, "at": 5}}}))
    t = load_trusted(tmp_path)
    assert t == {"s2": "pA"} and t.cant_tell == {"s1"}


def test_the_earlier_names_come_from_the_nights_before_the_probe_night_only(w):
    prior = earlier_world(w)
    out = w.night(w.build(), overlays={prior: []}, earlier=EarlierPolicy(nights=3, top_up=12))
    assert [n.day for n in out["earlier"].nights] == ["2026-10-19", "2026-10-18", "2026-10-17"]


# no forced names: a picture the board called a stranger is named like any other (owner 2026-12-21) ---------------


def test_a_picture_the_board_called_a_stranger_is_named_by_the_same_rule_as_any_other(w):
    clear = basis(0)  # as good a picture of pA as pA's own
    off = unit(0.5 * basis(0) + np.sqrt(0.75) * basis(7))  # some pA in it, and nothing like pA's own pictures
    for sid, vec, state in (("s_clear", clear, "stranger"), ("u_clear", clear, "uncertain"),
                            ("s_off", off, "stranger"), ("u_off", off, "uncertain")):
        w.add(sid, DAY, 0, face=False, board_state=state)
        w.faces.setdefault(DAY, []).append((sid, 0, vec, 0.9, 80.0))
    out = w.night(w.build())
    names = out["result"].names
    assert {l.sighting_id for l in out["labels"]} == {"s_clear", "u_clear"}  # a face that clears the naming bar
    assert names["s_off"].reason == names["u_off"].reason == "below_floor"  # one under the own bar, whatever the board
    assert names["s_off"].floor == names["u_off"].floor and names["s_off"].score == names["u_off"].score
    assert not [k for k in out["summary"] if "stranger" in k]  # no counter of a separate rule for them
    assert not [f.name for f in fields(Params) if "stranger" in f.name]  # and no separate bar
    groups = out["summary"]["face_groups"]  # the own bars are in the run's record, next to the floors
    assert set(groups) == {"pA", "pB"}
    assert all(g["own_bar"] is not None and "own_bar_hard" in g for g in groups.values())
    json.dumps(out["summary"], allow_nan=False)


# pictures that are not on the list, and the kept answers ----------------------------------------------------------

OLD_DAY = "2026-07-01"  # before the reference window of DAY


def unexported(w, sid, day, axis):
    """A picture the export does not hold; its face is still in that night's cache."""
    w.faces.setdefault(day, []).append((sid, 0, near(basis(axis), 0.05, w.rng), 0.9, 80.0))


def kept_of(**rows):
    """Kept answers as the run passes them on: sid -> (day, person id or None, saved at ms[, facility])."""
    return Trusted({sid: r[1] for sid, r in rows.items()},
                   info={sid: (r[3] if len(r) > 3 else FAC, r[0], r[2]) for sid, r in rows.items()})


def items_of(w, **kw):
    return by_sid(build_items(w.build(), FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy(), **kw)[0])


def test_only_a_not_on_the_list_said_by_someone_who_looked_before_the_cutoff_makes_a_picture_unlisted(w):
    for day, tag in ((DAY, "t"), (EARLY, "e")):
        for kind in ("seen", "removed", "offroster"):
            w.add(f"{kind}_{tag}", day, 0, human_state="stranger", reviewed=True)
        w.add(f"unseen_{tag}", day, 0, human_state="stranger")  # nobody looked at this picture
        w.add(f"page_{tag}", day, 0)
        w.add(f"late_{tag}", day, 0)
    said = {"page": (None, BEFORE), "removed": (None, BEFORE), "offroster": ("pZ", BEFORE), "late": (None, AFTER)}
    nights = (("t", DAY), ("e", EARLY))
    trusted = Trusted({f"{k}_{t}": person for k, (person, _) in said.items() for t, _ in nights},
                      info={f"{k}_{t}": (FAC, day, at) for k, (_, at) in said.items() for t, day in nights},
                      not_them={"removed_t", "removed_e"})
    items, nobody = build_items(w.build(), FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy(), trusted=trusted)
    got = by_sid(items)
    assert {s for s, i in got.items() if i.unlisted} == {"seen_t", "page_t", "seen_e", "page_e"}
    assert all(got[s].anchor is None and got[s].face is not None and not got[s].probe for s in ("seen_e", "page_e"))
    assert not {"unseen_e", "removed_e", "offroster_e", "late_e"} & set(got)  # no item at all
    assert nobody == {"page_t", "removed_t", "offroster_t"}  # an answer drops the machine row, the app's mark does not


def test_load_trusted_says_not_them_only_of_the_pictures_whose_none_is_a_removal(tmp_path):
    night = tmp_path / "3_2026-10-20"
    night.mkdir()
    (night / "frozen.json").write_text(json.dumps({
        "facility_id": "3", "day": DAY, "people": [{"key": "k1", "person_id": "pB"}],
        "items": [{"sighting_id": "said_other"}, {"sighting_id": "renamed"}]}))
    (night / "marks.json").write_text(json.dumps({"submitted": True, "updated_at": 5,
                                                  "answers": {"0": "other", "1": "k1"}}))
    row = {"facility_id": "3", "day": DAY, "at": 6}
    removed_path(tmp_path).write_text(json.dumps({"removed": {"gone": {"pA": row}, "renamed": {"pA": row}}}))
    t = load_trusted(tmp_path)
    assert t == {"said_other": None, "gone": None, "renamed": "pB"} and t.not_them == {"gone"}


def test_a_kept_name_older_than_the_window_is_an_example_and_a_kept_not_on_the_list_an_unlisted_item(w):
    unexported(w, "k_named", OLD_DAY, 0)
    unexported(w, "k_none", OLD_DAY, 0)
    kept = kept_of(k_named=(OLD_DAY, "pA", BEFORE), k_none=(OLD_DAY, None, 0))
    got = items_of(w, kept=kept)
    assert (got["k_named"].anchor, got["k_named"].unlisted, got["k_named"].probe) == ("pA", False, False)
    assert (got["k_none"].anchor, got["k_none"].unlisted, got["k_none"].probe) == (None, True, False)
    out = w.night(w.build(), kept=kept)  # the run's entry point passes them on
    assert out["summary"]["face_groups"]["pA"]["anchors"] == 9 and out["summary"]["unlisted"] == 1


def test_the_check_page_and_the_export_overrule_a_kept_name(w):
    for sid in ("page_b", "page_none", "page_off", "page_removed", "page_late"):
        unexported(w, sid, EARLY, 0)
    w.add("app_b", EARLY, 1, human_state="known", human_pid="pB", reviewed=True, corrected_ts=BEFORE)
    w.add("taken_off", EARLY, 0)  # in the export with no answer
    kept = kept_of(**{sid: (EARLY, "pA", BEFORE) for sid in
                      ("page_b", "page_none", "page_off", "page_removed", "page_late", "app_b", "taken_off")})
    said = {"page_b": ("pB", BEFORE), "page_none": (None, BEFORE), "page_off": ("pZ", BEFORE),
            "page_removed": (None, BEFORE), "page_late": ("pB", AFTER)}
    trusted = Trusted({s: p for s, (p, _) in said.items()}, info={s: (FAC, EARLY, at) for s, (_, at) in said.items()},
                      not_them={"page_removed"})
    got = items_of(w, trusted=trusted, kept=kept)
    assert got["page_b"].anchor == "pB" and got["app_b"].anchor == "pB"
    assert (got["page_none"].anchor, got["page_none"].unlisted) == (None, True)
    assert not {"page_off", "page_removed", "taken_off"} & set(got)
    assert got["page_late"].anchor == "pA"  # that answer did not exist when the run started


def test_kept_answers_of_another_facility_tonight_later_after_the_cutoff_or_off_the_roster_are_ignored(w):
    for sid, day in (("fac", EARLY), ("tonight", DAY), ("later", "2026-10-22"), ("late", EARLY), ("off", EARLY)):
        unexported(w, sid, day, 0)
    got = items_of(w, kept=kept_of(fac=(EARLY, "pA", BEFORE, "2"), tonight=(DAY, "pA", BEFORE),
                                   later=("2026-10-22", "pA", BEFORE), late=(EARLY, "pA", AFTER),
                                   off=(EARLY, "pZ", BEFORE)))
    assert sorted(got) == sorted(f"c{p}{i}" for p in ("pA", "pB") for i in range(8))


def test_a_check_page_answer_older_than_the_window_counts(w):
    unexported(w, "ghost", OLD_DAY, 0)
    got = items_of(w, trusted=Trusted({"ghost": "pA"}, info={"ghost": (FAC, OLD_DAY, BEFORE)}))
    assert got["ghost"].anchor == "pA"


def test_the_row_carries_the_lead_and_the_summary_the_lead_bar_and_the_count_of_marked_faces(w):
    w.add("q", DAY, 0)
    first = w.night(w.build())
    assert "lead" not in first["labels"][0].evidence and first["summary"]["unlisted"] == 0
    assert first["summary"]["face_groups"]["pA"]["lead_bar"] is None
    for i in range(3):
        w.add(f"m{i}", EARLY, None, human_state="stranger", reviewed=True)  # faces unlike both people
    out = w.night(w.build())
    (row,) = out["labels"]
    assert row.sighting_id == "q" and isinstance(row.evidence["lead"], float) and row.evidence["lead"] > 0
    assert row.evidence["lead"] == out["result"].names["q"].lead
    assert out["summary"]["unlisted"] == 3 and out["summary"]["face_groups"]["pA"]["lead_bar"] == 0.0
    assert out["summary"]["face_groups"]["pB"]["lead_bar"] is None  # no face name of pB tonight
    json.dumps(out["summary"], allow_nan=False)


def test_an_answer_without_a_time_is_no_answer_so_the_apps_not_on_the_list_mark_still_counts(w):
    w.add("m", EARLY, 0, human_state="stranger", reviewed=True)
    got = items_of(w, trusted=Trusted({"m": "pA"}))  # no info: nobody knows when this was said
    assert (got["m"].anchor, got["m"].unlisted) == (None, True)


def test_check_page_answers_about_pictures_of_a_later_night_give_no_item(w):
    later = "2026-10-22"
    unexported(w, "later_named", later, 0)
    unexported(w, "later_none", later, 0)
    trusted = Trusted({"later_named": "pA", "later_none": None},
                      info={s: (FAC, later, BEFORE) for s in ("later_named", "later_none")})
    assert not {"later_named", "later_none"} & set(items_of(w, trusted=trusted))


@pytest.mark.parametrize("damage", [lambda data: b"", lambda data: b"not a face table",
                                    lambda data: data[:len(data) // 2]], ids=["empty", "junk", "first_half"])
def test_one_old_nights_damaged_face_table_leaves_the_items_of_the_other_nights(w, damage):
    unexported(w, "bad", OLD_DAY, 0)  # the oldest night, so it is read before the other old one
    w.add("q", DAY, 0)
    ws = w.build()
    (f,) = w.emb.rglob(f"{OLD_DAY}.npz")
    f.write_bytes(damage(f.read_bytes()))
    items, _ = build_items(ws, FAC, DAY, label_cutoff_ms=NOW, ref_policy=RefPolicy(),
                           trusted=Trusted({"bad": "pA"}, info={"bad": (FAC, OLD_DAY, BEFORE)}))
    got = by_sid(items)
    assert sorted(got) == sorted(["q"] + [f"c{p}{i}" for p in ("pA", "pB") for i in range(8)])
    assert all(i.face is not None for i in got.values())


def test_faces_hold_one_night_so_only_a_repeat_of_the_last_night_is_not_read_again(w, monkeypatch):
    ws, read = w.build(), []

    def counted(root, model_id, facility, day, quality):
        read.append(day)
        return load_face(root, model_id, facility, day, quality)
    monkeypatch.setattr("vbb_reid_server.regroup_night.load_face", counted)
    faces = _Faces(ws, FAC, RefPolicy(), VetPolicy())
    for day in (EARLY, DAY, EARLY):
        faces.night(day)
    assert read == [EARLY, DAY, EARLY]
    assert len(faces.night(EARLY)) == 16 and read == [EARLY, DAY, EARLY]
