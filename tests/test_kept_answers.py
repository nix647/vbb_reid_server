"""The answers kept on this machine (``kept_answers``): the file, the nights read, what an update keeps."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta

import pytest
from helpers import sighting
from vbb_reid_server import kept_answers
from vbb_reid_server.data import Export
from vbb_reid_server.kept_answers import Answer, Kept

FAC, DAY = "5", "2026-12-25"
START = "2026-10-26"  # DAY minus the 60 days of the window
KEPT = Kept({"s1": Answer("2026-12-01", "pA", 1000), "s2": Answer("2026-12-02", None, 0)},
            frozenset({"2026-12-02", "2026-12-01"}))
EMPTY = Kept({}, frozenset())


def back(k):
    """The night ``k`` nights before DAY."""
    return (date.fromisoformat(DAY) - timedelta(days=k)).isoformat()


def live(root):
    return root / "kept_answers_5.json"


def prev(root):
    return root / "kept_answers_5.json.prev"


def content(**over):
    return json.dumps({"schema": 1, "facility_id": "5", "nights": ["2026-12-01"],
                       "answers": {"s9": {"day": "2026-12-01", "person_id": "pB", "at": 7}}, **over})


FROM_CONTENT = Kept({"s9": Answer("2026-12-01", "pB", 7)}, frozenset({"2026-12-01"}))

DAMAGED = {"truncated": content()[:40], "a_list": "[1, 2]", "another_schema": content(schema=2),
           "schema_true": content(schema=True), "another_facility": content(facility_id="3"),
           "answers_a_list": content(answers=[])}


# load -------------------------------------------------------------------------------------------------------------


def test_load_with_neither_file_is_empty(tmp_path):
    assert kept_answers.load(tmp_path, FAC) == EMPTY


def test_load_gives_back_what_save_wrote(tmp_path):
    kept_answers.save(tmp_path, FAC, KEPT)
    assert kept_answers.load(tmp_path, FAC) == KEPT


@pytest.mark.parametrize("text", DAMAGED.values(), ids=DAMAGED)
def test_a_damaged_file_gives_way_to_the_version_before_it(tmp_path, text):
    live(tmp_path).write_text(text)
    prev(tmp_path).write_text(content())
    assert kept_answers.load(tmp_path, FAC) == FROM_CONTENT


@pytest.mark.parametrize("text", DAMAGED.values(), ids=DAMAGED)
def test_a_damaged_file_with_no_version_before_it_raises_and_names_the_file(tmp_path, text):
    live(tmp_path).write_text(text)
    with pytest.raises(ValueError, match=r"kept_answers_5\.json "):
        kept_answers.load(tmp_path, FAC)


def test_a_missing_file_gives_way_to_the_version_before_it(tmp_path):
    prev(tmp_path).write_text(content())
    assert kept_answers.load(tmp_path, FAC) == FROM_CONTENT


@pytest.mark.parametrize("first", ["[1]", None], ids=["damaged", "missing"])
def test_a_damaged_version_before_raises_when_the_file_cannot_be_used(tmp_path, first):
    if first is not None:
        live(tmp_path).write_text(first)
    prev(tmp_path).write_text("{")
    with pytest.raises(ValueError, match=r"kept_answers_5\.json\.prev"):
        kept_answers.load(tmp_path, FAC)


def test_a_row_that_is_not_an_answer_is_skipped_and_the_others_are_used(tmp_path):
    good = {"day": "2026-12-01", "person_id": "pA", "at": 5}
    bad = {"not_a_row": [1], "day_a_number": {**good, "day": 20261201}, "day_compact": {**good, "day": "20261201"},
           "day_impossible": {**good, "day": "2026-13-01"}, "person_a_number": {**good, "person_id": 7},
           "no_person": {"day": "2026-12-01", "at": 5}, "at_a_bool": {**good, "at": True},
           "at_a_float": {**good, "at": 1.5}, "at_missing": {"day": "2026-12-01", "person_id": "pA"}}
    live(tmp_path).write_text(content(answers={"good": good, **bad}))
    assert set(kept_answers.load(tmp_path, FAC).answers) == {"good"}


@pytest.mark.parametrize("nights, expect", [(["2026-12-01", "x", 4], {"2026-12-01"}), ("2026-12-01", set())])
def test_a_night_that_is_not_an_iso_day_is_not_counted_as_read(tmp_path, nights, expect):
    live(tmp_path).write_text(content(nights=nights))
    assert kept_answers.load(tmp_path, FAC).nights == expect


# save -------------------------------------------------------------------------------------------------------------


def test_the_file_holds_schema_facility_sorted_nights_and_one_row_per_answer(tmp_path):
    kept_answers.save(tmp_path, FAC, KEPT)
    assert json.loads(live(tmp_path).read_text()) == {
        "schema": 1, "facility_id": "5", "nights": ["2026-12-01", "2026-12-02"],
        "answers": {"s1": {"day": "2026-12-01", "person_id": "pA", "at": 1000},
                    "s2": {"day": "2026-12-02", "person_id": None, "at": 0}}}
    assert [p.name for p in tmp_path.iterdir()] == ["kept_answers_5.json"]  # no .prev yet, no temporary file


def test_save_moves_the_old_content_to_prev_and_leaves_no_temporary_file(tmp_path):
    live(tmp_path).write_text(content())
    kept_answers.save(tmp_path, FAC, KEPT)
    assert prev(tmp_path).read_text() == content() and kept_answers.load(tmp_path, FAC) == KEPT
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept_answers_5.json", "kept_answers_5.json.prev"]


def test_a_save_that_fails_halfway_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    live(tmp_path).write_text(content())

    def full_disk(obj, fh, **kw):
        fh.write('{"sch')
        raise OSError("no space left on device")
    monkeypatch.setattr(json, "dump", full_disk)
    with pytest.raises(OSError):
        kept_answers.save(tmp_path, FAC, KEPT)
    monkeypatch.undo()
    assert live(tmp_path).read_text() == content()


def test_save_does_not_copy_a_damaged_file_over_the_good_version_before_it(tmp_path):
    live(tmp_path).write_text("{")
    prev(tmp_path).write_text(content())
    kept_answers.save(tmp_path, FAC, KEPT)
    assert prev(tmp_path).read_text() == content() and kept_answers.load(tmp_path, FAC) == KEPT


# the nights read --------------------------------------------------------------------------------------------------


def test_the_six_nights_before_come_first_then_ten_never_read_ones_newest_first():
    assert kept_answers.nights_to_read(EMPTY, DAY, 60) == [back(k) for k in range(1, 17)]


def test_nights_already_read_are_skipped_further_back_but_the_six_recent_ones_are_read_again():
    read = Kept({}, frozenset({back(1), back(7), back(9)}))
    assert kept_answers.nights_to_read(read, DAY, 60) == [back(k) for k in (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14,
                                                                            15, 16, 17, 18)]


def test_no_night_before_the_window_start_is_read():
    assert kept_answers.nights_to_read(EMPTY, DAY, 9) == [back(k) for k in range(1, 10)]


def test_marked_are_the_pulled_rows_labelled_not_on_the_list_by_someone_who_looked():
    base = {"human_labeled": True, "human_state": "stranger", "human_reviewed": True}
    rows = [{**base, "sighting_id": "yes"}, {**base, "sighting_id": 7},
            {**base, "sighting_id": "unlabelled", "human_labeled": False},
            {**base, "sighting_id": "known", "human_state": "known"},
            {**base, "sighting_id": "unseen", "human_reviewed": False}, {"sighting_id": "plain"}]
    assert kept_answers.marked_unlisted(rows) == ["yes", "7"]


# the update -------------------------------------------------------------------------------------------------------


def seen(sid, day, state=None, pid=None, ts=None, looked=True, facility=FAC):
    return replace(sighting(sid, facility=facility, day=day, human_state=state, human_pid=pid, corrected_ts=ts),
                   human_reviewed=looked)


def update(answers, *sightings, marks=None, nights=()):
    ex = Export(root=None, sightings=list(sightings), people={}, facility_tz={}, facility_org={})
    return kept_answers.updated(Kept(answers, frozenset(nights)), ex, FAC, DAY, 60, marks or {})


def test_an_old_answer_is_dropped_when_the_export_has_any_human_answer_for_its_picture():
    old = {sid: Answer("2026-09-01", "pA", 1) for sid in ("known", "stranger", "reset")}
    got = update(old, *(seen(sid, "2026-09-01", sid, "pB" if sid == "known" else None, looked=False) for sid in old))
    assert got.answers == {}


def test_an_exported_picture_without_an_answer_or_of_another_facility_covers_nothing():
    old = {"plain": Answer("2026-09-01", "pA", 1), "other": Answer("2026-09-01", "pA", 1)}
    got = update(old, seen("plain", "2026-09-01"), seen("other", "2026-09-01", "stranger", facility="3"))
    assert got.answers == old


def test_old_answers_of_the_night_itself_and_of_the_nights_just_read_are_dropped():
    old = {"tonight": Answer(DAY, None, 0), "read": Answer(back(3), None, 0), "not_read": Answer(back(4), None, 0)}
    assert set(update(old, marks={back(3): []}).answers) == {"not_read"}


def test_a_name_from_inside_the_window_is_dropped_and_one_from_before_it_is_kept():
    old = {"recent": Answer(back(9), "pA", 1), "first_day": Answer(START, "pA", 1),
           "older": Answer("2026-10-25", "pA", 1)}
    assert set(update(old).answers) == {"older"}


def test_a_not_on_the_list_answer_that_was_not_read_again_is_kept_whatever_its_age():
    old = {"recent": Answer(back(9), None, 0), "older": Answer("2026-09-01", None, 0)}
    assert update(old).answers == old


def test_the_exports_looked_at_answers_are_taken():
    got = update({}, seen("n", back(2), "known", "pA", 123), seen("s", back(3), "stranger"))
    assert got.answers == {"n": Answer(back(2), "pA", 123), "s": Answer(back(3), None, 0)}


def test_an_unseen_answer_a_reset_a_name_without_id_or_time_and_another_facility_are_not_taken():
    got = update({}, seen("unseen_name", DAY, "known", "pA", 1, looked=False),
                 seen("unseen_none", DAY, "stranger", looked=False), seen("reset", DAY, "reset"),
                 seen("no_id", DAY, "known", None, 1), seen("no_time", DAY, "known", "pA"),
                 seen("other", DAY, "known", "pA", 1, facility="3"))
    assert got.answers == {}


def test_the_marks_of_a_night_read_become_not_on_the_list_and_win_over_the_export():
    got = update({}, seen("renamed", back(3), "known", "pA", 5), marks={back(3): ["new", "renamed"]})
    assert got.answers == {"new": Answer(back(3), None, 0), "renamed": Answer(back(3), None, 0)}


def test_the_nights_read_are_the_old_ones_tonight_and_the_marked_ones_from_the_window_start_on():
    got = update({}, marks={back(3): []}, nights={START, "2026-10-25", back(10)})
    assert got.nights == {START, back(10), back(3), DAY}


def test_as_trusted_gives_the_sorter_the_answers_with_facility_day_and_time():
    t = kept_answers.as_trusted(KEPT, FAC)
    assert t == {"s1": "pA", "s2": None}
    assert t.info == {"s1": ("5", "2026-12-01", 1000), "s2": ("5", "2026-12-02", 0)}
    assert t.not_them == set() and t.cant_tell == set()


def test_save_creates_the_folder_that_is_not_there_yet_and_load_gives_the_answers_back(tmp_path):
    root = tmp_path / "new_site" / "verify"
    kept_answers.save(root, FAC, KEPT)
    assert kept_answers.load(root, FAC) == KEPT
