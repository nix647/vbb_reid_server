"""Results follow person merges (owner 2026-12-16, plan decision 41, #158): the backend merged one person id into another
after a night was drawn, so an answer for one and the machine's name for the other are the same person. ``refs.json``'s
``merged`` (written by ``verify-refs``) is read when the list page scores. Made-up ids only."""

from __future__ import annotations

import json

import pytest
from test_ref_removal import NIGHT, _data, _post, srv  # noqa: F401  (srv is a fixture)
from test_verify import _req
from vbb_reid_server.data import Export, Person
from vbb_reid_server.verify import Store, fold_person, pick_references, score_night


def _frozen_two_people(machine_names):
    """H1 = pA3, H2 = pB3; one item per name the machine gave."""
    return {"people": [{"key": "H1", "person_id": "pA3"}, {"key": "H2", "person_id": "pB3"}],
            "items": [{"person_id": pid, "via": "face", "face_sim": "0.5", "body_sim": ""} for pid in machine_names]}


def test_an_answer_and_a_machine_name_that_were_merged_into_one_person_score_right_and_unmerged_they_score_wrong():
    fz = _frozen_two_people(["pB3", "pA3", "pB3"])  # the machine said the merged-away id, the survivor, the merged-away id
    marks = {"answers": {"0": "H1", "1": "H2", "2": "other"}}
    merged = score_night(fz, marks, {"pB3": "pA3"})
    assert (merged["right"], merged["wrong"]) == (2, 1)
    assert merged["per_person"] == {"pA3": [2, 1]} and merged["per_via"] == {"face": [2, 1]}
    assert [(x["i"], x["answer"], x["machine"]) for x in merged["wrong_items"]] == [(2, "other", "pB3")]  # raw name kept
    for plain in (score_night(fz, marks), score_night(fz, marks, None), score_night(fz, marks, {})):
        assert (plain["right"], plain["wrong"]) == (0, 3)
        assert plain["per_person"] == {"pB3": [0, 2], "pA3": [0, 1]}
        assert [x["machine"] for x in plain["wrong_items"]] == ["pB3", "pA3", "pB3"]


def test_an_answer_naming_someone_off_the_list_stays_wrong_even_when_the_machine_name_was_merged():
    fz = _frozen_two_people(["pB3"])
    assert score_night(fz, {"answers": {"0": "H9"}}, {"pB3": "pA3"})["wrong"] == 1  # "H9" is no one on the page
    assert score_night(fz, {"answers": {"0": "cant_tell"}}, {"pB3": "pA3"})["cant_tell"] == 1


def test_fold_person_follows_a_chain_to_its_end_and_stops_where_a_cycle_closes():
    chain = {"pX": "pB3", "pB3": "pA3"}
    assert [fold_person(p, chain) for p in ("pX", "pB3", "pA3", "pQ")] == ["pA3", "pA3", "pA3", "pQ"]
    assert fold_person("pA3", {"pA3": "pB3", "pB3": "pA3"}) in {"pA3", "pB3"}  # returns: no endless loop
    assert fold_person("pA3", {"pA3": "pA3"}) == "pA3"
    assert fold_person(None, chain) is None and fold_person(7, chain) == 7  # not a text id: as it was


def _export(*people):
    """``people``: (person_id, facility_id, merged_into)."""
    return Export(root=None, sightings=[], people={p: Person(p, f, merged_into=m) for p, f, m in people},
                  facility_tz={"3": "Asia/Shanghai"}, facility_org={"3": "b"})


def _pick(ex):
    return pick_references(ex, "3", [], one_face=lambda s: True, exclude=set())


def test_pick_references_writes_this_facilitys_merged_ids_mapped_to_the_survivor_through_a_chain():
    ex = _export(("pA", "3", None), ("pB", "3", "pA"), ("pC", "3", "pB"), ("pY", "2", None), ("pZ", "2", "pY"))
    refs = _pick(ex)
    assert refs["merged"] == {"pB": "pA", "pC": "pA"}  # pZ is another facility's merge; pC folds through pB
    assert [p["person_id"] for p in refs["people"]] == ["pA"]  # the roster is still the survivors only


def test_pick_references_writes_an_empty_merged_when_nobody_was_merged():
    assert _pick(_export(("pA", "3", None), ("pB", "3", None)))["merged"] == {}


def _list_page(base):
    return _req(f"{base}/")[1].decode()


def _answer_h2_and_finish(base):
    """The machine said H1 (pA3) for the night's one picture; the reviewer answered H2 (pB3) and marked the night done."""
    assert _post(base, f"/n/{NIGHT}/marks", {"answers": {"0": "H2"}, "seen": [0], "submitted": True})[0] == 200


def test_the_list_page_scores_a_merge_made_after_the_night_was_drawn_as_right(srv):  # noqa: F811
    base, root = srv
    _answer_h2_and_finish(base)
    page = _list_page(base)
    assert "0 right" in page and "1 wrong" in page  # refs.json has no merged key: two different people
    refs = json.loads((root / "refs.json").read_text())
    (root / "refs.json").write_text(json.dumps({**refs, "merged": {"pB3": "pA3"}}))
    page = _list_page(base)
    assert "1 right" in page and "0 wrong" in page
    assert Store(root).merged() == {"pB3": "pA3"}


@pytest.mark.parametrize("damage", ["not json", "[1, 2]", '{"merged": ["pB3", "pA3"]}', '{"merged": {"pB3": 5}}',
                                    '{"merged": {"pB3": null, "pA3": ["x"]}}', '{"merged": {"pB3": "pB3"}}'])
def test_a_refs_file_whose_merged_is_unusable_leaves_the_list_page_open_with_no_folding(srv, damage):  # noqa: F811
    base, root = srv
    _answer_h2_and_finish(base)
    (root / "refs.json").write_text(damage)
    assert Store(root).merged() == {}
    code, page = _req(f"{base}/")
    assert code == 200 and "1 wrong" in page.decode()


def test_only_text_to_text_merges_are_kept_when_some_entries_of_merged_are_unusable(srv):  # noqa: F811
    base, root = srv
    (root / "refs.json").write_text(json.dumps({"merged": {"pB3": "pA3", "pC": 7, "pD": "pD", "pE": None}}))
    assert Store(root).merged() == {"pB3": "pA3"}
    (root / "refs.json").unlink()
    assert Store(root).merged() == {}  # no refs.json at all
