"""Two reviewers on one night must not erase each other's answers (owner 2026-12-16, plan decision 41, #150): a save carries
only the answers its page changed and the server merges them into the saved ones per picture, under a lock. Also the
date each reference picture was taken (``days``). Made-up ids only."""

from __future__ import annotations

import json
import threading
import time
from http.server import ThreadingHTTPServer

import pytest
from test_ref_removal import NIGHT, _data, _photo, _post, srv  # noqa: F401  (srv is a fixture)
from test_verify import URL, _req
from vbb_reid_server import verify
from vbb_reid_server.verify import Store, fix_page_data, make_handler, page_data

N_ITEMS = 5
MARKS = f"/n/{NIGHT}/marks"


@pytest.fixture
def night5(tmp_path):
    """The night of ``_root`` with five pictures (p0..p4, the machine says H1 for each), and a server over it."""
    root = tmp_path / "verify5"
    (root / NIGHT).mkdir(parents=True)
    people = [{"person_id": "pA3", "key": "H1", "name": "", "photos": [_photo("r1")]},
              {"person_id": "pB3", "key": "H2", "name": "", "photos": [_photo("r3")]}]
    items = [{"sighting_id": f"p{i}", "url": URL.format(f"p{i}"), "person_id": "pA3", "via": "face", "face_sim": "0.5",
              "body_sim": ""} for i in range(N_ITEMS)]
    (root / NIGHT / "frozen.json").write_text(json.dumps({"facility_id": "3", "day": "2026-11-06", "run_id": "a" * 32,
                                                          "pool": N_ITEMS, "items": items, "people": people}))
    (root / "refs.json").write_text(json.dumps({"facility_id": "3", "built_at": 5, "people": people}))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(root, fetch=lambda url: b"JPEG")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", root
    httpd.shutdown()


def _saved(root):
    return json.loads((root / NIGHT / "marks.json").read_text())


def test_an_empty_save_from_a_second_page_keeps_the_saved_answers_and_a_changed_answer_replaces_only_its_picture(srv):  # noqa: F811
    base, root = srv
    code, out = _post(base, MARKS, {"answers": {"0": "H1"}, "seen": [0], "reviewer": "a"})
    assert code == 200 and _saved(root)["answers"] == {"0": "H1"}
    code, out = _post(base, MARKS, {"answers": {}, "reviewer": "b"})
    assert code == 200 and _saved(root)["answers"] == {"0": "H1"} and _saved(root)["seen"] == [0]
    assert out["answers"] == {"0": "H1"} and out["reviewer"] == "b"  # the last saver's name
    code, out = _post(base, MARKS, {"answers": {"0": "H2"}})
    assert code == 200 and _saved(root)["answers"] == {"0": "H2"} and out["answers"] == _saved(root)["answers"]


def test_two_pages_answering_different_pictures_both_land_and_the_second_response_shows_the_first_pages_answer(night5):
    base, root = night5
    assert _post(base, MARKS, {"answers": {"0": "H1"}, "seen": [0]})[0] == 200  # page A
    code, out = _post(base, MARKS, {"answers": {"1": "H2"}, "seen": [1]})  # page B, which never saw item 0
    assert code == 200 and out["answers"] == {"0": "H1", "1": "H2"} and out["seen"] == [0, 1]
    assert _saved(root)["answers"] == {"0": "H1", "1": "H2"}
    assert json.loads(_req(base + MARKS)[1])["answers"] == {"0": "H1", "1": "H2"}


def test_a_night_marked_done_stays_done_when_a_later_save_says_not_submitted(srv):  # noqa: F811
    base, root = srv
    assert _post(base, MARKS, {"answers": {"0": "H1"}, "submitted": True})[0] == 200
    code, out = _post(base, MARKS, {"answers": {}, "submitted": False})
    assert code == 200 and out["submitted"] is True and _saved(root)["submitted"] is True
    assert _post(base, MARKS, {"answers": {}})[1]["submitted"] is True  # and with the key left out
    assert _post(base, MARKS, {"answers": {}})[1]["answers"] == {"0": "H1"}


def test_failed_pictures_are_the_saved_and_the_new_ones_minus_every_seen_picture(night5):
    base, root = night5
    assert _post(base, MARKS, {"answers": {}, "failed": [1, 2]})[0] == 200
    assert _saved(root)["failed"] == [1, 2]
    code, out = _post(base, MARKS, {"answers": {}, "failed": [3], "seen": [2]})
    assert code == 200 and out["seen"] == [2] and out["failed"] == [1, 3]  # 2 loaded on another page: no longer failed
    assert _post(base, MARKS, {"answers": {}, "failed": [2, 9, "x"]})[1]["failed"] == [1, 3]  # seen, off the night, junk


def test_five_saves_at_once_all_land_because_the_read_merge_write_is_one_step(night5, monkeypatch):
    base, root = night5
    real = verify._atomic_json

    def slow(path, obj):  # a slow disk widens the window between a save's read and its write
        time.sleep(0.05)
        real(path, obj)

    monkeypatch.setattr("vbb_reid_server.verify._atomic_json", slow)
    start, results = threading.Barrier(N_ITEMS), {}

    def save_one(i):
        start.wait()
        results[i] = _post(base, MARKS, {"answers": {str(i): "H2"}, "seen": [i]})[0]

    threads = [threading.Thread(target=save_one, args=(i,)) for i in range(N_ITEMS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert results == {i: 200 for i in range(N_ITEMS)}
    assert _saved(root)["answers"] == {str(i): "H2" for i in range(N_ITEMS)} and _saved(root)["seen"] == list(range(N_ITEMS))


def test_a_marks_file_that_is_not_json_or_has_answers_that_are_not_an_object_is_refused_and_never_written_over(night5):
    base, root = night5
    f, log = root / NIGHT / "marks.json", root / NIGHT / "marks.log"
    for text, why in (("{not json", None), ('{"answers": [1], "seen": [0]}', "marks.json"), ('{"answers": null}', "marks.json"),
                      ("[1, 2]", "marks.json")):
        f.write_text(text)
        code, out = _post(base, MARKS, {"answers": {"0": "H1"}, "seen": [0]})
        assert code == 400 and "error" in out, text
        assert why is None or why in out["error"], text
        assert f.read_text() == text and not log.exists() and not (root / NIGHT / "marks.json.tmp").exists(), text


def test_junk_in_the_saved_seen_and_failed_is_dropped_instead_of_failing_the_save(night5):
    base, root = night5
    (root / NIGHT / "marks.json").write_text(json.dumps({"answers": {"0": "H1"}, "seen": ["x", [1], 0, 99, -1],
                                                         "failed": [None, "y", 4], "submitted": False}))
    code, out = _post(base, MARKS, {"answers": {"1": "H2"}, "seen": [3]})
    assert code == 200
    assert out["seen"] == [0, 3] and out["failed"] == [4] and out["answers"] == {"0": "H1", "1": "H2"}
    assert _saved(root) == out


def test_a_saved_seen_or_failed_that_is_not_a_list_is_dropped_instead_of_failing_the_save(night5):
    base, root = night5
    (root / NIGHT / "marks.json").write_text(json.dumps({"answers": {"0": "H1"}, "seen": 5, "failed": {"1": 1}}))
    code, out = _post(base, MARKS, {"answers": {"1": "H2"}, "seen": [2], "failed": 3})
    assert code == 200 and out["seen"] == [2] and out["failed"] == [] and out["answers"] == {"0": "H1", "1": "H2"}


def test_a_body_that_is_not_an_object_is_refused_and_nothing_is_written(night5):
    base, root = night5
    for bad in ([1, 2], "text", 7, None):
        assert _post(base, MARKS, bad)[0] == 400, bad
    assert not (root / NIGHT / "marks.json").exists()


def test_a_bad_answer_in_the_body_is_still_refused_and_the_saved_answers_stay(night5):
    base, root = night5
    assert _post(base, MARKS, {"answers": {"0": "H1"}})[0] == 200
    for bad in ({"answers": {"0": "H9"}}, {"answers": {"5": "H1"}}, {"answers": {"x": "H1"}}, {"answers": [1]}, {}):
        assert _post(base, MARKS, bad)[0] == 400, bad
    assert _saved(root)["answers"] == {"0": "H1"}


def test_the_marks_log_line_says_how_many_answers_the_save_carried_and_how_many_are_saved_in_all(night5):
    base, root = night5
    assert _post(base, MARKS, {"answers": {"0": "H1", "1": "H2"}, "seen": [0, 1], "reviewer": "me"})[0] == 200
    assert _post(base, MARKS, {"answers": {"2": "H1"}, "reviewer": "me"})[0] == 200
    assert _post(base, MARKS, {"answers": {}})[0] == 200
    lines = [json.loads(x) for x in (root / NIGHT / "marks.log").read_text().splitlines()]
    assert [(x["changed"], x["answered"]) for x in lines] == [(2, 2), (1, 3), (0, 3)]
    assert lines[1]["seen"] == 2 and lines[1]["submitted"] is False and lines[1]["reviewer"] == "me"


# ---------------------------------------------------------------------------------------- reference picture dates --
def test_page_data_lists_each_reference_pictures_day_in_picture_order_and_an_empty_text_for_a_picture_without_one():
    photos = [{"sighting_id": "a", "day": "2026-11-01"}, {"sighting_id": "b"}, {"sighting_id": "c", "day": None},
              {"sighting_id": "d", "day": "2026-10-30"}]
    fz = {"day": "2026-11-06", "items": [], "people": [{"key": "H1", "person_id": "pA3", "photos": photos},
                                                       {"key": "H2", "person_id": "pB3", "photos": []}]}
    people = page_data(fz)["people"]
    assert [p["key"] for p in people] == ["H1"]  # H2 has no pictures: not offered
    assert people[0]["days"] == ["2026-11-01", "", "", "2026-10-30"] and people[0]["photos"] == 4


def test_the_night_page_and_the_batch_page_carry_each_reference_pictures_day(srv):  # noqa: F811
    base, root = srv
    night = _data(_req(f"{base}/n/{NIGHT}")[1])["people"]
    assert [p["days"] for p in night] == [["2026-11-01"] * 3, ["2026-11-01"]]
    batch = _data(_req(f"{base}/fix/p/pA3")[1])
    assert batch["me"]["days"] == ["2026-11-01"] * 3 and [p["days"] for p in batch["people"]] == [["2026-11-01"]]
    assert fix_page_data(Store(root), "pA3")["me"]["days"] == ["2026-11-01"] * 3


def test_the_pages_script_draws_the_day_under_a_reference_picture_and_names_it_in_the_enlarged_view(srv):  # noqa: F811
    base, root = srv
    page = _req(f"{base}/n/{NIGHT}")[1].decode()
    assert 'fig.className = "rp"' in page and "(p.days || [])[j]" in page and '" · taken " + p.days[j]' in page
    assert ".rp small{" in page and _req(f"{base}/fix/p/pA3")[1].decode().count('fig.className = "rp"') == 1
