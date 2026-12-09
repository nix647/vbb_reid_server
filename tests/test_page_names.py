"""Names typed on the check page (owner 2026-12-09, plan decision 40): DHW's backend sends no names, so its pages showed
person ids. A reviewer names a person once, on a night's page or a batch; the name is kept on the box only
(``names.json``) and every page shows it. Made-up names only."""

from __future__ import annotations

import json

from test_ref_removal import NIGHT, _data, _post, srv  # noqa: F401  (srv is a fixture)
from test_verify import REVIEW, _req
from vbb_reid_server.verify import load_names, names_path, page_data


def _done(base):
    """The night answered (H1, the machine's person) and marked done, so the list page shows its results by person."""
    assert _post(base, f"/n/{NIGHT}/marks", {"answers": {"0": "H1"}, "seen": [0], "submitted": True})[0] == 200


def _labels(base, path):
    return [p["label"] for p in _data(_req(base + path)[1])["people"]]


def test_a_name_typed_on_a_page_shows_on_every_page_and_can_be_cleared(srv, monkeypatch):  # noqa: F811
    base, root = srv
    monkeypatch.setattr("vbb_reid_server.verify.time.time", lambda: 100)
    assert _post(base, f"/n/{NIGHT}/name", {"ref": 0, "name": "  Made \t Up ", "reviewer": "me"}) == \
        (200, {"name": "Made Up", "label": "Made Up · H1"})
    assert _labels(base, f"/n/{NIGHT}") == ["Made Up · H1", "H2"]
    batch = _data(_req(f"{base}/fix/p/pA3")[1])
    assert batch["label"] == "Made Up · H1" and batch["me"]["label"] == "Made Up · H1"
    assert _data(_req(f"{base}/fix/p/pB3")[1])["people"][0]["label"] == "Made Up · H1"
    _done(base)
    assert "Made Up · H1" in _req(f"{base}/")[1].decode()  # the results by person
    # from a batch page, by refs.json's numbering, while the pictures are the ones the page loaded with
    assert _post(base, "/fix/name", {"ref": 1, "name": "Another One", "built_at": 5}) == \
        (200, {"name": "Another One", "label": "Another One · H2"})
    assert _labels(base, f"/n/{NIGHT}") == ["Made Up · H1", "Another One · H2"]
    assert load_names(root) == {"pA3": "Made Up", "pB3": "Another One"}
    assert json.loads(names_path(root).read_text())["names"]["pA3"] == {"name": "Made Up", "at": 100, "reviewer": "me"}
    assert _post(base, f"/n/{NIGHT}/name", {"ref": 0, "name": ""}) == (200, {"name": "", "label": "H1"})  # cleared
    assert _labels(base, f"/n/{NIGHT}") == ["H1", "Another One · H2"] and load_names(root) == {"pB3": "Another One"}
    log = [json.loads(x) for x in (root / "names.log").read_text().splitlines()]
    assert [(x["person_id"], x["name"]) for x in log] == [("pA3", "Made Up"), ("pB3", "Another One"), ("pA3", "")]


def test_a_name_is_one_short_line_unique_and_names_a_person_on_the_page(srv):  # noqa: F811
    base, root = srv
    assert _post(base, f"/n/{NIGHT}/name", {"ref": 0, "name": "Made Up"})[0] == 200
    before = names_path(root).read_bytes()
    ok = {"ref": 1, "name": "Someone"}
    assert _post(base, f"/n/{NIGHT}/name", ok, {"Content-Type": "application/json"})[0] == 403  # not from the page
    assert _post(base, f"/n/{NIGHT}/name", ok, REVIEW | {"Host": "evil.example"})[0] == 403
    assert _post(base, "/n/3_2026-11-07/name", ok)[0] == 404
    for bad in ({"ref": 2, "name": "x"}, {"ref": -1, "name": "x"}, {"ref": "1", "name": "x"}, {"ref": True, "name": "x"},
                {"ref": 1}, {"ref": 1, "name": 7}, {"ref": 1, "name": "x" * 41}, {"ref": 1, "name": "a\x00b"},
                {"ref": 1, "name": "made  UP"}, [1, "x"]):  # the last but one: already the other person's name
        assert _post(base, f"/n/{NIGHT}/name", bad)[0] == 400, bad
    code, out = _post(base, f"/n/{NIGHT}/name", {"ref": 1, "name": "made  UP"})
    assert "already" in out["error"]
    for stale in ({**ok, "built_at": 4}, ok):  # refs.json rebuilt since the batch page loaded, or no date at all
        code, out = _post(base, "/fix/name", stale)
        assert code == 400 and "reload" in out["error"], stale
    assert names_path(root).read_bytes() == before  # nothing refused was saved
    assert _post(base, f"/n/{NIGHT}/name", {"ref": 0, "name": "Made Up"})[0] == 200  # the same name again: fine
    assert _post(base, f"/n/{NIGHT}/name", {"ref": 1, "name": "x" * 40})[0] == 200  # 40 characters: fine


def test_a_long_id_shows_as_its_last_four_characters_beside_the_name():
    fz = {"day": "d", "items": [], "people": [
        {"person_id": "p_000000000000000000wxyz", "key": "p_000000000000000000wxyz", "name": "", "photos": [{}]},
        {"person_id": "pA", "key": "H1", "name": "From The Alias File", "photos": [{}]}]}
    data = page_data(fz, names={"p_000000000000000000wxyz": "Made Up"})
    assert [p["label"] for p in data["people"]] == ["Made Up · …wxyz", "From The Alias File · H1"]
    assert [p["label"] for p in page_data(fz)["people"]] == ["p_000000000000000000wxyz", "From The Alias File · H1"]
    # a typed name wins over the alias file's
    assert page_data(fz, names={"pA": "Typed"})["people"][1]["label"] == "Typed · H1"


def test_a_damaged_names_file_is_never_saved_over_and_the_pages_still_open(srv):  # noqa: F811
    base, root = srv
    names_path(root).write_text("{not json")
    code, out = _post(base, f"/n/{NIGHT}/name", {"ref": 0, "name": "Made Up"})
    assert code == 400 and "names.json" in out["error"]
    assert names_path(root).read_text() == "{not json"
    assert _req(f"{base}/n/{NIGHT}")[0] == 200 and _labels(base, f"/n/{NIGHT}") == ["H1", "H2"]
    page = _req(f"{base}/")[1].decode()
    assert "names.json" in page and "not readable" in page  # said on the list page, not hidden


def test_a_name_is_shown_as_text_never_as_markup(srv):  # noqa: F811
    base, root = srv
    assert _post(base, f"/n/{NIGHT}/name", {"ref": 0, "name": "<b>x</b>"})[0] == 200
    assert _post(base, f"/n/{NIGHT}/name", {"ref": 1, "name": "<i>y</i>"})[0] == 200
    # answered H2 where the machine said H1: the list page shows the machine's person and the answer's, both named
    assert _post(base, f"/n/{NIGHT}/marks", {"answers": {"0": "H2"}, "seen": [0], "submitted": True})[0] == 200
    for path in ("/", "/fix", f"/n/{NIGHT}", "/fix/p/pA3"):
        page = _req(base + path)[1].decode()
        assert "<b>x</b>" not in page and "<i>y</i>" not in page, path
    index = _req(f"{base}/")[1].decode()
    assert "machine: &lt;b&gt;x&lt;/b&gt; · H1" in index and "answer: &lt;i&gt;y&lt;/i&gt; · H2" in index
