"""``link_eval``: the reviewer-free tests count what they claim to count. Made-up tracks only: no real person is here."""

from __future__ import annotations

import gzip
import json

from vbb_reid_server import act, link_eval
from vbb_reid_server.link_eval import (BY_LIST, ELSE, ELSE_NAME, MIXED, N_MIXED, N_NEVER, N_NO_ID, N_ONLY, N_OTHERS, SAME,
                                       SAME_NAME, UNKNOWN)
from vbb_reid_server.verify import IMAGE_PREFIX

DAY, DID, S = "2026-11-27", "73", 1_795_800_000
BOX, FAR = [100, 200, 300, 600], [1000, 200, 1200, 600]
SHIFTED = [220, 200, 420, 600]          # overlaps BOX by 0.25
REFUSAL_6 = "a listed track is not on screen when the activity says it was seen"
DIFFERS = "control: recordings of an activity where the listed-only pick is not the builder's boxes (must be 0)"
LEFT_OUT = "control: frame lines where today's box is on a track refusal 6 leaves out"


def _file(spec, names=(), start=0, end=700, run="run1", fps=5):
    """``fps`` frame lines a second from ``start`` to ``end``; spec = (track id, from, to, box[, guessed from])."""
    lines = [{"kind": "header", "v": 1, "frame_w": 1920, "frame_h": 1080, "tracker_run": run, "start_ts_wall": S + start}]
    for k in range(start * fps, end * fps + 1):
        t = k / fps
        lines.append({"kind": "frame", "ts": S + t, "t": t - start,
                      "people": [{"track_id": x[0], "box": x[3], "conf": 0.9, "missed": 1 if len(x) > 4 and t >= x[4] else 0}
                                 for x in spec if x[1] <= t < x[2]]})
    lines += [{"kind": "identity", "ts": S + 1, "track_id": tid, "identity_state": "known", "person_id": pid} for tid, pid in names]
    lines.append({"kind": "end", "frames": (end - start) * 5 + 1, "dropped": 0})
    return gzip.compress("\n".join(json.dumps(x) for x in lines).encode())


def _act(i, actor, start, last, *tracks, did=DID):
    return {"activity_id": str(i), "did": did, "camera": "wide", "kind": "holding", "actor_key": f"p:{actor}",
            "person_id": actor, "start": S + start, "last": S + last, "tracks": [[t, S + s] for t, s in tracks]}


class Client:
    def __init__(self, acts, media):
        self.acts, self.media = acts, media

    def pull_activities(self, facility, day):
        return [dict(a) for a in self.acts]

    def pull_media(self, facility, day):
        return [dict(m) for m in self.media]


def _media(did, session, start, end):
    url = f"{IMAGE_PREFIX}evidence/{did}/{DAY}/{session}"
    return url + ".tracks.jsonl.gz", [
        {"did": did, "kind": "footage", "camera": "wide", "url": url + ".mp4", "session_id": session,
         "start_ts_wall": S + start, "end_ts_wall": S + end},
        {"did": did, "kind": "tracks", "camera": "wide", "url": url + ".tracks.jsonl.gz", "session_id": session}]


def world(extra=None):
    """``extra``: {recording: more tracks}. Board 73, one long recording:
    X (PA) lists 12 and 13. 30 and 31 follow 12 in the same place, then 32, which the board named PQ. 14 is across the room
      and the board named it PA. X2, another activity of PA, lists 31.
    Y (PB) lists 20; Z (PC) lists 21, born where 20 ended: another person's track.
    W (PD) lists both halves of one hand-over, 50 and 51.
    V (PE) lists 60 and 61: the person went across the room (61, only guessed from 618 on) while someone else took their
      place (62, unlisted). The board named 61 PE and, at another moment, PZ.
    U (PG) lists 70 and 71, measured at once in different places: the list itself disagrees. The board named 71 PH.
    Board 74, two recordings of one tracker run: T (PT) saw 80 and 81 in the first. 80 carries on into the second; the
      second also holds an 81, born 10 s in: that number was given out again.
    Board 75, two recordings of two tracker runs: R (PR) saw 90 in the first, and a 90 is on screen as the second begins."""
    spec = [(12, 95, 110, BOX), (30, 110.4, 120, BOX), (31, 120.4, 130, BOX), (32, 130.4, 140, BOX), (14, 141, 150, FAR),
            (13, 155, 165, BOX),
            (20, 295, 310, FAR), (21, 310.4, 320, FAR),
            (50, 495, 510, BOX), (51, 510.4, 520, BOX),
            (60, 595, 610, BOX), (61, 610.4, 620, FAR, 618), (62, 610.4, 620, BOX),
            (70, 660, 680, BOX), (71, 665, 680, FAR)]
    names = [(12, "PA"), (13, "PA"), (14, "PA"), (32, "PQ"), (20, "PB"), (50, "PD"), (60, "PE"), (61, "PE"), (61, "PZ"),
             (70, "PG"), (71, "PH")]
    acts = [_act(1, "PA", 100, 160, (12, 101), (13, 156)), _act(10, "PA", 120, 128, (31, 121)),
            _act(2, "PB", 300, 315, (20, 301)), _act(3, "PC", 310, 320, (21, 311)),
            _act(4, "PD", 500, 515, (50, 501), (51, 511)), _act(5, "PE", 600, 620, (60, 601), (61, 611)),
            _act(7, "PG", 662, 678, (70, 663), (71, 666)),
            _act(6, "PF", 650, 660), {"did": DID, "start": "soon"},     # lists no track / has no usable times
            _act(8, "PT", 90, 130, (80, 95), (81, 96), did="74"), _act(9, "PR", 90, 110, (90, 95), did="75")]
    files, media = {}, []
    for did, session, start, end, sp, nm, run in (
            (DID, "s1", 0, 1800, spec, names, "run1"),
            ("74", "a1", 0, 100, [(80, 85, 100.2, BOX), (81, 90, 99, FAR)], [(80, "PT")], "runA"),
            ("74", "a2", 100, 200, [(80, 100, 120, BOX), (81, 110, 118, FAR)], [], "runA"),
            ("75", "b1", 0, 100, [(90, 85, 100.2, BOX)], [], "runC"),
            ("75", "b2", 100, 200, [(90, 100, 105, BOX)], [], "runD")):
        url, m = _media(did, session, start, end)
        media += m
        files[url] = _file(sp + list((extra or {}).get(session, [])), nm, start, min(end, 700), run)
    return Client(acts, media), files


def run(change=None, extra=None, module=act):
    client, files = world(extra)
    if change:
        change(client)
    g = link_eval.Group()
    link_eval.evaluate(module, client, lambda u: files[u], 5, [DAY], g)
    return g


G = run()


def test_counts_of_the_population():
    n = G.n
    assert n["activities"] == 11 and n["activities measured"] == 9
    assert n["activities that list no track"] == 1 and n["activities with no usable times"] == 1
    assert n["track-box files read"] == 5
    # per recording: 12 13 31 20 21 50 51 60 61 70 71 | 80 81 | 80 (its 81 is another track) | 90 | 90
    assert n["tracks listed by an activity"] == 16 and n["tracks listed by two people's activities"] == 0


def test_the_control_the_listed_only_pick_is_exactly_what_the_builder_draws():
    n = G.n
    # frame lines with a listed track inside start - 5 .. last + 5:
    # X 75 + 50, X2 48, Y 75, Z 48, W 75 + 48, V 75 + 48, U 100, T 76 + 99, R 76 + 24
    assert n["control: boxes the builder draws"] == 917
    assert DIFFERS in n and n[DIFFERS] == 0
    # T's second recording holds an 81 born 10 s in: today's page draws its 40 frame lines (110.0 .. 117.8) as T's person
    assert n["control: listed tracks left out by refusal 6"] == 1 and n[LEFT_OUT] == 40


def test_the_control_fires_when_the_builder_and_the_pick_differ():
    class Tampered:
        """The builder, losing the last box of every recording it draws."""

        def __getattr__(self, k):
            return getattr(act, k)

        @staticmethod
        def _boxes(*a, **kw):
            return act._boxes(*a, **kw)[:-1]

    n = run(module=Tampered()).n
    # every recording of every measured activity: X, X2, Y, Z, W, V, U, and two each for T and R
    assert n[DIFFERS] == 11 and n["control: boxes the builder draws"] == 917 - 11


def test_the_control_thins_the_pick_as_the_builder_does():
    # 10 frame lines a second: the builder keeps at most 5 boxes a second of video time, and so must the pick
    url, media = _media(DID, "s1", 0, 200)
    client = Client([_act(1, "PA", 100, 108, (12, 101))], media)
    files = {url: _file([(12, 95, 110, BOX)], [], 0, 200, fps=10)}
    g = link_eval.Group()
    link_eval.evaluate(act, client, lambda u: files[u], 5, [DAY], g)
    assert g.n["control: boxes the builder draws"] == 75 and g.n[DIFFERS] == 0        # 150 frame lines, 95.0 .. 109.9


def test_the_control_counts_what_refusal_6_takes_away():
    def late(client):
        client.acts[0]["tracks"][1][1] += 40      # X now says it saw track 13 long after 13 left the screen
    n = run(late).n
    assert n["control: listed tracks left out by refusal 6"] == 2 and n[LEFT_OUT] == 40 + 50      # 13: 155.0 .. 164.8
    assert n[DIFFERS] == 0 and n["control: boxes the builder draws"] == 917
    assert n["tracks listed by an activity"] == 15


def test_a_listed_track_carried_over_from_another_recording_is_counted_by_tracker_run():
    n = G.n
    assert n["listed tracks on screen: seen in this recording"] == 14
    assert n["listed tracks on screen: carried over from another recording of the same tracker run"] == 1      # T's 80
    assert n["listed tracks on screen: carried over from a recording of ANOTHER tracker run"] == 1            # R's 90
    assert not any("no recording of the activity" in k or "not known" in k for k in n)


def test_seconds_by_source_and_drawn_tracks():
    c = G.by_setting["base"]
    # one sample per 0.2 s of the span; a sample belongs to the NEAREST box within 0.5 s.
    # X: 12 gives 100.0 .. 110.0 (51), 30 and 31 give 110.2 .. 130.2 (101), 14 gives 140.6 .. 150.2 (49), 13 gives
    # 154.6 .. 160.0 (28). X2: 30's last box (119.8) is nearer to 120.0 than 31's first (120.4), so B 1 and listed 40.
    assert (c["s:A"], c["s:B"], c["s:C"]) == (49, 102, 0)
    assert c["s:listed"] == 79 + 40 + 52 + 51 + 76 + 101 + 81 + (51 + 102) + (51 + 27) and c["s:none"] == 72 + 24 + 49 + 24
    assert (c["drawn:A"], c["drawn:B"], c["drawn:C"]) == (1, 3, 0)          # 14 | 30 and 31 for X, 30 for X2
    one = G.by_setting["1 join deep"]
    assert (one["s:B"], one["drawn:B"]) == (51 + 1, 2)                       # 31 is two joins from 12
    today = G.by_setting["today: listed tracks only"]
    assert (today["s:A"], today["s:B"], today["drawn:A"], today["drawn:B"]) == (0, 0, 0, 0)
    assert today["s:listed"] == 80 + 41 + 52 + 51 + 76 + 101 + 81 + 153 + 78 and today["s:none"] == 221 + 24 + 49 + 24
    assert sum(v for k, v in c.items() if k.startswith("s:")) == sum(v for k, v in today.items() if k.startswith("s:")) == 1031


def test_the_two_switched_off_tests_count_provable_mistakes():
    c = G.by_setting["base"]
    # refusal 2 off: Y takes 21 (Z's). Z does not take 20 (Y's): the board named 20 PB, so refusal 3 still stops it
    assert c["another person's: tracks"] == 1 and c["another person's: frame lines drawn"] == 48
    # refusal 3 off: X takes 32 (named PQ) three joins away, 48 frame lines; X2 takes it one join away, 130.4 .. 133.0
    assert c["named as someone else: tracks"] == 2 and c["named as someone else: frame lines drawn"] == 48 + 14
    one = G.by_setting["1 join deep"]
    assert one["named as someone else: tracks"] == 1 and one["named as someone else: frame lines drawn"] == 14


def test_rules_b_and_c_on_their_own_are_judged_by_both_labels():
    c = G.by_setting["base"]
    got = {dim: {k: (c[f"solo:{dim}:{k}:tracks"], c[f"solo:{dim}:{k}:lines"]) for k in classes}
           for dim, classes in (("list", BY_LIST), ("name", link_eval.NAMINGS))}
    # X joins 30, 31 (X2 lists it) and 32; X2 joins 30, 12 (X lists it; outside X2's window) and 32; Y joins 21; Z joins 20
    assert got["list"] == {BY_LIST[0]: (2, 48), BY_LIST[1]: (2, 48 + 25), BY_LIST[2]: (4, 48 + 48 + 25 + 14)}
    assert got["name"] == {N_ONLY: (1, 0), N_MIXED: (0, 0), N_OTHERS: (3, 48 + 14 + 25), N_NEVER: (4, 48 + 48 + 25 + 48),
                           N_NO_ID: (0, 0)}
    assert not any(k.startswith("solo:") for k in G.by_setting["today: listed tracks only"])


def test_hide_one_with_the_name_kept_measures_rule_a():
    h = G.hide[("base", "kept")]
    # U with 71 hidden: the box stays on 70, a LISTED track, so that is the list's own disagreement and counts nowhere
    assert dict(h) == {"hidden tracks": 10, "found again by rule A": 4, "found again by rule B": 1, "not found": 5,
                       "open frame lines": 417, "frame lines: box on the hidden track or in its place": 323,
                       "frame lines: rule B box somewhere else": 38, "hidden tracks: rule B box somewhere else": 1}
    assert h["hidden tracks"] == 10                       # X, W, V, U and T's first recording list two tracks each
    # A finds 12, 13, 50 and 60 by their names; B finds 51 (never named); 61 (named twice), 70 (rule A: two places at
    # once with 71), 71 (named as someone else), 80 (two places at once with 81) and 81 are not found
    assert (h["found again by rule A"], h["found again by rule B"], h["found again by rule C"], h["not found"]) == (4, 1, 0, 5)
    # open: 12 75, 13 50, 50 75, 51 48, 60 75, 61 38 (measured only to 617.8), 70 25 (before 71), 71 0, 80 25 + 6, 81 0
    assert h["open frame lines"] == 417 and h["frame lines: box on the hidden track or in its place"] == 75 + 50 + 75 + 48 + 75
    # V with 61 hidden: 62 is joined (nothing says it is someone else) and drawn while 61 is MEASURED across the room
    assert h["frame lines: rule B box somewhere else"] == 38 and h["hidden tracks: rule B box somewhere else"] == 1
    assert h["frame lines: rule A box somewhere else"] == 0 and h["hidden tracks: rule A box somewhere else"] == 0


def test_hide_one_with_the_name_hidden_too_measures_rules_b_and_c():
    h = G.hide[("base", "hidden")]
    assert dict(h) == {"hidden tracks": 10, "found again by rule B": 2, "not found": 8, "open frame lines": 417,
                       "frame lines: box on the hidden track or in its place": 123,
                       "frame lines: rule B box somewhere else": 38, "hidden tracks: rule B box somewhere else": 1}
    # with no name to go by, only the two halves of W's hand-over are found; 12, 13 and 60 are out of rule B's reach
    assert (h["found again by rule A"], h["found again by rule B"], h["found again by rule C"], h["not found"]) == (0, 2, 0, 8)
    assert h["open frame lines"] == 417 and h["frame lines: box on the hidden track or in its place"] == 75 + 48
    assert h["frame lines: rule B box somewhere else"] == 38 and h["hidden tracks: rule B box somewhere else"] == 1
    strict = G.hide[("strict: gap 1 s, overlap 0.7, 1 deep", "hidden")]
    assert (strict["found again by rule B"], strict["not found"], strict["hidden tracks: rule B box somewhere else"]) == (2, 8, 1)
    assert set(G.hide) == {(s, v) for s in link_eval.HIDE_ONE for v in ("kept", "hidden")}


def test_hide_one_counts_only_frame_lines_inside_the_activitys_window():
    def later(client):
        client.acts[5]["start"] += 3          # V starts at 603: its window opens at 598, after 60's first 15 frame lines
    h = run(later).hide[("base", "kept")]
    assert h["open frame lines"] == 417 - 15 and h["frame lines: box on the hidden track or in its place"] == 323 - 15


def test_a_rule_a_box_somewhere_else_is_counted_under_rule_a():
    # the board names 62 (the one who took V's place) PE as well: with 61 hidden, rule A takes 62
    client, files = world()
    url = next(u for u in files if "/s1" in u)
    raw = gzip.decompress(files[url]).decode().splitlines()
    raw.insert(-1, json.dumps({"kind": "identity", "ts": S + 2, "track_id": 62, "identity_state": "known", "person_id": "PE"}))
    files[url] = gzip.compress("\n".join(raw).encode())
    g = link_eval.Group()
    link_eval.evaluate(act, client, lambda u: files[u], 5, [DAY], g)
    h = g.hide[("base", "kept")]
    assert h["frame lines: rule A box somewhere else"] == 38 and h["hidden tracks: rule A box somewhere else"] == 1
    assert h["frame lines: rule B box somewhere else"] == 0


def test_each_hand_over_is_counted_once_and_labelled_by_both_labels():
    p = G.pairs
    assert p[(SAME, ">=0.7", "<=1s", False)] == 1          # W: 50 -> 51
    assert p[(SAME, "<0.1", "<=1s", True)] == 1            # V: 60 -> 61 across the room, with 62 in 60's place
    assert p[(ELSE, ">=0.7", "<=1s", False)] == 1          # 20 (Y's) -> 21 (Z's)
    assert p[(SAME_NAME, "<0.1", "3-10s", False)] == 1     # 14 (named PA) ends 5.2 s before 13 begins, across the room
    assert p[(ELSE_NAME, ">=0.7", "<=1s", False)] == 1     # 31 -> 32 (named PQ)
    assert p[(UNKNOWN, ">=0.7", "<=1s", False)] == 3       # 12 -> 30, 30 -> 31, 60 -> 62
    assert sum(p.values()) == 8 and sum(v for (label, *_), v in p.items() if label == MIXED) == 0


def test_the_same_persons_other_track_is_not_someone_near():
    def third(client):
        client.acts[4]["tracks"].append([52, S + 509])       # W lists 52 too: PD again, a step from the hand-over
    p = run(third, extra={"s1": [(52, 508, 512, SHIFTED)]}).pairs
    assert p[(SAME, ">=0.7", "<=1s", False)] == 1 and p[(SAME, ">=0.7", "<=1s", True)] == 0


def test_a_hand_over_needs_the_old_track_born_first_and_ended_inside_the_file():
    # 63 is born with 61 and gone 0.4 s later: it did not come before 61. It does follow 60 (in another place).
    p = run(extra={"s1": [(63, 610.4, 610.8, FAR)]}).pairs
    assert sum(p.values()) == 8 + 1 and p[(UNKNOWN, "<0.1", "<=1s", True)] == 1
    # 82 is born in 80's place as board 74's first recording ends, with 80 still on screen: 80 did not end there, so that
    # is no hand-over. 81 did end, 1.0 s before 82 was born across the room: that one is.
    p = run(extra={"a1": [(82, 99.8, 100.2, BOX)]}).pairs
    assert sum(p.values()) == 8 + 1 and p[(UNKNOWN, "<0.1", "<=1s", False)] == 1 and p[(UNKNOWN, ">=0.7", "<=1s", False)] == 3


def test_a_track_two_activities_of_one_person_list_is_named_once():
    def twice(client):
        client.acts.append(_act(11, "PA", 100, 160, (12, 101), (13, 156)))
    assert run(twice).naming == G.naming


def test_pair_label_and_naming():
    per_file = {1: {"p:PA"}, 2: {"p:PA", "p:PB"}, 3: {"p:PC"}, 4: {"u"}}
    names = {5: {"PA"}, 6: {"PA", "PZ"}, 7: {"PZ"}, 8: set()}
    pid_of = {"p:PA": "PA", "p:PB": "PB", "p:PC": "PC", "u": None}
    label = lambda a, b: link_eval.pair_label(per_file, names, pid_of, a, b)   # noqa: E731
    assert label(1, 2) == SAME and label(1, 3) == ELSE == label(3, 2)
    assert label(1, 5) == SAME_NAME == label(5, 1) and label(2, 5) == SAME_NAME
    assert label(1, 6) == MIXED and label(1, 7) == ELSE_NAME and label(3, 5) == ELSE_NAME
    assert label(1, 8) == UNKNOWN == label(1, 9) and label(4, 5) == UNKNOWN       # nothing known / the lister has no id
    naming = link_eval.naming
    assert [naming(n, "PA") for n in ({"PA"}, {"PA", "PZ"}, {"PZ"}, set(), None)] == [N_ONLY, N_MIXED, N_OTHERS, N_NEVER, N_NEVER]
    assert naming({"PA"}, None) == N_NO_ID
    without = link_eval._Without({1: {"PA"}, 2: {"PB"}}, 1)
    assert without.get(1) is None and without.get(2) == {"PB"} and without.get(3, "x") == "x"


def test_how_the_board_named_the_listed_tracks():
    # that person only: 12 13 20 50 60 70, and 80 in both of T's recordings; and others: 61; only others: 71;
    # never: 31 21 51 81, and 90 in both of R's recordings
    assert G.naming == {N_ONLY: 8, N_MIXED: 1, N_OTHERS: 1, N_NEVER: 6}


def test_why_tracks_were_refused():
    assert G.refused == {"rule B: the board named it as someone else": 2, "rule B: another person's activity lists it": 2,
                         "rule B: in two places at once": 1, REFUSAL_6: 1}


def test_the_report_prints_counts_and_no_ids():
    lines = []
    link_eval.report("GROUP x: 2026-11-27", G, out=lines.append)
    text = "\n".join(lines)
    for want in ("found again by rule B", "refusal 2 off", "tracks drawn by A", "(must be 0)", "this measures B and C",
                 "rule B: the board named it as someone else", "rule B: another person's activity lists it",
                 "E. Rules B and C on their own", "F. How the board named the listed tracks", BY_LIST[1], N_OTHERS, SAME_NAME):
        assert want in text, want
    assert not any(x in text for x in ("PA", "PQ", "PT", "evidence/", "https://", "runA"))
    row = next(ln for ln in lines if ln.strip().startswith("base") and "%" in ln)
    assert row.split()[1:7] == ["206", "69.0%", "10", "20", "0", "83.6%"]      # 1031 samples: 711 listed, 49 A, 102 B
    solo = next(ln for ln in lines[lines.index("  by the board's names:"):] if ln.strip().startswith("base"))
    assert "1 / 0" in solo and "3 / 87" in solo and "4 / 169" in solo
