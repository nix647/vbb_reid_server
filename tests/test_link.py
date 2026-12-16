"""Re-joining broken tracks (``link``): each rule, and each refusal that keeps the box off the wrong person. Made-up
tracks only: no real person, picture or footage is here."""

from __future__ import annotations

from dataclasses import replace

import pytest
from vbb_reid_server import act, link
from vbb_reid_server.link import LISTED, RULE_A, RULE_B, RULE_C, Linked, Member, Params, Tracks

T0 = 1_795_800_000
BOX, FAR = (100, 200, 300, 600), (1000, 200, 1200, 600)
SHIFTED = (220, 200, 420, 600)          # overlaps BOX by 0.25: the same person a step away, or someone beside them
EDGE_R, EDGE_L = (1750, 200, 1915, 600), (5, 200, 200, 600)
BY_R, BY_L = (1730, 200, 1895, 600), (25, 200, 220, 600)   # the same places, a step inside the picture
P = Params()


def tracks(*spec, start=0, end=40, w=1920):
    """A track-box file with 5 frame lines a second from ``start`` to ``end``. Each spec is
    ``(track id, from, to, box)`` or ``(track id, from, to, box, predicted_from)``: on screen for from <= t < to, and
    from ``predicted_from`` on its box is the tracker's guess (``missed`` > 0)."""
    frames = []
    for k in range(int(round(start * 5)), int(round(end * 5)) + 1):
        t = k / 5
        people = []
        for s in spec:
            tid, a, b, box = s[:4]
            if a <= t < b:
                people.append({"track_id": tid, "box": list(box), "conf": 0.9,
                               "missed": 1 if len(s) > 4 and t >= s[4] else 0})
        frames.append({"ts": T0 + t, "t": t, "people": people})
    return Tracks(frames, w, 1080)


def seen(*pairs):
    return {tid: T0 + t for tid, t in pairs}


def ids(linked, src=None):
    return sorted(t for t, m in linked.members.items() if src is None or m.src == src)


# ----------------------------------------------------------------------------------- the rules --
def test_a_listed_track_alone_is_the_only_member():
    got = link.link(tracks((12, 0, 10, BOX), (30, 20, 30, FAR)), seen((12, 1)))
    assert ids(got) == [12] and got.members[12] == Member(LISTED, 0)


def test_rule_b_joins_the_track_born_in_the_same_place_a_moment_later():
    got = link.link(tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX)), seen((12, 1)))
    assert ids(got) == [12, 30]
    m = got.members[30]
    assert (m.src, m.depth, m.via, m.way) == (RULE_B, 1, 12, link.AFTER) and m.gap == pytest.approx(0.6) and m.iou == 1.0


def test_rule_b_joins_backwards_the_track_that_ended_where_the_listed_one_begins():
    got = link.link(tracks((30, 2, 10, BOX), (12, 10.4, 20, BOX)), seen((12, 11)))
    assert ids(got) == [12, 30] and got.members[30].way == link.BEFORE and got.members[30].via == 12


def test_the_old_tracks_last_measured_box_counts_not_its_last_guess():
    # 12 is detected until 8, then the tracker guesses for 1.4 s; 30 is born where 12 was last MEASURED
    tr = tracks((12, 0, 8, BOX), (12, 8, 9.4, FAR, 8), (30, 8.6, 20, BOX))
    got = link.link(tr, seen((12, 1)))
    assert ids(got, RULE_B) == [30] and got.members[30].gap == pytest.approx(0.8)


def test_joins_chain_up_to_max_depth():
    tr = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (31, 20.4, 30, BOX), (32, 30.4, 38, BOX))
    assert ids(link.link(tr, seen((12, 1)))) == [12, 30, 31, 32]
    got = link.link(tr, seen((12, 1)), params=replace(P, max_depth=2))
    assert ids(got) == [12, 30, 31] and got.members[31].depth == 2


def test_a_track_born_too_late_or_too_far_is_not_joined():
    late = tracks((12, 0, 10, BOX), (30, 14, 20, BOX))             # 4.2 s after the last measured frame: over gap_s
    aside = tracks((12, 0, 10, BOX), (30, 10.4, 20, SHIFTED))      # overlap 0.25: under min_iou
    assert ids(link.link(late, seen((12, 1)))) == [12]
    assert ids(link.link(aside, seen((12, 1)))) == [12]
    assert ids(link.link(aside, seen((12, 1)), params=replace(P, min_iou=0.2))) == [12, 30]


def test_rule_c_joins_after_a_long_absence_only_while_nobody_came_near():
    alone = tracks((12, 0, 10, BOX), (30, 30, 38, BOX))
    assert ids(link.link(alone, seen((12, 1)))) == [12]                      # rule C is off by default
    c = replace(P, fill_s=30)
    got = link.link(alone, seen((12, 1)), params=c)
    assert ids(got, RULE_C) == [30] and got.members[30].gap == pytest.approx(20.2)
    passerby = tracks((12, 0, 10, BOX), (30, 30, 38, BOX), (77, 18, 19, SHIFTED))   # someone crosses the place meanwhile
    assert ids(link.link(passerby, seen((12, 1)), params=c)) == [12]
    # the "nobody came near" check of rule C cannot be switched off, unlike refusal 4 of rule B
    assert ids(link.link(passerby, seen((12, 1)), params=replace(c, refuse_near=False))) == [12]
    elsewhere = tracks((12, 0, 10, BOX), (30, 30, 38, BOX), (77, 18, 19, FAR))
    assert ids(link.link(elsewhere, seen((12, 1)), params=c)) == [12, 30]


def test_rule_a_joins_a_track_the_board_named_as_the_activitys_person():
    tr = tracks((12, 0, 10, BOX), (30, 25, 35, FAR))
    assert ids(link.link(tr, seen((12, 1)), names={30: {"PA"}}, person="PA"), RULE_A) == [30]
    assert ids(link.link(tr, seen((12, 1)), names={30: {"PA"}}, person=None)) == [12]           # no person id: rule A is off
    assert ids(link.link(tr, seen((12, 1)), names={30: {"PA"}}, person="PA", params=replace(P, rule_a=False))) == [12]
    assert ids(link.link(tr, seen((12, 1)), names={30: {"PA", "PB"}}, person="PA")) == [12]     # named as two people
    got = link.link(tr, seen((12, 1)), names={30: {"PA"}}, person="PA", taken={30})
    assert ids(got) == [12] and got.refused["rule A: another person's activity lists it"] == 1
    at_once = tracks((12, 0, 10, BOX), (30, 5, 15, FAR))
    got = link.link(at_once, seen((12, 1)), names={30: {"PA"}}, person="PA")
    assert ids(got) == [12] and got.refused["rule A: in two places at once"] == 1


def test_a_track_joined_by_rule_a_hands_over_too():
    tr = tracks((12, 0, 5, BOX), (30, 15, 20, FAR), (31, 20.4, 30, FAR))
    got = link.link(tr, seen((12, 1)), names={30: {"PA"}}, person="PA")
    assert ids(got) == [12, 30, 31] and got.members[31].depth == 2 and got.members[31].via == 30


# ------------------------------------------------------------------------------- the refusals --
def test_refusal_1_a_track_measured_elsewhere_while_a_member_is_measured():
    # 30 is born where 12 ended, but while it lives the listed track 13 is measured across the room
    tr = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (13, 12, 25, FAR))
    got = link.link(tr, seen((12, 1), (13, 13)))
    assert ids(got) == [12, 13] and got.refused["rule B: in two places at once"] == 1
    # a member that is only GUESSED elsewhere (not detected) refuses nothing
    guessed = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (13, 12, 25, FAR, 12))
    assert ids(link.link(guessed, seen((12, 1), (13, 13)))) == [12, 13, 30]
    # the candidate's own GUESSED boxes refuse nothing either: 30 coasts away while the person is detected again as 13
    coasting = tracks((12, 0, 10, BOX), (30, 10.4, 15, BOX), (30, 15, 16.4, FAR, 15), (13, 15, 25, BOX))
    assert ids(link.link(coasting, seen((12, 1), (13, 16)))) == [12, 13, 30]
    # a second track on the same body (they overlap) is not "elsewhere"
    twin = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (13, 12, 25, BOX))
    assert ids(link.link(twin, seen((12, 1), (13, 13)))) == [12, 13, 30]


def test_refusal_2_a_track_another_persons_activity_lists():
    tr = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX))
    got = link.link(tr, seen((12, 1)), taken={30})
    assert ids(got) == [12] and got.refused["rule B: another person's activity lists it"] == 1
    assert ids(link.link(tr, seen((12, 1)), taken={30}, params=replace(P, refuse_taken=False))) == [12, 30]


def test_refusal_3_a_track_the_board_named_as_someone_else():
    tr = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX))
    got = link.link(tr, seen((12, 1)), names={30: {"PB"}}, person="PA")
    assert ids(got) == [12] and got.refused["rule B: the board named it as someone else"] == 1
    assert ids(link.link(tr, seen((12, 1)), names={30: {"PB"}}, person=None)) == [12]     # a name, and no person to match
    assert ids(link.link(tr, seen((12, 1)), names={30: {"PB"}}, person="PA", params=replace(P, refuse_named=False))) == [12, 30]
    assert ids(link.link(tr, seen((12, 1)), names={30: set()}, person="PA")) == [12, 30]  # unnamed is not "someone else"


def test_refusal_4_someone_else_is_near_at_the_hand_over():
    close = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (77, 9, 12, SHIFTED))
    got = link.link(close, seen((12, 1)))
    assert ids(got) == [12] and got.refused["rule B: someone else is near at the hand-over"] == 1
    assert ids(link.link(close, seen((12, 1)), params=replace(P, refuse_near=False))) == [12, 30]
    far = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (77, 9, 12, FAR))
    assert ids(link.link(far, seen((12, 1)))) == [12, 30]
    earlier = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (77, 2, 5, SHIFTED))     # near, but long before the hand-over
    assert ids(link.link(earlier, seen((12, 1)))) == [12, 30]
    # someone who touches only the NEW box (the new track sits a little to the right of the old one) is near too
    beside_new = tracks((12, 0, 10, BOX), (30, 10.4, 20, (160, 200, 360, 600)), (77, 9, 12, (330, 200, 530, 600)))
    assert ids(link.link(beside_new, seen((12, 1)))) == [12]
    assert ids(link.link(beside_new, seen((12, 1)), params=replace(P, refuse_near=False))) == [12, 30]
    # another track of the SAME person (a member) beside the hand-over is not "someone else"
    member = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (13, 9, 9.6, SHIFTED))
    assert 30 in link.link(member, seen((12, 1), (13, 9))).members


def test_refusal_5_the_old_track_walked_out_or_the_new_one_walked_in():
    edge = "rule B: it began or ended at the edge of the picture"
    # forwards: the listed track ended at the edge / the new track began at the edge
    left = tracks((12, 0, 10, EDGE_R), (30, 10.4, 20, BY_R))
    assert ids(link.link(left, seen((12, 1)))) == [12]
    assert ids(link.link(left, seen((12, 1)), params=replace(P, refuse_edge=False))) == [12, 30]
    came = tracks((12, 0, 10, BY_R), (30, 10.4, 20, EDGE_R))
    got = link.link(came, seen((12, 1)))
    assert ids(got) == [12] and got.refused[edge] == 1
    assert ids(link.link(came, seen((12, 1)), params=replace(P, refuse_edge=False))) == [12, 30]
    # backwards: the listed track began at the edge / the earlier track ended at the edge
    entered = tracks((30, 2, 10, BY_L), (12, 10.4, 20, EDGE_L))
    assert ids(link.link(entered, seen((12, 11)))) == [12]
    assert ids(link.link(entered, seen((12, 11)), params=replace(P, refuse_edge=False))) == [12, 30]
    gone = tracks((30, 2, 10, EDGE_L), (12, 10.4, 20, BY_L))
    got = link.link(gone, seen((12, 11)))
    assert ids(got) == [12] and got.refused[edge] == 1
    assert ids(link.link(tracks((12, 0, 10, BY_R), (30, 10.4, 20, BY_R)), seen((12, 1)))) == [12, 30]   # a step inside: fine
    assert ids(link.link(tracks((12, 0, 10, EDGE_R), (30, 10.4, 20, EDGE_R), w=None), seen((12, 1)))) == [12, 30]  # no frame size


def test_refusal_6_a_listed_track_not_on_screen_when_it_was_seen_is_not_used():
    tr = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX))
    got = link.link(tr, seen((12, 15)))            # the activity saw "12" five seconds after this 12 left the screen
    assert ids(got) == [] and got.refused["a listed track is not on screen when the activity says it was seen"] == 1
    assert ids(link.link(tr, seen((12, 10.6)))) == [12, 30]       # within seen_s of its last frame line
    none = link.link(tr, seen((99, 5)))                           # a track the file does not hold at all, seen inside it
    assert ids(none) == [] and none.refused["a listed track is not on screen when the activity says it was seen"] == 1
    assert link.pick(tr, got, seen((12, 15)), T0, T0 + 40) == []


def test_a_listed_track_seen_in_another_recording_is_kept_when_it_carries_on_into_this_one():
    # an activity can run over two recordings: this file covers 20 .. 40 s, and the activity saw 12 before it began
    tr = tracks((12, 20, 30, BOX), (30, 30.4, 38, BOX), start=20, end=40)
    got = link.link(tr, seen((12, 5)))
    assert ids(got) == [12, 30] and got.members[12] == Member(LISTED, 0) and not got.refused
    # 12's own frame lines here, 20.0 .. 29.8, are drawn as the page's builder draws them today
    assert [x[1] for x in link.pick(tr, got, seen((12, 5)), T0, T0 + 40)].count(12) == 50
    # seen AFTER this file ends, and still on screen at its last frame line
    late = tracks((12, 30, 40.2, BOX), start=20, end=40)
    assert ids(link.link(late, seen((12, 55)))) == [12]
    # a track this file does not hold, seen in another recording: nothing to draw here and nothing refused
    assert link.link(tr, seen((12, 5), (99, 5))).refused == {}


def test_refusal_6_a_track_seen_before_this_recording_but_born_later_in_it_is_not_the_same_track():
    # had it carried on from the earlier recording it would be on screen at this file's first frame line; it is born
    # 5 s in, so its number was given out again (track numbers start again when the board program restarts)
    tr = tracks((12, 25, 35, BOX), start=20, end=40)
    got = link.link(tr, seen((12, 5)))
    assert ids(got) == [] and got.refused["a listed track is not on screen when the activity says it was seen"] == 1
    assert ids(link.link(tr, seen((12, 55)))) == []            # seen after the file, but gone 5 s before its last frame line
    assert ids(link.link(tr, seen((12, 5)), params=replace(P, seen_s=5.0))) == [12]


def test_refusal_7_more_than_one_track_passes_for_the_same_hand_over():
    two = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (31, 10.6, 20, BOX))
    got = link.link(two, seen((12, 1)), params=replace(P, refuse_near=False))
    assert ids(got) == [12] and got.refused["more than one track passes for the same hand-over"] == 1
    # with refusal 4 on, each is "someone else near" for the other, so neither passes
    got = link.link(two, seen((12, 1)))
    assert ids(got) == [12] and got.refused["rule B: someone else is near at the hand-over"] == 2


def test_no_join_across_the_ends_of_the_file():
    still_there = tracks((12, 0, 40.2, BOX), (30, 39.8, 40.2, BOX))     # 12 is on screen in the last frame line
    assert ids(link.link(still_there, seen((12, 1)))) == [12]
    from_the_start = tracks((30, 0, 0.4, BOX), (12, 0, 20, BOX))         # 12 is on screen in the first frame line
    assert ids(link.link(from_the_start, seen((12, 1)))) == [12]


def test_a_short_track_born_after_the_member_track_did_not_come_before_it():
    tr = tracks((12, 10.4, 20, BOX), (30, 10.6, 10.8, BOX))
    assert ids(link.link(tr, seen((12, 11)))) == [12]


def test_the_result_does_not_depend_on_the_order_of_the_list():
    tr = tracks((12, 0, 10, BOX), (30, 10.4, 20, BOX), (13, 20.4, 30, BOX), (31, 30.4, 38, BOX))
    a = link.link(tr, {12: T0 + 1, 13: T0 + 21})
    b = link.link(tr, {13: T0 + 21, 12: T0 + 1})
    assert a.members == b.members and ids(a) == [12, 13, 30, 31]


# ------------------------------------------------------------------------------------ the box --
def test_pick_gives_the_builders_own_boxes_when_only_listed_tracks_are_on_screen():
    tr = tracks((12, 0, 10, BOX), (13, 8, 20, FAR), (50, 0, 40, SHIFTED))
    s = seen((12, 1), (13, 9))
    mine = [[round(tr.frames[i]["t"], 3), *box] for i, _, box, src, _ in link.pick(tr, link.link(tr, s), s, T0 + 2, T0 + 30)]
    builder = act._boxes({"frames": tr.frames}, T0, s, T0 + 2, T0 + 30)
    assert mine == builder and len(mine) == 90    # 2.0 .. 19.8 and nothing after


def test_pick_shows_a_joined_track_only_where_no_listed_one_is():
    tr = tracks((12, 0, 10, BOX), (12, 10, 11.4, FAR, 10), (30, 10.4, 20, BOX))   # 12 is guessed for 1.4 s after 10
    s = seen((12, 1))
    got = link.pick(tr, link.link(tr, s), s, T0, T0 + 40)
    by_time = {round(tr.ts[i] - T0, 1): (tid, src, measured) for i, tid, _, src, measured in got}
    assert by_time[9.8] == (12, LISTED, True)
    assert by_time[10.6] == (12, LISTED, False)      # the listed track's guess is kept while it is on screen, as today
    assert by_time[11.4] == (30, RULE_B, True) and by_time[19.8] == (30, RULE_B, True)
    assert 20.0 not in by_time and 0.0 in by_time


def test_pick_draws_nothing_where_two_joined_tracks_are_measured_apart():
    tr = tracks((12, 0, 5, BOX), (30, 10, 20, BOX), (31, 10, 20, FAR))
    linked = Linked({12: Member(LISTED, 0), 30: Member(RULE_B, 1), 31: Member(RULE_A, 1)})
    got = link.pick(tr, linked, seen((12, 1)), T0, T0 + 40)
    assert {round(tr.ts[i] - T0, 1) for i, *_ in got} == {k / 5 for k in range(0, 25)}
    one_guessed = tracks((12, 0, 5, BOX), (30, 10, 20, BOX), (31, 10, 20, FAR, 10))
    got = link.pick(one_guessed, linked, seen((12, 1)), T0 + 10, T0 + 12)
    assert {tid for _, tid, *_ in got} == {30}       # the measured one, not the guess


def test_pick_keeps_to_the_asked_time_range():
    tr = tracks((12, 0, 30, BOX))
    s = seen((12, 1))
    linked = link.link(tr, s)
    assert len(link.pick(tr, linked, s, T0 + 10, T0 + 12)) == 11
    assert len(link.pick(tr, linked, s, T0 + 10, T0 + 12, lo_open=True)) == 10


def test_a_track_written_twice_in_one_frame_line_and_bad_entries_are_ignored():
    frames = [{"ts": T0 + k / 5, "people": [{"track_id": 12, "box": list(BOX)}, {"track_id": 12, "box": list(FAR)},
                                             {"track_id": "x", "box": list(BOX)}, {"track_id": 7, "box": [1, 2, 3]}, 5]}
              for k in range(10)] + [{"ts": "soon", "people": []}, {"people": []}]
    tr = Tracks(frames, 1920, 1080)
    assert sorted(tr.obs) == [12] and len(tr.obs[12]) == 10 and tr.first[12].box == BOX and tr.first[12].measured
