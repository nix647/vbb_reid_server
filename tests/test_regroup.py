"""Nightly regroup (docs/DESIGN_nightly_regroup.md): sorting the pictures inside each named person.

Synthetic vectors only: a picture is ``unit(a_c * common + a_i * identity + a_n * noise)``. ``common`` and the
identities are fixed orthonormal vectors, so how alike two people look is set by ``a_c`` alone. Every test uses a fixed
seed; where a count is statistical (a fresh picture can clear a floor by chance, about one time in the number of
impostor scores) the test says so and allows for it.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from vbb_reid_server.regroup import Item, Name, Params, _floors, _verdict, regroup

DIM, BODY_DIM = 128, 96
_Q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(DIM, 12)))
COMMON = _Q[:, 0]
ID = {name: _Q[:, i + 1] for i, name in enumerate("ABCDEFGHIJK")}
_QB, _ = np.linalg.qr(np.random.default_rng(8).normal(size=(BODY_DIM, 6)))
CLOTHES = {name: _QB[:, i] for i, name in enumerate("ABCDE")}
UNIFORM = _QB[:, 5]

NORMAL = dict(a_c=0.5, a_i=0.8, a_n=0.6)
HARD = dict(a_c=0.8, a_i=0.6, a_n=0.4)  # different people share about 0.55 of raw similarity
LOOSE = dict(a_c=0.8, a_i=0.6, a_n=1.0)  # a person's own pictures are spread wide: the own bar (F5) sits low
CLEAR = dict(a_c=0.0, a_i=1.0, a_n=0.05)  # a picture that is almost exactly its ``who`` vector: a clear likeness
# the bar share the hand-worked counts of the weak-name cases were made with; the default moved to 0.02 (decision 49)
OLD = Params(fmr=0.005)


def _unit(v):
    return v / np.linalg.norm(v)


def pics(rng, who, n, *, a_c=0.5, a_i=0.8, a_n=0.6):
    """n pictures of one identity; ``who`` is a name in ID or a ready identity vector."""
    ident = ID[who] if isinstance(who, str) else who
    return [_unit(a_c * COMMON + a_i * ident + a_n * _unit(rng.normal(size=DIM))) for _ in range(n)]


def clothes(rng, who, n, a_n=0.5):
    base = CLOTHES[who] if isinstance(who, str) else who
    return [_unit(base + a_n * _unit(rng.normal(size=BODY_DIM))) for _ in range(n)]


class Maker:
    """Builds items with sequential ids; keeps the ids of each group so tests can ask about them."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.items = []
        self.ids = {}

    def add(self, tag, who, n, *, weak=None, anchor=None, probe=True, body=None, weights=NORMAL, quality=None):
        """``who`` None = no face. ``body`` is a clothes name (or None). ``quality``: one number for all the new
        pictures, or a list. Returns the new sids."""
        faces = pics(self.rng, who, n, **weights) if who is not None else [None] * n
        bodies = clothes(self.rng, body, n) if body is not None else [None] * n
        sids = []
        for k, (f, b) in enumerate(zip(faces, bodies)):
            sid = f"{tag}{k:03d}"
            q = quality[k] if isinstance(quality, list) else quality
            extra = () if q is None else (q,)
            self.items.append(Item(sid, probe, weak, anchor, f, b, *extra))
            sids.append(sid)
        self.ids.setdefault(tag, []).extend(sids)
        return sids

    def run(self, params=Params(), order=None):
        items = list(self.items)
        if order is not None:
            np.random.default_rng(order).shuffle(items)
        return regroup(items, params)


def named(res, sids):
    return [res.names[s].person for s in sids]


def reasons(res, sids):
    return [res.names[s].reason for s in sids]


def mostly(res, sids, who, of=None):
    """``sids`` are named ``who``, except the lowest-scoring few. A name must clear the own bar (F5), a quantile of the
    scores of the group's own members, so a few members of any group (about ``own_share`` of them) sit below it by
    construction. Nobody is named anyone else, and no more than that share (and two more, for fresh pictures that land
    in the tail by chance) goes unnamed. ``of``: the size of the group these pictures are a part of."""
    got = named(res, sids)
    assert set(got) <= {who, None}, got
    assert got.count(None) <= math.ceil(0.05 * (of or len(sids))) + 2, (got.count(None), len(got))


def three_people(seed=1, weights=NORMAL):
    """A, B, C: 60 board-named pictures each, plus a few unnamed pictures of each (weak name None)."""
    m = Maker(seed)
    for p in "ABC":
        m.add(p, p, 60, weak=p, weights=weights)
        m.add(f"u{p}", p, 6, weights=weights)
    return m


# 1. clean names ---------------------------------------------------------------------------------------------------


def test_clean_names_keep_their_name_and_unnamed_pictures_find_theirs():
    m = three_people()
    m.add("dD", "D", 8, weights=dict(a_c=0.1, a_i=0.9, a_n=0.4))  # a 4th person who looks unlike the others
    res = m.run()
    for p in "ABC":
        mostly(res, m.ids[p], p)  # a member never beats the impostor that set its own floor
        got = [res.names[s] for s in m.ids[p] if res.names[s].person]
        assert {n.via for n in got} == {"face"} and {n.reason for n in got} == {"named"}
        mostly(res, m.ids[f"u{p}"], p)
    assert named(res, m.ids["dD"]) == [None] * 8
    assert reasons(res, m.ids["dD"]) == ["below_floor"] * 8
    assert res.disputes == ()


def test_a_fourth_person_at_ordinary_distance_is_mostly_left_unnamed():
    m = three_people()
    m.add("fD", "D", 20)  # statistical: each picture clears a floor by chance about 1 time in 120
    res = m.run()
    assert sum(p is not None for p in named(res, m.ids["fD"])) <= 2


# 2. mixed group ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("weights", [NORMAL, HARD], ids=["ordinary", "hard-site"])
def test_pictures_of_b_under_the_name_a_come_out_b(weights):
    m = Maker(2)
    m.add("a", "A", 42, weak="A", weights=weights)
    m.add("x", "B", 18, weak="A", weights=weights)  # 30% of "A" is B
    m.add("b", "B", 60, weak="B", weights=weights)
    m.add("c", "C", 60, weak="C", weights=weights)
    res = m.run(OLD)
    assert res.disputes == ()
    mostly(res, m.ids["x"], "B")
    mostly(res, m.ids["a"], "A")
    mostly(res, m.ids["b"], "B")
    # cleaning only removes: B's pictures left A and were named B, but they are not members of B's group
    assert res.face_groups["A"].n_members == 42 and res.face_groups["B"].n_members == 60


def test_pictures_under_a_name_that_fit_nobody_leave_every_group():
    m = Maker(40)
    m.add("a", "A", 42, weak="A")
    # 30% of the pictures under "A" show a person nobody is named after
    m.add("j", "D", 18, weak="A", weights=dict(a_c=0.1, a_i=0.9, a_n=0.4))
    m.add("b", "B", 60, weak="B")
    m.add("c", "C", 60, weak="C")
    res = m.run(OLD)
    assert named(res, m.ids["j"]) == [None] * 18 and reasons(res, m.ids["j"]) == ["below_floor"] * 18
    assert [res.face_groups[p].n_members for p in "ABC"] == [42, 60, 60]  # they sit in no group, A's or anyone's


def test_hard_site_floors_adapt_without_new_parameters():
    easy, hard = three_people(5, NORMAL).run(), three_people(5, HARD).run()
    # the floor sits just above what the other people reach, wherever that is
    assert hard.face_groups["A"].floor > easy.face_groups["A"].floor + 0.2
    assert hard.face_groups["A"].floor > 0.5
    m = three_people(5, HARD)
    res = m.run()
    for p in "ABC":
        mostly(res, m.ids[p], p)


def test_a_larger_fmr_lowers_the_floor():
    m = three_people(5)
    strict = m.run(Params(fmr=0.005)).face_groups["A"].floor  # 120 impostors, fmr 0.005: nothing may be above it
    loose = m.run(Params(fmr=0.05)).face_groups["A"].floor  # 6 of them may be above it
    assert loose < strict


# 3. majority wrong / 4. anchors fix it -----------------------------------------------------------------------------


def majority_wrong(anchors=0, seed=3):
    m = Maker(seed)
    m.add("a", "B", 48, weak="A")  # "A" is 80% B's face
    m.add("aa", "A", 12, weak="A")
    m.add("b", "B", 60, weak="B")
    m.add("c", "C", 60, weak="C")
    m.add("uB", "B", 6)
    m.add("uA", "A", 6)
    m.add("uC", "C", 6)
    if anchors:
        m.add("anA", "A", anchors, weak="A", anchor="A")
        m.add("anB", "B", anchors, weak="B", anchor="B")
    return m


def test_when_the_majority_of_a_name_is_another_person_both_names_are_disputed():
    m = majority_wrong()
    res = m.run()
    assert [(a, b) for a, b, _, _ in res.disputes] == [("A", "B")]
    _, _, ba, ab = res.disputes[0]
    assert ba >= 0.25 and ab >= 0.25
    probes = m.ids["a"] + m.ids["aa"] + m.ids["b"] + m.ids["uB"] + m.ids["uA"]
    assert all(res.names[s].person not in ("A", "B") for s in probes)
    got = [res.names[s] for s in m.ids["b"] + m.ids["uB"]]  # B's pictures land in the merged set, which gives no name
    assert all(n.person is None and n.others == ("A", "B") for n in got)
    assert {n.reason for n in got} <= {"disputed", "below_floor"}  # the set's few lowest-scoring pictures: no claim
    assert sum(n.reason == "disputed" for n in got) >= 0.9 * len(got)
    mostly(res, m.ids["c"] + m.ids["uC"], "C")
    g = res.face_groups["A|B"]
    assert (g.disputed_with, g.anchor_seeded, g.active) == (("A", "B"), False, True)
    assert "A" not in res.face_groups and "B" not in res.face_groups


def test_enough_confirmed_pictures_settle_the_dispute():
    m = majority_wrong(anchors=20)
    res = m.run()
    assert res.disputes == () and res.refuted == () and res.displaced == (("A", "B"),)
    # B's confirmed pictures home in the merged set: it is B's group, and what stays in it is named B
    mostly(res, m.ids["a"] + m.ids["b"] + m.ids["uB"], "B")
    # A's confirmed pictures find no home, so A gets a group of its own from them; true A pictures are named A
    mostly(res, m.ids["uA"] + m.ids["aa"], "A")
    mostly(res, m.ids["c"] + m.ids["uC"], "C")
    a, b = res.face_groups["A"], res.face_groups["B"]
    assert (a.anchor_seeded, a.n_anchor, a.n_weak) == (True, 20, 0)
    assert (b.anchor_seeded, b.n_anchor, b.n_weak) == (False, 20, 120)


def test_a_name_whose_person_is_confirmed_in_another_group_is_refuted_and_its_pictures_leave():
    m = Maker(41)
    m.add("an", "A", 20, anchor="A")  # A's confirmed pictures show A's face ...
    m.add("b", "A", 60, weak="B")  # ... which is what the name "B" holds
    m.add("a", "D", 60, weak="A", weights=dict(a_c=0.1, a_i=0.9, a_n=0.4))  # and the name "A" holds a third person
    m.add("c", "C", 60, weak="C")
    res = m.run(OLD)
    assert res.displaced == (("B", "A"),) and res.refuted == ("A",)
    mostly(res, m.ids["b"], "A")  # B's group is A's
    assert named(res, m.ids["a"]) == [None] * 60 and reasons(res, m.ids["a"]) == ["below_floor"] * 60
    assert "B" not in {n.person for n in res.names.values()}
    assert res.face_groups["A"].n_weak == 60 and res.face_groups["A"].n_members == 80


def test_a_confirmed_person_with_a_group_of_their_own_displaces_nobody():
    m = Maker(32)
    m.add("an", "A", 12, weak="A", anchor="A")
    m.add("wa", "A", 30, weak="A")
    m.add("b", "B", 60, weak="B")
    m.add("c", "C", 60, weak="C")
    res = m.run()
    assert res.displaced == () and res.refuted == () and res.disputes == ()
    mostly(res, m.ids["b"], "B")
    assert res.face_groups["A"].anchor_seeded is False  # A's weak group was theirs: no group made from anchors


def test_hard_anchors_do_not_spoil_the_average():
    m = Maker(43)
    m.add("a", "A", 60, weak="A")
    m.add("an", "A", 12, weak="A", anchor="A", weights=dict(a_c=0.5, a_i=0.8, a_n=2.0))  # very noisy confirmed pictures
    m.add("b", "B", 60, weak="B")
    m.add("c", "C", 60, weak="C")
    res = m.run()
    g = res.face_groups["A"]
    assert named(res, m.ids["a"]) == ["A"] * 60
    assert (g.n_weak, g.n_anchor, g.anchor_seeded) == (60, 12, False) and g.n_members - g.n_anchor >= 54
    assert res.displaced == () and res.refuted == ()


def with_anchors(*groups, seed=44):
    """A, B, C with 60 weak pictures each, plus anchors of A: (face of, count, noise) per entry; "junk" = random."""
    m = Maker(seed)
    for p in "ABC":
        m.add(p, p, 60, weak=p)
    for k, (who, n, a_n) in enumerate(groups):
        if who == "junk":
            for j in range(n):
                v = _unit(m.rng.normal(size=DIM))
                m.items.append(Item(f"junk{k}_{j}", True, None, "A", v, None))
        else:
            m.add(f"an{k}", who, n, anchor="A", weights=dict(a_c=0.5, a_i=0.8, a_n=a_n))
    return m


@pytest.mark.parametrize("anchors", [
    [("B", 1, 0.05)],  # a single vote is not a home
    [("B", 4, 0.05), ("junk", 16, 0)],  # 4 votes of 20 anchors: below ceil(0.25 * 20) = 5
    [("B", 6, 0.05), ("C", 6, 0.05)],  # a tie between two groups is not a home
    [("B", 20, 2.0)],  # pictures no typical picture of any group: no vote at all
], ids=["one-vote", "below-share", "tie", "not-typical"])
def test_without_a_home_confirmed_pictures_join_their_persons_own_weak_group(anchors):
    m = with_anchors(*anchors)
    res = m.run()
    assert res.displaced == () and res.refuted == () and res.disputes == ()
    a = res.face_groups["A"]
    assert (a.anchor_seeded, a.n_weak, a.n_anchor) == (False, 60, sum(n for _, n, _ in anchors))


def test_enough_votes_make_a_home():
    m = with_anchors(("B", 5, 0.05), ("junk", 15, 0))  # 5 of 20 = ceil(0.25 * 20): a home
    res = m.run()
    assert res.displaced == (("B", "A"),) and res.refuted == ("A",)


def test_a_confirmed_person_without_a_group_gets_one_from_enough_anchors():
    m = three_people(45)
    m.add("e", "E", 3, anchor="E")  # min_anchors = 3
    # cleaner likenesses than the three confirmed ones: E's own bar comes from only those three, so it is rough
    m.add("ue", "E", 6, weights=dict(a_c=0.5, a_i=0.8, a_n=0.2))
    m.add("f", "F", 2, anchor="F")  # 2 anchors and nothing else: not enough
    m.add("uf", "F", 6)
    res = m.run()
    e = res.face_groups["E"]
    assert (e.anchor_seeded, e.n_anchor, e.n_members) == (True, 3, 3)
    assert named(res, m.ids["ue"]) == ["E"] * 6
    assert "F" not in res.face_groups and named(res, m.ids["uf"]) == [None] * 6
    assert named(res, m.ids["f"]) == ["F"] * 2  # an anchor is named however little there is to go on


def test_anchors_and_the_weak_pictures_of_a_dead_weak_group_can_make_a_group_together():
    m = three_people(46)
    m.add("e", "E", 2, anchor="E")
    m.add("we", "E", 3, weak="E")  # 3 weak pictures < min_core, but 2 + 3 = 5
    res = m.run(OLD)
    e = res.face_groups["E"]
    assert (e.anchor_seeded, e.n_weak, e.n_anchor, e.n_members) == (True, 3, 2, 5)


def test_a_look_alike_in_one_direction_only_is_not_a_dispute():
    m = Maker(4)
    m.add("a", "D", 60, weak="A", weights=dict(a_c=0.5, a_i=0.8, a_n=1.5))  # very loose group
    m.add("b", "D", 60, weak="B", weights=dict(a_c=0.5, a_i=0.8, a_n=0.15))  # very tight group, same person
    res = m.run()
    assert res.disputes == ()
    assert set(res.face_groups) == {"A", "B"}


# 5. anchors are final ---------------------------------------------------------------------------------------------


def test_an_anchor_is_final_and_its_weak_name_is_ignored():
    m = Maker(5)
    m.add("a", "A", 60, weak="A")
    m.add("b", "B", 60, weak="B")
    m.add("c", "C", 60, weak="C")
    odd = m.add("odd", "B", 1, weak="B", anchor="A")  # a human said A, the face is B's, the board said B
    res = m.run(OLD)
    n = res.names[odd[0]]
    assert (n.person, n.via, n.reason) == ("A", "anchor", "anchor")
    # it sits in A only: the weak name B was not used (B's own members are not asserted: this picture is B's face
    # inside A's group, so it is the highest impostor score B has and sets B's floor)
    assert (res.face_groups["A"].n_anchor, res.face_groups["A"].n_members) == (1, 61)
    assert res.face_groups["B"].n_weak == 60


def test_an_anchor_without_any_usable_vector_is_still_named():
    m = Maker(5)
    m.add("a", "A", 60, weak="A")
    m.add("b", "B", 60, weak="B")
    bare = m.add("bare", None, 1, anchor="C")
    assert named(m.run(), bare) == ["C"]


# 6. exactly one ---------------------------------------------------------------------------------------------------


def test_a_picture_halfway_between_two_people_is_ambiguous_best_first():
    m = three_people(6, LOOSE)  # to clear both names a picture must look like each one's own pictures: wide spread
    mid = _unit(0.52 * COMMON + 0.65 * ID["A"] + 0.55 * ID["B"])
    halves = m.add("h", mid, 10, weights=CLEAR)
    res = m.run()
    for s in halves:
        n = res.names[s]
        assert (n.person, n.reason, n.others) == (None, "ambiguous", ("A", "B"))
    mostly(res, m.ids["A"], "A")


# 7. too little to judge --------------------------------------------------------------------------------------------


def test_one_active_group_names_nothing():
    m = Maker(7)
    m.add("a", "A", 60, weak="A")
    m.add("b", "B", 3, weak="B")  # min_core = 5: B is not a group
    m.add("u", "A", 5)
    res = m.run()
    assert set(reasons(res, [i.sid for i in m.items])) == {"no_groups"}
    assert "B" not in res.face_groups  # 3 weak pictures are no group: no report either


def test_a_group_with_few_impostor_scores_has_no_bar_and_cannot_make_a_picture_ambiguous():
    m = Maker(8)
    m.add("a", "A", 60, weak="A", weights=LOOSE)
    m.add("b", "B", 20, weak="B", weights=LOOSE)  # A's impostors: 20 scores, below min_impostors = 30
    pa = m.add("pa", "A", 6, weights=LOOSE)
    pb = m.add("pb", "B", 6, weights=LOOSE)
    mid = m.add("mid", _unit(0.52 * COMMON + 0.25 * ID["A"] + 0.75 * ID["B"]), 6)  # nearer to B; A would clear it too
    res = m.run()
    assert res.face_groups["A"].floor is None and res.face_groups["B"].floor is not None
    assert named(res, pa + m.ids["a"]) == [None] * 66
    assert set(reasons(res, pa)) == {"no_floor"}
    mostly(res, pb + m.ids["b"], "B")
    assert named(res, mid) == ["B"] * 6  # A cannot claim a picture, so it cannot make it ambiguous either


def test_a_picture_nearer_to_a_group_without_a_bar_than_to_the_group_it_cleared_is_not_named():
    m = Maker(8)
    m.add("a", "A", 60, weak="A", weights=LOOSE)  # no bar: its impostors are B's 20 members
    m.add("b", "B", 20, weak="B", weights=LOOSE)
    lean = m.add("lean", _unit(0.55 * COMMON + 0.6 * ID["A"] + 0.5 * ID["B"]), 6)  # clears B's bar, nearer to A
    res = m.run()
    assert res.face_groups["A"].floor is None and res.face_groups["B"].floor is not None
    assert "B" not in named(res, lean)  # a group too thin for a bar can stop a wrong name, never give one
    assert sum(res.names[s].reason == "not_nearest" and res.names[s].others == ("B", "A") for s in lean) >= 5


# 8. bad input -----------------------------------------------------------------------------------------------------


def test_unusable_vectors_count_as_absent_without_raising():
    m = Maker(9)
    m.add("a", "A", 40, weak="A")
    m.add("b", "B", 40, weak="B")
    base = [i.sid for i in m.items]
    nan = np.full(DIM, np.nan)
    inf = np.ones(DIM)
    inf[3] = np.inf
    bad = {"nan": nan, "inf": inf, "empty": np.array([]), "twod": np.ones((4, 4)), "zero": np.zeros(DIM)}
    for k, v in bad.items():
        m.items.append(Item(f"bad_{k}", True, None, None, v, None))
        m.items.append(Item(f"badbody_{k}", True, None, None, None, v))
    m.items.append(Item("bad_both", True, None, None, nan, inf))
    res = m.run()
    assert set(reasons(res, [s for s in res.names if s.startswith("bad")])) == {"no_vector"}
    mostly(res, base[:40], "A")  # the bad rows did not disturb anyone
    mostly(res, base[40:], "B")


def test_faces_that_nobody_named_give_no_groups_and_do_not_raise():
    """A site where nobody has checked a usable face yet, and no weak names are passed."""
    m = Maker(12)
    sids = m.add("u", "A", 12) + m.add("ub", "B", 12, body="B")  # half of them have a body too
    res = m.run()
    assert named(res, sids) == [None] * 24 and reasons(res, sids) == ["no_groups"] * 24
    assert res.face_groups == {} and res.body_groups == {}


def test_bodies_that_nobody_named_give_no_groups_and_do_not_raise():
    m = Maker(13)
    sids = m.add("u", None, 8, body="A")
    res = m.run()
    assert named(res, sids) == [None] * 8 and reasons(res, sids) == ["no_groups"] * 8
    assert res.face_groups == {} and res.body_groups == {}


def test_a_bad_face_row_does_not_hide_a_good_body():
    m = three_people(9)
    odd = Item("odd", True, None, None, np.full(DIM, np.nan), clothes(m.rng, "A", 1)[0])
    m.items.append(odd)
    assert m.run().names["odd"].reason == "no_groups"  # nobody has body examples: judged by body, not by face


def test_a_face_or_body_of_another_size_raises_and_names_the_sid():
    m = three_people(10)
    m.items.append(Item("short_face", True, None, None, np.ones(64), None))
    with pytest.raises(ValueError, match="short_face"):
        m.run()
    m = three_people(10)
    m.items.append(Item("body1", True, None, None, None, np.ones(10)))
    m.items.append(Item("body2", True, None, None, None, np.ones(10)))
    m.items.append(Item("body_odd", True, None, None, None, np.ones(11)))
    with pytest.raises(ValueError, match="body_odd"):
        m.run()


def test_a_repeated_sid_raises():
    m = three_people(11)
    m.items.append(m.items[0])
    with pytest.raises(ValueError, match=m.items[0].sid):
        m.run()


@pytest.mark.parametrize("field", ["weak", "anchor"])
def test_a_name_with_a_bar_raises_and_names_the_sid(field):
    m = three_people(11)
    m.items.append(Item("barred", True, "A|B" if field == "weak" else None, "A|B" if field == "anchor" else None,
                        m.items[0].face, None))
    with pytest.raises(ValueError, match="barred"):
        m.run()


def _floor_of(scores, fmr=0.005):
    x = np.asarray(scores, float)
    return _floors(x[:, None], np.ones(len(x), int), np.array([True]), Params(fmr=fmr, min_impostors=5))[0]


def test_the_floor_is_the_higher_of_the_counted_and_the_fitted_estimate():
    # few, tame scores: the highest one is 1.0 but mean + z * std (population std 0.4, z = 2.5758) is higher
    assert _floor_of([0, 0, 0, 0, 1]) == pytest.approx(0.2 + 2.5758293035489004 * 0.4, abs=1e-9)
    # a heavy tail: 10% of the scores sit at 1.0, so the counted value (the maximum) beats mean + z * std = 0.873
    assert _floor_of([0.0] * 90 + [1.0] * 10) == 1.0
    # fmr 0.05 of 200 scores lets 10 through: the counted value is 0.0 (5 above it), so the fitted one decides
    tail = [0.0] * 195 + [0.5, 0.6, 0.7, 0.8, 0.9]
    assert _floor_of(tail, fmr=0.05) == pytest.approx(np.mean(tail) + 1.6448536269514722 * np.std(tail))
    # enough scores for the count to allow some above it: 200 scores, fmr 0.01 lets 2 through
    assert _floor_of(list(np.linspace(0, 1, 200)), fmr=0.01) == pytest.approx(
        max(np.linspace(0, 1, 200)[197], 0.5 + 2.3263478740408408 * np.std(np.linspace(0, 1, 200))))


@pytest.mark.parametrize("bad", [dict(fmr=0), dict(fmr=1), dict(fmr=-0.1), dict(fmr=float("nan")), dict(min_core=0),
                                 dict(min_core=1), dict(dup_share=0), dict(dup_share=1.5), dict(dup_share=-0.1),
                                 dict(min_anchors=0), dict(min_impostors=0), dict(rounds=0), dict(body_topk=0),
                                 dict(hard_share=1.0), dict(hard_share=-0.1), dict(hard_share=float("nan")),
                                 dict(unlisted_share=0), dict(unlisted_share=0.5), dict(unlisted_share=-0.1),
                                 dict(unlisted_share=float("nan")), dict(unlisted_topk=0)])
def test_bad_params_raise(bad):
    with pytest.raises(ValueError):
        Params(**bad)


# 9. bodies --------------------------------------------------------------------------------------------------------


def with_clothes(seed=12, same_clothes=False, weights=NORMAL):
    """A, B, C: 80 probes each that have a face and clothes, and 8 more that have clothes only."""
    m = Maker(seed)
    for p in "ABC":
        c = UNIFORM if same_clothes else p
        m.add(p, p, 80, weak=p, body=c, weights=weights)
        m.add(f"nf{p}", None, 8, body=c)
    return m


def test_a_picture_without_a_face_is_named_by_the_clothes_of_the_day():
    m = with_clothes()
    res = m.run()
    for p in "ABC":
        got = named(res, m.ids[f"nf{p}"])
        assert got.count(p) >= 7 and all(g in (p, None) for g in got)  # statistical: a fluke makes it ambiguous
        assert {res.names[s].via for s in m.ids[f"nf{p}"] if res.names[s].person} == {"body"}
        mostly(res, m.ids[p], p)  # the few the face leaves under its own bar may be named by their clothes instead
        assert {res.names[s].via for s in m.ids[p] if res.names[s].person} <= {"face", "body"}
    by_face = sum(res.names[s].via == "face" for s in m.ids["A"])
    assert by_face >= 74 and res.body_groups["A"].n_members == by_face and res.body_groups["A"].active


def test_when_everyone_wears_the_same_uniform_the_clothes_name_nobody():
    m = with_clothes(same_clothes=True)
    res = m.run()
    flat = [s for p in "ABC" for s in m.ids[f"nf{p}"]]
    assert sum(p is not None for p in named(res, flat)) <= 3  # statistical, 24 pictures
    # the faces still sort their own pictures
    mostly(res, m.ids["A"], "A")


STRANGER = dict(a_c=0.1, a_i=0.9, a_n=0.4)  # a face unlike everybody's: no face bar is cleared


def test_a_face_that_fits_nobody_points_at_its_nearest_group_and_clothes_may_agree_with_it():
    m = with_clothes()
    # a stranger's face with a little of A in it: below every bar, but nearest to A
    face = _unit(0.25 * ID["A"] + 0.9 * ID["D"])
    odd = m.add("odd", face, 8, body="A", weights=STRANGER)
    res = m.run()
    plain = Maker_without_body(m, odd)
    assert sum(plain.names[s].reason == "below_floor" and plain.names[s].others == ("A",) for s in odd) >= 7
    got = named(res, odd)
    assert got.count("A") >= 7 and all(g in ("A", None) for g in got)  # statistical: a fresh picture may clear two bars
    assert {res.names[s].via for s in odd if res.names[s].person} == {"body"}
    # no chaining: the pictures clothes named are no examples, the groups hold what the faces named, as without clothes
    assert [res.body_groups[p].n_members for p in "ABC"] == [plain.body_groups[p].n_members for p in "ABC"]
    assert "D" not in res.body_groups


def test_a_face_that_fits_nobody_is_not_named_by_clothes_that_point_away_from_its_nearest_group():
    m = with_clothes()
    face = _unit(0.25 * ID["A"] + 0.9 * ID["D"])
    odd = m.add("odd", face, 8, body="B", weights=STRANGER)  # nearest to A, wearing B's clothes
    res = m.run()
    plain = Maker_without_body(m, odd)
    assert sum(res.names[s] == plain.names[s] for s in odd) == 8 and "B" not in named(res, odd)
    assert sum(plain.names[s].reason == "below_floor" and plain.names[s].others == ("A",) for s in odd) >= 7


def test_a_face_without_a_bar_points_at_its_nearest_group_and_only_agreeing_clothes_name_it():
    m = Maker(60)
    m.add("a", "A", 60, weak="A")  # A's impostors: the 10 members of B and C, below min_impostors: no face bar
    m.add("anA", None, 40, anchor="A", body="A")  # confirmed pictures with no face: clothes examples for A
    for p in "BC":
        m.add(p, p, 5, weak=p, body=p)
        m.add(f"pool{p}", p, 40, body=p)  # unnamed pictures the face bars of B and C name: clothes examples
    agree = m.add("t", "A", 8, body="A")  # A's face, A's clothes
    away = m.add("u", "A", 8, body="B")  # A's face, B's clothes
    res = m.run()
    plain = Maker_without_body(m, agree + away)
    assert all(plain.names[s].reason == "no_floor" and plain.names[s].others == ("A",) for s in agree + away)
    got = named(res, agree)
    assert got.count("A") >= 7 and all(g in ("A", None) for g in got)
    assert {res.names[s].via for s in agree if res.names[s].person} == {"body"}
    assert all(res.names[s] == plain.names[s] for s in away)  # B is not where the face points


def Maker_without_body(m, sids):
    """The result of the same items with those pictures' clothes taken away (their faces are unchanged)."""
    items = [replace(i, body=None) if i.sid in set(sids) else i for i in m.items]
    return regroup(items, Params())


def test_a_face_with_fewer_than_two_groups_can_be_named_by_clothes():
    m = Maker(61)
    m.add("a", "A", 60, weak="A")  # the only face group
    for p in "ABC":
        m.add(f"an{p}", None, 40, anchor=p, body=p)  # confirmed pictures with no face: clothes examples
    t = m.add("t", "D", 8, body="B", weights=STRANGER)
    res = m.run()
    assert reasons(Maker_without_body(m, t), t) == ["no_groups"] * 8
    got = named(res, t)
    assert got.count("B") >= 7 and all(g in ("B", None) for g in got)
    assert {res.names[s].via for s in t if res.names[s].person} == {"body"}


def test_an_ambiguous_face_may_only_be_named_by_clothes_among_its_own_choices():
    m = with_clothes(weights=LOOSE)  # wide spread, so a picture between A and B can clear both bars
    mid = _unit(0.52 * COMMON + 0.65 * ID["A"] + 0.55 * ID["B"])  # between A and B
    inside = m.add("in", mid, 8, body="A", weights=CLEAR)  # clothes say A, one of the face's choices
    outside = m.add("out", mid, 8, body="C", weights=CLEAR)  # clothes say C, which the face did not offer
    res = m.run()
    plain = Maker_without_body(m, inside + outside)
    assert all(plain.names[s].reason == "ambiguous" and plain.names[s].others == ("A", "B") for s in inside + outside)
    got = named(res, inside)
    assert got.count("A") >= 7 and all(g in ("A", None) for g in got)
    assert {res.names[s].via for s in inside if res.names[s].person} == {"body"}
    for s in outside:  # outside the choices is no answer: the face answer stays as it was
        assert res.names[s] == plain.names[s] and res.names[s].reason == "ambiguous"


def test_a_face_that_names_a_person_is_a_lock_clothes_never_change():
    m = Maker(62)
    for p in "BC":
        m.add(p, p, 80, weak=p, body=p)
    m.add("a", "A", 60, weak="A")  # A's faces carry no clothes
    # A's face (named by face), C's clothes. Four examples are too few for a clothes group of A, so these pictures
    # do not help set C's bar, and only the lock keeps clothes from naming them C.
    t = m.add("t", "A", 4, body="C")
    res = m.run()
    plain = Maker_without_body(m, t)
    assert sum(res.names[s].via == "face" and res.names[s].person == "A" for s in t) >= 3
    assert "C" not in named(res, t) and all(res.names[s] == plain.names[s] for s in t)


def test_a_disputed_face_is_a_lock_too():
    m = with_clothes()
    for name in "XY":  # two names holding the same stranger's face: a disputed set
        m.add(f"p{name}", "D", 60, weak=name)
    t = m.add("t", "D", 4, body="A")  # 4 < min_core: as examples they do not make a clothes group of the set
    res = m.run()
    assert [(a, b) for a, b, _, _ in res.disputes] == [("X", "Y")]
    assert named(res, t) == [None] * 4  # clothes name nobody here
    assert sum(res.names[s].reason == "disputed" and res.names[s].others == ("X", "Y") for s in t) >= 3  # statistical


def test_a_disputed_face_is_not_named_by_clothes_even_for_a_person_the_set_names():
    m = Maker(63)
    for name in "AB":  # the names A and B both hold a stranger's face: the disputed set (A, B)
        m.add(f"p{name}", "D", 60, weak=name)
        m.add(f"an{name}", None, 20, anchor=name, body=name)  # clothes examples: confirmed, no face
    m.add("c", "C", 60, weak="C", body="C")
    # a disputed face wearing A's clothes: A is one of the set's names. Clear likenesses of the set's face: one under
    # the set's own bar would be no lock (below_floor), and clothes could then name it among the set's names
    t = m.add("t", "D", 4, body="A", weights=dict(a_c=0.5, a_i=0.8, a_n=0.1))
    res = m.run()
    assert [(a, b) for a, b, _, _ in res.disputes] == [("A", "B")]
    assert named(res, t) == [None] * 4  # a lock, not just the pointer: the set's own names never come from clothes
    assert sum(res.names[s].reason == "disputed" for s in t) >= 3


def test_an_anchor_is_never_touched_by_clothes():
    m = with_clothes()
    # confirmed Z (one picture: too few for a clothes group of Z), wearing A's clothes
    anc = m.add("anc", "D", 1, anchor="Z", body="A", weights=STRANGER)
    res = m.run()
    assert all(res.names[s] == Name(s, "Z", "anchor", None, None, "anchor", ()) for s in anc)


def test_a_face_clothes_leave_unnamed_keeps_its_own_reason_score_and_bar():
    m = with_clothes()
    t = m.add("t", "D", 8, body="E", weights=STRANGER)  # nobody wears E's clothes
    res = m.run()
    plain = Maker_without_body(m, t)
    assert sum(res.names[s] == plain.names[s] for s in t) >= 7  # statistical: a fresh picture may clear a bar
    assert all(plain.names[s].reason == "below_floor" and plain.names[s].score is not None for s in t)


def test_the_same_items_in_any_order_give_the_same_result_with_clothes_on_unlocked_faces():
    m = with_clothes()
    m.add("in", _unit(0.6 * ID["A"] + 0.4 * ID["B"]), 6, body="A")
    m.add("t", "D", 6, body="B", weights=STRANGER)
    base = m.run()
    for seed in (1, 2):
        assert m.run(order=seed) == base


def test_clothes_examples_come_from_probes_only():
    m = Maker(13)
    m.add("a", "A", 3, weak="A", body="A")  # 3 probes: not enough examples (min_core = 5)
    m.add("old", "A", 40, weak="A", probe=False, body="A")  # pictures of other days do not count
    for p in "BC":
        m.add(p, p, 30, weak=p, body=p)
    nf = m.add("nf", None, 8, body="A")
    res = m.run()
    assert res.body_groups["A"].n_members == 3 and res.body_groups["A"].active is False
    assert "A" not in named(res, nf)  # A has too few examples; a fresh picture may still clear B or C by chance
    assert set(res.names) == {i.sid for i in m.items if i.probe}


def test_clothes_with_one_active_group_name_nothing():
    m = Maker(14)
    m.add("a", "A", 30, weak="A", body="A")
    m.add("b", "B", 27, weak="B")
    m.add("bb", "B", 3, weak="B", body="B")  # B has only 3 clothes examples: not a group (min_core = 5)
    nf = m.add("nf", None, 4, body="B")
    res = m.run()
    assert res.body_groups["A"].active and not res.body_groups["B"].active
    assert reasons(res, nf) == ["no_groups"] * 4


# 11, 12. order and probes ------------------------------------------------------------------------------------------


def test_the_same_items_in_any_order_give_the_same_result():
    m = majority_wrong(anchors=3)
    m.add("nf", None, 6, body="A")
    base = m.run()
    for seed in (1, 2, 3):
        assert m.run(order=seed) == base


def test_only_probes_get_an_answer_but_other_pictures_still_shape_the_groups():
    m = Maker(15)
    only = m.add("p", "A", 3, weak="A")  # 3 probes alone are below min_core
    m.add("other", "A", 57, weak="A", probe=False)
    m.add("b", "B", 60, weak="B", probe=False)
    res = m.run(OLD)
    assert set(res.names) == set(only)
    assert named(res, only) == ["A"] * 3
    assert res.face_groups["A"].n_members == 60


# 13. group reports -------------------------------------------------------------------------------------------------


def test_group_reports_on_a_small_case_counted_by_hand():
    m = Maker(16)
    m.add("an", "A", 3, weak="A", anchor="A")  # 3 anchors: A starts from them alone
    m.add("a", "A", 4, weak="A")
    m.add("a_nf", None, 1, weak="A")  # no face: not counted anywhere
    m.add("an_nf", None, 1, weak="A", anchor="A")  # an anchor without a face: not counted either
    m.add("b", "B", 6, weak="B")
    res = m.run(Params(min_impostors=5))
    a, b = res.face_groups["A"], res.face_groups["B"]
    assert (a.n_weak, a.n_anchor, a.n_members, a.anchor_seeded, a.active) == (4, 3, 7, True, True)
    assert (b.n_weak, b.n_anchor, b.n_members, b.anchor_seeded, b.active) == (6, 0, 6, False, True)
    assert a.floor is not None and b.floor is not None and a.floor < 0.6 and b.floor < 0.6
    assert (a.coverage, b.coverage) == (1.0, 1.0)
    assert a.disputed_with == () == b.disputed_with
    assert res.disputes == ()
    assert res.names["a_nf000"].reason == "no_vector" and res.names["an_nf000"].reason == "anchor"
    assert res.body_groups == {}


def test_a_group_below_min_core_is_inactive_and_its_pictures_stay_unnamed():
    m = three_people(17)
    d = m.add("d", "D", 2, weak="D", weights=dict(a_c=0.1, a_i=0.9, a_n=0.4))  # two pictures: below min_core = 5
    res = m.run(OLD)
    assert "D" not in res.face_groups  # not a group, so nothing to report
    assert [res.face_groups[p].n_members for p in "ABC"] == [60, 60, 60]  # and its pictures sit in no group
    assert named(res, d) == [None, None] and reasons(res, d) == ["below_floor"] * 2


def test_a_handful_under_another_persons_name_is_no_group_and_no_dispute():
    m = Maker(22)
    m.add("b", "B", 60, weak="B")
    m.add("c", "C", 60, weak="C")
    m.add("a", "A", 60, weak="A")
    small = m.add("x", "B", 19, weak="X")  # 19 < min_core = 20: X is no group, so no dispute; pool
    res = m.run(Params(min_core=20))
    assert res.disputes == () and "X" not in res.face_groups
    mostly(res, small, "B")


def test_a_few_pictures_under_a_tiny_name_stay_in_the_pool_yet_get_named():
    m = three_people(23)
    tiny = m.add("t", "B", 3, weak="T")  # 3 < min_core: "T" is not a group
    res = m.run(OLD)
    assert [res.face_groups[p].n_members for p in "ABC"] == [60, 60, 60]  # the pool shapes no group
    assert "T" not in res.face_groups
    assert named(res, tiny) == ["B"] * 3  # judged in F5 like any picture: they clear exactly B's floor


def test_a_dropped_group_stays_dropped_and_its_pictures_are_pool():
    m = three_people(24)
    dd = dict(a_c=0.1, a_i=0.9, a_n=0.4)
    x = m.add("x", "D", 3, weak="X", weights=dd)
    m.add("xc", "C", 2, weak="X")  # X starts with 5 = min_core, but the two C pictures are removed in round 1
    wa = m.add("wa", "D", 1, weak="A", weights=dd)  # a stranger under A's name is removed from A as well
    res = m.run(OLD)
    g = res.face_groups["X"]
    assert (g.n_weak, g.n_members, g.active) == (5, 0, False)  # a group that fell below min_core never comes back
    assert [res.face_groups[p].n_members for p in "ABC"] == [60, 60, 60]  # nothing moved: the pool is no group
    assert named(res, x + wa) == [None] * 4
    assert named(res, ["xc000", "xc001"]) == ["C", "C"]  # in the pool, named in F6 like any picture


def test_a_group_that_falls_below_min_core_while_cleaning_is_dropped():
    m = three_people(18)
    x = m.add("x", "D", 4, weak="X", weights=dict(a_c=0.1, a_i=0.9, a_n=0.4))
    m.add("xc", "C", 1, weak="X")  # 5 = min_core at the start; its C picture leaves in round 1
    res = m.run()
    g = res.face_groups["X"]
    assert (g.n_weak, g.n_members, g.active) == (5, 0, False)
    assert named(res, x) == [None] * 4
    assert named(res, ["xc000"]) == ["C"]


def _exact_vectors(p_b, p_c):
    """a, b, c, p with a.b = a.c = 0.3, b.c = 0.8, p.a = 0.5, p.b = p_b, p.c = p_c (unit vectors, no noise)."""
    b1 = np.sqrt(1 - 0.09)
    cy = (0.8 - 0.09) / b1
    cz = np.sqrt(1 - 0.09 - cy**2)
    py = (p_b - 0.15) / b1
    pz = (p_c - 0.15 - cy * py) / cz
    pw = np.sqrt(1 - 0.25 - py**2 - pz**2)
    vec = lambda *v: np.concatenate([v, np.zeros(DIM - len(v))])  # noqa: E731
    return vec(1, 0, 0, 0), vec(0.3, b1, 0, 0), vec(0.3, cy, cz, 0), vec(0.5, py, pz, pw)


def _exact_tail(v, label, axis):
    """Two confirmed pictures of ``label`` leaning to either side of ``v``: they cancel out, so the group's average
    direction stays ``v`` exactly. Poor likenesses (leave-one-out about 0.27), so the group's own bar (F5) sits below
    a picture at 0.5 and the exact cases below can still name one."""
    lean = np.sqrt(0.84) * np.eye(DIM)[axis]
    return [Item(f"t{label}{k}", True, None, label, 0.4 * v + s * lean, None) for k, s in enumerate((1, -1))]


def _exact_case(p_b, p_c, tails="A"):
    """Exact vectors, no noise, so the rounds can be followed by hand. Cosines: a.b = a.c = 0.3, b.c = 0.8, and the
    picture p, weak name A, has p.a = 0.5, p.b = p_b, p.c = p_c. Six copies each of a, b, c; fmr 0.3 makes the
    floors A 0.3, B 0.8, C 0.8. ``tails``: the groups that also hold two poor confirmed pictures (_exact_tail)."""
    a, b, c, p = _exact_vectors(p_b, p_c)
    items = [Item(f"{n}{k}", True, n.upper(), None, v, None) for n, v in (("a", a), ("b", b), ("c", c))
             for k in range(6)]
    items.append(Item("p", True, "A", None, p, None))
    items += [i for k, (label, v) in enumerate((("A", a), ("B", b), ("C", c))) if label in tails
              for i in _exact_tail(v, label, 5 + k)]
    return regroup(items, Params(fmr=0.3, min_impostors=10))


def test_cleaning_judges_every_candidate_every_round_so_a_removed_picture_can_return():
    # round 1 removes p from A (B fits it better, 0.6 against 0.5); in round 2 it clears A's floor (0.3) and nobody
    # else's (B and C: 0.8), so it is a member again
    res = _exact_case(0.6, 0.6)
    assert (res.face_groups["A"].n_weak, res.face_groups["A"].n_members) == (7, 9)  # 6 copies, p, the two tail pictures
    # it clears only A's bar, but B is nearer (0.6 against 0.5): no name. Cleaning is not touched by that guard.
    assert res.disputes == () and (res.names["p"].person, res.names["p"].reason) == (None, "not_nearest")


def test_a_removed_picture_that_clears_another_groups_floor_too_stays_out():
    # p.b = 0.9 now clears B's floor (0.8) as well as A's: two floors, so no membership
    res = _exact_case(0.9, 0.75, tails="AB")  # B's tail puts B's own bar below p's 0.9: p clears both names' bars
    assert (res.face_groups["A"].n_weak, res.face_groups["A"].n_members) == (7, 8)
    assert res.names["p"].reason == "ambiguous" and res.names["p"].others == ("B", "A")


def test_a_picture_is_never_named_by_a_group_because_of_itself():
    m = three_people(19)
    dd = dict(a_c=0.1, a_i=0.9, a_n=0.4)
    two = m.add("t", "D", 1, weak="X", weights=dd) + m.add("t2", "E", 1, weak="X", weights=dd)  # two strangers
    res = m.run(Params(min_core=2))
    assert "X" not in named(res, two)  # each one is scored against the other only, which is nothing like it


def test_cleaning_stops_and_reports_how_many_rounds_it_took():
    res = three_people(20).run(OLD)
    assert 2 <= res.rounds <= 4  # round 1 has no floors; it stops on a later round that changes nothing
    assert three_people(20).run(replace(OLD, rounds=1)).rounds == 1



# 14. quality classes for face floors -----------------------------------------------------------------------------


def _hard_items(q_h=1.0):
    """Exact vectors, no noise, so every floor can be worked out by hand. A: 12 copies of a (quality 10), B: 6 copies
    of b (quality 1, hard), C: 12 copies of c (quality 10), and one probe h with no name, quality ``q_h``.
    Scores against A's group: b 0.6, c 0.3, h 0.5. So A's impostors are 12 easy at 0.3 and 6 hard at 0.6.
    A also holds two confirmed pictures that lean to either side of ``a`` (they cancel out: A's average is still ``a``
    exactly). They are poor likenesses (leave-one-out about 0.33), so A's own bar (F5) sits below h's 0.5."""
    vec = lambda *v: np.concatenate([v, np.zeros(DIM - len(v))])  # noqa: E731
    a, b = vec(1), vec(0.6, 0.8)
    c, h = vec(0.3, 0, np.sqrt(0.91)), vec(0.5, 0, 0, np.sqrt(0.75))
    items = [Item(f"a{k:02d}", True, "A", None, a, None, 10.0) for k in range(12)]
    items += [Item(f"t{k}", True, None, "A", vec(0.4) + sign * np.sqrt(0.84) * np.eye(DIM)[5], None, 10.0)
              for k, sign in enumerate((1, -1))]
    items += [Item(f"b{k:02d}", True, "B", None, b, None, 1.0) for k in range(6)]
    items += [Item(f"c{k:02d}", True, "C", None, c, None, 10.0) for k in range(12)]
    items.append(Item("h", True, None, None, h, None, q_h))
    return items


HARDP = Params(fmr=0.34, min_impostors=5)  # 0.34 of 18 scores = 6 may be above the single-class floor


def test_a_hard_impostor_that_clears_the_single_class_floor_does_not_clear_its_own_class_floor():
    res = regroup(_hard_items(), HARDP)
    a = res.face_groups["A"]
    assert (a.floor, a.floor_hard) == (pytest.approx(0.3), pytest.approx(0.6))  # easy and hard impostors apart
    h = res.names["h"]
    assert (h.person, h.reason, h.floor) == (None, "below_floor", pytest.approx(0.6))  # h.a = 0.5 < 0.6
    single = regroup(_hard_items(), replace(HARDP, hard_share=0))
    assert single.names["h"].person == "A"  # one class: the mixed bar (0.46, or 0.3 once B is gone) lets it through


def test_a_class_with_too_few_impostors_falls_back_to_both_classes():
    res = regroup(_hard_items(), replace(OLD, min_impostors=7))  # A has 6 hard impostors, 12 easy ones
    a = res.face_groups["A"]
    both = 0.4 + 2.5758293035489004 * np.sqrt(0.02)  # mean + z * std of all 18 scores (12 at 0.3, 6 at 0.6)
    assert (a.floor, a.floor_hard) == (pytest.approx(0.3), pytest.approx(both))  # the hard bar from all of them
    assert (res.names["h"].reason, res.names["h"].floor) == ("below_floor", pytest.approx(both))


def test_with_too_few_impostors_even_after_the_fallback_a_group_has_no_floor_at_all():
    res = regroup(_hard_items(), Params(min_impostors=19))
    a = res.face_groups["A"]
    assert (a.floor, a.floor_hard) == (None, None) and res.names["h"].reason == "no_floor"


def test_hard_share_zero_reproduces_the_single_class_floors_exactly():
    plain = regroup([replace(i, face_quality=None) for i in _hard_items()], HARDP)
    zero = regroup(_hard_items(), replace(HARDP, hard_share=0))
    assert zero == plain
    m = three_people(26)
    rated = [replace(i, face_quality=float(m.rng.uniform(1, 20))) for i in m.items]
    assert regroup(rated, Params(hard_share=0)) == regroup(m.items, Params(hard_share=0))


def test_a_face_of_unknown_quality_is_easy():
    items = [i if i.sid != "h" else replace(i, face_quality=None) for i in _hard_items()]
    res = regroup(items, HARDP)
    assert res.face_groups["A"].floor_hard == pytest.approx(0.6)  # B is still hard (6 of 30 known)
    assert res.names["h"].person == "A"  # h is judged by the easy bar 0.3


@pytest.mark.parametrize("q", [True, np.True_, float("nan"), float("inf"), "low", [1.0]],
                         ids=["bool", "np-bool", "nan", "inf", "str", "list"])
def test_a_quality_that_is_not_a_finite_real_number_counts_as_unknown(q):
    res = regroup(_hard_items(q), HARDP)
    # unknown = easy: h is judged by 0.3; B alone is the hard class (a bool would be 1.0, nan would blind the cut)
    assert res.names["h"].person == "A" and res.face_groups["A"].floor_hard == pytest.approx(0.6)


def test_a_quality_on_a_picture_without_a_usable_face_takes_no_part_in_the_cut():
    odd = replace(_hard_items()[-1], face=np.full(DIM, np.nan), face_quality=0.001)  # tiny quality, but no face
    res = regroup(_hard_items() + [replace(odd, sid="z")], HARDP)
    assert res.face_groups["A"].floor_hard == pytest.approx(0.6) and res.names["h"].reason == "below_floor"


def test_the_same_items_in_any_order_give_the_same_result_with_qualities():
    items = _hard_items()
    base = regroup(items, HARDP)
    for seed in (1, 2, 3):
        shuffled = list(items)
        np.random.default_rng(seed).shuffle(shuffled)
        assert regroup(shuffled, HARDP) == base


# 15. a pile that two people's confirmed pictures choose is dissolved ----------------------------------------------


def two_peoples_pile(seed=50):
    m = Maker(seed)
    for name in "XY":  # two board names that each hold the same mix of A's and B's faces
        m.add(f"{name}a", "A", 30, weak=name)
        m.add(f"{name}b", "B", 30, weak=name)
    m.add("an", "A", 20, anchor="A")
    m.add("bn", "B", 20, anchor="B")
    m.add("c", "C", 60, weak="C")
    return m


def test_a_pile_chosen_by_two_peoples_confirmed_pictures_is_dissolved():
    m = two_peoples_pile()
    res = m.run()
    assert res.disputes == ()  # no "homed" dispute any more
    assert "X|Y" not in res.face_groups and "A|B" not in res.face_groups  # no group is made from the pile
    assert res.dissolved == (("X|Y", ("A", "B")),)
    for person in "AB":  # each person is served by a group of their own, made from their anchors
        g = res.face_groups[person]
        assert (g.anchor_seeded, g.n_anchor, g.n_members, g.n_weak) == (True, 20, 20, 0)
    # the pile's pictures are in the pool and are named by those two groups: right, and none of them wrong
    mine, theirs = m.ids["Xa"] + m.ids["Ya"], m.ids["Xb"] + m.ids["Yb"]
    got_a, got_b = named(res, mine), named(res, theirs)
    assert got_a.count("A") >= 50 and got_b.count("B") >= 50  # statistical: two groups of 20, so the own bars are rough
    assert "B" not in got_a and "A" not in got_b
    assert res.refuted == () and res.displaced == ()


def test_the_dissolved_result_does_not_depend_on_the_order_of_the_items():
    m = two_peoples_pile()
    base = m.run()
    for seed in (1, 2):
        assert m.run(order=seed) == base


def test_a_person_inside_a_disputed_set_gets_a_group_of_their_own_and_leaves_the_set():
    m = Maker(51)
    m.add("a", "D", 60, weak="A")  # the names A and B both hold D's face: a disputed set nobody settles
    m.add("b", "D", 60, weak="B")
    m.add("an", "E", 20, anchor="A")  # A's confirmed pictures show someone else's face than the pile
    m.add("uE", "E", 6)
    m.add("c", "C", 60, weak="C")
    res = m.run()
    assert res.face_groups["A|B"].n_anchor == 0  # the anchors are never members of a disputed set
    own = res.face_groups["A"]  # a disputed set that contains the name does not count as their group
    assert (own.anchor_seeded, own.n_anchor, own.n_members) == (True, 20, 20)
    mostly(res, m.ids["uE"], "A")
    assert res.dissolved == () and [(a, b) for a, b, _, _ in res.disputes] == [("A", "B")]
    got = reasons(res, m.ids["a"] + m.ids["b"])
    assert set(got) <= {"disputed", "below_floor"} and got.count("disputed") >= 110  # the set's lowest few: no claim


def test_a_person_without_enough_anchors_inside_a_disputed_set_has_anchors_in_no_group():
    m = Maker(52)
    m.add("a", "D", 60, weak="A")
    m.add("b", "D", 60, weak="B")
    one = m.add("an", "E", 2, anchor="A")  # 2 < min_anchors and no weak pictures to add: no group of their own
    m.add("c", "C", 60, weak="C")
    res = m.run()
    assert res.face_groups["A|B"].n_anchor == 0 and "A" not in res.face_groups
    assert named(res, one) == ["A", "A"]  # an anchor still keeps its own name


# 16. the nearest-group guard (F6, B4) ------------------------------------------------------------------------------


def verdict(s, floors, labels, active=None):
    return _verdict("x", np.array(s, dtype=float), floors, active or [True] * len(s), labels, "face")


AB = [("A",), ("B",)]


def test_a_picture_that_clears_only_one_bar_but_is_nearer_to_another_group_is_not_named():
    n = verdict([0.5, 0.6], [0.3, 0.8], AB)  # clears A's bar, scores higher against B, whose bar it misses
    assert (n.person, n.via, n.reason, n.others) == (None, None, "not_nearest", ("A", "B"))
    assert (n.score, n.floor) == (0.5, 0.3)  # those of the cleared group


def test_a_picture_whose_nearest_group_also_clears_is_named_as_before():
    n = verdict([0.5, 0.4], [0.3, 0.8], AB)
    assert (n.person, n.via, n.reason, n.others, n.score, n.floor) == ("A", "face", "named", (), 0.5, 0.3)


def test_a_disputed_set_is_disputed_when_nearest_and_not_nearest_when_it_is_not():
    sets = [("X", "Y"), ("B",)]
    near = verdict([0.9, 0.2], [0.3, 0.8], sets)
    assert (near.person, near.reason, near.others) == (None, "disputed", ("X", "Y"))
    far = verdict([0.5, 0.6], [0.3, 0.8], sets)
    assert (far.reason, far.others) == ("not_nearest", ("X", "Y", "B"))


def test_when_scores_tie_the_lower_group_index_is_the_nearest():
    assert verdict([0.5, 0.5], [0.3, 0.9], AB).reason == "named"  # the cleared group is index 0: it is the nearest
    n = verdict([0.5, 0.5], [0.9, 0.3], AB)  # the cleared group is index 1; index 0 ties and wins
    assert (n.reason, n.others) == ("not_nearest", ("B", "A"))


def test_only_active_groups_count_as_nearest():
    n = verdict([0.5, 0.9, 0.4], [0.3, None, 0.9], [("A",), ("B",), ("C",)], active=[True, False, True])
    assert (n.person, n.reason) == ("A", "named")  # B scores higher but is not a group tonight


def test_ambiguous_and_below_floor_are_unchanged_by_the_guard():
    two = verdict([0.5, 0.6], [0.3, 0.4], AB)
    assert (two.reason, two.others) == ("ambiguous", ("B", "A"))
    none = verdict([0.5, 0.6], [0.7, 0.8], AB)
    assert (none.reason, none.person) == ("below_floor", None)
    nobar = verdict([0.5, 0.6], [0.7, None], AB)
    assert nobar.reason == "no_floor"


def test_the_guard_changes_the_name_but_not_who_is_a_member():
    res = _exact_case(0.6, 0.55)
    p = res.names["p"]
    assert (p.person, p.reason, p.others) == (None, "not_nearest", ("A", "B"))
    assert p.score == pytest.approx(0.5) and p.floor < 0.5  # the cleared group's: p clears A's bar
    # cleaning still keeps p in A (it clears A's bar and nobody else's in round 2): 6 copies + p
    assert [res.face_groups[k].n_members for k in "ABC"] == [9, 6, 6]  # 6 copies + p + the tail


def test_a_picture_that_nobody_else_is_nearer_to_is_named_in_the_same_world():
    res = _exact_case(0.35, 0.2)  # p.a = 0.5 is its highest score
    assert (res.names["p"].person, res.names["p"].reason) == ("A", "named")
    assert [res.face_groups[k].n_members for k in "ABC"] == [9, 6, 6]


def _exact_with_clothes(p_b, p_c, clothes_of_p):
    """The exact face case, every copy also with a clothes vector (e0, e1, e2 of an 8-dim space) and p with
    ``clothes_of_p`` (an index): clothes bars are all 0, so p's clothes name whoever it wears. Every group has its tail
    (_exact_tail): without one the copies score exactly their group's own bar, are not named, and give no examples."""
    a, b, c, p = _exact_vectors(p_b, p_c)
    eye = np.eye(8)
    items = [Item(f"{n}{k}", True, n.upper(), None, v, eye[i])
             for i, (n, v) in enumerate((("a", a), ("b", b), ("c", c))) for k in range(6)]
    items.append(Item("p", True, "A", None, p, eye[clothes_of_p]))
    items += [i for k, (label, v) in enumerate((("A", a), ("B", b), ("C", c))) for i in _exact_tail(v, label, 5 + k)]
    return regroup(items, Params(fmr=0.3, min_impostors=10))


@pytest.mark.parametrize("wears, expect", [(0, "A"), (1, "B"), (2, None)], ids=["A", "B", "C-not-a-choice"])
def test_a_not_nearest_face_may_be_named_by_clothes_only_among_its_own_choices(wears, expect):
    res = _exact_with_clothes(0.6, 0.55, wears)
    p = res.names["p"]
    if expect is None:  # C is not one of the face's candidates (A, B): the face answer stays as it was
        assert (p.person, p.reason, p.others, p.via) == (None, "not_nearest", ("A", "B"), None)
    else:
        assert (p.person, p.via, p.reason) == (expect, "body", "named")


def test_a_faceless_picture_whose_clothes_answer_is_not_nearest_records_that_answer():
    a, b, c, p = _exact_vectors(0.6, 0.55)
    items = [Item(f"{n}{k}", True, None, n.upper(), None, v) for n, v in (("a", a), ("b", b), ("c", c))
             for k in range(6)]  # confirmed pictures with no face: the clothes examples
    items.append(Item("q", True, None, None, None, p))
    q = regroup(items, Params(fmr=0.3, min_impostors=10)).names["q"]
    assert (q.person, q.via, q.reason, q.others) == (None, None, "not_nearest", ("A", "B"))
    assert q.score == pytest.approx(0.5) and q.floor == pytest.approx(0.3)


def test_the_same_items_in_any_order_give_the_same_result_with_the_guard():
    a, b, c, p = _exact_vectors(0.6, 0.55)
    items = [Item(f"{n}{k}", True, n.upper(), None, v, np.eye(8)[i])
             for i, (n, v) in enumerate((("a", a), ("b", b), ("c", c))) for k in range(6)]
    items.append(Item("p", True, "A", None, p, np.eye(8)[1]))
    base = regroup(items, Params(fmr=0.3, min_impostors=10))
    for seed in (1, 2, 3):
        shuffled = list(items)
        np.random.default_rng(seed).shuffle(shuffled)
        assert regroup(shuffled, Params(fmr=0.3, min_impostors=10)) == base


def test_a_face_that_cleared_no_bar_points_at_its_nearest_group_and_clothes_point_nowhere():
    below = verdict([0.5, 0.6], [0.7, 0.8], AB)
    assert (below.reason, below.others, below.score) == ("below_floor", ("B",), 0.6)  # the picture's best score
    nobar = verdict([0.5, 0.6], [0.7, None], AB)
    assert (nobar.reason, nobar.others) == ("no_floor", ("B",))
    assert verdict([0.5, 0.5], [0.9, 0.9], AB).others == ("A",)  # a tie goes to the lower index
    assert verdict([0.5, 0.6], [0.9, 0.9], [("X", "Y"), ("B",)]).others == ("B",)
    by_clothes = _verdict("x", np.array([0.5, 0.6]), [0.7, 0.8], [True, True], AB, "body")
    assert (by_clothes.reason, by_clothes.others) == ("below_floor", ())  # clothes keep no pointer


# 17. the own bar: no forced names (owner 2026-12-21) ----------------------------------------------------------------
#
# Exact worlds. A picture of a person sits at cosine ``c`` from that person's axis and the rest of it on a noise axis of
# its own, so two people share nothing (every impostor score is exactly 0 and every floor is 0) and the leave-one-out
# score of a member can be worked out with plain arithmetic (_own_loo). The floor is then no obstacle and the own bar
# alone decides what is named.

CS_A = [0.95, 0.93, 0.91, 0.89, 0.87, 0.85, 0.83, 0.81, 0.79, 0.77]
OWNP = Params(min_impostors=5)  # groups of 10: every group has 20 impostor scores


class _OwnWorld:
    def __init__(self):
        self.items, self.k = [], 10  # axes 0, 1, 2 are the people; axes from 10 up are one noise axis per picture

    def add(self, tag, axis, cs, *, weak=None, anchor=None, quality=None, also=None, probe=True, unlisted=False,
            body=None):
        """Pictures at the cosines ``cs`` from person axis ``axis``; ``also`` adds a fixed share of other axes."""
        sids = []
        for j, c in enumerate(cs):
            v = np.zeros(DIM)
            v[axis] = c
            for ax, x in (also or {}).items():
                v[ax] = x
            v[self.k] = np.sqrt(1 - sum(x * x for x in v[:10]))
            self.k += 1
            q = quality[j] if isinstance(quality, list) else quality
            b = None if body is None else CLOTHES[body]
            self.items.append(Item(f"{tag}{j:02d}", probe, weak, anchor, v, b, q, unlisted))
            sids.append(f"{tag}{j:02d}")
        return sids


def _own_loo(cs):
    """Each picture's score against the others' centroid: c_i * S / sqrt(S**2 + sum of the others' s_j**2), with S the
    others' sum of c_j (the noise axes are all different, so they add up in squares)."""
    cs = np.asarray(cs, float)
    s2 = 1 - cs**2
    S, N = cs.sum() - cs, s2.sum() - s2
    return cs * S / np.sqrt(S**2 + N)


def _own_probe(c, cs):
    """The score of a new picture at cosine c against the centroid of the whole group ``cs``."""
    cs = np.asarray(cs, float)
    return float(c * cs.sum() / np.sqrt(cs.sum() ** 2 + (1 - cs**2).sum()))


def _own_bar(cs, share=0.05):
    return float(np.quantile(_own_loo(cs), share))


def _own_abc(cs_a=CS_A):
    """A with the spread ``cs_a`` (board name A), B and C: 10 tight pictures each."""
    w = _OwnWorld()
    if cs_a:
        w.add("a", 0, cs_a, weak="A")
    w.add("b", 1, [0.9] * 10, weak="B")
    w.add("c", 2, [0.9] * 10, weak="C")
    return w


def test_a_face_that_clears_the_impostor_floor_but_not_the_own_bar_is_not_named():
    w = _own_abc()
    w.add("lo", 0, [0.5])  # looks somewhat like A, and like nobody else
    own = _own_bar(CS_A)
    assert 0 < _own_probe(0.5, CS_A) < own  # above A's floor (0: nobody else looks like A), below A's own pictures
    res = regroup(w.items, OWNP)
    a = res.face_groups["A"]
    assert a.floor == pytest.approx(0, abs=1e-9) and a.n_members == 10
    n = res.names["lo00"]
    assert (n.person, n.reason, n.others) == (None, "below_floor", ("A",))  # where it points, as any unnamed face
    assert n.floor == pytest.approx(own) and n.score == pytest.approx(_own_probe(0.5, CS_A))


def test_a_new_picture_that_looks_like_the_person_the_way_their_own_pictures_do_is_still_named():
    w = _own_abc()
    w.add("hi", 0, [0.92])
    own = _own_bar(CS_A)
    assert _own_probe(0.92, CS_A) > own
    n = regroup(w.items, OWNP).names["hi00"]
    assert (n.person, n.via, n.reason) == ("A", "face", "named")
    assert n.floor == pytest.approx(own)  # the name was judged by the own bar, not by the floor of 0


def test_the_own_bar_never_lowers_a_bar_where_the_impostor_floor_is_higher_the_floor_is_the_naming_bar():
    w = _OwnWorld()
    cs = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.5, 0.45]  # A's confirmed pictures: some of them poor
    w.add("a", 0, cs, anchor="A")  # an anchor is never cleaned out, however low it scores
    for tag, axis in (("b", 1), ("c", 2)):  # B and C look partly like A: every one of them scores 0.6 * (A's pull)
        w.add(tag, axis, [0.7] * 10, weak=tag.upper(), also={0: 0.6})
    w.add("mid", 0, [0.55])
    w.add("hi", 0, [0.8])
    res = regroup(w.items, OWNP)
    a = res.face_groups["A"]
    impostor = 0.6 * _own_probe(1.0, cs)
    assert a.own_bar == pytest.approx(_own_bar(cs)) and a.floor == pytest.approx(impostor)
    assert a.own_bar < a.floor  # the own bar sits below the floor here
    assert (a.anchor_seeded, a.n_members) == (True, 10)
    mid = res.names["mid00"]  # above the own bar (0.45), below the floor (0.57): not named
    assert _own_bar(cs) < _own_probe(0.55, cs) < impostor
    assert (mid.person, mid.reason) == (None, "below_floor") and mid.floor == pytest.approx(impostor)
    hi = res.names["hi00"]
    assert (hi.person, hi.reason) == ("A", "named") and hi.floor == pytest.approx(impostor)


def _own_classes():
    """A with 8 easy pictures (quality 10) and 6 hard ones (quality 1, a worse likeness); B and C easy."""
    ce, ch = [0.95, 0.93, 0.91, 0.89, 0.87, 0.85, 0.83, 0.81], [0.7, 0.66, 0.62, 0.58, 0.54, 0.5]
    w = _OwnWorld()
    w.add("a", 0, ce, weak="A", quality=10.0)
    w.add("h", 0, ch, weak="A", quality=1.0)
    w.add("b", 1, [0.9] * 10, weak="B", quality=10.0)
    w.add("c", 2, [0.9] * 10, weak="C", quality=10.0)
    return w, ce + ch


def test_a_hard_picture_is_judged_by_the_hard_own_bar_and_an_easy_one_by_the_easy_own_bar():
    w, cs = _own_classes()
    w.add("ph", 0, [0.65], quality=1.0)  # hard, a likeness of 0.63
    w.add("pe", 0, [0.65], quality=10.0)  # easy, the same likeness
    w.add("pl", 0, [0.45], quality=1.0)  # hard and worse than A's hardest own pictures
    w.add("pg", 0, [0.9], quality=10.0)  # easy and as good as A's easy ones
    loo = _own_loo(cs)
    own_e, own_h = float(np.quantile(loo[:8], 0.05)), float(np.quantile(loo[8:], 0.05))
    assert _own_probe(0.45, cs) < own_h < _own_probe(0.65, cs) < own_e < _own_probe(0.9, cs)
    res = regroup(w.items, OWNP)
    assert [res.names[s].person for s in ("ph00", "pe00", "pl00", "pg00")] == ["A", None, None, "A"]
    assert res.names["ph00"].floor == pytest.approx(own_h) and res.names["pe00"].floor == pytest.approx(own_e)
    assert res.names["pl00"].floor == pytest.approx(own_h) and res.names["pl00"].reason == "below_floor"
    a = res.face_groups["A"]
    assert (a.own_bar, a.own_bar_hard) == (pytest.approx(own_e), pytest.approx(own_h)) and a.n_members == 14


def test_a_class_with_fewer_than_min_core_members_uses_the_whole_groups_pictures_for_its_own_bar():
    ce, ch = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55], [0.9, 0.88, 0.86]  # 3 hard members < min_core = 5
    w = _OwnWorld()
    w.add("a", 0, ce, weak="A", quality=10.0)
    w.add("h", 0, ch, weak="A", quality=1.0)
    w.add("b", 1, [0.9] * 10, weak="B", quality=10.0)
    w.add("c", 2, [0.9] * 10, weak="C", quality=10.0)
    w.add("ph", 0, [0.7], quality=1.0)
    loo = _own_loo(ce + ch)
    whole, alone = float(np.quantile(loo, 0.05)), float(np.quantile(loo[9:], 0.05))
    assert whole < _own_probe(0.7, ce + ch) < alone  # the three hard members alone would give a bar above the probe
    res = regroup(w.items, OWNP)
    n = res.names["ph00"]
    assert (n.person, n.reason) == ("A", "named") and n.floor == pytest.approx(whole)
    a = res.face_groups["A"]
    assert a.own_bar == pytest.approx(float(np.quantile(loo[:9], 0.05))) and a.own_bar_hard == pytest.approx(whole)


def test_a_group_of_three_confirmed_pictures_gets_its_own_bar_from_those_three():
    w = _own_abc(cs_a=None)  # A is made from three confirmed pictures only: min_anchors = 3 keeps it alive (< min_core)
    cs = [0.6, 0.8, 1.0]  # leave-one-out: 1.08/sqrt(3.6), 1.28/sqrt(3.2), 1.4/sqrt(2.96) = 0.5692, 0.7155, 0.8137
    w.add("an", 0, cs, anchor="A")
    w.add("lo", 0, [0.5])  # a likeness of 0.46: above A's floor (0), under the three's own scores
    w.add("hi", 0, [0.95])  # a likeness of 0.88, like theirs
    own = 0.5692099788 + 0.1 * (0.7155417528 - 0.5692099788)  # the 5% quantile of three: 0.1 up the lowest two
    assert _own_bar(cs) == pytest.approx(own, abs=1e-9) and _own_probe(0.5, cs) < own < _own_probe(0.95, cs)
    res = regroup(w.items, OWNP)
    a = res.face_groups["A"]
    assert (a.anchor_seeded, a.active, a.n_members) == (True, True, 3)
    lo, hi = res.names["lo00"], res.names["hi00"]
    assert (lo.person, lo.reason, lo.others) == (None, "below_floor", ("A",))
    assert lo.floor == pytest.approx(own)
    assert (hi.person, hi.reason) == ("A", "named") and hi.floor == pytest.approx(own)
    assert a.own_bar == pytest.approx(own) and a.own_bar_hard == pytest.approx(own)  # no hard member: the whole group


def test_a_group_with_a_single_member_has_no_own_bar_and_names_nothing():
    w = _own_abc(cs_a=None)
    w.add("an", 0, [0.9], anchor="A")  # one confirmed picture: min_anchors = 1 keeps the group active
    w.add("p", 0, [0.9])  # a clear likeness of that one picture
    res = regroup(w.items, replace(OWNP, min_anchors=1))
    a = res.face_groups["A"]
    assert (a.anchor_seeded, a.active, a.n_members) == (True, True, 1)
    assert a.floor is not None and (a.own_bar, a.own_bar_hard) == (None, None)  # a floor, but nothing to measure by
    n = res.names["p00"]  # a group whose own pictures cannot say what "looks like this person" means gives no name
    assert (n.person, n.reason, n.floor, n.others) == (None, "no_floor", None, ("A",))


def test_a_group_without_a_floor_still_names_nothing_whatever_its_own_bar():
    w = _OwnWorld()
    cs = CS_A + [0.8, 0.8]
    w.add("a", 0, cs, weak="A")
    w.add("b", 1, [0.9] * 6, weak="B")  # A's impostors: B's 6 scores, below min_impostors = 7
    w.add("p", 0, [0.9])
    assert _own_probe(0.9, cs) > _own_bar(cs)  # the picture would clear A's own bar
    res = regroup(w.items, Params(min_impostors=7))
    a, b = res.face_groups["A"], res.face_groups["B"]
    assert a.floor is None and b.floor is not None and a.own_bar is not None
    n = res.names["p00"]
    assert (n.person, n.reason, n.floor, n.others) == (None, "no_floor", None, ("A",))


def test_the_group_report_carries_the_own_bars_and_leaves_the_floors_and_coverage_as_they_were():
    w = _OwnWorld()
    w.add("a", 0, [0.6, 0.8, 1.0], weak="A")  # leave-one-out: 1.08/sqrt(3.6), 1.28/sqrt(3.2), 1.4/sqrt(2.96)
    w.add("b", 1, [0.9] * 10, weak="B")
    w.add("c", 2, [0.9] * 10, weak="C")
    res = regroup(w.items, Params(min_core=3, min_impostors=5))
    a = res.face_groups["A"]
    by_hand = 0.5692099788 + 0.1 * (0.7155417528 - 0.5692099788)  # the 5% quantile: 0.1 of the way up the lowest two
    assert by_hand == pytest.approx(0.5838431562, abs=1e-9) and a.own_bar == pytest.approx(by_hand, abs=1e-9)
    assert a.own_bar_hard == pytest.approx(a.own_bar)  # no hard member: the whole group's bar
    assert a.floor == pytest.approx(0, abs=1e-9) and a.floor_hard == pytest.approx(0, abs=1e-9)
    assert a.coverage == 1.0  # against the floor, not the own bar (that would leave the lowest member out)


def test_clothes_groups_have_no_own_bar():
    res = with_clothes().run()
    assert res.body_groups and all(g.own_bar is None and g.own_bar_hard is None for g in res.body_groups.values())
    assert all(g.own_bar is not None for g in res.face_groups.values())


def test_own_share_is_a_quantile_below_the_middle_and_there_is_no_value_that_turns_it_off():
    assert Params().own_share == 0.05
    Params(own_share=0.01), Params(own_share=0.49)
    for bad in (0, -0.1, 0.5, 1.0, float("nan")):
        with pytest.raises(ValueError, match="own_share"):
            Params(own_share=bad)


def test_the_same_items_in_any_order_give_the_same_result_with_the_own_bar():
    w, _ = _own_classes()
    w.add("lo", 0, [0.5], quality=10.0)
    w.add("ph", 0, [0.65], quality=1.0)
    base = regroup(w.items, OWNP)
    assert base.names["lo00"].person is None and base.names["ph00"].person == "A"  # the own bar is deciding here
    for seed in (1, 2, 3):
        shuffled = list(w.items)
        np.random.default_rng(seed).shuffle(shuffled)
        assert regroup(shuffled, OWNP) == base


def test_cleaning_is_not_judged_by_the_own_bar_only_the_final_names_are():
    m = Maker(70)
    loose = dict(a_c=0.5, a_i=0.8, a_n=1.2)
    for p in "ABC":
        m.add(p, p, 40, weak=p, weights=loose)
    m.add("x", "D", 10, weak="A", weights=STRANGER)  # strangers under A's name: cleaning takes them out
    res = m.run(OLD)
    # pinned from the run before the own bar existed: the members of each group after cleaning, and the rounds
    assert [res.face_groups[p].n_members for p in "ABC"] == [40, 40, 40]
    assert res.rounds == 4


# F7: the last check, against pictures a human said are not on the list ---------------------------------------------
# The exact worlds again. LOOKALIKE with cosine 0.8 to A's axis is somebody who is not on the list and looks like A:
# that much of A and 0.5 of their own.

LOOKALIKE = {3: 0.5}


def _checked_world(bodies=False):
    """A, B and C with 10 human-checked pictures each (anchors): A's spread as CS_A, B's and C's all at 0.9."""
    w = _OwnWorld()
    for tag, axis, cs in (("a", 0, CS_A), ("b", 1, [0.9] * 10), ("c", 2, [0.9] * 10)):
        w.add(tag, axis, cs, anchor=tag.upper(), body=tag.upper() if bodies else None)
    return w


def _mark(w, tag, axis, cs, also=None):
    """Pictures a human said show nobody on the list; they ask for no answer."""
    return w.add(tag, axis, cs, also=also, probe=False, unlisted=True)


def test_a_face_nearer_to_marked_pictures_than_to_the_persons_own_is_refused_and_keeps_score_and_floor():
    w = _checked_world()
    w.add("x", 0, [0.8], also=LOOKALIKE)
    before = regroup(w.items, OWNP).names["x00"]
    assert (before.person, before.via, before.reason, before.lead) == ("A", "face", "named", None)
    _mark(w, "u", 0, [0.8] * 3, also=LOOKALIKE)
    _mark(w, "far", 4, [0.9])  # like nobody: only the nearest three of the marked pictures count
    res = regroup(w.items, OWNP)
    n = res.names["x00"]
    assert (n.person, n.via, n.reason, n.others) == (None, None, "not_listed", ("A",))
    assert (n.score, n.floor) == (before.score, before.floor)
    # the nearest three own pictures: cosines .95 .93 .91, times its own .8; the nearest three marked: .8*.8 + .5*.5
    assert n.lead == pytest.approx(0.8 * 0.93 - 0.89)
    assert res.face_groups["A"].lead_bar == 0.0 and res.n_unlisted == 4
    assert res.face_groups["B"].lead_bar is None  # no face name of B: nothing compared


def test_a_face_like_the_persons_own_pictures_keeps_its_name_with_marked_pictures_around():
    w = _checked_world()
    w.add("hi", 0, [0.92])
    _mark(w, "u", 0, [0.8] * 3, also=LOOKALIKE)
    n = regroup(w.items, OWNP).names["hi00"]
    assert (n.person, n.via, n.reason, n.others) == ("A", "face", "named", ())
    assert n.lead == pytest.approx(0.92 * 0.93 - 0.92 * 0.8)


def test_a_person_whose_own_pictures_are_near_marked_ones_gets_a_bar_below_zero_and_keeps_the_names():
    w = _checked_world()
    sids = w.add("p", 0, [0.92, 0.9, 0.88, 0.86])
    _mark(w, "u", 0, [0.95] * 3)  # A was marked "not on the list" before being registered
    res = regroup(w.items, OWNP)
    assert [res.names[s].person for s in sids] == ["A"] * 4
    assert all(res.names[s].lead < 0 for s in sids)  # a bar of 0 would refuse every one
    # the own pictures' leads, lowest first: .95 * (.91 - .95) = -.038, then .93 * (2.75/3 - .95) = -.031; the 10%
    # quantile of ten is 0.9 of the way from the lowest to the next
    assert res.face_groups["A"].lead_bar == pytest.approx(-0.038 + 0.9 * 0.007)


def test_a_face_with_a_lead_above_zero_is_kept_though_every_own_picture_leads_by_more():
    w = _checked_world()
    w.add("p", 0, [0.8], also={3: 0.15})  # a little like the look-alike
    _mark(w, "u", 0, [0.8] * 3, also=LOOKALIKE)
    res = regroup(w.items, OWNP)
    n = res.names["p00"]
    assert n.lead == pytest.approx(0.8 * 0.93 - (0.64 + 0.5 * 0.15))  # 0.029
    own = [c * (np.mean(sorted(CS_A[:i] + CS_A[i + 1:])[-3:]) - 0.8) for i, c in enumerate(CS_A)]
    assert 0 < n.lead < min(own)
    assert (n.person, n.reason, res.face_groups["A"].lead_bar) == ("A", "named", 0.0)


def test_a_face_leading_by_exactly_the_bar_is_kept_and_one_leading_by_less_is_refused():
    """3-4-5 vectors, so two pictures of the same make have the same similarities to the last bit."""
    axis_of_its_own = iter(range(10, DIM))

    def pic(sid, axis, along, across, **kw):
        v = np.zeros(DIM)
        v[axis], v[next(axis_of_its_own)] = along, across
        return Item(sid, kw.get("probe", True), None, kw.get("anchor"), v, None, unlisted=kw.get("unlisted", False))

    items = [pic(f"{p}{i}", axis, 3, 4, anchor=p) for axis, p in enumerate("AB") for i in range(10)]
    items += [pic(f"u{i}", 1, 4, 3, probe=False, unlisted=True) for i in range(3)]  # B was once marked
    items += [pic("same", 1, 3, 4), pic("under", 1, 4, 3)]
    res = regroup(items, OWNP)
    bar = res.face_groups["B"].lead_bar
    assert bar == pytest.approx(0.6 * 0.6 - 0.6 * 0.8)
    same, under = res.names["same"], res.names["under"]
    assert same.lead == bar and (same.person, same.reason) == ("B", "named")
    assert under.lead == pytest.approx(0.8 * 0.6 - 0.8 * 0.8) and under.lead < bar
    assert (under.person, under.reason, under.others) == (None, "not_listed", ("B",))


def test_each_persons_bar_is_measured_on_that_persons_own_pictures():
    w = _checked_world()
    w.add("pa", 0, [0.9])
    w.add("pb", 1, [0.9])
    _mark(w, "ua", 0, [0.95] * 3)
    _mark(w, "ub", 1, [0.95] * 3)
    res = regroup(w.items, OWNP)
    assert res.face_groups["A"].lead_bar == pytest.approx(-0.038 + 0.9 * 0.007)
    assert res.face_groups["B"].lead_bar == pytest.approx(0.9 * (0.9 - 0.95))


def test_a_refused_face_is_not_named_by_clothes_and_every_other_answer_is_as_without_the_check():
    w = _checked_world(bodies=True)
    w.add("x", 0, [0.8], also=LOOKALIKE, body="A")
    w.add("hi", 0, [0.92], body="A")
    w.add("lo", 0, [0.5], body="A")  # under A's own bar: the clothes may name it
    w.add("pb", 1, [0.92], body="B")
    w.items.append(Item("nf", True, None, None, None, CLOTHES["A"]))  # no face at all
    base = regroup(w.items, OWNP)
    assert base.names["lo00"].via == base.names["nf"].via == "body"  # the clothes are at work
    _mark(w, "u", 0, [0.8] * 3, also=LOOKALIKE)
    res = regroup(w.items, OWNP)
    x = res.names["x00"]
    assert (x.person, x.via, x.reason) == (None, None, "not_listed")
    assert res.body_groups == base.body_groups  # the refused face had already taught the clothes

    def rest(r):
        return {s: replace(n, lead=None) for s, n in r.names.items() if s != "x00"}
    assert rest(res) == rest(base)
    assert {s for s, n in res.names.items() if n.lead is not None} == {"x00", "hi00", "pb00"}


def test_marked_non_probes_change_no_group_report_but_the_lead_bar_and_get_no_answer():
    w = _OwnWorld()
    w.add("a", 0, CS_A, anchor="A", quality=list(range(1, 11)))
    w.add("b", 1, [0.9] * 10, anchor="B", quality=list(range(11, 21)))
    w.add("c", 2, [0.9] * 10, anchor="C", quality=list(range(21, 31)))
    w.add("hi", 0, [0.92], quality=20.0)
    base = regroup(w.items, OWNP)
    # a weak name and a very unclear face: either would move a group or the quality cut, if these took part
    marks = w.add("u", 0, [0.8] * 10, also=LOOKALIKE, weak="A", quality=0.5, probe=False, unlisted=True)
    res = regroup(w.items, OWNP)
    assert res.n_unlisted == 10 and res.face_groups["A"].lead_bar is not None
    assert {k: replace(g, lead_bar=None) for k, g in res.face_groups.items()} == base.face_groups
    assert not set(marks) & set(res.names)


def test_with_fewer_marked_faces_than_unlisted_topk_nothing_is_compared():
    w = _checked_world()
    w.add("x", 0, [0.8], also=LOOKALIKE)
    _mark(w, "u", 0, [0.8] * 2, also=LOOKALIKE)
    res = regroup(w.items, OWNP)
    n = res.names["x00"]
    assert (n.person, n.reason, n.lead) == ("A", "named", None)
    assert (res.face_groups["A"].lead_bar, res.n_unlisted) == (None, 2)
    assert regroup(w.items, replace(OWNP, unlisted_topk=2)).names["x00"].reason == "not_listed"


@pytest.mark.parametrize("pictures, expect", [(1, ("A", "named", None)), (2, (None, "not_listed", 0.0))])
def test_a_person_is_compared_only_with_two_own_checked_pictures_or_more(pictures, expect):
    w = _own_abc()  # weak names, so that one checked picture is enough for a group
    w.add("an", 0, [0.9] * pictures, anchor="A")
    w.add("x", 0, [0.8], also=LOOKALIKE)
    _mark(w, "u", 0, [0.8] * 3, also=LOOKALIKE)
    res = regroup(w.items, OWNP)
    n = res.names["x00"]
    assert (n.person, n.reason, res.face_groups["A"].lead_bar) == expect
    assert (n.lead is None) == (pictures == 1)


def test_a_marked_probe_is_answered_and_not_compared_with_itself():
    w = _checked_world()
    w.add("x", 0, [0.8], also=LOOKALIKE, unlisted=True)
    _mark(w, "u", 0, [0.8] * 3, also=LOOKALIKE)
    res = regroup(w.items, OWNP)
    n = res.names["x00"]
    assert res.n_unlisted == 4 and (n.person, n.reason) == (None, "not_listed")
    assert n.lead == pytest.approx(0.8 * 0.93 - 0.89)  # with itself among them the nearest three would mean 0.927


def test_the_mark_on_a_picture_with_a_humans_name_is_ignored():
    w = _checked_world()
    w.add("x", 0, [0.8], also=LOOKALIKE)
    _mark(w, "u", 0, [0.8] * 3, also=LOOKALIKE)
    plain = [replace(it, probe=False) if it.anchor is not None else it for it in w.items]
    marked = [replace(it, unlisted=True) if it.anchor is not None else it for it in plain]
    res = regroup(marked, OWNP)
    assert res == regroup(plain, OWNP)
    assert (res.n_unlisted, res.face_groups["A"].n_anchor, res.names["x00"].reason) == (3, 10, "not_listed")


def test_marked_pictures_without_a_usable_face_are_not_compared_with():
    w = _checked_world()
    w.add("x", 0, [0.8], also=LOOKALIKE)
    _mark(w, "u", 0, [0.8] * 2, also=LOOKALIKE)
    bad = [None, np.full(DIM, np.nan), np.zeros(DIM), np.array([]), np.ones((4, 4))]
    w.items += [Item(f"bad{k}", False, None, None, v, None, unlisted=True) for k, v in enumerate(bad)]
    res = regroup(w.items, OWNP)
    assert res.n_unlisted == 2 and res.names["x00"].reason == "named"
    _mark(w, "third", 0, [0.8], also=LOOKALIKE)
    res = regroup(w.items, OWNP)
    assert res.n_unlisted == 3 and res.names["x00"].reason == "not_listed"


def test_the_check_gives_the_same_result_for_any_order_of_the_items_and_any_block_size(monkeypatch):
    w = _checked_world()
    w.add("hi", 0, [0.92, 0.9, 0.88])
    w.add("p", 1, [0.92])
    w.add("x", 0, [0.8], also=LOOKALIKE, unlisted=True)  # the fourth of A's face names: in the second block of three
    _mark(w, "u", 0, [0.8] * 3, also=LOOKALIKE)
    _mark(w, "v", 1, [0.95] * 3)

    def said(r):
        return {s: (n.person, n.reason) for s, n in r.names.items()}

    def leads(r):
        return {s: n.lead for s, n in r.names.items() if n.lead is not None}

    def bars(r):
        return {k: g.lead_bar for k, g in r.face_groups.items() if g.lead_bar is not None}

    base = regroup(w.items, OWNP)
    assert {n.reason for n in base.names.values()} >= {"named", "not_listed"} and set(bars(base)) == {"A", "B"}
    for block in (3, 512):
        monkeypatch.setattr("vbb_reid_server.regroup.BLOCK", block)
        for seed in (1, 2, 3):
            shuffled = list(w.items)
            np.random.default_rng(seed).shuffle(shuffled)
            res = regroup(shuffled, OWNP)
            assert said(res) == said(base)
            assert leads(res) == pytest.approx(leads(base)) and bars(res) == pytest.approx(bars(base))
