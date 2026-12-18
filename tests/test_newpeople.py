"""Possible unregistered people (docs/DESIGN_nightly_regroup.md, "New people (preview, #149)").

Synthetic vectors with exact geometry, so every bar can be worked out by hand and the tests do not depend on luck:

- A listed person's picture is ``c*COMMON + t*IDENTITY + w*PRIVATE`` (``c2 + t2 + w2 = 1``). Two pictures of one listed
  person look ``D = c2 + t2`` alike, two pictures of different listed people look ``c2`` alike. With 12 clear pictures
  per person (the defaults here, c2 = 0.4, t2 = 0.1) that gives: pair bar 0.4, join bar about 0.677 (a picture against
  its own group without itself), gate about 0.544 (a picture against the nearest other group). See ``hand_bars``.
- An unlisted person's picture is ``sqrt(a)*IDENTITY + sqrt(1-a)*PRIVATE``: two of them look ``a`` alike (0.8 unless
  said), pictures of different unlisted people look 0 alike, and they look exactly 0 like any listed person (the
  dimensions do not overlap), which is far below the gate.
- ``PRIVATE`` is a dimension that only one picture has, so no noise and no random numbers are needed.

``Faces.all()`` pads each day with named filler faces of low quality so that exactly the pictures a test calls "clear"
are the clearest third of the day (clear_share 1/3): with H clear and L low known qualities the cut falls between them
when L = 2H (checked by hand: the cut sits a third of the way from the highest low to the lowest clear).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from vbb_reid_server.newpeople import Face, Params, Stranger, _average_linkage, assign, discover, unknown

DIM = 4000
COMMON = 0  # listed people share this dimension
IDENTITY = 1  # listed person p has dimension 1 + p
OUTSIDE = 10  # unlisted person u has dimension 10 + u
PLANE = 20  # blobs live in the plane of dimensions 20 and 21
PRIVATE = 100  # from here every picture has a dimension of its own
SPARE = 3000  # filler faces
FREE = 3900  # a dimension nobody uses
PERSONS = ("pA", "pB", "pC", "pD")


def unit(v):
    return v / np.linalg.norm(v)


def _known(q) -> bool:
    return isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(q)


class Faces:
    """The faces of one test. ``quality``: "clear" (a new high number), "low" (a new low number), a number, None or any
    other value as it is, or a list of those, one per vector. Any other field may be a list too, one per vector."""

    def __init__(self, c2=0.4, t2=0.1):
        self.c2, self.t2 = c2, t2
        self.faces: list[Face] = []
        self._next = PRIVATE
        self._serial = 0

    def _private(self) -> int:
        d = self._next
        self._next += 1
        assert d < SPARE, "this test used up its private dimensions"
        return d

    def listed_vec(self, p, c2=None, t2=None):
        c2, t2 = self.c2 if c2 is None else c2, self.t2 if t2 is None else t2
        v = np.zeros(DIM)
        v[COMMON], v[IDENTITY + p], v[self._private()] = math.sqrt(c2), math.sqrt(t2), math.sqrt(1 - c2 - t2)
        return v

    def outside_vec(self, who, alpha=0.8):
        v = np.zeros(DIM)
        v[OUTSIDE + who], v[self._private()] = math.sqrt(alpha), math.sqrt(1 - alpha)
        return v

    def plane_vec(self, centre, alpha=0.8):
        v = np.zeros(DIM)
        v[PLANE], v[PLANE + 1] = math.sqrt(alpha) * centre[0], math.sqrt(alpha) * centre[1]
        v[self._private()] = math.sqrt(1 - alpha)
        return v

    def like_vec(self, p):
        """A picture of listed person p who looks less like the common face than the person's usual pictures, so that
        it scores 0.35 against the other people's centroids (the gate there is 0.44): an unnamed picture of someone the
        labeler did not name tonight. Two of them look 0.85 alike."""
        v = np.zeros(DIM)
        v[COMMON], v[IDENTITY + p], v[self._private()] = 0.5, math.sqrt(0.6), math.sqrt(0.15)
        return v

    def centre_vec(self, centre, alpha=0.8):
        """Like plane_vec, for a centre with any number of values (dimensions 20, 21, 22 ...)."""
        v = np.zeros(DIM)
        for k, x in enumerate(centre):
            v[PLANE + k] = math.sqrt(alpha) * x
        v[self._private()] = math.sqrt(1 - alpha)
        return v

    def add(self, day, tag, vecs, quality="clear", **fields) -> list[str]:
        sids = []
        for k, v in enumerate(vecs):
            q = quality[k] if isinstance(quality, list) else quality
            if isinstance(q, str) and q in ("clear", "low"):
                self._serial += 1
                q = (100.0 if q == "clear" else 1.0) + 0.001 * self._serial
            kw = {name: (val[k] if isinstance(val, list) else val) for name, val in fields.items()}
            sid = f"{day}-{tag}{k:03d}"
            self.faces.append(Face(sid, day, v, q, **kw))
            sids.append(sid)
        return sids

    def all(self) -> list[Face]:
        """The faces plus the fillers that put the cut of every day between its low and its clear qualities."""
        out = list(self.faces)
        spare = SPARE
        for day in sorted({f.day for f in self.faces}):
            known = [f.quality for f in self.faces if f.day == day and _known(f.quality)]
            high = sum(1 for q in known if q >= 100)
            low = len(known) - high
            if high == 0:
                continue
            assert low <= 2 * high, f"test setup: {low} low qualities against {high} clear ones on {day}"
            for k in range(2 * high - low):
                v = np.zeros(DIM)
                v[spare] = 1.0
                spare += 1
                out.append(Face(f"{day}-fill{k:03d}", day, v, 50.0, named=True))
        return out


def add_listed(fx, day, persons=PERSONS, n=12, **kw):
    """n clear pictures per listed person, named by face. Returns {person: sids}."""
    return {who: fx.add(day, f"{who}-", [fx.listed_vec(p, **kw) for _ in range(n)], listed=who, named=True)
            for p, who in enumerate(persons)}


def hand_bars(n, c2, t2):
    """(gate, pair, join) when every listed person has n clear pictures and all pictures of one person look D alike.
    Group sum S has |S|^2 = n + n(n-1)D. A member against the rest of its group: (n-1)D / sqrt((n-1) + (n-1)(n-2)D).
    A member against another group: n*c2 / |S|."""
    d = c2 + t2
    own = (n - 1) * d / math.sqrt((n - 1) + (n - 1) * (n - 2) * d)
    gate = n * c2 / math.sqrt(n + n * (n - 1) * d)
    return gate, c2, own


def in_groups(res):
    return {s for g in res.groups for s in g.seeds + g.grown}


def mean_pairwise(vecs):
    M = np.stack([unit(v) for v in vecs])
    n = len(M)
    return (float((M @ M.T).sum()) - n) / (n * (n - 1))


def vec_of(faces):
    return {f.sid: f.vec for f in faces}


# 0. the setup is what the docstring says -----------------------------------------------------------------------------


def test_the_hand_worked_bars_match_the_listed_world_the_other_tests_rely_on():
    fx = Faces()
    add_listed(fx, "d1")
    night = discover(fx.all()).nights[0]
    gate, pair, join = hand_bars(12, 0.4, 0.1)
    assert (night.status, night.listed_people) == ("used", 4)
    assert night.gate == pytest.approx(gate, abs=1e-9)
    assert night.pair == pytest.approx(pair, abs=1e-9)
    assert night.join == pytest.approx(join, abs=1e-9)
    assert (round(gate, 2), pair, round(join, 2)) == (0.54, 0.4, 0.68)


# 1. one unlisted person ---------------------------------------------------------------------------------------------


def test_an_unlisted_persons_clear_pictures_form_one_group_and_no_listed_picture_is_a_seed_or_grown():
    fx = Faces()
    listed = add_listed(fx, "d1")
    u0 = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(20)])
    # unnamed pictures of a listed person: six clear ones (alike enough to form a group if they were candidates) and
    # three that are not clear
    like_clear = fx.add("d1", "likeA-", [fx.listed_vec(0) for _ in range(6)])
    like_low = fx.add("d1", "likeB-", [fx.listed_vec(1) for _ in range(3)], quality="low")
    res = discover(fx.all())
    assert len(res.groups) == 1
    assert set(res.groups[0].seeds) == set(u0) and len(res.groups[0].seeds) == 20
    assert res.groups[0].grown == ()
    named = {s for sids in listed.values() for s in sids}
    assert not (in_groups(res) & (named | set(like_clear) | set(like_low)))
    assert res.nights[0].candidates == 20 and res.candidates == 20 and res.dropped == 0


def test_the_pictures_of_two_unlisted_people_come_out_as_two_groups():
    fx = Faces()
    add_listed(fx, "d1")
    u0 = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(8)])
    u1 = fx.add("d1", "u1-", [fx.outside_vec(1) for _ in range(7)])
    res = discover(fx.all())
    assert {frozenset(g.seeds) for g in res.groups} == {frozenset(u0), frozenset(u1)}


def test_a_cluster_smaller_than_min_group_is_not_a_group_and_a_smaller_min_group_makes_it_one():
    fx = Faces()
    add_listed(fx, "d1")
    four = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(4)])
    faces = fx.all()
    res = discover(faces)
    assert res.groups == () and res.candidates == 4
    res = discover(faces, Params(min_group=4))
    assert [set(g.seeds) for g in res.groups] == [set(four)]


# 2. average linkage does not chain ----------------------------------------------------------------------------------


def test_a_chain_of_blobs_each_above_the_pair_bar_to_the_next_does_not_come_out_as_one_group():
    fx = Faces()
    add_listed(fx, "d1")
    # the blob centres: A.B = 0.6, B.C = 0.6, A.C = -0.28; two pictures of one blob look 0.8 alike, so the means
    # between blobs are 0.8 * the centres' product: A-B 0.48 and B-C 0.48 (above the bar 0.4), A-C -0.224
    a = fx.add("d1", "A-", [fx.plane_vec((1.0, 0.0)) for _ in range(5)])
    b = fx.add("d1", "B-", [fx.plane_vec((0.6, 0.8)) for _ in range(5)])
    c = fx.add("d1", "C-", [fx.plane_vec((-0.28, 0.96)) for _ in range(5)])
    faces = fx.all()
    res = discover(faces)
    assert res.pair_bar == pytest.approx(0.4)
    # after two blobs have merged, the mean against the third is (25 * 0.48 + 25 * -0.224) / 50 = 0.128, below the bar
    assert sorted(len(g.seeds) for g in res.groups) == [5, 10]
    for g in res.groups:
        assert not (set(g.seeds) & set(a) and set(g.seeds) & set(c))
    assert set().union(*(set(g.seeds) for g in res.groups)) == set(a) | set(b) | set(c)


def test_every_groups_mean_pairwise_likeness_is_at_or_above_the_pair_bar():
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "A-", [fx.plane_vec((1.0, 0.0)) for _ in range(5)])
    fx.add("d1", "B-", [fx.plane_vec((0.6, 0.8)) for _ in range(5)])
    fx.add("d1", "C-", [fx.plane_vec((-0.28, 0.96)) for _ in range(5)])
    fx.add("d1", "u3-", [fx.outside_vec(3) for _ in range(6)])
    faces = fx.all()
    res = discover(faces)
    vecs = vec_of(faces)
    assert len(res.groups) == 3
    for g in res.groups:
        assert mean_pairwise([vecs[s] for s in g.seeds]) >= res.pair_bar - 1e-9


@pytest.mark.parametrize("bar", [0.2, 0.5, 0.8])
def test_average_linkage_equals_a_brute_force_mean_of_all_cross_pair_dot_products(bar):
    rng = np.random.default_rng(11)
    centres = rng.normal(size=(4, 6))
    V = np.stack([unit(centres[k % 4] + 0.6 * rng.normal(size=6)) for k in range(30)])

    def brute(V, bar):
        clusters = [[i] for i in range(len(V))]
        while len(clusters) > 1:
            best, pick = -np.inf, None
            for a in range(len(clusters)):
                for b in range(a + 1, len(clusters)):
                    m = float(np.mean([V[i] @ V[j] for i in clusters[a] for j in clusters[b]]))
                    if m > best:
                        best, pick = m, (a, b)
            if best < bar:
                break
            a, b = pick
            clusters[a] = sorted(clusters[a] + clusters[b])
            del clusters[b]
        return clusters

    assert _average_linkage(V, bar) == brute(V, bar)


# 3. nights that are not used ----------------------------------------------------------------------------------------


def test_a_day_with_one_listed_person_is_no_listed_and_gives_no_candidates_and_no_grown_pictures():
    fx = Faces()
    add_listed(fx, "d1", persons=("pA",))
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(10)])  # would be candidates on a used day
    fx.add("d1", "u0low-", [fx.outside_vec(0) for _ in range(3)], quality="low")  # would be grown
    add_listed(fx, "d2")
    u0_d2 = fx.add("d2", "u0-", [fx.outside_vec(0) for _ in range(10)])
    res = discover(fx.all())
    first, second = res.nights
    assert (first.day, first.status, first.candidates) == ("d1", "no_listed", 0)
    assert (first.gate, first.pair, first.join) == (None, None, None)
    assert second.status == "used"
    assert len(res.groups) == 1
    assert set(res.groups[0].seeds) == set(u0_d2) and res.groups[0].grown == ()
    assert res.groups[0].days == ("d2",)
    assert res.candidates == 10


def test_listed_people_with_fewer_than_min_listed_clear_pictures_do_not_count():
    fx = Faces()
    add_listed(fx, "d1", persons=("pA", "pB"))
    fx.add("d1", "pC-", [fx.listed_vec(2) for _ in range(4)], listed="pC", named=True)  # 4 clear
    fx.add("d1", "pC-low-", [fx.listed_vec(2) for _ in range(8)], quality="low", listed="pC", named=True)
    night = discover(fx.all()).nights[0]
    assert night.status == "used" and night.listed_people == 2
    assert night.gate == pytest.approx(hand_bars(12, 0.4, 0.1)[0], abs=1e-9)  # pC's pictures set no bar


def test_a_day_without_two_people_who_reach_min_listed_is_no_listed():
    fx = Faces()
    add_listed(fx, "d1", persons=("pA", "pB"), n=4)
    night = discover(fx.all()).nights[0]
    assert (night.status, night.listed_people, night.candidates) == ("no_listed", 0, 0)


@pytest.mark.parametrize("sizes, status", [((5, 5), "no_pairs"), ((5, 6), "used"), ((6, 6), "used")],
                         ids=["25 pairs", "30 pairs", "36 pairs"])
def test_a_day_needs_min_pairs_pairs_of_different_listed_people_to_set_its_pair_bar(sizes, status):
    fx = Faces()
    for p, n in enumerate(sizes):
        fx.add("d1", f"p{p}-", [fx.listed_vec(p) for _ in range(n)], listed=f"p{p}", named=True)
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(8)])
    res = discover(fx.all())
    night = res.nights[0]
    assert (night.status, night.listed_people) == (status, 2)
    if status == "no_pairs":
        assert (night.gate, night.pair, night.join, night.candidates) == (None, None, None, 0)
        assert res.groups == () and res.pair_bar is None
    else:
        assert night.candidates == 8 and night.pair is not None


def test_without_a_used_day_there_are_no_groups_no_bars_and_nothing_tested():
    fx = Faces()
    add_listed(fx, "d1", persons=("pA",))
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(10)])
    fx.add("d1", "c-", [fx.outside_vec(0)], human=True, named=True, confirmed="pA")
    res = discover(fx.all())
    assert res.groups == () and (res.pair_bar, res.join_bar) == (None, None)
    assert (res.candidates, res.dropped, res.leak) == (0, 0, (0, 0))
    assert [n.status for n in res.nights] == ["no_listed"]


def test_no_faces_give_an_empty_result():
    res = discover([])
    assert (res.groups, res.nights, res.pair_bar, res.join_bar) == ((), (), None, None)
    assert (res.candidates, res.dropped, res.leak) == (0, 0, (0, 0))


# 4. who may be a seed, who may be grown -------------------------------------------------------------------------------


def test_named_and_human_pictures_are_never_seeds_or_grown_and_unknown_or_low_clarity_pictures_can_only_be_grown():
    fx = Faces()
    add_listed(fx, "d1")
    seeds = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(10)])
    named = fx.add("d1", "named-", [fx.outside_vec(0) for _ in range(2)], named=True)
    human = fx.add("d1", "human-", [fx.outside_vec(0) for _ in range(2)], human=True)
    unknown = fx.add("d1", "unknown-", [fx.outside_vec(0) for _ in range(2)], quality=None)
    low = fx.add("d1", "low-", [fx.outside_vec(0) for _ in range(2)], quality="low")
    res = discover(fx.all())
    assert len(res.groups) == 1
    assert set(res.groups[0].seeds) == set(seeds)
    assert set(res.groups[0].grown) == set(unknown) | set(low)
    assert not (in_groups(res) & (set(named) | set(human)))


def test_a_quality_that_is_none_a_bool_text_or_not_finite_is_unknown_so_that_picture_is_never_a_seed():
    fx = Faces()
    add_listed(fx, "d1")
    seeds = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(6)])
    odd = fx.add("d1", "odd-", [fx.outside_vec(0) for _ in range(6)],
                 quality=[None, True, False, "9999", float("nan"), float("inf")])
    res = discover(fx.all())
    assert len(res.groups) == 1
    assert set(res.groups[0].seeds) == set(seeds)
    assert set(res.groups[0].grown) == set(odd)


def test_the_clearest_third_of_each_days_known_qualities_is_clear_and_unknown_quality_is_never_clear():
    fx = Faces()
    # day 1: 8 low, 4 high known qualities (cut a third of the way from 8 to 100) and 5 unknown
    fx.add("d1", "f-", [fx.outside_vec(0) for _ in range(17)],
           quality=[1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102, 103, None, None, None, None, None])
    # day 2 has its own cut: its LOW qualities are higher than all of day 1's
    fx.add("d2", "f-", [fx.outside_vec(0) for _ in range(12)],
           quality=[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 5000, 5001, 5002, 5003])
    res = discover(fx.faces)  # no fillers: the numbers above already make the thirds
    assert [(n.day, n.faces, n.clear) for n in res.nights] == [("d1", 17, 4), ("d2", 12, 4)]


def test_a_day_with_no_known_quality_has_no_clear_pictures():
    fx = Faces()
    fx.add("d1", "f-", [fx.outside_vec(0) for _ in range(6)], quality=None)
    night = discover(fx.faces).nights[0]
    assert (night.faces, night.clear) == (6, 0)


# 5. growth does not move the centroid -------------------------------------------------------------------------------


def test_grown_pictures_do_not_move_the_centroid_the_later_pictures_are_scored_against():
    fx = Faces()
    add_listed(fx, "d1")
    seeds = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(5)])
    base = fx.all()
    first = discover(base)
    join = first.join_bar
    mine = set(seeds)
    cen = unit(np.sum([unit(v) for s, v in vec_of(base).items() if s in mine], axis=0))
    away = np.zeros(DIM)
    away[FREE] = 1.0  # nobody has this dimension, so it is at right angles to the centroid and to every listed person

    def like(score):
        return Face(f"d1-like{round(score * 1000)}", "d1", score * cen + math.sqrt(1 - score ** 2) * away, None)

    x = like(0.8)  # far from the centroid, but above the join bar: it joins
    y = like(join - 0.01)  # just below the join bar; the centroid that x would pull toward y would let it in
    assert 0.8 > join > y.vec @ cen
    without_x = discover(base + [y])
    with_x = discover(base + [x, y])
    assert without_x.groups[0].grown == ()
    assert with_x.groups[0].grown == (x.sid,)
    assert replace(with_x.groups[0], grown=()) == without_x.groups[0]
    assert with_x.join_bar == without_x.join_bar and with_x.pair_bar == without_x.pair_bar


def test_growth_judges_a_picture_by_its_own_days_gate_and_the_bars_are_the_highest_of_the_used_days():
    fx = Faces()
    # day 2 has people who look more alike, so every one of its bars is higher
    one = add_listed(fx, "d1")
    two = add_listed(fx, "d2", c2=0.5, t2=0.1)
    s1 = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(10)])
    s2 = fx.add("d2", "u0-", [fx.outside_vec(0) for _ in range(10)])
    base = fx.all()
    first = discover(base)
    d1, d2 = first.nights
    assert d1.gate < d2.gate and d1.pair < d2.pair and d1.join < d2.join
    assert first.pair_bar == d2.pair and first.join_bar == d2.join
    vecs = vec_of(base)
    cen = unit(np.sum([unit(vecs[s]) for s in s1 + s2], axis=0))
    mid = (d1.gate + d2.gate) / 2  # above day 1's gate, below day 2's

    def listed_like(day, who):
        c = unit(np.sum([unit(vecs[s]) for s in (one if day == "d1" else two)[who]], axis=0))
        v = mid * c + math.sqrt(1 - mid ** 2) * cen
        return Face(f"{day}-mixed", day, v, None)  # unknown quality: any clarity may be grown

    m1, m2 = listed_like("d1", "pA"), listed_like("d2", "pA")
    assert math.sqrt(1 - mid ** 2) > first.join_bar  # it would join the group
    res = discover(base + [m1, m2])
    g = res.groups[0]
    assert set(g.seeds) == set(s1) | set(s2)
    assert g.grown == (m2.sid,)  # day 2's gate lets it in, day 1's keeps it out
    assert g.days == ("d1", "d2")


# 6. one person in two pieces ----------------------------------------------------------------------------------------


def test_two_groups_whose_centroids_are_above_the_join_bar_list_each_other_in_near_and_a_stranger_group_does_not():
    fx = Faces()
    add_listed(fx, "d1")
    # two pieces of one person: 0.45 alike within a piece (above the bar 0.4), the pieces' centres 0.8 alike, so
    # 0.45 * 0.8 = 0.36 between the pieces (below the bar): they stay two groups, whose centroids look
    # 20 * 0.45 * 0.8 / (1 + 19 * 0.45) = 0.754 alike (above the join bar 0.677)
    a = fx.add("d1", "pieceA-", [fx.plane_vec((1.0, 0.0), 0.45) for _ in range(20)])
    b = fx.add("d1", "pieceB-", [fx.plane_vec((0.8, 0.6), 0.45) for _ in range(20)])
    c = fx.add("d1", "other-", [fx.outside_vec(2) for _ in range(6)])
    res = discover(fx.all())
    assert [set(g.seeds) for g in res.groups] == [set(a), set(b), set(c)]
    likeness = 20 * 0.45 * 0.8 / (1 + 19 * 0.45)
    assert likeness > res.join_bar
    assert [h for h, _ in res.groups[0].near] == [1] and [h for h, _ in res.groups[1].near] == [0]
    assert res.groups[0].near[0][1] == pytest.approx(likeness, abs=1e-9)
    assert res.groups[1].near[0][1] == pytest.approx(likeness, abs=1e-9)
    assert res.groups[2].near == ()
    # this world has too few pairs of sets of one person for a merge bar, so nothing is joined (N10)
    assert res.merge_bar is None and [g.pieces for g in res.groups] == [1, 1, 1]


# 7. clashes ---------------------------------------------------------------------------------------------------------

CLASH_CASES = [
    ("same camera, different tracks, 500 ms apart", ("cam1", 1, 0), ("cam1", 2, 500), 1),
    ("just inside the window", ("cam1", 1, 0), ("cam1", 2, 999), 1),
    ("the later one listed first", ("cam1", 1, 5000), ("cam1", 2, 4500), 1),
    ("same track", ("cam1", 1, 0), ("cam1", 1, 500), 0),
    ("another camera", ("cam1", 1, 0), ("cam2", 2, 500), 0),
    ("first track missing", ("cam1", None, 0), ("cam1", 2, 500), 0),
    ("second track missing", ("cam1", 1, 0), ("cam1", None, 500), 0),
    ("2 s apart", ("cam1", 1, 0), ("cam1", 2, 2000), 0),
    ("exactly the window apart", ("cam1", 1, 0), ("cam1", 2, 1000), 0),
    ("no camera named", ("", 1, 0), ("", 2, 500), 0),
]


@pytest.mark.parametrize("first, second, expected", [c[1:] for c in CLASH_CASES], ids=[c[0] for c in CLASH_CASES])
def test_clashes_of_two_pictures_of_one_group(first, second, expected):
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "plain-", [fx.outside_vec(0) for _ in range(5)])  # no camera, no track
    fx.add("d1", "pair-", [fx.outside_vec(0) for _ in range(2)], did=[first[0], second[0]],
           track=[first[1], second[1]], ts=[first[2], second[2]])
    res = discover(fx.all())
    assert len(res.groups) == 1 and len(res.groups[0].seeds) == 7
    assert res.groups[0].clashes == expected


def test_clashes_count_pairs_and_include_the_pictures_that_joined_afterwards():
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "plain-", [fx.outside_vec(0) for _ in range(2)])
    seeds = fx.add("d1", "cam-", [fx.outside_vec(0) for _ in range(3)], did="cam1", track=[1, 2, 3], ts=[0, 100, 200])
    late = fx.add("d1", "late-", [fx.outside_vec(0)], quality="low", did="cam1", track=4, ts=300)
    res = discover(fx.all())
    g = res.groups[0]
    assert set(g.seeds) == set(seeds) | {f"d1-plain-00{k}" for k in range(2)}
    assert g.grown == tuple(late)
    assert g.clashes == 6  # four pictures that are all in different tracks within a second: 4 * 3 / 2 pairs
    assert g.cameras == ("cam1",)


# 8. leak ------------------------------------------------------------------------------------------------------------


def test_staff_confirmed_pictures_on_used_days_are_tested_and_only_those_like_the_new_group_would_join():
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(20)])
    kw = dict(human=True, named=True, confirmed="pA")
    fx.add("d1", "c-like-listed-", [fx.listed_vec(0)], **kw)  # looks like pA: not below the gate
    fx.add("d1", "c-like-group-", [fx.outside_vec(0)], **kw)  # like the new group: would join
    fx.add("d1", "c-like-group-low-", [fx.outside_vec(0)], quality="low", **kw)  # any clarity: would join
    fx.add("d1", "c-like-nobody-", [fx.outside_vec(5)], **kw)  # below the gate, but like no group
    # a day with one listed person: used by nothing, so its confirmed picture is not tested
    add_listed(fx, "d2", persons=("pA",))
    fx.add("d2", "c-like-group-", [fx.outside_vec(0)], **kw)
    res = discover(fx.all())
    assert len(res.groups) == 1
    assert res.leak == (4, 2)


def test_without_any_group_the_leak_counts_the_tested_pictures_and_none_would_join():
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "c-", [fx.outside_vec(0) for _ in range(3)], human=True, named=True, confirmed="pA")
    res = discover(fx.all())
    assert res.groups == ()
    assert res.leak == (3, 0)


# 9. order -----------------------------------------------------------------------------------------------------------


def test_the_result_does_not_depend_on_the_order_of_the_faces():
    fx = Faces()
    add_listed(fx, "d1")
    add_listed(fx, "d2", c2=0.5, t2=0.1)
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(9)], did="cam1", track=list(range(9)),
           ts=[k * 300 for k in range(9)])
    fx.add("d2", "u0-", [fx.outside_vec(0) for _ in range(7)])
    fx.add("d1", "u1-", [fx.outside_vec(1) for _ in range(6)])
    fx.add("d1", "grow-", [fx.outside_vec(0, 0.7) for _ in range(3)], quality="low", did="cam2", track=[1, 2, 3],
           ts=[10, 20, 30])
    fx.add("d1", "c-", [fx.outside_vec(0)], human=True, named=True, confirmed="pA")
    faces = fx.all()
    expected = discover(faces)
    assert len(expected.groups) == 2 and expected.groups[0].grown and expected.groups[0].clashes > 0
    rng = np.random.default_rng(5)
    for _ in range(5):
        shuffled = list(faces)
        rng.shuffle(shuffled)
        assert discover(shuffled) == expected


# 10. input rules ----------------------------------------------------------------------------------------------------


def test_a_repeated_sid_raises_even_when_one_of_the_two_vectors_is_unusable():
    good = Face("dup", "d1", np.ones(4), 1.0)
    with pytest.raises(ValueError, match="repeated sid: dup"):
        discover([good, Face("other", "d1", np.ones(4), 1.0), replace(good, vec=[float("nan")] * 4)])


def test_usable_vectors_of_different_sizes_raise_naming_one_sid():
    faces = [Face(f"s{k}", "d1", np.ones(4), 1.0) for k in range(3)] + [Face("odd", "d1", np.ones(5), 1.0)]
    with pytest.raises(ValueError, match="odd"):
        discover(faces)


@pytest.mark.parametrize("bad", [[float("nan")] * 4, [float("inf")] * 4, [], [[1.0, 2.0], [3.0, 4.0]], [0.0] * 4,
                                 None, ["a", "b", "c", "d"], "text", 5.0],
                         ids=["nan", "inf", "empty", "2-D", "zeros", "None", "strings", "a string", "a scalar"])
def test_a_face_with_an_unusable_vector_is_dropped_silently(bad):
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(6)])
    good = fx.all()
    broken = [Face("d1-broken", "d1", bad, 500.0)]
    assert discover(good + broken) == discover(good)
    assert discover(good + broken).nights[0].faces == len(good)


@pytest.mark.parametrize("kwargs", [
    dict(clear_share=0), dict(clear_share=1), dict(clear_share=-0.1), dict(stranger_q=0), dict(stranger_q=1),
    dict(pair_fmr=0), dict(pair_fmr=1), dict(join_q=0), dict(join_q=1.5), dict(min_group=1), dict(min_group=0),
    dict(min_listed=0), dict(min_pairs=0), dict(same_moment_ms=0), dict(max_seeds=0), dict(max_seeds=-3),
    dict(piece_size=1), dict(piece_size=0), dict(merge_same_q=0), dict(merge_same_q=1),
], ids=lambda kw: "-".join(f"{k}={v}" for k, v in kw.items()))
def test_params_refuse_a_value_outside_their_range(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        Params(**kwargs)


def test_params_accept_their_smallest_allowed_values():
    Params(min_group=2, min_listed=1, min_pairs=1, same_moment_ms=1, max_seeds=1, clear_share=0.01, piece_size=2,
           merge_same_q=0.99)


# 11. max_seeds ------------------------------------------------------------------------------------------------------


def _ten_with_qualities():
    fx = Faces()
    add_listed(fx, "d1")
    qualities = [105, 101, 109, 103, 107, 102, 108, 104, 110, 106]
    sids = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(10)], quality=qualities)
    return fx.all(), sids, qualities


def test_max_seeds_keeps_the_clearest_candidates_and_counts_the_rest_as_dropped():
    faces, sids, qualities = _ten_with_qualities()
    res = discover(faces, Params(max_seeds=8))
    assert (res.candidates, res.dropped) == (10, 2)
    weakest = {sids[1], sids[5]}  # the two with qualities 101 and 102
    assert set(res.groups[0].seeds) == set(sids) - weakest
    assert res.nights[0].candidates == 10
    res = discover(faces)
    assert (res.candidates, res.dropped) == (10, 0) and len(res.groups[0].seeds) == 10


def test_candidates_left_out_by_max_seeds_are_not_seeds_but_can_still_join_the_group():
    faces, sids, _ = _ten_with_qualities()
    res = discover(faces, Params(max_seeds=8))
    assert res.groups[0].grown == tuple(sorted({sids[1], sids[5]}))  # equal scores: lowest sid first


# 12. ordering -------------------------------------------------------------------------------------------------------


def test_groups_come_biggest_first_then_by_their_lowest_sid():
    fx = Faces()
    add_listed(fx, "d1")
    bb = fx.add("d1", "bb-", [fx.outside_vec(0) for _ in range(6)])
    zz = fx.add("d1", "zz-", [fx.outside_vec(1) for _ in range(9)])
    aa = fx.add("d1", "aa-", [fx.outside_vec(2) for _ in range(6)])
    res = discover(fx.all())
    assert [set(g.seeds) for g in res.groups] == [set(zz), set(aa), set(bb)]


def test_seeds_come_clearest_first_then_by_sid_and_grown_pictures_best_score_first_then_by_sid():
    fx = Faces()
    add_listed(fx, "d1")
    sids = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(10)],
                  quality=[105, 105, 110, 101, 107, 107, 103, 102, 104, 106])
    # one picture more alike the group's centre scores higher; two equal ones go by sid
    grown = {tag: fx.add("d1", tag, [fx.outside_vec(0, beta)], quality="low")[0]
             for tag, beta in [("w-", 0.7), ("x-", 0.9), ("y-", 0.8), ("z-", 0.8)]}
    res = discover(fx.all())
    g = res.groups[0]
    by_quality = [2, 4, 5, 9, 0, 1, 8, 6, 7, 3]  # 110, 107, 107, 106, 105, 105, 104, 103, 102, 101
    assert g.seeds == tuple(sids[k] for k in by_quality)
    assert g.grown == (grown["x-"], grown["y-"], grown["z-"], grown["w-"])


# 13. the bars are what the rules say ------------------------------------------------------------------------------


@pytest.mark.parametrize("params", [Params(), Params(stranger_q=0.9, join_q=0.3, pair_fmr=0.01)],
                         ids=["default", "other quantiles"])
def test_the_three_bars_equal_a_brute_force_computation_over_the_clear_listed_pictures(params):
    rng = np.random.default_rng(3)

    def noisy(p):
        v = np.zeros(DIM)
        v[COMMON], v[IDENTITY + p] = 0.6, 0.6
        return unit(v + 0.5 * unit(rng.normal(size=DIM)))

    fx = Faces()
    members = {}
    for p, who in enumerate(("pA", "pB", "pC")):
        members[who] = [noisy(p) for _ in range(8)]
        fx.add("d1", f"{who}-", members[who], listed=who, named=True)
        fx.add("d1", f"{who}-low-", [noisy(p) for _ in range(3)], quality="low", listed=who, named=True)  # not clear
    night = discover(fx.all(), params).nights[0]
    centroid = {who: unit(sum(vs)) for who, vs in members.items()}
    own, other, pairs = [], [], []
    for who, vs in members.items():
        for i, v in enumerate(vs):
            rest = sum(u for k, u in enumerate(vs) if k != i)
            own.append(float(v @ rest) / float(np.linalg.norm(rest)))
            other.append(max(float(v @ centroid[x]) for x in members if x != who))
        for x in members:
            if who < x:
                pairs += [float(a @ b) for a in vs for b in members[x]]
    assert night.status == "used"
    assert night.gate == pytest.approx(float(np.quantile(other, params.stranger_q)), abs=1e-9)
    assert night.join == pytest.approx(float(np.quantile(own, params.join_q)), abs=1e-9)
    assert night.pair == pytest.approx(float(np.quantile(pairs, 1 - params.pair_fmr)), abs=1e-9)


def test_pictures_of_one_person_on_two_nights_form_one_group_listing_both_days_and_cameras():
    fx = Faces()
    add_listed(fx, "d1")
    add_listed(fx, "d2")
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(5)], did="camA")
    fx.add("d2", "u0-", [fx.outside_vec(0) for _ in range(5)], did=["camB", "camB", "", "", ""])
    res = discover(fx.all())
    assert len(res.groups) == 1
    assert res.groups[0].days == ("d1", "d2") and res.groups[0].cameras == ("camA", "camB")
    assert [n.day for n in res.nights] == ["d1", "d2"]


# 14. pieces of one person are joined (N10) -------------------------------------------------------------------------


def hand_merge_bar(m, c2, t2, window=None):
    """(merge bar, same, diff) when every listed person's pictures look D = c2 + t2 alike and the sets have m pictures.
    A set's sum has |S|^2 = m^2 D + m (1 - D); two sets of one person: m^2 D / |S|^2, of different people:
    m^2 c2 / |S|^2. With ``window`` (the number of pictures each person has over all used nights) the window centroids
    of two different people look w^2 c2 / (w^2 D + w (1 - D)) alike, and ``diff`` is the higher of the two.
    The bar is halfway between diff and same (the quantile of a constant is the constant)."""
    d = c2 + t2
    size2 = m * m * d + m * (1 - d)
    same, diff = m * m * d / size2, m * m * c2 / size2
    if window is not None:
        diff = max(diff, window * window * c2 / (window * window * d + window * (1 - d)))
    return (same + diff) / 2, same, diff


def merge_world(days=("d1", "d2"), n=24):
    """Listed people whose sets of 8 look 0.970 alike (same person) or 0.485 alike (different): merge bar 0.727. The
    pair bar is 0.4 (c2)."""
    fx = Faces(c2=0.4, t2=0.4)
    for day in days:
        add_listed(fx, day, n=n)
    return fx


def two_pieces(fx, day, n=40):
    """One unlisted person in two pieces. Within a piece 0.46 alike (above the pair bar 0.4); the pieces' centres are
    0.8 alike, so between the pieces 0.46 * 0.8 = 0.368 (below the pair bar) and the centroids look
    n^2 * 0.46 * 0.8 / (n + n(n-1) * 0.46) = 0.777 alike (above the merge bar 0.727)."""
    a = fx.add(day, "pieceA-", [fx.plane_vec((1.0, 0.0), 0.46) for _ in range(n)])
    b = fx.add(day, "pieceB-", [fx.plane_vec((0.8, 0.6), 0.46) for _ in range(n)])
    return a, b


def test_the_merge_bar_of_the_hand_worked_world_is_what_the_other_merge_tests_rely_on():
    bar, same, diff = hand_merge_bar(8, 0.4, 0.4)
    assert (round(same, 3), round(diff, 3), round(bar, 3)) == (0.97, 0.485, 0.727)
    # 48 pictures of each person over the two days: their window centroids look 0.497 alike, above 0.485
    bar, same, diff = hand_merge_bar(8, 0.4, 0.4, window=48)
    assert (round(same, 3), round(diff, 3), round(bar, 3)) == (0.97, 0.497, 0.734)
    res = discover(merge_world().all())
    assert res.merge_bar == pytest.approx(bar, abs=1e-9)
    assert res.pair_bar == pytest.approx(0.4, abs=1e-9)


def test_two_pieces_of_one_unlisted_person_come_out_as_one_group_of_two_pieces_holding_both_pieces_seeds():
    fx = merge_world()
    a, b = two_pieces(fx, "d1")
    res = discover(fx.all())
    likeness = 40 * 40 * 0.46 * 0.8 / (40 + 40 * 39 * 0.46)
    assert 0.46 * 0.8 < res.pair_bar < 0.46 and res.merge_bar < likeness
    assert len(res.groups) == 1
    g = res.groups[0]
    assert g.pieces == 2
    assert set(g.seeds) == set(a) | set(b) and len(g.seeds) == 80
    assert g.near == ()


def test_two_different_unlisted_people_whose_centroids_are_below_the_merge_bar_stay_two_groups_of_one_piece():
    fx = merge_world()
    u0 = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(8)])
    u1 = fx.add("d1", "u1-", [fx.outside_vec(1) for _ in range(7)])
    res = discover(fx.all())
    assert res.merge_bar is not None
    assert [(set(g.seeds), g.pieces) for g in res.groups] == [(set(u0), 1), (set(u1), 1)]


@pytest.mark.parametrize("a_sets, b_sets, joined", [(5, 5, False), (8, 1, False), (6, 6, True)],
                         ids=["20 same-person pairs of sets", "8 different-person pairs of sets", "30 and 36 pairs"])
def test_pieces_are_joined_only_when_there_are_min_pairs_same_person_and_different_person_pairs_of_sets(
        a_sets, b_sets, joined):
    fx = Faces(c2=0.4, t2=0.4)
    fx.add("d1", "p0-", [fx.listed_vec(0) for _ in range(8 * a_sets)], listed="p0", named=True)
    fx.add("d1", "p1-", [fx.listed_vec(1) for _ in range(8 * b_sets)], listed="p1", named=True)
    two_pieces(fx, "d1")
    res = discover(fx.all(), Params(min_pairs=21))
    assert res.nights[0].status == "used"
    if joined:
        assert res.merge_bar == pytest.approx(hand_merge_bar(8, 0.4, 0.4, window=48)[0], abs=1e-9)
        assert [g.pieces for g in res.groups] == [2]
    else:
        assert res.merge_bar is None
        assert [g.pieces for g in res.groups] == [1, 1]


def test_there_is_no_merge_bar_when_the_sets_of_one_person_are_not_more_alike_than_those_of_different_people():
    rng = np.random.default_rng(21)
    fx = Faces()
    for p in range(2):  # two "people" whose pictures come from one and the same distribution
        fx.add("d1", f"p{p}-", [unit(rng.normal(size=DIM)) for _ in range(48)], listed=f"p{p}", named=True)
    res = discover(fx.all())
    assert res.nights[0].status == "used"
    assert res.merge_bar is None


@pytest.mark.parametrize("n, has_bar", [(15, False), (16, True)], ids=["a leftover of 7 is no set", "two full sets"])
def test_a_leftover_smaller_than_piece_size_is_not_a_set(n, has_bar):
    # per person and day: 15 pictures make one set of 8, 16 make two. Over two days and four people that is 4 or 24
    # pairs of sets of one person; counting the leftover of 15 as a set would give 24 as well.
    res = discover(merge_world(n=n).all(), Params(min_pairs=10))
    if has_bar:
        assert res.merge_bar == pytest.approx(hand_merge_bar(8, 0.4, 0.4, window=32)[0], abs=1e-9)
    else:
        assert res.merge_bar is None


@pytest.mark.parametrize("params", [Params(), Params(piece_size=4, merge_same_q=0.2)],
                         ids=["default", "sets of 4, 20th percentile"])
def test_merge_bar_equals_a_brute_force_computation_over_sets_of_listed_people_across_two_days(params):
    rng = np.random.default_rng(8)

    def noisy(p):
        v = np.zeros(DIM)
        v[COMMON], v[IDENTITY + p] = 0.6, 0.6
        return unit(v + 0.5 * unit(rng.normal(size=DIM)))

    fx = Faces()
    members = {}
    for day in ("d1", "d2"):
        for p, who in enumerate(("pA", "pB", "pC")):
            members[(day, who)] = [noisy(p) for _ in range(26)]
            fx.add(day, f"{who}-", members[(day, who)], listed=who, named=True)
    res = discover(fx.all(), params)
    m = params.piece_size
    sets = []  # (person, centroid) of every full set of m consecutive pictures
    for (day, who), vs in sorted(members.items()):
        for start in range(0, len(vs) // m * m, m):
            sets.append((who, unit(sum(vs[start:start + m]))))
    same, diff = [], []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            (same if sets[i][0] == sets[j][0] else diff).append(float(sets[i][1] @ sets[j][1]))
    windows = {who: unit(sum(v for (_, w), vs in members.items() if w == who for v in vs))
               for who in ("pA", "pB", "pC")}
    low = max(max(diff), max(float(windows[a] @ windows[b]) for a in windows for b in windows if a < b))
    high = float(np.quantile(same, params.merge_same_q))
    assert high > low  # setup check: this world has a bar
    assert res.merge_bar == pytest.approx((low + high) / 2, abs=1e-9)


def test_growth_after_joining_is_scored_against_the_joined_centroid_so_a_picture_between_the_pieces_joins():
    fx = merge_world()
    a, b = two_pieces(fx, "d1")
    base = fx.all()
    first = discover(base)
    assert len(first.groups) == 1 and first.groups[0].pieces == 2
    vecs = vec_of(base)

    def centre(sids):
        return unit(np.sum([unit(vecs[s]) for s in sids], axis=0))

    joined = centre(a + b)
    nearest_piece = max(joined @ centre(a), joined @ centre(b))
    join = first.join_bar
    # along the joined centroid the picture scores s against it and s * nearest_piece against a piece alone
    s = (join + join / nearest_piece) / 2
    away = np.zeros(DIM)
    away[FREE] = 1.0
    x = Face("d1-between", "d1", s * joined + math.sqrt(1 - s ** 2) * away, None)
    assert s - join > 0.01 and join - s * nearest_piece > 0.01  # setup check: a clear margin on both sides
    res = discover(base + [x])
    assert res.groups[0].grown == (x.sid,)


def test_the_result_with_a_joined_group_does_not_depend_on_the_order_of_the_faces():
    fx = merge_world()
    two_pieces(fx, "d1")
    fx.add("d2", "u1-", [fx.outside_vec(1) for _ in range(6)], did="cam1", track=list(range(6)),
           ts=[k * 200 for k in range(6)])
    fx.add("d2", "grow-", [fx.outside_vec(1, 0.9) for _ in range(2)], quality="low")
    faces = fx.all()
    expected = discover(faces)
    assert sorted(g.pieces for g in expected.groups) == [1, 2] and expected.merge_bar is not None
    assert any(g.grown for g in expected.groups) and any(g.clashes for g in expected.groups)
    rng = np.random.default_rng(9)
    for _ in range(5):
        shuffled = list(faces)
        rng.shuffle(shuffled)
        assert discover(shuffled) == expected


# 15. a joined group is compared by its own centroid --------------------------------------------------------------


def trio_world(n=40, alpha=0.46, ab=0.76, ac=0.705):
    """One unlisted person in three pieces A, B, C of n pictures. Two pieces' centroids look kappa * (centres' product)
    alike with kappa = n * alpha / (1 + (n - 1) * alpha) (0.9715 here), so the centres are chosen to make the centroids
    ab (0.76: above the merge bar 0.727) alike for A and B, and ac (0.705: below the bar) alike for C against A and
    against B. Between the pieces' pictures the mean is alpha * the centres' product, about 0.36 and 0.33: below the
    pair bar 0.4, so the pieces stay apart until N10. Joined, A + B and C look 2 * 0.705 / sqrt(2 + 2 * 0.76) = 0.7515
    alike: above the bar."""
    kappa = n * alpha / (1 + (n - 1) * alpha)
    p, q = ab / kappa, ac / kappa
    y = q * (1 - p) / math.sqrt(1 - p * p)  # makes centre C as far from centre B as from centre A
    centres = [(1.0, 0.0, 0.0), (p, math.sqrt(1 - p * p), 0.0), (q, y, math.sqrt(1 - q * q - y * y))]
    fx = merge_world()
    pieces = [fx.add("d1", f"piece{tag}-", [fx.centre_vec(c, alpha) for _ in range(n)])
              for tag, c in zip("ABC", centres)]
    return fx, pieces


def test_a_piece_below_the_bar_against_each_of_two_joined_pieces_but_not_against_their_joined_centroid_joins_them():
    fx, (a, b, c) = trio_world()
    faces = fx.all()
    res = discover(faces)
    vecs = vec_of(faces)

    def centre(sids):
        return unit(np.sum([unit(vecs[s]) for s in sids], axis=0))

    bar = res.merge_bar
    assert centre(a) @ centre(b) > bar + 0.02  # setup check: the first two pieces join
    assert max(centre(c) @ centre(a), centre(c) @ centre(b)) < bar - 0.01  # C is below the bar against each alone
    assert centre(c) @ centre(a + b) > bar + 0.01  # and above it against the two joined
    assert len(res.groups) == 1
    assert res.groups[0].pieces == 3 and set(res.groups[0].seeds) == set(a) | set(b) | set(c)


def test_in_a_result_with_a_merge_bar_no_two_groups_have_centroids_at_or_above_it_and_so_no_near_likeness_is():
    fx, _ = trio_world()
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(8)])
    fx.add("d1", "u1-", [fx.outside_vec(1) for _ in range(6)])
    faces = fx.all()
    res = discover(faces)
    vecs = vec_of(faces)
    assert res.merge_bar is not None and sorted(g.pieces for g in res.groups) == [1, 1, 3]
    cents = [unit(np.sum([unit(vecs[s]) for s in g.seeds], axis=0)) for g in res.groups]
    for i in range(len(cents)):
        for j in range(i + 1, len(cents)):
            assert cents[i] @ cents[j] < res.merge_bar
    assert all(likeness < res.merge_bar for g in res.groups for _, likeness in g.near)


def test_the_result_with_three_joined_pieces_does_not_depend_on_the_order_of_the_faces():
    fx, _ = trio_world()
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(8)])
    faces = fx.all()
    expected = discover(faces)
    assert sorted(g.pieces for g in expected.groups) == [1, 3]
    rng = np.random.default_rng(13)
    for _ in range(5):
        shuffled = list(faces)
        rng.shuffle(shuffled)
        assert discover(shuffled) == expected


# 16. a group that looks like a listed person (N11), and the window centroids behind it -------------------------------


def test_the_merge_bars_different_people_side_is_the_window_centroids_pair_when_that_is_higher_than_every_set_pair():
    faces = merge_world().all()
    res = discover(faces)
    window = {}
    for f in faces:
        if f.listed:
            window.setdefault(f.listed, []).append(unit(f.vec))
    cents = {who: unit(sum(vs)) for who, vs in window.items()}
    highest = max(float(cents[a] @ cents[b]) for a in cents for b in cents if a < b)
    sets_bar, same, diff = hand_merge_bar(8, 0.4, 0.4)
    assert highest > diff + 0.005  # setup check: the window pair is the higher one
    assert res.merge_bar == pytest.approx((highest + same) / 2, abs=1e-9)
    assert res.merge_bar > sets_bar + 0.004


def _world_without_pA_on_d2():
    """Four listed people on d1; on d2 the labeler names pB, pC and pD only. 8 clear pictures of pA, unnamed, on d2."""
    fx = merge_world(days=("d1",))
    for p, who in enumerate(PERSONS):
        if who != "pA":
            fx.add("d2", f"{who}-", [fx.listed_vec(p) for _ in range(24)], listed=who, named=True)
    like = fx.add("d2", "likeA-", [fx.like_vec(0) for _ in range(8)])
    return fx, like


def test_a_group_of_a_listed_persons_pictures_from_a_night_they_were_not_named_lists_them_in_listed_like():
    fx, like = _world_without_pA_on_d2()
    faces = fx.all()
    res = discover(faces)
    vecs = vec_of(faces)
    assert res.merge_bar is not None and len(res.groups) == 1
    g = res.groups[0]
    assert set(g.seeds) == set(like)
    mine = unit(np.sum([unit(vecs[s]) for s in g.seeds], axis=0))
    window = unit(np.sum([unit(f.vec) for f in faces if f.listed == "pA"], axis=0))  # pA's 24 pictures of d1
    assert mine @ window > res.merge_bar + 0.1  # setup check
    assert [who for who, _ in g.listed_like] == ["pA"]
    assert g.listed_like[0][1] == pytest.approx(float(mine @ window), abs=1e-9)


@pytest.mark.parametrize("confirmed, expected", [(4, ()), (5, ("pE",))],
                         ids=["4 confirmed pictures: no window centroid", "5 confirmed pictures: min_listed"])
def test_a_person_known_only_from_confirmed_pictures_is_recognised_from_min_listed_of_them(confirmed, expected):
    fx = merge_world()
    # pE is named by the labeler on no night; staff confirmed these pictures (any clarity) as pE
    fx.add("d1", "conf-", [fx.like_vec(4) for _ in range(confirmed)], quality="low", human=True, named=True,
           confirmed="pE")
    fx.add("d1", "likeE-", [fx.like_vec(4) for _ in range(8)])
    res = discover(fx.all())
    assert res.merge_bar is not None and len(res.groups) == 1
    assert tuple(who for who, _ in res.groups[0].listed_like) == expected


def test_a_group_of_a_genuinely_unlisted_person_has_an_empty_listed_like():
    fx = merge_world()
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(8)])
    res = discover(fx.all())
    assert res.merge_bar is not None
    assert [g.listed_like for g in res.groups] == [()]


def test_a_group_has_no_listed_like_when_there_is_no_merge_bar():
    fx = Faces(c2=0.4, t2=0.4)
    for p, who in enumerate(PERSONS):
        if who != "pA":
            fx.add("d1", f"{who}-", [fx.listed_vec(p) for _ in range(12)], listed=who, named=True)
    fx.add("d1", "conf-", [fx.like_vec(0) for _ in range(6)], human=True, named=True, confirmed="pA")
    like = fx.add("d1", "likeA-", [fx.like_vec(0) for _ in range(8)])
    res = discover(fx.all())
    assert res.merge_bar is None  # one set of 8 per person: no pair of sets of one person
    assert [(set(g.seeds), g.listed_like) for g in res.groups] == [(set(like), ())]


def test_the_result_with_a_listed_like_group_does_not_depend_on_the_order_of_the_faces():
    fx, _ = _world_without_pA_on_d2()
    faces = fx.all()
    expected = discover(faces)
    assert expected.groups[0].listed_like
    rng = np.random.default_rng(17)
    for _ in range(5):
        shuffled = list(faces)
        rng.shuffle(shuffled)
        assert discover(shuffled) == expected


# 17. growth into fixed, confirmed people (N12) ----------------------------------------------------------------------


def one_hot(dim):
    v = np.zeros(DIM)
    v[dim] = 1.0
    return v


def seed_vecs(fx, who, n=5, alpha=0.8):
    """n pictures of unlisted person ``who`` that are NOT among the faces: the seeds of a stranger from outside the
    window (each has a private dimension of its own, so none of them is a face)."""
    return tuple(fx.outside_vec(who, alpha) for _ in range(n))


def centroid_of(vecs):
    return unit(np.sum([unit(v) for v in vecs], axis=0))


def test_assign_puts_every_face_that_discover_grew_into_a_group_into_that_group_with_the_same_score():
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(8)])
    fx.add("d1", "u1-", [fx.outside_vec(1) for _ in range(6)])
    fx.add("d1", "grow0-", [fx.outside_vec(0, 0.7) for _ in range(2)], quality="low")
    fx.add("d1", "grow1-", [fx.outside_vec(1, 0.9) for _ in range(2)], quality="low")
    faces = fx.all()
    res = discover(faces)
    vecs = vec_of(faces)
    assert len(res.groups) == 2 and all(len(g.grown) == 2 for g in res.groups)
    out = assign(faces, [Stranger(str(k), tuple(vecs[s] for s in g.seeds)) for k, g in enumerate(res.groups)])
    seeds = {s for g in res.groups for s in g.seeds}
    got = {sid: v for sid, v in out.joins.items() if sid not in seeds}
    assert set(got) == {s for g in res.groups for s in g.grown}
    for k, g in enumerate(res.groups):
        cen = centroid_of([vecs[s] for s in g.seeds])
        for sid in g.grown:
            assert got[sid][0] == str(k)
            assert got[sid][1] == pytest.approx(float(unit(vecs[sid]) @ cen), abs=1e-9)
    assert out.nights == res.nights and out.join_bar == res.join_bar


def test_seeds_that_are_not_among_the_faces_take_the_matching_faces_and_no_others():
    fx = Faces()
    add_listed(fx, "d1")
    mine = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(6)])
    fx.add("d1", "u1-", [fx.outside_vec(1) for _ in range(6)])
    stranger = Stranger("s1", seed_vecs(fx, 0))
    out = assign(fx.all(), [stranger])
    vecs = vec_of(fx.faces)
    cen = centroid_of(stranger.seeds)
    assert set(out.joins) == set(mine) and out.looks == {}
    for sid in mine:
        assert out.joins[sid][0] == "s1"
        assert out.joins[sid][1] == pytest.approx(float(unit(vecs[sid]) @ cen), abs=1e-9)
    assert out.clashes == {"s1": 0}


def test_a_named_face_and_a_human_face_never_join_and_a_human_face_like_the_stranger_is_listed_in_looks():
    fx = Faces()
    add_listed(fx, "d1")
    plain = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(6)])
    fx.add("d1", "named-", [fx.outside_vec(0) for _ in range(2)], named=True)
    human = fx.add("d1", "human-", [fx.outside_vec(0) for _ in range(2)], human=True)
    human_named = fx.add("d1", "humannamed-", [fx.outside_vec(0)], human=True, named=True)
    fx.add("d1", "humanother-", [fx.outside_vec(1)], human=True)  # a human picture of somebody else: not like it
    out = assign(fx.all(), [Stranger("s1", seed_vecs(fx, 0))])
    assert set(out.joins) == set(plain)
    assert set(out.looks) == set(human) | set(human_named)
    assert all(key == "s1" and score > out.join_bar for key, score in out.looks.values())


def test_a_human_face_like_the_stranger_is_listed_on_a_night_that_is_not_used_and_above_its_listed_gate():
    fx = Faces()
    add_listed(fx, "d1")
    seeds = seed_vecs(fx, 0, n=8)
    cen_a = centroid_of([f.vec for f in fx.faces if f.listed == "pA"])  # d1's pA only: d2 is added below
    # half pA, half the stranger: 0.707 against pA's centroid (the gate is about 0.544) and 0.707 against the stranger
    both = math.sqrt(0.5) * cen_a + math.sqrt(0.5) * centroid_of(seeds)
    human = fx.add("d1", "both-human-", [both], quality="low", human=True)
    plain = fx.add("d1", "both-plain-", [both], quality="low")
    add_listed(fx, "d2", persons=("pA",))  # one listed person: that night is not used
    far_human = fx.add("d2", "far-human-", [fx.outside_vec(0)], human=True)
    far_plain = fx.add("d2", "far-plain-", [fx.outside_vec(0)])
    out = assign(fx.all(), [Stranger("s1", seeds)])
    d1, d2 = out.nights
    assert (d1.status, d2.status) == ("used", "no_listed")
    assert float(unit(both) @ cen_a) > d1.gate + 0.1  # setup check: listed score above the gate
    assert float(unit(both) @ centroid_of(seeds)) > out.join_bar + 0.01  # setup check: like the stranger
    assert set(out.looks) == set(human) | set(far_human)
    assert not (set(out.joins) & (set(plain) | set(far_plain)))  # at or above the gate / night not used: no join
    assert out.joins == {}


def test_a_face_joins_only_at_or_above_the_join_bar():
    fx = Faces()
    add_listed(fx, "d1")
    seeds = seed_vecs(fx, 0, n=8)
    strangers = [Stranger("s1", seeds)]
    base = fx.all()
    join = assign(base, strangers).join_bar
    cen = centroid_of(seeds)

    def like(score, tag):  # likeness `score` to the centroid, nothing in common with any listed person
        return Face(f"d1-{tag}", "d1", score * cen + math.sqrt(1 - score ** 2) * one_hot(FREE), None)

    above, below = like(join + 0.01, "above"), like(join - 0.01, "below")
    out = assign(base + [above, below], strangers)
    assert out.join_bar == join
    assert set(out.joins) == {above.sid}
    assert out.joins[above.sid] == ("s1", pytest.approx(join + 0.01, abs=1e-9))


def test_without_a_used_night_nothing_joins_nothing_looks_and_the_join_bar_is_none():
    fx = Faces()
    add_listed(fx, "d1", persons=("pA",))
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(6)])
    fx.add("d1", "human-", [fx.outside_vec(0)], human=True)
    out = assign(fx.all(), [Stranger("s1", seed_vecs(fx, 0))])
    assert [n.status for n in out.nights] == ["no_listed"]
    assert (out.joins, out.looks, out.clashes, out.join_bar) == ({}, {}, {"s1": 0}, None)


def test_without_strangers_or_without_faces_nothing_is_assigned_but_the_nights_and_the_join_bar_are_reported():
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(6)])
    faces = fx.all()
    res = discover(faces)
    out = assign(faces, [])
    assert (out.joins, out.looks, out.clashes) == ({}, {}, {})
    assert out.nights == res.nights and out.join_bar == res.join_bar and out.join_bar is not None
    empty = assign([], [Stranger("s1", (one_hot(10),))])
    assert (empty.joins, empty.looks, empty.clashes, empty.nights, empty.join_bar) == ({}, {}, {"s1": 0}, (), None)


@pytest.mark.parametrize("seeds", [
    (), (np.full(DIM, np.nan), [], None, "text"), (one_hot(10), -one_hot(10)),
], ids=["no seeds", "only unusable seeds", "seeds that cancel out"])
def test_a_stranger_without_a_usable_seed_or_whose_seeds_cancel_out_takes_nothing(seeds):
    fx = Faces()
    add_listed(fx, "d1")
    mine = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(6)])
    faces = fx.all()
    good = Stranger("good", seed_vecs(fx, 0))
    out = assign(faces, [Stranger("bad", seeds), good])
    assert set(out.joins) == set(mine) and {key for key, _ in out.joins.values()} == {"good"}
    assert set(out.clashes) == {"good"}
    assert out == assign(faces, [good])
    assert assign(faces, [Stranger("bad", seeds)]) == assign(faces, [])


def test_a_seed_of_another_size_than_the_faces_raises_naming_the_stranger():
    fx = Faces()
    add_listed(fx, "d1")
    faces = fx.all()
    with pytest.raises(ValueError, match="stranger odd "):
        assign(faces, [Stranger("fine", seed_vecs(fx, 0)), Stranger("odd", (np.ones(5),))])


def test_without_any_usable_face_seeds_of_two_different_sizes_raise_naming_the_stranger():
    with pytest.raises(ValueError, match="stranger b "):
        assign([], [Stranger("b", (np.ones(4),)), Stranger("a", (np.ones(3),))])
    with pytest.raises(ValueError, match="stranger m "):
        assign([Face("x", "d1", [float("nan")] * 3, 1.0)], [Stranger("m", (np.ones(3), np.ones(4)))])


def test_a_repeated_stranger_key_raises():
    seeds = (np.ones(4),)
    with pytest.raises(ValueError, match="dup"):
        assign([], [Stranger("dup", seeds), Stranger("other", seeds), Stranger("dup", ())])


def test_a_face_equally_close_to_two_strangers_goes_to_the_lower_key_whatever_their_order():
    fx = Faces()
    add_listed(fx, "d1")
    # the face looks 0.7071 like both (above the join bar 0.677): the vectors are exact, so the two scores are equal
    between = np.zeros(DIM)
    between[10] = between[11] = 1.0
    sid = fx.add("d1", "between-", [between])[0]
    faces = fx.all()
    a = Stranger("a", (one_hot(11),))  # the lower key has the higher dimension, so a first-found rule would pick "b"
    b = Stranger("b", (one_hot(10),))
    for order in ([a, b], [b, a]):
        out = assign(faces, order)
        assert out.joins == {sid: ("a", pytest.approx(2 ** -0.5, abs=1e-12))}


def test_two_joined_faces_of_one_stranger_on_one_camera_in_different_tracks_within_the_window_are_a_clash():
    fx = Faces()
    add_listed(fx, "d1")
    pair = fx.add("d1", "pair-", [fx.outside_vec(0) for _ in range(2)], did="cam1", track=[1, 2], ts=[0, 500])
    calm = fx.add("d1", "calm-", [fx.outside_vec(1) for _ in range(2)], did="cam1", track=[3, 3], ts=[0, 500])
    strangers = [Stranger("s1", seed_vecs(fx, 0)), Stranger("s2", seed_vecs(fx, 1))]
    faces = fx.all()
    out = assign(faces, strangers)
    assert set(out.joins) == set(pair) | set(calm)
    assert out.clashes == {"s1": 1, "s2": 0}
    # 500 ms apart is not closer than a 500 ms window
    assert assign(faces, strangers, Params(same_moment_ms=500)).clashes == {"s1": 0, "s2": 0}


def test_the_assignment_does_not_depend_on_the_order_of_the_faces_or_of_the_strangers():
    fx = Faces()
    add_listed(fx, "d1")
    add_listed(fx, "d2", c2=0.5, t2=0.1)
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(9)], did="cam1", track=list(range(9)),
           ts=[k * 300 for k in range(9)])
    fx.add("d2", "u0-", [fx.outside_vec(0) for _ in range(7)])
    fx.add("d1", "u1-", [fx.outside_vec(1) for _ in range(6)])
    fx.add("d1", "grow-", [fx.outside_vec(0, 0.7) for _ in range(3)], quality="low", did="cam2", track=[1, 2, 3],
           ts=[10, 20, 30])
    fx.add("d1", "c-", [fx.outside_vec(0)], human=True, named=True, confirmed="pA")
    fx.add("d2", "h-", [fx.outside_vec(1)], human=True)
    faces = fx.all()
    strangers = [Stranger("s1", seed_vecs(fx, 0)), Stranger("s2", seed_vecs(fx, 1)),
                 Stranger("s3", (np.full(DIM, np.nan),))]
    expected = assign(faces, strangers)
    assert expected.joins and expected.looks and any(expected.clashes.values())
    assert set(expected.clashes) == {"s1", "s2"}
    rng = np.random.default_rng(5)
    for _ in range(5):
        shuffled, reordered = list(faces), list(strangers)
        rng.shuffle(shuffled)
        rng.shuffle(reordered)
        assert assign(shuffled, reordered) == expected


def test_a_face_built_without_human_person_has_none_and_discover_gives_the_same_result_with_or_without_it():
    assert Face("s", "d1", np.ones(3), 1.0).human_person is None
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(8)])
    fx.add("d1", "grow-", [fx.outside_vec(0, 0.7) for _ in range(2)], quality="low")
    faces = fx.all()
    res = discover(faces)
    assert res.groups and res.groups[0].grown
    tagged = [replace(f, human_person="pQ" if k % 2 else None) for k, f in enumerate(faces)]
    assert discover(tagged) == res


# 8. "nobody we know" calls (N15) ---------------------------------------------------------------------------------------


def test_a_clear_far_face_of_a_used_night_is_a_call_with_its_best_listed_score_and_its_nights_gate():
    fx = Faces()
    add_listed(fx, "d1")
    far = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(6)])
    faces = fx.all()
    got = unknown(faces)
    gate = discover(faces).nights[0].gate
    assert set(got) == set(far)
    assert all(best == pytest.approx(0.0, abs=1e-9) and g == gate for best, g in got.values())
    assert all(type(best) is float and type(g) is float for best, g in got.values())


def test_the_calls_are_exactly_the_candidates_discover_groups_from():
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(8)])
    fx.add("d1", "u1-", [fx.outside_vec(1) for _ in range(3)])  # too few to be a group, still nobody we know
    faces = fx.all()
    assert len(unknown(faces)) == discover(faces).nights[0].candidates == 11


def test_a_named_face_is_not_a_call():
    fx = Faces()
    add_listed(fx, "d1")
    far = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(3)])
    named = fx.add("d1", "named-", [fx.outside_vec(0) for _ in range(2)], named=True)
    got = unknown(fx.all())
    assert set(got) == set(far) and not set(got) & set(named)


def test_a_face_with_a_human_overlay_is_not_a_call():
    fx = Faces()
    add_listed(fx, "d1")
    far = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(3)])
    human = fx.add("d1", "human-", [fx.outside_vec(0) for _ in range(2)], human=True)
    got = unknown(fx.all())
    assert set(got) == set(far) and not set(got) & set(human)


def test_a_face_outside_the_nights_clearest_share_is_not_a_call():
    fx = Faces()
    add_listed(fx, "d1")
    far = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(4)])
    low = fx.add("d1", "low-", [fx.outside_vec(0) for _ in range(2)], quality="low")
    no_quality = fx.add("d1", "noq-", [fx.outside_vec(0)], quality=None)
    got = unknown(fx.all())
    assert set(got) == set(far) and not set(got) & (set(low) | set(no_quality))


def test_a_clear_face_scoring_above_the_gate_against_a_listed_person_is_not_a_call():
    fx = Faces()
    add_listed(fx, "d1")
    far = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(3)])
    like = fx.add("d1", "like-", [fx.listed_vec(0) for _ in range(2)])  # an unnamed picture of a listed person
    faces = fx.all()
    got = unknown(faces)
    assert set(got) == set(far) and not set(got) & set(like)


def test_a_night_that_is_not_used_gives_no_calls():
    fx = Faces()
    add_listed(fx, "d1", persons=("pA",))  # one listed person: no_listed
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(6)])
    add_listed(fx, "d2", persons=("pA", "pB"), n=4)  # nobody reaches min_listed: no_listed
    fx.add("d2", "u0-", [fx.outside_vec(0) for _ in range(6)])
    faces = fx.all()
    assert {n.status for n in discover(faces).nights} == {"no_listed"}
    assert unknown(faces) == {}


def test_every_used_night_is_judged_by_its_own_gate_and_an_unused_one_adds_nothing():
    fx = Faces()
    add_listed(fx, "d1")
    add_listed(fx, "d2", c2=0.5, t2=0.1)
    add_listed(fx, "d3", persons=("pA",))
    s1 = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(3)])
    s2 = fx.add("d2", "u0-", [fx.outside_vec(0) for _ in range(3)])
    fx.add("d3", "u0-", [fx.outside_vec(0) for _ in range(3)])
    faces = fx.all()
    d1, d2, d3 = discover(faces).nights
    got = unknown(faces)
    assert d3.status == "no_listed" and set(got) == set(s1) | set(s2)
    assert {got[s][1] for s in s1} == {d1.gate} and {got[s][1] for s in s2} == {d2.gate} and d1.gate != d2.gate


def test_a_sid_in_skip_is_not_a_call_and_skip_may_hold_sids_that_are_not_faces():
    fx = Faces()
    add_listed(fx, "d1")
    far = fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(4)])
    got = unknown(fx.all(), skip=[far[0], "nobody-by-that-sid"])
    assert set(got) == set(far[1:])
    assert set(unknown(fx.all(), skip=iter(far))) == set()


def test_no_faces_give_no_calls_and_the_order_of_the_faces_does_not_matter():
    assert unknown([]) == {}
    fx = Faces()
    add_listed(fx, "d1")
    fx.add("d1", "u0-", [fx.outside_vec(0) for _ in range(5)])
    faces = fx.all()
    assert unknown(list(reversed(faces))) == unknown(faces)
