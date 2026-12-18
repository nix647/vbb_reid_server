"""Possible unregistered people: groups of clear faces that look like nobody on the list
(docs/DESIGN_nightly_regroup.md, "New people (preview, #149)").

The nightly labeler names a picture only when it clearly fits one listed person's group, so most pictures stay
unnamed. Here the clearest unnamed faces that are clearly NOT a listed person are grouped by average linkage (a group
needs the pictures to look alike on average, so it cannot chain), then the pictures that were not clear enough to start
a group may join one afterwards. Nothing here names anybody. ``assign`` (N12) grows a window's faces into people a
reviewer already confirmed, given by their face vectors. ``unknown`` (N15) lists the faces the groups start from as
"nobody we know" calls, group or no group. Pure numpy: no I/O, no randomness, no import
from the rest of the package, and the same faces in any order give the same answer.
"""

from __future__ import annotations

import math
import numbers
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Face:
    sid: str
    day: str
    vec: object  # the face vector (any numeric 1-D array-like); scaled to length 1 inside
    quality: float | None  # how clear the face is (raw feature norm); None / nan / not finite = unknown
    listed: str | None = None  # the listed person the nightly labeler named this picture BY FACE, else None
    named: bool = False  # the labeler gave it any name (face or clothes)
    human: bool = False  # it carries a human overlay of any kind
    confirmed: str | None = None  # the listed person staff confirmed it as: used only for the leak count (N9)
    did: str = ""  # camera board
    track: int | None = None  # the board's track
    ts: int = 0  # capture time, ms
    human_person: str | None = None  # the person a human labelled this picture as (looked at or not): N14 only


@dataclass(frozen=True)
class Params:
    clear_share: float = 1 / 3  # the clearest share of a night's faces that may start a group
    stranger_q: float = 0.95  # gate: this quantile of "a listed person's picture against the nearest OTHER one"
    pair_fmr: float = 0.001  # pair bar: only this share of pairs of different listed people is more alike
    join_q: float = 0.10  # join bar: this quantile of "a listed person's picture against their own group"
    min_group: int = 5  # pictures a group needs
    min_listed: int = 5  # clear pictures a listed person needs in a night to count
    min_pairs: int = 30  # pairs of different listed people a night needs to set its pair bar
    same_moment_ms: int = 1000  # two pictures this close in time on one camera in different tracks are two people
    max_seeds: int = 6000  # at most this many candidates are grouped (the clearest are kept)
    piece_size: int = 8  # pictures in the sets the merge bar is measured on (N10)
    merge_same_q: float = 0.05  # merge bar: halfway between the highest "different people" and this quantile of "same"

    def __post_init__(self):
        for name in ("clear_share", "stranger_q", "pair_fmr", "join_q", "merge_same_q"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be inside (0, 1), got {getattr(self, name)}")
        if self.min_group < 2:  # a group of one is not a group
            raise ValueError(f"min_group must be at least 2, got {self.min_group}")
        if self.piece_size < 2:  # a set of one picture has no centroid worth comparing
            raise ValueError(f"piece_size must be at least 2, got {self.piece_size}")
        for name in ("min_listed", "min_pairs", "same_moment_ms", "max_seeds"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")


@dataclass(frozen=True)
class NightBars:
    day: str
    status: str  # "used" | "no_listed" | "no_pairs"
    faces: int  # usable faces of the day
    clear: int
    listed_people: int  # listed people with min_listed clear pictures
    candidates: int
    gate: float | None
    pair: float | None
    join: float | None


@dataclass(frozen=True)
class Group:
    seeds: tuple[str, ...]  # sids, clearest first (quality descending, then sid)
    grown: tuple[str, ...]  # sids that joined afterwards, best score first (then sid)
    days: tuple[str, ...]  # sorted distinct days over seeds + grown
    cameras: tuple[str, ...]  # sorted distinct non-empty did over seeds + grown
    clashes: int  # N8
    near: tuple[tuple[int, float], ...]  # (index of another group, likeness of the two centroids), best first
    pieces: int  # how many pieces were joined into it (N10); 1 = none
    listed_like: tuple[tuple[str, float], ...]  # N11: (listed person, likeness) it looks like, best first


@dataclass(frozen=True)
class Result:
    groups: tuple[Group, ...]
    nights: tuple[NightBars, ...]  # in day order
    pair_bar: float | None  # None when no night was used
    join_bar: float | None
    candidates: int  # over all used nights, before max_seeds
    dropped: int  # candidates left out by max_seeds
    leak: tuple[int, int]  # (staff-confirmed listed pictures tested, of which would join a group)
    merge_bar: float | None = None  # N10: the bar pieces are joined at; None when nothing could be joined


@dataclass(frozen=True)
class Stranger:
    """A person a reviewer confirmed as one new person: fixed, given by the face vectors the reviewer saw (N12)."""

    key: str  # the stranger's id
    seeds: tuple  # the face vectors a person confirmed (numeric 1-D array-likes)


@dataclass(frozen=True)
class Assigned:
    joins: dict  # sid -> (stranger key, score): the faces that join a stranger (N12)
    looks: dict  # sid -> (stranger key, score): faces with human=True that look like a stranger (N14 input)
    clashes: dict  # stranger key -> same-moment clashes among its joined faces (the N8 count)
    nights: tuple  # NightBars, in day order, as discover reports them for these faces
    join_bar: float | None  # the highest join bar of the used nights; None when no night was used


@dataclass(frozen=True)
class _Row:
    face: Face
    unit: np.ndarray
    quality: float | None


@dataclass(frozen=True)
class _Used:
    """What a used night leaves behind for growth and the leak count."""

    ix: np.ndarray  # row numbers of the night's faces, sid order
    best: np.ndarray  # per face: its highest score against the night's listed centroids
    gate: float
    join: float
    pair: float
    sets: tuple  # (listed person, the row numbers of the members in sid order) of every listed person of the night


def _unit(x) -> np.ndarray | None:
    """The vector scaled to length 1, or None when it is not usable (one bad row must not stop the night)."""
    try:
        a = np.asarray(x)
        if a.dtype.kind not in "fiu":
            return None
        a = a.astype(float)
    except (TypeError, ValueError):
        return None
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all():
        return None
    n = float(np.linalg.norm(a))
    return a / n if n > 0 else None


def _quality(x) -> float | None:
    """A face quality as a float, or None when it is not a finite real number (a bool is not one)."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real):
        return None
    try:
        q = float(x)
    except (OverflowError, ValueError):
        return None
    return q if math.isfinite(q) else None


def _scaled(s: np.ndarray) -> np.ndarray | None:
    """The sum scaled to length 1, or None when the vectors cancelled out."""
    n = float(np.linalg.norm(s))
    return s / n if n > 1e-12 else None


def _prepare(faces: Iterable[Face]) -> list[_Row]:
    """Rows with clean vectors, in sid order (so no float sum or tie depends on the order given) (N0)."""
    faces = list(faces)
    again = sorted(s for s, n in Counter(f.sid for f in faces).items() if n > 1)
    if again:
        raise ValueError(f"repeated sid: {again[0]}")
    rows = []
    for f in sorted(faces, key=lambda f: f.sid):
        u = _unit(f.vec)
        if u is not None:
            rows.append(_Row(f, u, _quality(f.quality)))
    sizes = Counter(r.unit.size for r in rows)
    if len(sizes) > 1:
        usual = min(sizes, key=lambda d: (-sizes[d], d))
        odd = next(r for r in rows if r.unit.size != usual)
        raise ValueError(f"vec of {odd.face.sid} has {odd.unit.size} values, the others have {usual}")
    return rows


def _judge_day(day: str, ix: list[int], rows: list[_Row], U: np.ndarray, p: Params):
    """N1-N4 for one night. Returns (its NightBars, _Used or None when the night is not used, candidate row numbers)."""
    n = len(ix)
    q = np.array([rows[i].quality if rows[i].quality is not None else np.nan for i in ix], dtype=float)
    known = np.isfinite(q)
    clear = np.zeros(n, dtype=bool)
    if known.any():
        cut = float(np.quantile(q[known], 1 - p.clear_share))
        clear[known] = q[known] >= cut
    held: dict[str, list[int]] = {}
    for k in np.flatnonzero(clear):
        who = rows[ix[k]].face.listed
        if who is not None:
            held.setdefault(who, []).append(ix[k])
    people = []  # (members' unit vectors, their sum, the centroid)
    who_of = []  # the listed person of each entry of people
    for who in sorted(held):
        if len(held[who]) >= p.min_listed:
            M = U[held[who]]
            s = M.sum(axis=0)
            c = _scaled(s)
            if c is not None:
                people.append((M, s, c))
                who_of.append(who)

    def bars(status, gate=None, pair=None, join=None, candidates=0):
        return NightBars(day, status, n, int(clear.sum()), len(people), candidates, gate, pair, join)

    if len(people) < 2:
        return bars("no_listed"), None, []
    C = np.stack([c for _, _, c in people])
    owner = np.concatenate([np.full(len(M), g) for g, (M, _, _) in enumerate(people)])
    members = np.concatenate([M for M, _, _ in people])
    own = []
    for M, s, _ in people:
        rest = s - M  # each member's own group without itself
        length = np.linalg.norm(rest, axis=1)
        ok = length > 1e-9
        own.append(np.einsum("ij,ij->i", M[ok], rest[ok]) / length[ok])
    own = np.concatenate(own)
    if own.size == 0:  # every group is a single picture: nobody can be scored against their own group
        return bars("no_listed"), None, []
    against = members @ C.T
    against[np.arange(len(members)), owner] = -np.inf
    other = against.max(axis=1)
    cross = [(people[g][0] @ people[h][0].T).ravel() for g in range(len(people)) for h in range(g + 1, len(people))]
    pairs = np.concatenate(cross)
    if pairs.size < p.min_pairs:
        return bars("no_pairs"), None, []
    gate = float(np.quantile(other, p.stranger_q))
    join = float(np.quantile(own, p.join_q))
    pair = float(np.quantile(pairs, 1 - p.pair_fmr))
    best = (U[ix] @ C.T).max(axis=1)
    cands = [ix[k] for k in range(n)
             if clear[k] and not rows[ix[k]].face.named and not rows[ix[k]].face.human and best[k] < gate]
    sets = tuple((who, held[who]) for who in who_of)
    return bars("used", gate, pair, join, len(cands)), _Used(np.array(ix), best, gate, join, pair, sets), cands


def _average_linkage(V: np.ndarray, bar: float) -> list[list[int]]:
    """Average linkage over unit vectors: merge the two clusters whose cross pairs have the highest mean dot product
    while that mean is >= bar. Lance-Williams update of a float64 matrix; ties go to the lowest (row, column), where a
    cluster's position is its lowest member. Each row remembers its best column, so a merge costs one pass over the
    rows that pointed at the two merged clusters, not a search of the whole matrix. Returns the clusters as sorted
    index lists, ordered by their first index."""
    n = len(V)
    if n == 0:
        return []
    sim = np.empty((n, n))
    for r in range(n):  # row by row, so sim is exactly symmetric whatever the matrix product does
        sim[r, r] = -np.inf
        if r + 1 < n:
            row = V[r] @ V[r + 1:].T
            sim[r, r + 1:] = row
            sim[r + 1:, r] = row
    size = np.ones(n)
    alive = np.ones(n, dtype=bool)
    members = [[i] for i in range(n)]
    nn = sim.argmax(axis=1)
    top = sim[np.arange(n), nn]
    for _ in range(n - 1):
        i = int(np.argmax(top))  # the lowest row holding the highest value
        if not top[i] >= bar:
            break
        j = int(nn[i])  # its lowest column; j > i because sim is symmetric and row i came first
        total = size[i] + size[j]
        new = (size[i] * sim[i] + size[j] * sim[j]) / total
        alive[j] = False
        new[~alive] = -np.inf
        new[i] = -np.inf
        sim[i, :] = new
        sim[:, i] = new
        sim[j, :] = -np.inf
        sim[:, j] = -np.inf
        size[i] = total
        members[i] += members[j]
        members[j] = []
        top[j] = -np.inf
        rest = np.flatnonzero(alive)
        rest = rest[rest != i]
        stale = (nn[rest] == i) | (nn[rest] == j)
        keep = rest[~stale]
        v = sim[keep, i]
        better = (v > top[keep]) | ((v == top[keep]) & (i < nn[keep]))
        top[keep[better]] = v[better]
        nn[keep[better]] = i
        for k in [i, *rest[stale].tolist()]:
            nn[k] = int(np.argmax(sim[k]))
            top[k] = sim[k, nn[k]]
    return sorted(sorted(m) for m in members if m)


def _window_centroids(used: dict[str, _Used], rows: list[_Row], U: np.ndarray, p: Params) -> dict[str, np.ndarray]:
    """N10/N11: a centroid per listed person over every used night: their members of each night (clear, named by face,
    the person among that night's listed people) and every picture staff confirmed as them (any clarity, on any used
    night), each picture once. A person needs min_listed such pictures and a sum that does not cancel out."""
    faces: dict[str, set[int]] = {}
    for day in sorted(used):
        for who, held in used[day].sets:
            faces.setdefault(who, set()).update(held)
        for i in used[day].ix:
            who = rows[i].face.confirmed
            if who is not None:
                faces.setdefault(who, set()).add(int(i))
    out = {}
    for who in sorted(faces):
        if len(faces[who]) >= p.min_listed:
            c = _scaled(U[sorted(faces[who])].sum(axis=0))
            if c is not None:
                out[who] = c
    return out


def _merge_bar(used: dict[str, _Used], U: np.ndarray, window: dict[str, np.ndarray], p: Params) -> float | None:
    """N10 yardstick: halfway between how alike the centroids of two sets of piece_size pictures of DIFFERENT listed
    people can be (the highest seen, or the highest between two people's window centroids if that is higher) and of the
    SAME listed person (a low quantile), over all used nights together."""
    owners, cents = [], []
    for day in sorted(used):
        for who, held in used[day].sets:
            M = U[held]
            for start in range(0, len(M) - p.piece_size + 1, p.piece_size):  # a smaller leftover is not a set
                c = _scaled(M[start:start + p.piece_size].sum(axis=0))
                if c is not None:
                    owners.append(who)
                    cents.append(c)
    if len(cents) < 2:
        return None
    ids = {who: k for k, who in enumerate(sorted(set(owners)))}
    owner = np.array([ids[who] for who in owners])
    C = np.stack(cents)
    first, second = np.triu_indices(len(C), 1)
    dots = (C @ C.T)[first, second]
    alike = owner[first] == owner[second]
    same, diff = dots[alike], dots[~alike]
    if same.size < p.min_pairs or diff.size < p.min_pairs:
        return None
    lo, hi = float(diff.max()), float(np.quantile(same, p.merge_same_q))
    if len(window) >= 2:  # averaging a whole window of pictures makes two people's centroids MORE alike
        W = np.stack([window[who] for who in sorted(window)])
        a, b = np.triu_indices(len(W), 1)
        lo = max(lo, float((W @ W.T)[a, b].max()))
    return (lo + hi) / 2 if hi > lo else None


def _clashes(members: list[int], rows: list[_Row], window: int) -> int:
    """N8: pairs of pictures on one camera, in different tracks, closer in time than the window."""
    by_camera: dict[str, list[tuple[int, int]]] = {}
    for i in members:
        f = rows[i].face
        if f.did and f.track is not None:
            by_camera.setdefault(f.did, []).append((f.ts, f.track))
    total = 0
    for items in by_camera.values():
        items.sort()
        for a in range(len(items)):
            b = a + 1
            while b < len(items) and items[b][0] - items[a][0] < window:
                if items[b][1] != items[a][1]:
                    total += 1
                b += 1
    return total


def _judge_days(rows: list[_Row], U: np.ndarray, p: Params):
    """N1-N4 for every night of the window. Returns (the NightBars in day order, {day: _Used} of the used nights, the
    candidate row numbers of all used nights, night by night)."""
    by_day: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_day.setdefault(r.face.day, []).append(i)
    nights, used, cands = [], {}, []
    for day in sorted(by_day):
        night, state, c = _judge_day(day, by_day[day], rows, U, p)
        nights.append(night)
        if state is not None:
            used[day] = state
            cands += c
    return nights, used, cands


def discover(faces: Iterable[Face], params: Params = Params()) -> Result:
    p = params
    rows = _prepare(faces)
    U = np.stack([r.unit for r in rows]) if rows else np.empty((0, 0))
    nights, used, cands = _judge_days(rows, U, p)
    if not used:
        return Result((), tuple(nights), None, None, 0, 0, (0, 0))
    pair_bar = max(u.pair for u in used.values())
    join_bar = max(u.join for u in used.values())

    # N5: the candidates of every used night, grouped together
    cands.sort()  # row numbers run in sid order
    total = len(cands)
    if total > p.max_seeds:
        clearest = sorted(cands, key=lambda i: (-rows[i].quality, rows[i].face.sid))[:p.max_seeds]
        cands = sorted(clearest)
    dropped = total - len(cands)
    clusters = _average_linkage(U[cands], pair_bar) if cands else []

    # N6: groups, biggest first, then by the lowest sid
    seeds = []
    for cl in clusters:
        if len(cl) >= p.min_group:
            mine = [cands[k] for k in cl]
            seeds.append(sorted(mine, key=lambda i: (-rows[i].quality, rows[i].face.sid)))
    seeds.sort(key=lambda s: (-len(s), min(rows[i].face.sid for i in s)))

    # N10: pieces of one person are joined by comparing their centroids; a joined group is compared by ITS OWN centroid
    # (all its seeds), so no two finished groups are at or above the merge bar
    window = _window_centroids(used, rows, U, p)
    merge_bar = _merge_bar(used, U, window, p)
    pieces = [1] * len(seeds)
    if merge_bar is not None and len(seeds) >= 2:
        centre = [_scaled(U[s].sum(axis=0)) for s in seeds]
        while True:
            live = [g for g, c in enumerate(centre) if c is not None]
            if len(live) < 2:
                break
            C = np.stack([centre[g] for g in live])
            first, second = np.triu_indices(len(live), 1)  # row-major: the lowest (first, second) wins a tie
            dots = (C @ C.T)[first, second]
            k = int(np.argmax(dots))
            if not dots[k] >= merge_bar:
                break
            a, b = live[first[k]], live[second[k]]  # a < b: the joined group keeps a's place
            seeds[a] = sorted(seeds[a] + seeds[b], key=lambda i: (-rows[i].quality, rows[i].face.sid))
            pieces[a] += pieces[b]
            centre[a] = _scaled(U[seeds[a]].sum(axis=0))
            del seeds[b], pieces[b], centre[b]
        order = sorted(range(len(seeds)), key=lambda k: (-len(seeds[k]), min(rows[i].face.sid for i in seeds[k])))
        seeds = [seeds[k] for k in order]
        pieces = [pieces[k] for k in order]

    # N7: growth against the seeds' centroids only
    G = np.zeros((len(seeds), U.shape[1]))
    valid = np.zeros(len(seeds), dtype=bool)
    for g, s in enumerate(seeds):
        c = _scaled(U[s].sum(axis=0))
        if c is not None:
            G[g] = c
            valid[g] = True
    is_seed = np.zeros(len(rows), dtype=bool)
    for s in seeds:
        is_seed[s] = True
    grown: list[list[tuple[float, str, int]]] = [[] for _ in seeds]
    would_join = 0
    tested = 0
    for u in used.values():
        mine = u.ix
        confirmed = np.array([rows[i].face.confirmed is not None for i in mine], dtype=bool)
        tested += int(confirmed.sum())
        if not seeds:
            continue
        S = U[mine] @ G.T
        S[:, ~valid] = -np.inf
        where = S.argmax(axis=1)  # the first of equal scores: the lower group number
        score = S[np.arange(len(mine)), where]
        outside = (u.best < u.gate) & (score >= join_bar)
        free = np.array([not (rows[i].face.named or rows[i].face.human) for i in mine], dtype=bool)
        free &= ~is_seed[mine]
        for k in np.flatnonzero(outside & free):
            grown[int(where[k])].append((float(score[k]), rows[mine[k]].face.sid, int(mine[k])))
        would_join += int((outside & confirmed).sum())  # N9: any clarity, named or not

    # N8: the finished groups
    near_of = G @ G.T if seeds else np.empty((0, 0))
    groups = []
    for g, s in enumerate(seeds):
        add = sorted(grown[g], key=lambda t: (-t[0], t[1]))
        everyone = s + [t[2] for t in add]
        near = sorted(((h, float(near_of[g, h])) for h in range(len(seeds))
                       if h != g and valid[g] and valid[h] and near_of[g, h] >= join_bar),
                      key=lambda t: (-t[1], t[0]))
        like = []  # N11
        if merge_bar is not None and valid[g]:
            like = sorted(((who, float(G[g] @ c)) for who, c in window.items() if G[g] @ c >= merge_bar),
                          key=lambda t: (-t[1], t[0]))
        groups.append(Group(
            tuple(rows[i].face.sid for i in s), tuple(t[1] for t in add),
            tuple(sorted({rows[i].face.day for i in everyone})),
            tuple(sorted({rows[i].face.did for i in everyone if rows[i].face.did})),
            _clashes(everyone, rows, p.same_moment_ms), tuple(near), pieces[g], tuple(like)))
    return Result(tuple(groups), tuple(nights), pair_bar, join_bar, total, dropped, (tested, would_join), merge_bar)


def assign(faces: Iterable[Face], strangers: Iterable[Stranger], params: Params = Params()) -> Assigned:
    """N12: growth into FIXED people, rule N7 with the groups replaced by the strangers. The faces are prepared (N0)
    and the nights judged (N1-N4) exactly as discover does. A stranger's centroid is its usable seed vectors, each
    scaled to length 1, summed and scaled to length 1 (a stranger with no usable seed, or whose seeds cancel out, has no
    centroid and takes nothing). A face of a used night that is not named, has no human overlay and scores below its own
    night's gate against every listed person joins the stranger it is most like (a tie goes to the lower key) when that
    likeness is at or above the join bar, whatever its clarity. N14 input: a face WITH a human overlay, on any night,
    that is that much like a stranger is listed in ``looks``, whatever its listed scores."""
    p = params
    rows = _prepare(faces)
    U = np.stack([r.unit for r in rows]) if rows else np.empty((0, 0))
    nights, used, _ = _judge_days(rows, U, p)
    join_bar = max(u.join for u in used.values()) if used else None

    people = sorted(strangers, key=lambda s: s.key)
    again = sorted(k for k, n in Counter(s.key for s in people).items() if n > 1)
    if again:
        raise ValueError(f"repeated stranger key: {again[0]}")
    size = U.shape[1] if rows else None  # with no usable face the strangers' seeds must agree among themselves
    keys, cents = [], []
    for s in people:
        units = [u for u in (_unit(v) for v in s.seeds) if u is not None]
        for u in units:
            if size is None:
                size = u.size
            elif u.size != size:
                raise ValueError(f"a seed of stranger {s.key} has {u.size} values, expected {size}")
        c = _scaled(np.stack(units).sum(axis=0)) if units else None
        if c is not None:
            keys.append(s.key)
            cents.append(c)
    if not keys:
        return Assigned({}, {}, {}, tuple(nights), join_bar)
    if not rows:
        return Assigned({}, {}, {k: 0 for k in keys}, tuple(nights), join_bar)

    S = U @ np.stack(cents).T
    where = S.argmax(axis=1)  # the first of equal scores: the lower key, as the strangers are in key order
    score = S[np.arange(len(rows)), where]
    joins: dict[str, tuple[str, float]] = {}
    mine: dict[str, list[int]] = {k: [] for k in keys}
    for u in used.values():
        for pos, i in enumerate(u.ix):
            f = rows[i].face
            if u.best[pos] < u.gate and not f.named and not f.human and score[i] >= join_bar:
                joins[f.sid] = (keys[where[i]], float(score[i]))
                mine[keys[where[i]]].append(int(i))
    looks: dict[str, tuple[str, float]] = {}
    if join_bar is not None:
        for i, r in enumerate(rows):
            if r.face.human and score[i] >= join_bar:
                looks[r.face.sid] = (keys[where[i]], float(score[i]))
    clashes = {k: _clashes(m, rows, p.same_moment_ms) for k, m in mine.items()}
    return Assigned(joins, looks, clashes, tuple(nights), join_bar)


def unknown(faces: Iterable[Face], params: Params = Params(),
            skip: Iterable[str] = ()) -> dict[str, tuple[float, float]]:
    """N15: the "nobody we know" calls. The faces are prepared (N0) and the nights judged (N1-N4) exactly as discover
    and assign do. Every face of a used night that is among its night's clearest share (N1), is not named, has no human
    overlay and scores below its night's gate against every listed person is a call (these are exactly the night's
    candidates), unless its sid is in ``skip``. -> {sid: (best listed score, the night's gate)}; a night that is not
    used gives none."""
    rows = _prepare(faces)
    U = np.stack([r.unit for r in rows]) if rows else np.empty((0, 0))
    _, used, cands = _judge_days(rows, U, params)
    left = set(skip)
    seen: dict[int, tuple[float, float]] = {}
    for u in used.values():
        for pos, i in enumerate(u.ix):
            seen[int(i)] = (float(u.best[pos]), float(u.gate))
    return {rows[i].face.sid: seen[i] for i in cands if rows[i].face.sid not in left}
