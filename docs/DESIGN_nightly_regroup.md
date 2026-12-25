# Nightly regroup: sorting the pictures inside each named person

Status: PROPOSED, prototype stage (owner 2026-11-20). Nothing here is wired into `run` yet.

## Why

Three layers name a picture, each more accurate than the one below:

1. **The board's name**, given live with small models. A board-named person can hold pictures of several people.
2. **The nightly machine name**, given by this job with larger face and body models and the whole day at hand.
3. **A human confirmation**, final and ground truth.

Until 0.2.6 the job learned who is who only from human names (plan §5.3: "never machine labels"), so it could not
work where nobody had confirmed every person. Owner, 2026-11-20: the board's names are the starting point, with or
without human confirmation; the job's task is to **sort the pictures inside each named person**. If A holds
pictures of A, B and C, A must end up holding only A, and the others must move to B and C.

Owner's steps:

- A person **with** human-confirmed pictures: start from those, keep what matches, take out what does not.
- A person **without**: majority vote. The biggest group of look-alike pictures is that person; the rest goes to
  a pool.
- At the end, every pooled picture is assigned to the cleaned person it fits.

Four safeguards the owner agreed to:

1. **The majority can be the wrong person.** If two names end up showing the same face, the machine names
   neither and reports the pair as a question for a human.
2. **The pool has a "nobody" exit.** A picture is named only when it clearly fits exactly one person.
3. **Pictures the board left unnamed go into the pool too.**
4. **"Fits" is set per site from that site's own pictures**, never carried over from another site.

And one rule of hygiene: the sort is redone from scratch every night from the board's names, the human
confirmations and, for people with too few pictures tonight, the face names the nightly machine gave earlier
nights' pictures ("Earlier nights"; owner 2026-11-21: "a picture belongs to someone, and it was decided already").
Once the sorter is the nightly job (plan decision 38), those are its own earlier names. They enter only as weak
names: re-judged every night, never above a human, and a person whose machine names disagree with human answers
is not topped up (E5).

**Changed 2026-12-23 (#223, plan decision 49): only pictures a human checked are examples**, the same rule on every
site. The nightly run no longer hands in the board's names, staff names without the reviewed mark, or its own earlier
names. Why: a picture the board named wrongly became an example of the wrong person, so the sorter tended to repeat
the mistake it is there to correct. What follows from it:

- A person's group is their anchors (F3 "Own groups"): with fewer than `min_anchors` checked faces they have no group
  and get no machine name. The "majority vote" for a person without confirmed pictures is
  no longer used by the run.
- A site gets machine names only when at least two people have such a group and `min_impostors` checked faces of others
  stand against each (F5). A site where nobody has checked anything gets none, and so no stranger labels either (that
  step needs listed people named from the face). The run still finishes.
- The board's name keeps its other role: it is what a machine name is compared with (`agree` / `relabel` / `promote`),
  and it stays on every picture the sorter leaves unnamed.
- The weak-name rules (F1, F2, the votes of F3, E1-E7) stay in the module. They act only when the caller passes weak
  names, which the run does only with `--earlier-nights N`, N above 0.

**Changed 2026-12-25 (#227, plan decision 50): the answers "not on the list" are examples too, and answers do not
expire.** Until then the sorter knew listed people only. Someone who is not on the list got the name of the listed
person they look most like, however many of their pictures people had marked. Now a face name falls when the picture is
clearly nearer to such marked pictures than that person's own checked pictures are (F7). And checked pictures count
however old they are ("Kept answers"): once the system runs by itself people answer rarely, and with a memory of 60
days the machine would forget everybody.

## Terms

- **Item**: one picture (sighting) with what the sort needs.
- **Weak name**: a name nobody confirmed that the caller offers as a starting point. Until 2026-12-23 the run passed
  a staff name without the reviewed mark, else the board's name; now it passes none (plan decision 49), except the
  job's own earlier names with `--earlier-nights N`.
- **Anchor**: the person a human confirmed for this very picture (the reviewed mark, or a check-page / correction
  list answer). Final.
- **Group**: the pictures currently held under one person.
- **Centroid**: the average of a group's face vectors, scaled back to length 1.
- **Score**: the similarity of a picture to a group. Face: dot product with the group's centroid. Body: mean of
  the picture's top-k dot products with the group's body examples of that day.
- **Leave-one-out (LOO)**: when a picture is itself a member of the group it is scored against, the group is
  taken without that picture.
- **Impostors of a group**: pictures held by the *other* groups, and other people's anchors.
- **Floor of a group**: the score that only a share `fmr` of its impostors exceed. Per group, per site, per night,
  and per quality class (F5).
- **Own bar of a group**: the score below which only a share `own_share` of the group's own members fall (their
  leave-one-out scores, per quality class). A picture below it does not look like that person the way their own
  pictures do (F5).
- **Naming bar**: what a face must score to be named: the higher of the floor and the own bar. The floor says "more
  than the other listed people look like this person", the own bar says "as much as this person's own pictures do".
- **Face quality**: how clear a face is, by the face model's own measure (the length of its feature vector before
  scaling). Low quality = a blurred, turned or small face.
- **Hard picture**: a face among the least clear share `hard_share` of the night's work set. Every other face is
  an **easy picture**. Faces of unknown quality are easy.
- **Probe**: a picture of the night being sorted. Only probes get an output row; other items only help.
- **Unlisted picture**: a picture a human looked at and marked "not on the list". It shapes no group and no bar; only F7
  uses it.
- **Lead** of a picture for a person: how much nearer it is to that person's own checked pictures than to the unlisted
  pictures (the mean of its `unlisted_topk` highest similarities to each, the picture itself left out). Below 0: nearer
  to people who are not on the list.

## Module

`src/vbb_reid_server/regroup.py`, pure functions: numpy only, no file or network access, no randomness, no
import from the rest of the package. `tests/test_regroup.py` builds its own synthetic vectors.

```python
@dataclass(frozen=True)
class Item:
    sid: str
    probe: bool
    weak: str | None
    anchor: str | None
    face: np.ndarray | None   # unit vector of one clear face, else None
    body: np.ndarray | None   # unit vector; the caller passes it for probe-day items only
    face_quality: float | None = None   # the face's quality (see Terms); None = unknown
    unlisted: bool = False    # a human looked at this very picture: nobody on the list (F7)

@dataclass(frozen=True)
class Params:
    fmr: float = 0.02         # share of a group's impostors allowed above its floor (0.005 until 2026-12-23, see F5)
    min_core: int = 5         # members with a vector a group needs to act
    min_anchors: int = 3      # with this many anchors holding a face, the group starts from them alone
    min_impostors: int = 30   # impostor scores a group needs before it may name anything
    rounds: int = 10          # cap on cleaning rounds
    dup_share: float = 0.25   # see "Disputes"
    body_topk: int = 3
    hard_share: float = 0.25  # share of the least clear faces judged by bars of their own (F5); 0 = one class
    own_share: float = 0.05   # a name also needs a score above this quantile of the group's own members' scores
                              # (F5); inside (0, 0.5), and no value turns it off (owner 2026-12-21)
    unlisted_share: float = 0.10  # F7: a name falls below this quantile of the leads of the person's own checked
                              # pictures; inside (0, 0.5), and no value turns it off
    unlisted_topk: int = 3    # F7: how many nearest pictures of each side are compared

@dataclass(frozen=True)
class Name:
    sid: str
    person: str | None        # None = the machine makes no claim
    via: str | None           # "anchor" | "face" | "body" | None
    score: float | None       # named: that person's score; ambiguous / not_nearest: the best CLEARED group's score;
                              # otherwise the picture's best score
    floor: float | None       # the bar that score was compared with: for faces the naming bar (F5), for clothes the floor
    reason: str               # see "Reasons"
    others: tuple[str, ...]   # ambiguous: every group whose floor it cleared; disputed: the names in dispute;
                              # not_nearest: the cleared group's names, then the nearest group's; a face that
                              # cleared no bar (below_floor / no_floor): the nearest group's names; not_listed:
                              # the person whose name was taken back
    lead: float | None = None # F7: the picture's lead for that person; None = not compared

@dataclass(frozen=True)
class GroupReport:
    person: str               # for a disputed set: the names joined with "|"
    n_weak: int               # the group's weak pictures (its candidates without the anchors)
    n_anchor: int             # anchors with a face
    n_members: int            # members after cleaning
    anchor_seeded: bool       # made from a person's anchors because no weak group was theirs
    active: bool
    floor: float | None       # the bar for easy pictures; None when it could not be set
    coverage: float | None    # share of its own members whose LOO score clears the bar of their own class
    disputed_with: tuple[str, ...]
    floor_hard: float | None = None   # the bar for hard pictures (faces only; bodies leave it None)
    own_bar: float | None = None      # the own bar for easy pictures (faces only; None when the group has fewer than
                                      # 2 members with a score, and then it names nothing; bodies leave it None)
    own_bar_hard: float | None = None # the own bar for hard pictures (faces only)
    lead_bar: float | None = None     # F7: the lead a face name needs (faces only; None = not compared)

@dataclass(frozen=True)
class Result:
    names: dict[str, Name]            # probe sids only
    face_groups: dict[str, GroupReport]
    body_groups: dict[str, GroupReport]
    disputes: tuple[tuple[str, str, float, float], ...]   # (a, b, look(b into a), look(a into b)), a < b
    displaced: tuple[tuple[str, str], ...]                # (weak name, the confirmed person its group belongs to)
    refuted: tuple[str, ...]                              # names whose own group was dropped: confirmed elsewhere
    dissolved: tuple[tuple[str, tuple[str, ...]], ...]    # (the pile's weak names joined by "|", the people who
                                                          #  claimed it, sorted): see F3
    rounds: int
    n_unlisted: int = 0                                   # unlisted pictures with a usable face (F7)

def regroup(items: Iterable[Item], params: Params = Params()) -> Result: ...
```

`Params.__post_init__` rejects `fmr` outside (0, 1), `dup_share` outside (0, 1], `hard_share` outside [0, 1),
`own_share` and `unlisted_share` outside (0, 0.5) (NaN included),
`min_core` below 2 (a group of one cannot be scored without itself) and the other counts below 1. A person string
containing `|` raises `ValueError`: `|` joins the names of a disputed set.

## Faces

Work set: items whose `face` is usable (see "Input rules"). The order is **group first, name second**: groups come
from the names the pictures carry, confirmed pictures then say whose group each one is, and only then is each
group cleaned. (The first version let a person's confirmed pictures replace the group's average face and moved
pictures between names while cleaning. Checked on saved data, 2026-11-20: confirmed pictures are mostly
corrections of the board's mistakes, so the hardest pictures, and made loose groups; and pictures that fit nobody
drifted from group to group.)

**F1. Weak groups.** For each name `g`, `W_g` = the items with `weak == g` and no anchor. The weak group is active
when it has at least `min_core` pictures. Anchored items take no part in forming weak groups: an anchored item's
weak name is ignored everywhere.

**F2. Look-alike names.** Judged once, on the weak groups.

- `own_a` = median LOO score of `a`'s pictures against `a`.
- `look(b into a)` = share of `b`'s pictures whose score against `a` is at least `own_a`.

Two active weak groups **look alike** when both `look(b into a)` and `look(a into b)` are at least `dup_share`.
This fires when about half or more of one name's pictures show the other's face, the case a majority vote cannot
settle. Look-alike pairs are joined transitively into sets, and each set becomes one merged group (its pictures:
the union).

**F3. Confirmed pictures choose their group.** Every anchor is scored against every group from F2 (weak pictures
only). An anchor **votes** for the group it scores highest against, provided that score is at least that group's
`own` (it looks like a typical picture of the group); otherwise it does not vote. A person's **home** is the group
with the most of their votes, when those votes number at least `max(2, ceil(dup_share * anchors of that person))`
and strictly more than any other group got. Then every group gets its label:

- **Exactly one person's home**: the group is that person's. Each of its weak names that is not that person is
  listed in `Result.displaced` as `(weak name, person)`.
- **Home of two or more people**: the pile is mixed. Its average is a blend of several faces, which is why
  several people's confirmed pictures match it, and a blend cannot tell them apart. The pile is **dissolved**: no
  group is made from it, its weak pictures go to the pool, and `Result.dissolved` gets `(its weak names joined by
  "|", the people)`. Each of those people is then served by the own-group rule below.
- **Nobody's home, a merged set**: a **disputed set** of its names: it competes, but gives no name. Nobody knows
  which name owns the face.
- **Nobody's home, a single name**: it keeps that name, unless that name's person has a home elsewhere (a
  dissolved pile counts). Then the name is **refuted** here: the group is dropped, its pictures go to the pool, the
  name goes into `Result.refuted`.

  A known limit (adversarial review, 2026-11-21): a pile under a person's name keeps that name even when it shows
  someone else, as long as that person's confirmed pictures choose no pile at all; their confirmed pictures are then
  blended into it. The obvious fix, refuting a pile that not one of its person's confirmed pictures chose, was built
  and measured: 2 more right names on the six office-linaro nights, but 10 fewer on the simulated quiet nights with
  the top-up (114 → 104), because a topped-up pile is tight and its person's hard confirmed pictures never look
  typical of it. Reverted. Refuting whenever the votes fell short of a home was worse still: 32 fewer right names
  and 6 more wrong. Judging each confirmed picture's vote within its quality class (hard against the pile's hard
  pictures, as the bars do in F5) was tried too, 2026-11-21: alone it changed no home and no score at either site;
  with the refuting rule the quiet nights still fell (114 → 109). Not adopted.

**Own groups.** A person with anchors and no group labelled with exactly their name (a disputed set that contains
their name does not count) gets a group of their own when they have at least `min_anchors` anchors, or when their
anchors plus their own weak pictures (those of an inactive weak group) number at least `min_core`. That group's
members to start with are those anchors and those weak pictures; its `GroupReport.anchor_seeded` is true.

Anchors are members of the group labelled with exactly their person's name whenever that group exists, and are
never removed from it. They are never members of a disputed set. A person with no such group (too few anchors for
an own group) has anchors in no group; each still keeps its own name (F6).

(Checked on saved DHW data, 2026-11-20: the 6 and 22 confirmed pictures of two people both chose the pile of two
look-alike board names. Keeping that pile as a disputed set of the two people named 2 of 41 held-out confirmed
pictures right; dissolving it and giving each person their own group named 11 right, 0 wrong.)

**F4. Cleaning only removes.** A group's candidates are its weak pictures plus its anchors. Nothing ever moves to
another group here; that is F6's job. Repeat at most `rounds` times:

1. Centroid of every active group from its current members (first round: all its candidates).
2. First round: a non-anchor candidate is a member while its own group is the active group it scores highest
   against (LOO; a tie counts as its own).
3. Later rounds: set the floors (F5) from the current members. A non-anchor candidate is a member when its score
   clears its own group's floor and no other group's, all floors of the candidate's own class (easy or hard). If
   its own group has no floor, rule 2 applies to it.
4. A group left with fewer than `min_core` members and fewer than `min_anchors` anchors becomes inactive for good.
5. Stop when a later round changes no membership and drops no group.

Membership is judged over all candidates every round, so a picture removed early can come back once the group has
sharpened. The **pool** is every item that is no member at the end: no weak name, a weak name whose group is
inactive, refuted or dropped, or a candidate the cleaning removed. Pool items never shape a centroid or a floor.

**F5. Floors.** Fewer than two active groups: nothing is named (`reason="no_groups"`).

Quality classes: with `hard_share > 0`, take the face qualities known in the work set; a face whose quality is
strictly below their `hard_share` quantile (`numpy.quantile`, default method) is hard, every other face is easy.
With `hard_share == 0`, or no quality known, every face is easy. Each active group gets two floors, one per class:
a picture is only ever compared with the floors of its own class. (Why: hard pictures of different people look
more alike than easy ones, so a bar set mostly by easy pictures lets hard impostors through. Checked on saved DHW
data, 2026-11-20: with half the confirmations as anchors, wrong names fell from 7 to 3, right names 12 to 13;
office-linaro unchanged.)

For each active group `g` and class `c`, its impostor scores are the scores against `g` of every member of class
`c` of every other active group (anchors included). With fewer than `min_impostors` of them, the class falls back
to the impostors of both classes. `floor_g` of class `c` is the higher of two estimates of the score only a share
`fmr` of those impostors exceed:

- counted: the smallest impostor score such that at most a share `fmr` of the impostor scores are strictly above
  it. With fewer than `1 / fmr` scores this is simply the highest one, which a fresh impostor beats far more
  often than `fmr`;
- fitted: `mean + z * std` of the impostor scores (population std), with `z` the normal quantile of `1 - fmr`
  (`statistics.NormalDist().inv_cdf`). It covers the small-sample case; the counted one covers a tail heavier
  than normal.

With fewer than `min_impostors` impostor scores even after the fallback, the group has no floor in either class:
it names nothing (`reason="no_floor"` when it would have been the best group), and it cannot make a picture
ambiguous. It still counts as a picture's nearest group (F6), so a picture nearer to it than to the one group whose
bar it cleared is `not_nearest`: a group too thin for a bar can stop a wrong name, never give one.
`GroupReport.floor` is the easy floor, `floor_hard` the hard one, and `Name.floor` the floor of the picture's own
class.

**Why `fmr` is 0.02** (2026-12-22, #222; 0.005 before). The floor is measured on the example pictures, so it moves when
the examples change. With human-checked examples only, 62 of the 64 right face names lost in one DHW room were nearest to
the right person and stopped by the floor: their score had fallen by 0.040 while the floor had risen by 0.048 (medians).
Replays of the real sorter, right corrections of the board / wrong names, each checked picture judged with its own answer
hidden (office-linaro 31 nights, DHW 32):

| | before (all names as examples, 0.005) | checked examples, 0.005 | checked examples, 0.02 |
|---|---|---|---|
| office-linaro | 39 / 2 | 39 / 4 | 41 / 2 |
| DHW, room 73 | 186 / 418 | 142 / 75 | 262 / 121 |
| DHW, room 74 | 59 / 72 | 38 / 29 | 63 / 56 |
| DHW stranger labels | 2,642 | 1,955 | 2,857 |

**Room 73's drop in wrong names comes almost entirely from the first 8 nights**, when little had been checked (11-20 to
11-24: 51-93 checked faces of 3 people; 12-21: 1,757 of 6). Room 73 again, with `fmr` 0.02 alone as a third version:

| | before | `fmr` 0.02 alone | both changes |
|---|---|---|---|
| 11-20..11-27 | 37 / 305 | 93 / 416 | 57 / 14 |
| 11-28..12-21 (24 nights) | 149 / 113 | 278 / 179 | 205 / 107 |
| the same 24 nights, app corrections only | 149 / 36 | 278 / 112 | 205 / 62 |

So with many checked pictures the two changes give more right corrections, and no fewer wrong names; with few, they keep
the board's mistakes out. The bar alone nets the same on the later nights, with more wrong names, and fails on the first
ones.

0.02 was the most cautious of the five values tried (0.005, 0.01, 0.02, 0.05, 0.10) at which no room lost right
corrections. It was chosen on these same nights; split into every other night, room 73 was better on both halves. **The
examples and `fmr` must be changed and replayed together.** The clothes floors (B3) use the same value.

**The own bar** (owner 2026-12-21: "It is WRONG to force every sighting to only registered persons, it is not a feature
to be turned on or off."). A floor is set from how the *other* listed people score, so on its own it only says "more
like this person than the other listed people are". With four listed people, a visitor who looks a little like one of
them clears that person's floor. So a name also needs a score above the group's **own bar**, per class:

- own scores: the leave-one-out scores against `g` of the members of `g` (anchors included) of class `c`, finite values
  only. With fewer than `min_core` of them, all the members of `g` (both classes), however few: a group held alive by
  three confirmed pictures gets its bar from those three. Only with fewer than 2 finite member scores (a single
  member has no leave-one-out score) does `g` have no own bar (`None`).
- own bar = their `own_share` quantile (`numpy.quantile`, default method; `own_share` 0.05).
- naming bar = `max(floor, own bar)`, so the own bar never lowers a bar. A group without a floor, or without an own
  bar, has no naming bar: it names nothing and makes nothing ambiguous (`no_floor` when it would have been the best
  group), whatever its other bar. A group whose own pictures cannot say what "looks like this person" means must not
  hand out names; falling back to the floor alone would force a name on anything that looks more like it than the
  other listed people do.

The naming bar is used in F6 only (`cleared`, `ambiguous`, `not_nearest`, `below_floor` and `Name.floor` all use it).
Cleaning (F4) keeps the floors: a bar that is a quantile of the members would take the bottom share of them out every
round and wear the groups away. `GroupReport.floor` / `floor_hard` and `coverage` stay the impostor floors; the own
bars are reported as `own_bar` / `own_bar_hard`. A picture stopped by the own bar is `below_floor`, with `others` the
nearest group's names, like any face that cleared no bar. By construction about `own_share` of a group's own members
sit under its own bar, so a few members of every group go unnamed (the lowest-scoring ones); that is the price of
the rule. (Measured 2026-12-21 on office-linaro, 37 nights, 622 owner answers, 23 of them "someone else": the installed code named
16 of the 23 "someone else" pictures; on 2026-12-19 one visitor got about 31 face names for one person at a face score
median of 0.36, while that person's own confirmed pictures scored far higher. With the own bar, a replay named 1 of the
23 and 333 right names instead of 343.)

A known limit (adversarial review, 2026-11-21): a confirmed picture is a member of its person's group for good,
so it is an impostor of every other group for good. Confirmed pictures are mostly corrections of the board, so
they tend to look like the group they were confused with, and below `1 / fmr` impostor scores the counted floor is
the single highest one. One such correction can therefore raise a thin group's bar for the night. It can only make
that group quieter, never give a wrong name; the quality classes soften it, since corrections are mostly hard
pictures and set only the hard bar.

**F6. Naming.** For every item in the work set:

- It has an anchor: `person=anchor`, `via="anchor"`, `reason="anchor"`. Always, whatever the scores say.
- Otherwise score it against every active group (LOO where it is a member) and collect the groups with
  `score > naming bar`, each bar of the picture's own class.
  - exactly one, and it is also the picture's **nearest** group (the active group it scores highest against; ties
    go to the lower group index):
    - a real person: named, `via="face"`, `reason="named"`;
    - a disputed set: no name, `reason="disputed"`, `others` = the set's names.
  - exactly one, but another active group scores higher (the picture is nearer to a group whose bar it did not
    clear): no name, `reason="not_nearest"`, `others` = the cleared group's names, then the nearest group's.
  - two or more: no name, `reason="ambiguous"`, `others` = those groups, best first.
  - none: no name, `reason="below_floor"` (or `no_floor`, above), `others` = the nearest group's names: where the
    face points, though it cleared no bar (B4 uses it).

  (The nearest-group condition is the usual open-set rule: accept the best match only when it clears that match's
  bar. Without it a small group with a low bar could claim a picture that looks more like someone else. Checked on
  saved data, 2026-11-21: it removed office-linaro's one wrong name and one wrong name at DHW in each setup tried,
  and cost one right name in one DHW setup.)

There is no further round: named pool pictures do not flow back into the centroids.

## Bodies

Clothes identify a person only within one day, so bodies use probe items only, and only after the faces.

**B1.** The body examples of person `g` are the body vectors of probe items named `g` by face or anchor. A
disputed set gets examples too (probes with `reason="disputed"` won by that set) and again never gives a name.
A group needs `min_core` examples to be active.

**B2.** Body score of a picture against `g`: mean of its `body_topk` highest dot products with `g`'s examples,
the picture itself left out. With fewer examples than `body_topk`, the mean of what there is.

**B3.** Floors as F5, from the other groups' examples, in one class (bodies have no quality classes;
`floor_hard` stays None).

**B4.** Named by body (owner, 2026-11-20: "if there's a face-lock, clothes shall not affect it. Clothes bar
facilitates pictures where there's no clear face lock"). Clothes judge every probe item with a body vector, no
anchor and **no face lock**:

- no usable face; or
- a usable face whose face answer is `below_floor`, `no_floor`, `no_groups`, `ambiguous` or `not_nearest`.

A face lock is a face answer of `named` (a person) or `disputed` (the face clearly showed one of a disputed set's
people); clothes never change either, and never an anchor. The rule is the same exactly-one rule against the clothes
bars and the same nearest-group condition, `via="body"` (a clothes answer that fails it is `not_nearest`), with
one limit: clothes may only choose one of the face's own candidates, the people in the face answer's `others`: for
an `ambiguous` or `not_nearest` face the groups it named there, for a `below_floor` or `no_floor` face the people of
its nearest group. A `no_groups` face points nowhere and is not limited. A clothes answer outside the candidates is
no answer, so clothes never name someone the face points away from. (Adversarial review, 2026-11-21: without the
limit for faces that fit nobody, a visitor with someone's clothes could get that person's name. Checked: no change
on the 117 office-linaro answers; 11 fewer clothes names over six nights, the ones pointing away from the face.)
When clothes give no name, a picture with a usable face keeps its face answer (its reason, score and floor); a
picture without one gets the clothes answer's reason.

Clothes have no own bar (owner 2026-12-21, measured: the same bar on clothes cost 49 of 196 right clothes names and
stopped no further "someone else" picture). Their bars are still set only against the other listed people. Clothes
names come from that night's face names, so the face own bar (F5) removes the clothes names that follow a visitor's
face names; a visitor who never shows a clear face and dresses like a listed person can still get a clothes name
(open, #197).

(Checked on office-linaro 11-13..18, 2026-11-21: 132 pictures had a usable face but no face lock. Clothes named 44
of them; 2 of 2 among your answers were right, and the 33 the nightly job had also named were named alike. Every
ambiguous one that clothes named, they named among the face's own choices. The same check found the clothes bars
sound on the pictures they judge: faceless pictures of other people cleared a bar 2 times in 936, judged by where
the nightly job and the board agree, and 1 time in 136 among the answered ones, near the `fmr` of that time, 0.005. At DHW
every clothes bar is above 1, so clothes name nobody there: staff look alike in clothes.)

## The last check: people who are not on the list (#227)

**F7.** Runs last, after the bodies, on face names only. For each person `g` with a face name tonight:

- own pictures = every item with a usable face and `anchor == g`; unlisted pictures = every item with `unlisted`, a
  usable face and no anchor (a human's name on the picture wins over the mark).
- `lead(x)` = (mean of `x`'s `unlisted_topk` highest similarities to `g`'s own pictures) - (the same to the unlisted
  pictures), `x` itself left out of both.
- `lead_bar` = the `unlisted_share` quantile of the leads of `g`'s own pictures, but never above 0.
- A face name with a lead below `lead_bar` falls: no person, `reason="not_listed"`, `others` = that person; score and
  floor stay. Every other answer stays as it is.
- Fewer than `unlisted_topk` unlisted pictures, or fewer than two own pictures: no comparison (`lead_bar` None).

Why the bar comes from the person's own pictures: some listed people look like someone who was marked, and a fixed bar
would take their right names. It also makes wrong marks harmless. A nurse who was marked "not on the list" for weeks
before being registered has own pictures just as near to those marks, so the bar is low and the names stay.

Why last: a body bar is set by the other people's pictures of the night (B3). Without the refused faces there are fewer
"others", the body bars drop, and the same strangers get names from the body model instead. Tried first, on 17 nights
of the care room: body names went from 296 to 2,105, and of those people had judged 26 were right and 67 wrong. So the
bodies are judged with the face names as they were, and the refused faces drop out afterwards. A refused face is never
named by its body.

Measured on recorded nights, the installed code -> this code. "Judged" are the pictures people corrected in the app or
answered on the check page; what they said was hidden from the sorter for the night being sorted.

| Nights | Room | All names (face + body) | Judged: right | wrong: not on the list | wrong: another listed person | wrong: name taken off | Right corrections of the board |
|---|---|---|---|---|---|---|---|
| 17 (12-08..12-24) | care (did 73) | 5,615 -> 5,385 | 257 -> 254 | 66 -> 19 | 18 -> 12 | 2 -> 2 | 124 -> 122 |
| | shower (did 74) | 1,587 -> 1,529 | 67 -> 67 | 22 -> 10 | 4 -> 3 | 3 -> 2 | 25 -> 25 |
| 28 (11-27..12-24) | care | 9,202 -> 8,805 | 442 -> 435 | 138 -> 80 | 31 -> 17 | 2 -> 2 | 231 -> 227 |
| | shower | 2,611 -> 2,515 | 110 -> 110 | 64 -> 47 | 7 -> 5 | 6 -> 5 | 51 -> 51 |
| 27 (from 11-14) | office | 7,006 -> 7,006 | 314 -> 314 | 2 -> 2 | 0 | 0 | 27 -> 27 |

- How many marked faces are needed (15 nights from 12-10, both rooms, wrong names on people not on the list; 73 without
  the check): 21 with all of them (2,144 to 2,950 a night), 24 to 26 with a quarter, 30 to 32 with a tenth (about 250),
  48 to 50 with 3% (about 85); 27 with those of the last 7 nights only. Right names stay at 293 to 295 throughout.
- The 28 nights look weaker for a reason outside the check. Before 12-10, 80 of the 96 wrong face names left are on two
  people, and those pictures match the same person's checked pictures of later weeks as well as that person's own
  pictures do (median likeness 0.63 against 0.59, and 0.55 against 0.52; other listed people 0.44 and 0.39). People gave
  these faces both answers. More marks do not help there: 106 left with the marks known then, 103 with every later mark
  added.
- Among the corrections, the pictures where the board had named one listed person as another: 112 -> 110 right in the
  care room and 24 -> 24 in the shower room (17 nights).
- A new person known by few pictures (each of the six listed people in turn cut to their first 5 / 10 / 20 checked
  faces, 17 nights): right names 105 -> 104, 157 -> 152, 187 -> 184; that person's name on people not on the list
  70 -> 67, 78 -> 63, 94 -> 60. The check does not hurt a newcomer, but protects them less.
- 5 to 10% of the checked pictures marked "not on the list" by mistake: 248 to 262 right, 30 to 34 wrong in the care
  room, against 254 and 33 without mistakes.

## Reasons

`anchor`, `named`, `disputed`, `ambiguous`, `not_nearest`, `below_floor`, `no_floor`, `no_groups`, `not_listed` (F7),
`no_vector` (a probe with neither a usable face nor a usable body).

## Input rules

- A vector is usable when it is a 1-D float array, every value finite, and its length is above 0. It is scaled to
  length 1 on the way in. Anything else counts as absent: one bad row must not stop the night.
- All usable faces must share one dimension, all usable bodies another; a different size raises `ValueError`
  naming the sid.
- A face quality is usable when it is a finite real number (not a bool); anything else counts as unknown. It is
  read only for items whose face is usable.
- A repeated `sid` raises `ValueError`.
- The result does not depend on the order of `items`.

## Earlier nights (item 122)

**Off by default since 2026-12-23** (`EarlierPolicy.nights` 0, plan decision 49): these are names no human checked. The
quiet-night problem below is met by all the confirmed pictures, which are in the work set every
night. The option stays for experiments; it has not been measured together with the rule above.

**Why.** A quiet night leaves the sorter silent. A bar needs at least `min_impostors` pictures of *other* people,
and on office-linaro 2026-11-15 (62 pictures) one person was nearly alone: their bar could not be set, the faces
named nobody, and so the clothes had no examples either. 0 of the night's 17 answered pictures got a name; the
nightly job named all 17 right.

**Source (owner, 2026-11-20).** The earlier nights' names of the nightly job, which are more accurate than the
board's. Measured on office-linaro 11-13..18, every night added to the sorter: the job's names did as well as the
board's or better on every night (six-night totals: looking back 3 nights 89 vs 83 right, 7 nights 80 vs 76).

**Only to top up.** Adding every earlier picture made busy nights quieter (seven nights: 88 → 80 right). On
11-14 the bars dropped (one person's from 0.30 to 0.16), pictures clearing two bars rose from 0 to 15, and more
pictures also fell below every bar, which points to each person's average face drifting toward other days. So
earlier pictures go only to people who are thin tonight. Measured, 2026-11-21:
top-up to 30 gave 92 right / 1 wrong / 24 no name (today: 88 / 1 / 28), including 6 right on 11-15, and on 12
simulated quiet nights (busy nights cut to 62 pictures) 114 right / 0 wrong of 240 (today: 102 / 0). A top-up to
60 did worse on both.

Module `src/vbb_reid_server/regroup_inputs.py` (file reading only; no network). The caller passes everything it
pulled from the backend.

```python
@dataclass(frozen=True)
class EarlierPolicy:
    nights: int = 0                       # look back this many nights before the probe night; 0 = off
    top_up: int = 30                      # a person with fewer pictures than this tonight is topped up to it
    namers: tuple[str, ...] = ("decide", "regroup")  # whose label files may be read (E6)
    test_runs: bool = False               # E1: also read dry runs (DHW's test line, W5)
    min_checked: int = 5                  # E5: a person's earlier names need this many human-checked pictures...
    max_disagree: float = 0.2             # ...and are not used when more than this share of them disagree

@dataclass(frozen=True)
class NightReport:
    day: str
    status: str            # "used" | "no_run" | "no_labels" | "namer" | "no_faces" | "no_overlays"
    face_names: int        # face names read from the night's labels file (after E1-E3)
    added: int             # pictures this night contributed

@dataclass(frozen=True)
class EarlierReport:
    nights: tuple[NightReport, ...]       # newest first
    added: dict[str, int]                 # person -> pictures added
    checked: dict[str, tuple[int, int]]   # person -> (human-checked pictures, of which disagree), E5
    dropped: tuple[str, ...]              # people E5 kept out

def usable_faces(ft, ref_policy, vet) -> dict[str, tuple[np.ndarray, float]]
def night_run(runs_dir, facility, day) -> tuple[dict, Path] | None
def earlier_items(*, facility, day, runs_dir, face_table, key, roster, tonight, confirmed, touched,
                  capture_ts=None, skip_days=(), policy=EarlierPolicy(), ref_policy=RefPolicy(), vet=VetPolicy())
                  -> tuple[list[Item], EarlierReport]
```

- `usable_faces`: per sighting, the **first row of the table** (table order) that is a clear crop (`vetting.clear_crop`)
  and usable as a reference (`pipeline.ref_usable`): its vector and its raw feature norm (the face quality). The same
  rule makes every face the sorter sees, tonight's included.
- `night_run(runs_dir, facility, day, namers=None, test_runs=False)`: the night's real run:
  `run_<facility>_<day>_*.json` with `dry_run` exactly `false` (with `test_runs`, `true` counts too), and, when
  `namers` is given, a `namer` (absent = `"decide"`) among them; the latest `started_at` among those, and its
  labels file `labels_<same tag>.csv`. A record that cannot be read is skipped;
  none left = `None`. (The namer is checked before the latest run is chosen, so a later sorter run of a night never
  hides that night's decide run.)
- `earlier_items` inputs: `face_table(facility, day)` returns that night's face table (`Workspace.face_table`);
  `key(person_id)` folds an id with tonight's merge chain; `roster` holds tonight's roster keys; `tonight` = every
  item the caller already built (tonight's probes and the confirmed pictures of any day); `confirmed` = sid ->
  person key, or `None` for "not on the list", for every human-checked picture the caller knows (reviewed staff
  labels and check-page answers); `touched` = earlier pictures carrying any human overlay now (known, stranger or
  reset); `capture_ts` = sid -> capture time, for the newest-first order.

**Rules.**

- E1. **Nights**: the `nights` calendar days before `day`, newest first. Never `day` itself or later. A night
  without a real run, without its labels file, or whose face table is empty or cannot be read (missing, unreadable,
  or stored in an older cache format: `embed.StaleCache`) contributes nothing; its `NightReport.status` says why.
  A night in `skip_days` (the caller could not pull its current overlays) is not read at all: `"no_overlays"`.
  (`prune` no longer deletes face tables, plan decision 50.)
- E2. **Face names only**: rows with `state == "known"`, `via == "face"` and a person id. A clothes name is
  same-day evidence and says nothing about the face.
- E3. **Weak, never final**: the person is `key(person_id)` (tonight's merge chain), kept only when it is in
  `roster`. The picture is skipped when it is in `tonight`, in `confirmed` (a human checked it: confirmed pictures
  are anchors already, "not on the list" excludes it) or in `touched`, or has no usable face. Each kept picture
  becomes `Item(sid, probe=False, weak=person, anchor=None, face, body=None, face_quality)`, and the cleaning
  re-judges it every night like any weak picture.
- E4. **Top-up**: a person's pictures tonight = the items of `tonight` with a face that are either anchored to
  them (any day) or probes whose weak name is theirs. A person below `top_up` gets earlier pictures until they reach
  it: nights newest first, within a night by `capture_ts` newest first (sid order when missing), ties by sid. A
  person at or above `top_up` gets none.
- E5. **Drift check**: per person, over the face names of the nights read, `checked` = those pictures that are in
  `confirmed`, `disagree` = those whose confirmed person is not this person (`None` included). A person with
  `checked >= min_checked` and `disagree / checked > max_disagree` gets no earlier pictures and is listed in
  `dropped`. (office-linaro, 11-13..18: 59 checked, 0 disagree.)
- E6. **Provenance**: a labels file is read only when its run record's `namer` (absent = `"decide"`, every run so
  far) is in `namers`. Among a night's real runs, only those with an accepted namer are candidates, and the latest of
  them is used; a night whose real runs all have other namers has the status `"namer"`. Since plan decision 38 the
  sorter's own runs (`"namer": "regroup"`, W3) are read by default; another namer is refused.
- E7. **Deterministic**: the same files and inputs give the same items in the same order. A labels row that cannot
  be read is skipped, not fatal.

**Obligations for the caller (#119, when this is wired into `run`).** The module trusts what it is given, so:

- `touched` must come from a fresh pull of each earlier night (`BackendClient.pull_sightings`), because a labels
  file only knows the overlays as of its own night. **Fail closed**: a night whose pull failed goes in `skip_days`,
  never read with an empty `touched`, which would let pictures staff rejected come back as weak names.
- `confirmed` must hold every human check the run knows: reviewed staff labels and every check-page answer,
  "not on the list" included, and the correction list's verdicts too (a picture someone marked wrong must never
  come back under that name). Those verdicts are chosen for disagreeing, so they make the drift check (E5) stricter
  than a random sample would: it can only stop a top-up, never cause a wrong name. A picture answered "can't tell"
  is a human check as well: pass it in `touched`.
- `capture_ts` comes from the same pulls.
- Runs whose names come from the sorter write `"namer": "regroup"` into their run record (E6, W3).
- A face-model upgrade or a face-cache format change leaves the earlier nights without usable cached faces: the
  top-up then stops (`no_faces`) until those nights are embedded again in full (`run.embed_missing` re-embeds only
  the days holding references, and only those pictures). Check the night reports after an upgrade.

## Wiring into the nightly run (#119) and DHW test runs (#99)

Plan decision 38 (owner, 2026-11-21): the sorter replaces the old decision path in the nightly run ("we don't need 2
systems"), corrections of the board's names included; DHW gets nightly test runs "for me to judge". The backend
already accepts a machine name that corrects the board (`MachineLabelHelper.php:905`, relation `relabel`) and shows
it over the board's name (`IdentityResolver.php:49`), so no backend change is needed; rows stay inactive until
activated, as now.

- **W1. One namer.** `run` names with the sorter only; it no longer calls `decide_night`. `decide.py` stays for the
  offline tools (`eval`, `shadow`, the adjudication pages), which measure the old path.
- **W2. `src/vbb_reid_server/regroup_night.py`**, the inputs and the rows for one facility-night:

  ```python
  def regroup_night(ws, facility, day, *, label_cutoff_ms, ref_policy, vet, trusted, runs_dir,
                    overlays: Mapping[str, list[dict] | None], earlier=EarlierPolicy(), params=Params()) -> dict
      # -> {"labels": [MachineLabel], "sightings": [probe Sighting], "result": Result, "earlier": EarlierReport,
      #     "summary": dict}
  ```

  - Probes: every sighting of the facility-night. Face: `usable_faces` of that night's table (vector and norm as
    the quality). Body: the night's body vector (`Workspace.probe_inputs`).
  - **Anchor** of a picture, the human check that existed before `label_cutoff_ms`: a check-page or
    correction-list answer (`trusted`, saved before the cutoff per `Trusted.info`) naming a person on the roster;
    otherwise a staff `known` label with the reviewed mark, `corrected_ts` before the cutoff, person on the roster.
    An answer of "not on the list" gives no anchor, and that picture gets no machine row.
  - **Unlisted picture** (F7): the last check-page answer is "not on the list", or, without one, the app's own mark by
    someone who looked at the picture (`human_state` `stranger` with the reviewed mark). Not: a reference picture a
    reviewer removed from a person (it may show someone else on the list), and not an answer naming a person who is off
    the roster (it may be a second registration of a listed person).
  - **Weak name**: none, for every probe and every earlier confirmed picture (plan decision 49). A staff `known` label
    without the reviewed mark and the board's `known` name are not examples.
  - **Earlier checked pictures**: every sighting of the facility before `day`, however old, with an anchor or an
    unlisted mark by the same rules: the export's references, answers found through `Trusted.info`, and the kept answers
    (`kept`, below) for pictures neither of the two covers; face from their own night's table, one night's table in
    memory at a time; not probes, no body.
  - **Earlier nights**: `earlier_items` with `confirmed` = every human check (all answers, "not on the list"
    included, and reviewed staff labels), `touched` = pictures with any overlay in `overlays[night]` plus pictures
    answered "can't tell", `skip_days` = nights whose `overlays` entry is `None`, `capture_ts` from `overlays`.
  - **Rows**: one per probe whose answer names a person (via face or body), never one for an unnamed probe:
    `MachineLabel(state="known", relation=` `"agree"` when the board's `known` name is that person, `"relabel"` when
    it is someone else, else `"promote"` `, person_key=key, person_id=` the facility's id for that key `, via=` the
    answer's via `, confidence=score, margin=None, face_sim=` score when via face `, body_sim=` score when via body
    `, evidence={"reason", "floor", "others"} `, plus `"lead"` when F7 compared the face `)`. A probe with a human overlay gets its row in the file like any other;
    the run never pushes it (unchanged rule of `run.py`).
  - **No visitor rule** (owner 2026-12-21, plan decision 48; it replaces the rule of 2026-12-18, #196, plan decision
    44, which held back a face name below a score of 0.36 on a picture the board called a stranger). A picture the board
    called a stranger is named by the same rule as any other: a face that clears its naming bar (F5) gets a row, one
    below it does not, and `board_state` plays no part. The rule's own score bar (a `Params` field) and its counter in
    the summary are gone. Why: with the face own bar, the old rule changed nothing on any checked visitor
    picture (the 23 "someone else" answers, and the 13 board-stranger pictures of 2026-12-11..17 that nobody renamed),
    and removing it added 2 face names over 37 nights. The summary's `face_groups` carry `own_bar` and `own_bar_hard`
    next to the floors; a row's `evidence["floor"]` is the naming bar the name cleared.
- **Kept answers (#227), `src/vbb_reid_server/kept_answers.py`.** What people answered in the app about this facility's
  pictures, kept in `<verify root>/kept_answers_<facility>.json`: picture id -> day, person id (or none = "not on the
  list") and time. Files only; the run does the pulling.
  - Why a file: `worker/references/pull` returns names, not "not on the list" marks, and a longer window makes it slow
    (first page at DHW, 2026-12-25: 7 s from 12-01, 17 s for the 60 days, more than 25 s from 06-01; the client gives up
    after 30 s).
  - Every run reads the names of the last `window_days` days (as before) and the marks of the `NIGHTS` last nights, the
    night itself included: people answer a picture within 6 days (all 8,906 names of both sites up to 2026-12-25), and
    the app's own list reaches back 7 days. Up to `CATCH_UP` older nights that were never read are read on top, newest
    first, so a new site or a machine that was off fills up by itself. The first failed pull ends the reading; the
    missing nights are read on a later run.
  - What was read now replaces what was kept: inside the window a name that is no longer returned was taken off by
    someone, and a picture whose new name nobody looked at gives no example.
  - A file that is damaged or gone falls back to the previous night's copy (`.prev`). When both are unusable the run goes
    on with the backend's window, reports `kept answers: not readable` as a guard line and leaves the file for repair. To
    start again on purpose, move both files away.
  - **Known limits.** (1) A correction of a whole person in a room also changes that room's older pictures
    (`PersonRoomForgetHelper::settleRoomRelabel`). Beyond the window the machine does not see it and keeps the old
    answers. No such change of a picture older than 6 days has happened up to 2026-12-25; the backend could close the
    gap with a "changed since" option on the pull. (2) When two records of one person are merged, the pictures older than
    the window still carry the old id. The merge is followed while the roster lists it; otherwise they give no example.
    (3) If the backend ever starts to delete old sightings, the rule "no longer returned = taken off" must change first.
    (4) The faces stay in the face cache (`emb/face`), which `prune` no longer deletes. After a change of the face model
    or of the cache format, the pictures older than the window have no face until they are embedded again. (5) A damaged
    face table of an old night gives no examples and no warning, and the run goes on. Inside the window it still stops the
    run, as before (`embed_missing` reads it).
- **W3. `run_night`.** Pulls each earlier night of the look-back (`BackendClient.pull_sightings`; a failed pull is
  `None`), calls `regroup_night`, and pushes relabels as names: the forcing of `allow_relabel` off goes. It writes
  the same files as now (labels CSV with the same columns, `label_check` empty; staff CSV; run JSON). The run JSON
  gets `"namer": "regroup"` and a `"regroup"` summary: counts by reason and via; per face group its members, floors,
  own bars and whether active; disputes, dissolved, displaced, refuted; the earlier-nights report. Guards kept:
  rejected rows, promotion share, crop failures, empty run. The thin-references guard goes (it measured the old path's references).
- **W4. Check page.** `verify-build` draws from every `known` row whose relation is `promote` or `relabel` (the
  machine's names that differ from the board) with no human label, so it measures the corrections too. With
  `--test-runs` it reads the newest dry run of the night (DHW).
- **W5. DHW test line.** `scripts/nightly_run.sh` with `VBB_RUN_TEST=1` passes `--dry-run --earlier-test-runs` to
  `run`, then still draws the check page (`verify-build --test-runs`) and skips the correction list. DHW settings:
  facility 5, root `/vmdata/vbb_eval/vbb_run_f5`, token `~/.config/vbb_reid_server/worker_f5.token`, the same point
  and models files as office-linaro; 01:30 Taiwan; `refs.json` built once with `verify-refs` for facility 5; its page
  server on port 8771, loopback only. Installing the line and the page server is the owner's call.
- **W6. `run` options.** `--earlier-nights N` (default 0 = off, plan decision 49) and `--earlier-test-runs`, which also
  tells the stranger step to read dry runs as earlier nights: DHW needs it whatever N is. With N = 0 the run pulls
  earlier nights only for the kept answers, and hands the last nights' rows to the stranger step, which reads the same
  nights.
- **W7. Reference pictures for a check page from the backend** (DHW has no offline export and no one-at-a-time
  answers). `verify-refs --from-backend` (with `--backend`, `--token-file`, `--facility`, `--day`, `--emb`,
  `--face-model`, `--per-person`, `--out`) builds `refs.json` from `export_from_backend` over the reference window:
  every staff `known` label with the reviewed mark counts as an answer for its person, with the same checks and the
  same per-person draw as `pick_references` (one face in the uploaded picture, an uploaded image, a roster person,
  one picture per day in turn). `--answers` is then not needed. The backend sends no names, so the page shows each
  person's id with their reference pictures. (Checked 2026-11-21: the existing builder reads only the offline SQL
  export and answer files, so DHW's page could not be built.)
- **W8. Board-named references for people nobody confirmed** (owner, 2026-11-21: "for other people who don't have
  confirmed pics, can we just pick high quality sightings as reference? Probably mark them as unconfirmed, say, a
  colored box"). With `--from-backend`, a roster person who gets no confirmed reference picture gets up to
  `per_person` pictures under the **board's** name instead, never the sorter's (the page measures the sorter, and its
  own names as references would let it grade itself):
  - candidates: the facility's sightings of the last `--board-days` days (default 14),
    pulled with `pull_sightings`, whose board name is that person, with no human overlay of any kind, an uploaded
    picture, and exactly one face (the same one-face check);
  - ranked by face quality (the raw feature norm of the cached face), best first; one picture per day in turn, as
    for confirmed references;
  - each such picture carries `"confirmed": false` in `refs.json` (confirmed pictures carry `true`; a picture without
    the field counts as confirmed, as every existing file does);
  - the check page and the correction list's batch view show them in a colored frame with the note "board's name,
    not confirmed".
  - **Never an answer**: `vetting.load_trusted` reads only confirmed pictures of `refs.json` as answers. A picture
    with `"confirmed": false` must never become a human check, an anchor or ground truth.

## What this does not do yet

- Naming a new person in the nightly run without a reviewer (the preview below only finds them; people a reviewer
  confirmed are handled in "Confirmed strangers in the nightly run (#175)").
- Using "two people in one frame are different people".
- Earlier nights for clothes (clothes change from day to day).
- An own bar for clothes (see B4: measured, it cost right names and stopped nothing more; open, #197).

## New people (preview, #149)

Owner, 2026-12-16 (#149): "go ahead build the preview page. Possibly for office-linaro sightings first, or both
together". **Preview only**: nothing here runs nightly, changes a label or is sent to the backend. The sorter names a
picture only when it clearly fits one listed person's group, so most pictures stay unnamed. This module looks for the
people among them who are not on the list.

**Why these rules.** Measured on DHW 2026-12-11..14: of the clearest unnamed faces, 56-73% look no more like a listed
person than a stranger would. A first attempt linked any two alike pictures (single linkage) and chained hundreds of
people into one blob (the known "unrecognizable faces cluster" effect). What held up: only the clearest faces that
clearly are not a listed person; average linkage (no chaining) at a bar only 1 in 1,000 pairs of different listed
people exceed; then comparing pictures with whole groups (a person's own pictures score 0.62-0.78 against their group,
other people's 0.21-0.54), pooled over several nights.

Module `src/vbb_reid_server/newpeople.py`, pure functions like `regroup.py`: numpy only, no file or network access,
no randomness, no import from the rest of the package, and the same faces in any order give the same answer.
`tests/test_newpeople.py` builds its own synthetic vectors.

```python
@dataclass(frozen=True)
class Face:
    sid: str
    day: str
    vec: object                  # the face vector (any numeric 1-D array-like); scaled to length 1 inside
    quality: float | None        # how clear the face is (raw feature norm); None / nan / not finite = unknown
    listed: str | None = None    # the listed person the nightly labeler named this picture BY FACE, else None
    named: bool = False          # the labeler gave it any name (face or clothes)
    human: bool = False          # it carries a human overlay of any kind
    confirmed: str | None = None # the listed person staff confirmed it as: used only for the leak count (N9)
    did: str = ""                # camera board
    track: int | None = None     # the board's track
    ts: int = 0                  # capture time, ms

@dataclass(frozen=True)
class Params:
    clear_share: float = 1 / 3   # the clearest share of a night's faces that may start a group
    stranger_q: float = 0.95     # gate: this quantile of "a listed person's picture against the nearest OTHER one"
    pair_fmr: float = 0.001      # pair bar: only this share of pairs of different listed people is more alike
    join_q: float = 0.10         # join bar: this quantile of "a listed person's picture against their own group"
    min_group: int = 5           # pictures a group needs
    min_listed: int = 5          # clear pictures a listed person needs in a night to count
    min_pairs: int = 30          # pairs of different listed people a night needs to set its pair bar
    same_moment_ms: int = 1000   # two pictures this close in time on one camera in different tracks are two people
    max_seeds: int = 6000        # at most this many candidates are grouped (the clearest are kept)
    piece_size: int = 8          # pictures in the sets the merge bar is measured on (N10)
    merge_same_q: float = 0.05   # merge bar: halfway between the highest "different people" and this quantile of "same"

@dataclass(frozen=True)
class NightBars:
    day: str
    status: str                  # "used" | "no_listed" | "no_pairs"
    faces: int                   # usable faces of the day
    clear: int
    listed_people: int           # listed people with min_listed clear pictures
    candidates: int
    gate: float | None
    pair: float | None
    join: float | None

@dataclass(frozen=True)
class Group:
    seeds: tuple[str, ...]       # sids, clearest first (quality descending, then sid)
    grown: tuple[str, ...]       # sids that joined afterwards, best score first (then sid)
    days: tuple[str, ...]        # sorted distinct days over seeds + grown
    cameras: tuple[str, ...]     # sorted distinct non-empty did over seeds + grown
    clashes: int                 # N8
    near: tuple[tuple[int, float], ...]  # (index of another group, likeness of the two centroids), best first
    pieces: int                  # how many pieces were joined into it (N10); 1 = none
    listed_like: tuple[tuple[str, float], ...]  # N11: (listed person, likeness) it looks like, best first

@dataclass(frozen=True)
class Result:
    groups: tuple[Group, ...]
    nights: tuple[NightBars, ...]  # in day order
    pair_bar: float | None         # None when no night was used
    join_bar: float | None
    candidates: int                # over all used nights, before max_seeds
    dropped: int                   # candidates left out by max_seeds
    leak: tuple[int, int]          # (staff-confirmed listed pictures tested, of which would join a group)
    merge_bar: float | None = None # N10: the bar pieces are joined at; None when nothing could be joined

def discover(faces: Iterable[Face], params: Params = Params()) -> Result: ...
```

`Params.__post_init__` raises `ValueError` for `clear_share`, `stranger_q`, `pair_fmr`, `join_q` outside (0, 1),
`min_group` below 2, and `min_listed`, `min_pairs`, `same_moment_ms`, `max_seeds` below 1; `merge_same_q` outside
(0, 1) and `piece_size` below 2.

**Rules.**

- N0. **Input.** A vector is usable when it is a 1-D numeric array, every value finite, length above 0 (the rule of
  `regroup._unit`, copied, not imported). A face with an unusable vector is dropped silently. A repeated `sid` raises
  `ValueError` (also when one of the two vectors is unusable). Usable vectors of different sizes raise `ValueError`
  naming one sid. Work is done in sid order. A quality that is None, a bool, not a real number or not finite is
  unknown.
- N1. **Clear faces.** Per day: cut = the `1 - clear_share` quantile of that day's known qualities; a face is clear
  when its quality is known and `>= cut`. A day with no known quality has no clear faces.
- N2. **Listed people of a day**: the persons with at least `min_listed` faces that are clear and have
  `listed == person`. Fewer than 2 of them: status `no_listed`; the day gives no candidates, no growth and no leak
  test.
- N3. **Bars of a day**, from those people's clear pictures (their "members"). A person's centroid is the sum of
  their members' unit vectors scaled to length 1.
  - `own_i`: member i against its own person's centroid WITHOUT itself (skipped when what is left has length ~0).
  - `other_i`: the highest score of member i against the centroids of the OTHER listed people.
  - `gate` = the `stranger_q` quantile of `other`; `join` = the `join_q` quantile of `own`.
  - `pair` = the `1 - pair_fmr` quantile of the dot products of every pair of members of DIFFERENT listed people;
    fewer than `min_pairs` such pairs: status `no_pairs`, treated like `no_listed`. (A day where every listed
    person has a single member cannot be scored against its own group either: also `no_listed`.)
- N4. **Candidates of a used day**: clear, `named` false, `human` false, and its highest score against the day's
  listed centroids strictly below `gate`.
- N5. **Grouping.** All used days' candidates together, in sid order. `pair_bar` = the highest `pair` of the used
  days. More than `max_seeds` candidates: the `max_seeds` clearest are kept (quality descending, then sid) and the
  rest are counted in `dropped`. Average linkage: one cluster per candidate; repeatedly merge the two clusters with the
  highest average pairwise likeness (the mean of the dot products of all cross pairs) while that average is
  `>= pair_bar`. Ties go to the lowest (row, column), a cluster's position being its lowest member. Lance-Williams
  update on a float64 matrix, `sim(new, k) = (n_i * sim(i, k) + n_j * sim(j, k)) / (n_i + n_j)`. Because every merge
  has an average at or above the bar, so does every finished cluster's mean over all its pairs: a group cannot chain.
- N6. **Groups** = clusters with at least `min_group` candidates; their members are the group's seeds. Order: more
  seeds first, then the lowest sid among the seeds.
- N7. **Growth** (after N10). `join_bar` = the highest `join` of the used days. A group's centroid = its seeds' unit
  vectors
  summed and scaled; grown pictures never enter a centroid. A face of a used day with `named` false, `human` false,
  not a seed of any group, of ANY clarity (unknown too), whose highest score against its own day's listed centroids is
  strictly below that day's `gate`, joins the group it scores highest against (ties: the lower group number) when
  that score is `>= join_bar`. (A candidate that `max_seeds` left out, or that sat in a cluster too small to be a
  group, can be grown like any other.)
- N8. **Near and clashes.** `near` of group g: the other groups whose centroid's dot product with g's centroid is
  `>= join_bar`, best first (then the lower number): the same person, in two pieces. `clashes` of a group: the number
  of pairs among its seeds and grown pictures with the same non-empty `did`, both tracks not None and different, and
  capture times less than `same_moment_ms` apart. Two tracks on one camera at one moment are two people, so a group
  with clashes probably holds more than one.
- N9. **Leak.** Over faces with `confirmed` not None on used days (any clarity; they carry a human overlay, so they are
  never a candidate or grown): `tested` = how many; would join = those whose highest listed score is strictly below
  their day's gate AND whose highest group-centroid score is `>= join_bar`. This is the share of staff-confirmed
  listed people's pictures that a new group would have taken. No groups: `(tested, 0)`.

- N10. **Join the pieces** (between N6 and N7). The pair bar is strict, so one person comes out in pieces: the
  groups of N6 are only "pieces". They are joined by comparing their centroids with a bar measured on the listed people.
  - *Yardstick.* For every used day and every listed person of that day (the members N3 uses, in sid order) cut the
    members into consecutive sets of `piece_size` (a leftover smaller than `piece_size` is dropped); a set's centroid
    is its unit vectors' sum scaled to length 1 (a set whose sum has length ~0 is skipped). Over ALL used days
    together: `same` = the dot products of every pair of sets of the same person (within a day and across days),
    `diff` = of every pair of sets of different people. With fewer than `min_pairs` values in `same` or in `diff`:
    `merge_bar = None`. Otherwise `lo` = the higher of `max(diff)` and the highest dot product between two DIFFERENT
    people's *window centroids* (below), `hi` = the `merge_same_q` quantile of `same`, and
    `merge_bar = (lo + hi) / 2` when `hi > lo`, else `None` (the two overlap: nothing is joined). The window centroids
    are in `lo` because averaging more pictures removes noise, so two different people's centroids get MORE alike as
    groups grow, and centroid linkage compares big joined groups.
  - *Window centroid of a listed person.* The unit vectors of every face of a used day that is either one of that
    day's N2/N3 members of that person, or has `confirmed == person` (any clarity; whether or not the person is among
    the day's listed people), each face once. A person with at least `min_listed` such faces and a sum that does not
    cancel out has a window centroid (the sum scaled to length 1). `min_pairs` still counts set pairs only.
  - *Joining.* Centroid linkage, repeated until no two groups' centroids are at or above the bar. Start with every
    N6 piece as a group (`pieces = 1`). A group's centroid is the sum of ALL its seeds' unit vectors scaled to length 1
    (a group whose sum has length ~0 never joins). Repeatedly take the pair of groups whose centroids have the highest
    dot product (ties: the lowest first, then second, position in the current list, which keeps N6 order, a joined
    group taking the place of its lower member); when that dot product is `>= merge_bar`, join them (seeds = the union,
    clearest first then sid; `pieces` = the sum) and look again, otherwise stop. A joined group is therefore compared
    by its own centroid, not by the average of its pieces' centroids: a piece that is just below the bar against
    each of two joined pieces still joins them when it is at or above the bar against their joined centroid.
    Without a `merge_bar` every piece is a group with `pieces == 1`.
  - The groups are then ordered by the N6 rule again; N7, N8 and N9 work on the joined groups, with centroids made
    from the joined seeds. `Result.merge_bar` reports the bar.

- N11. **Looks like a listed person.** A listed person whom the labeler does not name on some nights is not among
  that night's listed centroids, so their clear faces pass the "not listed" gate and could come out as a "new" group.
  Nothing in the rules prevents that, so a group says so: `Group.listed_like` lists the persons whose window centroid's
  dot product with the group's centroid (from its seeds, after joining) is `>= merge_bar`, best first (then by
  person). Empty when there is no `merge_bar` or the group has no centroid. The group is kept; the preview page says
  what it looks like.

**Known limits.** A listed person with no named and no confirmed picture in the window cannot be recognised as listed
by N11.

**Measured** (DHW 2026-12-11..14, read only, counts only): 37 groups of 5 or more pictures over the four nights,
holding 410 pictures; 28 of them seen on two or more nights; no group held two pictures taken at the same moment on
one camera; 1 of 171 staff-confirmed listed pictures would have joined a group. The first attempt's single linkage
gave one 537-1,219 picture blob per night and pulled in 25 of 152. The first 7-night build gave 39 pieces, 38 of
which looked like another piece; from listed people, two sets of 8 clear pictures of one person have centroids
0.82-0.92 alike and of two different people at most 0.64, which puts the pieces at about 10-12 people (N10). Two
different listed people's centroids over the whole window were up to 0.74 alike (sets of 8: about 0.69), one listed
person's two window centroids 0.85-0.94; no group of the first builds looked like a listed person (highest 0.66).

**Not judged yet.** No human has looked at these groups. The numbers above say the groups do not chain, do not take
staff's pictures and are seen again on later nights; they do not say a group is one person, or that the person is not
on the list. The preview page exists for that: a person looks at each group and answers whether it is one person and
whether that person is on the list. What the nightly run does with the people a reviewer confirmed is in the next
section, "Confirmed strangers in the nightly run (#175)"; the preview and `discover` themselves still change no label.

## Confirmed strangers in the nightly run (#175)

Owner, 2026-12-17/18: the nightly run may label pictures as "stranger S" for people a reviewer confirmed as ONE new person
(a person on no list). The backend accepts a row `{"sighting_id", "state": "stranger", "relation": "promote", "via":
"face", "confidence", "person_id": "m_" + 12 lowercase hex}` only on a picture the board did not name as a registered
person and no human labelled. DHW's runs send ONLY these rows for now (`run --strangers-only`, see `docs/DEPLOY.md`); its
names for registered people stay local. Code: `src/vbb_reid_server/strangers.py` (this section's N13, N14, the registry, the
rows and `report`), `newpeople.assign` (N12), `newpeople_page.window_faces` (the shared reader of a window of nights).

**The registry**: `<verify root>/newpeople/strangers.json`, made and changed only by `newpeople-confirm` and by the
nightly step's retirement (N14).

```
{"version": 1, "facility_id": "5", "face_model_id": "<id>", "dim": 512,
 "strangers": [{"id": "m_0123456789ab", "created_at": <s>, "status": "active" | "withdrawn" | "retired",
                "retired_at": null, "named_as": null,
                "sources": [{"built_at": <int>, "groups": [0, 6],
                             "seeds": [{"sighting_id": "...", "day": "2026-12-12"}],
                             "vectors": "<base64 of float32 little-endian, len(seeds) x dim, rows in seeds order>"}]}]}
```

- `load` returns None when the file is missing. Anything else that is not exactly this shape raises `ValueError` naming the
  file: not JSON, not an object, `version` not 1, an id that does not match `^m_[0-9a-f]{12}$` or repeats, a status
  outside the three, a source whose vectors do not decode to `len(seeds) x dim` finite numbers, `dim` not a positive whole
  number. **A damaged registry is never written over**: `confirm` and `night` fail first.
- A change is read, applied and written inside ONE exclusive `flock` on `strangers.lock`, the file re-read inside the
  lock. The old file is first copied to `strangers.json.prev` (a temporary file, then a swap), then the new one is written
  whole or not at all. The registry is the only state; the vectors are stored in it so a night never reads the old nights'
  face caches for them.
- A stranger's vectors = all its sources' vectors, in source (`built_at`) order.
- Logs, reports and the nightly summary hold counts and the last 4 characters of an id, never a person id, a sighting id or
  a link.

- **N12. Growth into fixed people** (`newpeople.assign`; rule N7 with the groups replaced by the strangers). Faces are
  prepared (N0) and days judged (N1-N4) exactly as `discover` does; `join_bar` = the highest `join` of the used days (None
  when no day is used). A stranger's centroid = its usable seed vectors (N0), each scaled to length 1, summed, scaled to
  length 1; a stranger with no usable seed, or whose seeds cancel out, has no centroid and takes nothing. A seed of another
  size than the faces raises `ValueError` naming the stranger; a repeated key raises. A face of a USED day with `named`
  false and `human` false, of any clarity, whose highest score against its own day's listed centroids is strictly below that
  day's gate, **joins** the stranger it scores highest against (a tie: the lower key) when that score is `>= join_bar`.
  Faces with `human` true that look as much like a stranger (any day of the window, whatever their listed scores) are
  **looks**: the input of N14. `clashes` per stranger counts pairs of joined faces on one camera, in different tracks,
  closer than `same_moment_ms` (N8): a stranger with clashes probably holds more than one person.
- **N13. Who is a confirmed new person, and which id they keep** (`newpeople-confirm`, by hand, after the reviewer judged
  the groups). Reads `preview.json` and `marks.json`; the answers must be of the same build (`built_at`).
  - *People.* Groups joined along every `same_as` answer (undirected) are one candidate. It is a confirmed new person when
    EVERY group in it is `one == "yes"`, every `who` in it is `new` or absent and at least one is `new`. Otherwise it is
    skipped with the first reason that applies: `bad_link` (a `same_as` that is not another group), `not_one_person`
    (a group whose `one` is not yes, unanswered included), `listed` (a `who` naming a listed person), `cant`, `no_answer`.
    A single group nobody answered and nobody links to is not reported.
  - *Seeds.* For its groups in number order, the shown pictures that are seeds and not in the group's `wrong` list, each
    sighting once: the pictures a person saw and did not reject. Never the joined (grown) pictures.
  - *Vectors.* Per seed day: that night's run record (`night_run`, namer `regroup`), its `face_model_id`, the face table and
    `usable_faces` exactly as the preview's build reads them. A seed without a usable vector, or on a night whose face model
    is not the registry's (the first confirm sets `face_model_id` and `dim`), is left out and counted. A person with fewer
    than `min_group` usable seeds is skipped: `few_seeds`.
  - *Which id* (people in order of their lowest group number; `B` = the preview's `built_at`, anchor = the person's lowest
    group number): (1) a stranger with a source of build `B` whose lowest group is the anchor keeps its id; (2) else, among
    strangers with NO source of build `B` and not taken in this call, the one whose centroid (all its vectors) is most like
    the person's centroid, when that is `>=` the preview's merge bar (ties: the earlier `created_at`, then the lower id);
    when that stranger is `retired` the person is skipped: `named_already` (the app already names them); (3) else a new
    id, `"m_" + secrets.token_hex(6)`, drawn again while it repeats. A preview without a merge bar while the registry holds
    a stranger with a source of another build raises: it cannot tell a new person from one confirmed before.
  - *Writing.* The chosen stranger's source for build `B` is replaced (other builds' sources stay); `status` becomes
    `active` unless it is `retired`. A stranger with a source of build `B` that no person chose in this call (the reviewer
    changed an answer) loses that source when it has an earlier one; with none, **its last source stays** (it is how rule
    1 or 2 finds the person again, with the same id) and an `active` stranger becomes `withdrawn`. A `retired` stranger
    keeps its sources for the same reason: they let rule 2 say `named_already`. `--dry-run` computes the report and writes
    nothing; a call that changes nothing writes nothing (and leaves `.prev` alone).
  - *Report* (counts and id tails): `{"built_at", "people": [{"id_tail", "groups" (1-based), "seeds", "left_out", "what":
    "new" | "kept" | "matched" | "retired" (confirmed again, but the app named them: no rows)}], "skipped": [{"groups",
    "why"}], "withdrawn": [tails], "written"}`.
- **N14. Retirement** (`strangers.night`, before the rows). When humans name the pictures that look like a stranger as
  somebody on the list, the stranger is no longer unregistered. For each active stranger: `touched` = the number of its
  `looks` (faces with a human overlay, any day of the window that look like it, N12); per person, how many of them a human
  labelled as that person (`Face.human_person`: the folded `person_id` of the backend's human `known` label, looked at or
  not); `top` = the highest count (ties: the lower person id). **Retired when `top >= 3` and `2 * top > touched`**:
  `status = retired`, `retired_at`, `named_as` = that person. With `write` the registry is saved (the change re-applied on
  the copy read inside the lock); without it nothing is written. Either way a stranger retired tonight gives no rows tonight.
  A retired stranger never comes back by itself (see the limits).
- **Rows** (`strangers.night`). Statuses: `no_registry` (no file; the step still reads the probe night, see "Nobody we
  know" below), `other_facility`, `no_active`, `night_unreadable` (tonight's own run record, labels file, face cache or pull could not
  be read; the summary's `why` is the night's status), `other_model` (tonight's run record names another face model than
  the registry's: its
  vectors would mean something else), `ok`. The faces of an EARLIER night of the window whose run used another face
  model are left out of N12 and N14 for the same reason. A damaged registry raises `ValueError`. For each face that joined
  an ACTIVE
  stranger (N12) on the probe day (`days_of[sid] == day`; earlier nights of the window only help N12 and N14), whose
  `board_state` is not `known`, that has NO row in the night's labels file (known or flag) and no human overlay:
  `{"sighting_id", "state": "stranger", "relation": "promote", "via": "face", "confidence": round(score, 5), "person_id": <the
  stranger's id>, "face_sim": round(score, 5), "margin": null, "body_sim": null, "evidence": {"rule": "newpeople", "join_bar":
  <the bar>}}`, in sighting order. The caller (`run.py`) drops a row whose sighting already has a name row in the same run.
- **Summary** (counts only, kept in the run's `newpeople_<facility>_<day>_<run>.json` and read by `newpeople-report`):
  `join_bar`, the nights' statuses, per stranger `{id_tail, rows, window (joins over the whole window), clashes}`, the
  tails retired tonight, and per camera over the day's pictures without a human overlay: `classes_before` (distinct board
  `provisional` ids among pictures the board called stranger), `loose_before` (stranger pictures with none), the same two
  `_after` leaving out the pictures that got a row, `machine_cards` (distinct strangers with a row on that camera) and
  `from_uncertain` (rows there whose picture the board did not call stranger). Every pulled picture of the day is
  counted, with or without a usable face (`window_faces`'s `info` lists them all), so the numbers are the cards the app
  would show for that camera and day.
- **N15. "Nobody we know" calls** (`newpeople.unknown`, then `strangers.night`; owner 2026-12-18, plan decisions 45-46).
  The machine says explicitly which pictures show nobody it knows, so the check page can ask whether it was right. The
  faces are prepared (N0) and the nights judged (N1-N4) exactly as `discover` and `assign` do. A face is a call when its
  night is used, it is among the night's clearest share (N1), it is not `named`, has no human overlay, and its best likeness
  to the night's listed people is below the night's gate: exactly the night's candidates. `unknown(faces, params, skip)`
  returns `{sid: (best, gate)}`; a night that is not used (`no_listed`, `no_pairs`) gives none; a sid in `skip` is left out.
  In the nightly step the calls are made on the PROBE DAY's faces only, for every status that read the window, with a
  registry or without one; `skip` is every picture that joined any stranger of the window, retired tonight or not (it is
  known). Pictures with no entry in the pull, with a human overlay or with any row in the night's labels file are dropped.
  Without an active stranger of this facility the step reads one night, not `nights`: only the probe day matters then.
  Each call is `{"sighting_id", "board_state", "best", "gate", "url"}` (scores rounded to 5 places, `url` the picture's
  link or null). The step returns them as `unknown`, and `urls` (`{sid: link}` for its rows and calls, so the pushed rows
  stay as the backend takes them); the summary gains `unknown` and `unknown_board_named` (calls on pictures the board
  named as a registered person: what a future correction of the board's name would have to decide, plan decision 45).
  `run` writes `newpeople_<facility>_<day>_<run>.json` every night it has a verify root, registry or not:
  `{"run_id", "day", "status" (the step's, or "error"), "rows": [{"sighting_id", "person_id", "score", "url"}],
  "unknown": [...], "summary"}`; a file from before this change has no `unknown` and no `url`, which a reader treats as
  none. `run` leaves out of `unknown` a picture the run named itself, and counts `unknown` in the run's counts. A failure
  of the step on a site with a registry keeps its old meaning (`stranger_error`, the guard line). On a site without one
  the calls are only for measuring: the failure counts `unknown_error` and adds no guard line, so it never marks the
  night's names suspect. `report` prints one more line per day when the file has `unknown`.

**What the reviewer's pictures are used for.** Only the shown pictures that are seeds and that nobody marked "not this
person". They become the stranger's fixed vectors. Pictures that joined a group afterwards (the grown ones) and every
picture a night assigns later are never added to the seeds, so the person cannot drift: a wrong assignment today does not
move tomorrow's centroid.

**Known limits.**

- The reviewer's later answers take effect only when `newpeople-confirm` is run again. A person answered "no" afterwards
  keeps getting rows until then.
- A retired stranger does not come back by itself; a person who was named wrongly by humans is un-retired by editing the
  registry by hand (it is a plain file, and `strangers.json.prev` holds the one before).
- The moving of a group between two people of one build keeps both ids only while each person's LOWEST group number does
  not change (rule 1); a person whose lowest group changes is matched by likeness only against strangers of OTHER builds
  and may get a new id (the old one is `withdrawn`).
- A confirm run while a night's files are unreadable (face cache missing) leaves those seeds out; a person left with fewer
  than `min_group` is skipped, and its stranger of this build is withdrawn. Running confirm again with the files back
  brings it back with the same id.
- Rows are built from `window_faces`'s faces only: a picture without a usable face is never labelled (it is still
  counted in the card summary, where it stays on the board's card).
- First real push of these rows waits for the backend's stranger support (`docs/DEPLOY.md`).

## Evaluation before wiring

Read-only, on vectors already cached on gpu-ubun. Counts only; no names, picture ids or links in any output.

1. **DHW, 2026-11-17 + 2026-11-19, no anchors**: the owner's design with zero human input. Scored on the 81
   pictures staff corrected on 11-19 (all board mistakes): right / wrong / no name, faces alone and with bodies,
   for `fmr` 0.01, 0.005 and 0.002.
2. **DHW with anchors**: the staff-confirmed pictures split in two halves by time; one half as anchors, scored on
   the other, then swapped.
3. **office-linaro, nights 11-13 to 11-18**: each night sorted with that night's check-page answers held out,
   scored on those answers, next to what the production run named on the same pictures.

The design is wired into `run` only if (1) names more right than wrong by a wide margin, (2) is sharper than (1),
and (3) is not worse than production on office-linaro.
