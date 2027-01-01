"""Activity check page (#67, owner 2026-11-28): a blind sample of yesterday's camera-seen activities, one board at a time.

``v_person_activities`` holds what the cameras saw: one row = one identified person's stretch "with a baby", or one feed.
Each morning one reviewer watches the footage of a random sample of those stretches, with a red box drawn around the
person, and says what the boxed person is doing. The page never shows what the system said (kind, person, actions): the
per-kind tally of agreements is the first measured accuracy of the activity layer.

Once a unit is marked done, and only then, its second look opens (``/act/<unit>/second``, owner 2026-12-17: "show the
model's verdict, so the reviewer can also mark if the model's verdict is correct or not ... the current score may not
reflect the real accuracy"): the same clips with the words the model read for the person beside each, the clips where
the blind answer differed first, and one mark (对, 不对, 看不清) for each of those words, with an optional note per clip.
Only the model's words are judged, never the name the record made of them (owner 2026-12-31). Those marks go to their own
file (``act_second.json``, ``act_second.log``): the blind answers are never touched, and the two counts are shown side by
side, never mixed.

A unit nobody has answered blind is checked in one pass instead (the check page, owner 2027-01-01: "The purpose of this
review page is to judge the correctness of the model"; "show what the model read, the reviewer judge its correctness ...
Add the 'how close the person was to the baby' reading ... allow the reviewer to add more activity labels and comments"):
its page puts up the words the model read for the boxed person, each marked 对, 不对 or 看不清; below them the activities
the reviewer may add because the model did not say them, and a note; on the red box 距离, the closeness the model read at
that moment, with one button (错) for a reading that is wrong; and at the bottom the two answers about the box. These
marks go to ``act_check.json`` and ``act_check.log``. Such a unit has no blind score and no second look: the reviewer
saw the model's words while answering. The name the record made of the readings, the person and the picture site's links
are still never sent. The units answered blind before that day keep their blind results and their second look.

One activity is one known person's unbroken stay with a baby; its name is one field of it, and counts only as far as the
activity's readings back it (owner 2026-12-23). So the results lead with the scored clips in three groups (``name_support``):
the name is backed by its readings, the name is unsure, or there is no hands-on name (nearby).

The review unit is one board's day, ``<facility>_<day>_<did>``:

- ``build`` (``act-build``): pulls the day's activities and the footage and track-box files' links from the backend once,
  then, for each board with activities, draws up to ``n_per_board`` of them whose start a recording of that board and
  camera holds (an activity that runs past the recording's end is drawn and cut there), and freezes the unit, boxes
  included, in ``<root>/act/<facility>_<day>_<did>/frozen.json`` (read-only). A board is drawn once its footage is up (a
  recording holds the start of its last activity of the day) or once the day is a week old; until then nothing is written
  for it. A unit that exists is never drawn again, and a day whose boards are all frozen costs no backend call.
- ``follow`` (``follow-build``, #80) may add ``follow.json`` beside ``frozen.json``: blue boxes where SAM 3 followed the
  person across the gaps between two red boxes. The page draws them only when they were written before the unit's page
  was first opened (``act_opened.json``, written on that first visit) and before its first answer.
- ``ActStore`` and the page helpers: what ``verify-serve`` serves under ``/act``. The browser receives only a clip's address
  on this server (``/act/<unit>/video/<i>``, which streams that item's footage and nothing else), its start and end, the
  boxes and the frame size; no link to the picture site, and not the system's kind, the person or the expected answer,
  which stay in ``frozen.json``. A clip's answer is the set of answers ticked for it (``ticks``); answers save to
  ``act_marks.json`` (atomic) plus a line in ``act_marks.log``; results open only for units marked done, and a done unit
  takes no more answers.
"""

from __future__ import annotations

import hashlib
import html
import http.client
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .metrics import cp_lower
from .verify import _STYLE, IMAGE_PREFIX, MAX_POST, _atomic_json, _js

# The reviewer's answers, in the order the buttons show. Wording is neutral about who the person is. Any of the first fourteen
# can be ticked together (owner 2026-12-17: "one activity may be judged in different ways"); the last two stand alone.
# 按摩 / 抚触, 玩耍 and 清洁护理: owner 2026-12-17. 喂奶 and 拍嗝 are two activities (owner 2026-12-17: compliance checks
# that burping follows feeding); 喂养 is their category, ``mealtime`` in code. 拍照 and 其它 (owner 2026-12-23; 2026-12-17:
# "taking a photo of the baby, there was no such option", "the action itself is not in the list"): 其它 may come with a few
# words of the reviewer's own (``TEXT_ANSWER``). It is written 其它, not with the character for "he": no label names the
# person's sex, and the check on that reads characters.
KIND_OPTIONS: list[tuple[str, str]] = [
    ("holding", "抱着宝宝"),
    ("changing", "换尿布"),
    ("feeding", "喂奶"),
    ("burping", "拍嗝"),
    ("bath", "洗澡 / 水中扶抱"),
    ("dressing_drying", "穿衣 / 擦干"),
    ("soothing", "安抚"),
    ("massage", "按摩 / 抚触"),
    ("play", "玩耍"),
    ("cleaning", "清洁护理"),
    ("photo", "拍照"),
    ("other", "其它"),
    ("nearby", "只是在宝宝身边"),
    ("not_with_baby", "没有和宝宝在一起"),
    ("wrong_person", "框没有一直框住同一个人（红框或蓝框：空框、跟丢、跳到别人身上）"),
    ("cant_tell", "看不清"),
]
OPTION_KEYS = [k for k, _ in KIND_OPTIONS]
NOT_SCORED = ("cant_tell", "wrong_person")  # the answer says nothing about the activity's name: ticked alone, never beside another
# The system's activity names this check scores, and the group each is drawn and scored in. The activity record names
# feeding and burping apart (two activities, owner 2026-12-17: compliance checks that burping follows feeding); its rows from
# before that joined them into one activity named feeding, and were renamed mealtime (喂养, their category).
_GROUP = {"holding": "holding", "changing": "changing", "feeding": "feeding", "burping": "burping", "mealtime": "mealtime",
          "bathing": "bath", "supporting_in_water": "bath", "dressing": "dressing_drying", "drying": "dressing_drying",
          "soothing": "soothing", "nearby": "nearby"}
# The reviewer's answers that agree with each group: a clip agrees when one of them is ticked.
AGREES = {"holding": ("holding",), "changing": ("changing",), "feeding": ("feeding",), "burping": ("burping",),
          "mealtime": ("feeding", "burping"), "bath": ("bath",), "dressing_drying": ("dressing_drying",),
          "soothing": ("soothing",), "nearby": ("nearby",)}
# The grouping a unit is drawn and scored under, kept in frozen.json (``groups``). A unit without it was drawn while feeding
# and burping were one group, named "feeding" before 45db05a and "mealtime" since: both read as mealtime (``_OLD_GROUP``).
GROUPS = 2
_OLD_GROUP = {"feeding": "mealtime", "burping": "mealtime"}
# The answer list's number: bump it whenever an answer is added or changes meaning. The page sends it with each answer, and an
# answer from a page with another number is refused (that page shows old buttons: it must be reloaded); each clip's answer is
# saved with it. 3: 喂奶 and 拍嗝 are separate answers. 4: 拍照 and 其它. 5: the answers are unchanged, but a unit nobody has
# answered is now checked on the check page, so a blind page left open from before must be reloaded. Clips saved before
# version 3 carry no number.
ANSWER_LIST = 5
_SPLIT_SINCE = {"mealtime": 3}  # from which list a group's answers were separate buttons
_ANSWER_SINCE = {"photo": 4, "other": 4}  # from which list an answer was a button: before it, nobody could tick it
TEXT_ANSWER = "other"  # the answer the reviewer may put into words; the words are kept only while it is ticked
TEXT_MAX = 200         # characters of such a text, and of a second-look note
# Answers no name of the system's agrees with: ticked like the others, and a clip ticked only with them counts against the
# system's name. How often each is ticked says whether the camera should learn it. Worked out from the lists above, so an
# answer leaves this list once a system name maps to it.
NO_NAME = [k for k in OPTION_KEYS
           if not any(k in a for a in AGREES.values()) and k not in NOT_SCORED and k != "not_with_baby"]
# The key that ticks each answer, shown in front of it on the page. 1-9 and 0 tick what they ticked before 2026-12-17, so a
# reviewer's habits still hold; the answers added that day take Q, W, E and R, and 拍照 and 其它 take T and Y.
KEYS = {"holding": "1", "changing": "2", "feeding": "3", "burping": "r", "bath": "4", "dressing_drying": "5", "soothing": "6",
        "massage": "q", "play": "w", "cleaning": "e", "photo": "t", "other": "y", "nearby": "7", "not_with_baby": "8",
        "wrong_person": "9", "cant_tell": "0"}
# The answers that say the person was doing something with the baby: every activity answer but "only near", "not with
# the baby" and 其它, whose words can name anything (sweeping the floor as well as cutting the baby's hair), so that it
# proves nothing on its own. On a clip whose name is unsure (``name_support``), one of these ticked means the stay itself
# was real care.
CARE_ANSWERS = [k for k in OPTION_KEYS if k not in NOT_SCORED and k not in ("nearby", "not_with_baby", TEXT_ANSWER)]
# The readings' words that carry a name, where they are not the words of the name's own group: the old joined name.
_NAME_WORDS = {"mealtime": ("feeding", "burping")}
# The second look (after a unit is done): one mark for each word the model read in a clip.
SECOND_MARKS = [("right", "对"), ("wrong", "不对"), ("cant_tell", "看不清")]
_SECOND = [k for k, _ in SECOND_MARKS]
SECOND_FILE, SECOND_LOG = "act_second.json", "act_second.log"
SECOND_LOCKED = b"the second look opens when the unit is marked done"
# The system's names and the other words the camera's readings give, as the second look glosses them beside the word itself.
# A word that is not here is shown as it is.
WORD_LABELS = {"holding": "抱着宝宝", "changing": "换尿布", "feeding": "喂奶", "burping": "拍嗝", "mealtime": "喂养",
               "bathing": "洗澡", "supporting_in_water": "水中扶抱", "dressing": "穿衣", "drying": "擦干", "soothing": "安抚",
               "nearby": "只是在宝宝身边", "supervising": "在旁看护", "phone_use": "看手机", "lying_down": "躺着",
               "chatting": "聊天", "chores": "做杂务", "walking": "走动", "idle": "没在做事", "other": "其它",
               "placing": "放下宝宝"}
# The check page (a unit nobody answered blind). What the reviewer may add because the model did not say it: every
# activity answer. "Only near" and "not with the baby" are statements about closeness, which 距离 on the box covers.
ADD_ANSWERS = [k for k in OPTION_KEYS if k not in NOT_SCORED and k not in ("nearby", "not_with_baby")]
ADD_KEYS = {"holding": "q", "changing": "w", "feeding": "e", "burping": "r", "bath": "a", "dressing_drying": "s",
            "soothing": "d", "massage": "f", "play": "g", "cleaning": "h", "photo": "t", "other": "y"}
BOX_ANSWERS = ["wrong_person", "cant_tell"]   # the answers about the box: ticked beside anything else, counted apart
BOX_KEYS = {"wrong_person": "z", "cant_tell": "c"}
PROX_KEY = "x"                                # flags the 距离 reading on screen as wrong, like the button on the box
PROX_LEVELS = (1, 2, 3, 4, 5)                 # the model's closeness levels: 1 contact ... 5 out of sight
# A clip's check answer is one set of tokens: ``word:mark`` for a word the model read, and, each a tick of its own,
# ``+answer`` (an added activity), ``!answer`` (about the box) and ``~n`` (the clip's n-th 距离 reading is wrong).
ADD, BOX, PROX = "+", "!", "~"
CHECK_FILE, CHECK_LOG = "act_check.json", "act_check.log"
NO_SECOND = b"this unit is checked on its own page: it has no second look"
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")

MARGIN_S = 5            # footage kept before an activity's start and after its last second
MIN_PER_KIND = 3        # per board, up to this many of each answer group are drawn (while there is room) before the rest is filled
MIN_BOX_GAP_S = 0.2     # at most 5 boxes per second of footage
BOX_NEAR_S = 0.5        # the page draws the nearest box within this many seconds of the video time
BLUE_NEAR_S = 0.3       # the blue box: the nearest moment the follower was fed (0.2 s apart), and only that one's box
FOLLOW_FILE, FOLLOW_FORMAT = "follow.json", "act_follow 1"   # the blue boxes beside frozen.json (``follow``)
OPENED_FILE = "act_opened.json"   # when the unit's page was first served: blue boxes written later are never shown

UNIT_RE = re.compile(r"^\d+_\d{4}-\d{2}-\d{2}_\d+$")  # <facility>_<day>_<did>
_DID_RE = re.compile(r"\d{1,12}")
FINAL_AFTER_DAYS = 7    # a day this old is drawn whatever footage has arrived
MIN_STABLE_S = 20 * 3600  # a board's uploads count as stopped when its set of files is unchanged for this long: boards upload
                          # only 00:30-06:30, so 20 h is longer than the 18 h between two upload windows
_VIDEO_PATH = re.compile(r"evidence/[A-Za-z0-9_\-./]+\.mp4")
_RANGE = re.compile(r"bytes=(\d+-\d*|-\d+)")  # one range only; anything else is played from the start
_ITEM_NO = re.compile(r"0|[1-9]\d*")
_ACT_LOCK = threading.Lock()  # the page server is threaded: two answers must not save over each other


class NotDone(Exception):
    """The unit is not marked done: its second look is closed."""


def _text(x) -> str:
    """A reviewer's own words (the text of 其它, a second-look note) as they are kept: plain text on one line, ``TEXT_MAX``
    characters at most; ValueError for anything else. Shown only through ``html.escape`` or a text node."""
    if not isinstance(x, str):
        raise ValueError("the text must be plain text")
    x = " ".join(_CONTROL.sub(" ", x).split())
    if len(x) > TEXT_MAX:
        raise ValueError(f"the text is too long: {TEXT_MAX} characters at most")
    return x


def ticks(a) -> list[str] | None:
    """A clip's saved answer as the ticked answers, in the buttons' order; None = unanswered. The one reading of an answer:
    ``ActStore.save`` takes what this accepts, and every reader goes through it. One answer on its own (how a clip was
    answered before 2026-12-17) is one tick. Anything else that is not a list of known answers, each once, with ``cant_tell``
    or ``wrong_person`` only on its own, reads as unanswered; so does an empty list."""
    if isinstance(a, str):
        a = [a]
    if not isinstance(a, list) or not a or not all(isinstance(k, str) and k in OPTION_KEYS for k in a) or len(set(a)) < len(a):
        return None
    if len(a) > 1 and any(k in NOT_SCORED for k in a):
        return None
    return [k for k in OPTION_KEYS if k in a]


def options_data() -> list[list[str]]:
    """The answers as the page receives them: ``[answer, label, key]``, in the buttons' order."""
    return [[k, label, KEYS[k]] for k, label in KIND_OPTIONS]


def scored_group(kind) -> str | None:
    """The group the system's activity name is scored in (``AGREES`` says which answers agree with it); None = a name the
    check does not score."""
    return _GROUP.get(kind) if isinstance(kind, str) else None


def unit_group(fz: dict, g: str | None) -> str | None:
    """A group as the unit ``fz`` means it, in today's names: a unit drawn under an older grouping reads through
    ``_OLD_GROUP``. The one place that tells the groupings apart: its clips (``frozen_group``) and its volumes go through it."""
    return g if fz.get("groups") == GROUPS else _OLD_GROUP.get(g, g)


def frozen_group(fz: dict, it: dict) -> str | None:
    """A drawn clip's group as its unit froze it, in today's names."""
    return unit_group(fz, it.get("expected"))


def agrees(group, said: list[str]) -> bool:
    """Whether the ticked answers agree with the group: one of its answers is among them."""
    return any(k in said for k in AGREES.get(group, ()))


def answer_group(kind) -> str:
    """The stratum an activity name is drawn and scored in: its ``scored_group``, or ``unscored`` for the names this check
    does not score. Names of one group (bathing and supporting_in_water) are drawn together, so within one board and one group
    the draw is uniform; feeding and burping are two groups."""
    return scored_group(kind) or "unscored"


def name_support(it: dict, fz: dict | None = None) -> str:
    """How far a drawn clip's readings back the system's name for it (owner 2026-12-23: the name is one field of an
    activity, shown only when its readings support it). The camera reads the scene about every 20 seconds and gives one
    word each time; the activity is named by the hands-on word most readings gave, even when that is one reading of several.

    - ``nearby``: the activity has no hands-on name, so there is nothing to back.
    - ``unsure``: exactly one reading carries the name and the activity has other readings, which say something else.
    - ``holds``: two or more readings carry the name, or the activity has a single reading.
    - ``unknown``: the clip was frozen without usable word counts (``activity.actions``), or with none for its name.

    A reading carries the name when its word is scored under the same answer as the name (dressing and drying, bathing and
    supporting in the water), since the reviewer could not tell them apart either. Groups are read as the clip's unit ``fz``
    means them (``unit_group``; today's when no unit is given): in a unit drawn while feeding and burping were one activity,
    a burping reading carries the name feeding. This is the only copy of the rule today:
    when a backend reader first shows an activity's name, the rule moves into the nursery library and the backend sends the
    verdict with each activity."""
    kind = it.get("kind")
    if kind == "nearby":
        return "nearby"
    activity = it.get("activity")
    counts = activity.get("actions") if isinstance(activity, dict) else None
    if not isinstance(counts, dict) or not all(isinstance(w, str) and type(n) is int and n >= 0 for w, n in counts.items()):
        return "unknown"
    unit = fz if fz is not None else {"groups": GROUPS}
    group = unit_group(unit, scored_group(kind))
    words = _NAME_WORDS.get(kind) or [w for w in counts
                                      if w == kind or (group is not None and unit_group(unit, scored_group(w)) == group)]
    carried, readings = sum(counts.get(w, 0) for w in words), sum(counts.values())
    if carried == 0:
        return "unknown"
    return "unsure" if carried == 1 and readings > 1 else "holds"


def _support() -> dict:
    """An empty count per ``name_support`` group: ``scored`` clips, of which ``agree`` (the name was ticked); for unsure
    names also ``care`` (an activity with the baby was ticked: ``CARE_ANSWERS``)."""
    return {"holds": {"agree": 0, "scored": 0}, "unsure": {"agree": 0, "care": 0, "scored": 0},
            "nearby": {"agree": 0, "scored": 0}, "unknown": {"agree": 0, "scored": 0}}


def video_url_ok(url) -> bool:
    """A footage link the page may play: the picture site's own ``evidence/…mp4``, with nothing that could climb out of it."""
    if not isinstance(url, str) or not url.startswith(IMAGE_PREFIX):
        return False
    rest = url[len(IMAGE_PREFIX):]
    return bool(_VIDEO_PATH.fullmatch(rest)) and ".." not in rest


# ------------------------------------------------------------------------------------ fetching --
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is refused when it arrives, before any request to where it points: the picture site never redirects, so
    one is a link that has left the site (or something on this box's network that someone wants read)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


_SITE = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)  # no proxy, no redirects


def default_fetch(url: str, timeout: float = 60) -> bytes:
    """A file from the picture site, with no proxy and no redirect."""
    try:
        with _SITE.open(url, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        if 300 <= e.code < 400:
            raise OSError(f"redirect refused (HTTP {e.code})") from None
        raise


def default_open_video(url: str, range_header: str | None):
    """The upstream response for a footage file (a ``Range`` goes on to it). A 416 comes back as the answer it is."""
    req = urllib.request.Request(url, headers={"Range": range_header} if range_header else {})
    try:
        return _SITE.open(req, timeout=30)
    except urllib.error.HTTPError as e:
        if e.code == 416:
            return e
        if 300 <= e.code < 400:
            raise OSError(f"redirect refused (HTTP {e.code})") from None
        raise


# ------------------------------------------------------------------------------------- the draw --
def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def _id_key(a: dict):
    s = str(a.get("activity_id"))
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def _read_tracks(raw: bytes) -> dict:
    """A ``footage_tracks`` file (gzip JSON Lines): the frame size and every frame line. A file a crash cut is read as far
    as it goes; lines that are not JSON are skipped."""
    text = zlib.decompressobj(31).decompress(raw).decode("utf-8", "replace")
    header: dict = {}
    frames = []
    for line in text.splitlines():
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if not isinstance(o, dict):
            continue
        if o.get("kind") == "header":
            header = o
        elif o.get("kind") in (None, "frame") and isinstance(o.get("people"), list) and _num(o.get("ts")):
            frames.append(o)
    frames.sort(key=lambda f: f["ts"])
    return {"w": header.get("frame_w") if _num(header.get("frame_w")) else None,
            "h": header.get("frame_h") if _num(header.get("frame_h")) else None, "frames": frames}


def _picks(tracks: dict, rec_start: float, seen: dict, lo: float, hi: float, lo_open: bool = False,
           thin: bool = True) -> list[tuple]:
    """``(video_t, frame index, track id, box, measured)`` for the frames in [lo, hi] (board time; ``lo`` excluded with
    ``lo_open``) that show one of the activity's tracks; with ``thin``, at most 5 a second of VIDEO time (the red boxes the
    page draws). ``seen``: track id -> the time the activity says that track was seen. When two of them are in one frame, the
    box goes to the track seen latest at or before the frame's time (the earliest, if none had been seen yet). ``video_t`` is
    the frame's exact video time (``t``) when the board gave one, else ``ts`` minus the recording's start. Frames reach the
    tracker in bursts, so ``ts`` is no guide to spacing in the video. The frame index counts ``tracks["frames"]``;
    ``measured`` is False where the tracker only predicted the box (``missed`` over 0). The blue boxes (``follow``) start
    from these picks, so the page and the follower share this one rule."""
    out: list[tuple] = []
    last_ms = None
    for idx, f in enumerate(tracks["frames"]):
        ts = f["ts"]
        if ts < lo or ts > hi or (lo_open and ts == lo):
            continue
        cands = [(seen[p["track_id"]], k, p) for k, p in enumerate(f["people"])
                 if isinstance(p, dict) and type(p.get("track_id")) is int and p["track_id"] in seen
                 and isinstance(p.get("box"), list) and len(p["box"]) == 4 and all(_num(x) for x in p["box"])]
        if not cands:
            continue
        vt = f["t"] if _num(f.get("t")) else ts - rec_start
        ms = round(vt * 1000)
        if thin and last_ms is not None and ms - last_ms < MIN_BOX_GAP_S * 1000:
            continue
        before = [c for c in cands if c[0] <= ts]
        mine = (max(before, key=lambda c: (c[0], -c[1])) if before else min(cands, key=lambda c: (c[0], c[1])))[2]
        last_ms = ms
        out.append((vt, idx, mine["track_id"], mine["box"], not (_num(mine.get("missed")) and mine["missed"] > 0)))
    return out


def _boxes(tracks: dict, rec_start: float, seen: dict, lo: float, hi: float, lo_open: bool = False) -> list[list]:
    """``[video_t, x1, y1, x2, y2]``: the red boxes the page draws (``_picks``, thinned), the time to the millisecond."""
    return [[round(vt, 3), *box] for vt, _, _, box, _ in _picks(tracks, rec_start, seen, lo, hi, lo_open)]


def _prox(a: dict, rec_start: float, lo: float, hi: float, lo_open: bool = False) -> list[list] | None:
    """``[video_t, level]`` for the activity's readings that fall in [lo, hi] (board time; ``lo`` excluded with
    ``lo_open``), in time order: the closeness the model read of the person in the window whose first frame was taken at
    that second (``readings``: ``[second, action, level]``, level 1..5, or None where the model gave none). ``video_t``
    is that second in the recording, to the second: a reading covers some 20 seconds, so the board's clock is near
    enough. None when the activity came without readings (a stay recorded before they were kept): nothing is frozen."""
    rd = a.get("readings")
    if not isinstance(rd, list):
        return None
    out = []
    for r in rd:
        if not (isinstance(r, (list, tuple)) and len(r) >= 3 and _num(r[0])):
            continue
        if r[0] < lo or r[0] > hi or (lo_open and r[0] == lo):
            continue
        out.append([round(max(0.0, r[0] - rec_start), 3), r[2] if type(r[2]) is int and r[2] in PROX_LEVELS else None])
    return sorted(out, key=lambda e: e[0])


def _seen(a: dict) -> dict[int, float]:
    """Track id -> the earliest time the activity says that track was seen."""
    seen: dict[int, float] = {}
    for t in a.get("tracks") or []:
        if isinstance(t, (list, tuple)) and len(t) >= 2 and type(t[0]) is int and _num(t[1]):
            seen[t[0]] = min(seen.get(t[0], t[1]), t[1])
    return seen


def _spans(a: dict, chain: list) -> list[tuple]:
    """``(recording, lo, hi, lo_open)`` per recording of an activity's chain: board time from ``MARGIN_S`` before its start
    to ``MARGIN_S`` after its last second, each part carrying on where the last one stopped (that moment belongs to the
    earlier part)."""
    out, prev_hi = [], None
    for rec in chain:
        hi = min(a["last"] + MARGIN_S, rec["end"])
        lo = a["start"] - MARGIN_S if prev_hi is None else prev_hi
        out.append((rec, lo, hi, prev_hi is not None))
        prev_hi = hi
    return out


def _recording(recs: list, start: float, camera):
    """The recording that holds the activity's START (``rec.start <= start < rec.end``), of the same camera or of one the
    backend did not name. Preferred, in order: a camera known to be this one's; one that began at least ``MARGIN_S`` before
    the start; the one that reaches furthest; then the link. -> the recording, or None."""
    held = [r for r in recs if r["start"] <= start < r["end"] and (r["camera"] is None or r["camera"] == camera)]
    return min(held, key=lambda r: (r["camera"] is None, r["start"] > start - MARGIN_S, -r["end"], r["url"]), default=None)


def _next_recording(recs: list, prev: dict, camera):
    """The recording that carries on from ``prev``: it starts no more than ``MARGIN_S`` after ``prev`` ends (earlier is fine:
    an overlap) and reaches past it. Same camera or unnamed; known camera, then furthest reach, then link."""
    nxt = [r for r in recs if r is not prev and r["start"] <= prev["end"] + MARGIN_S and r["end"] > prev["end"]
           and (r["camera"] is None or r["camera"] == camera)]
    return min(nxt, key=lambda r: (r["camera"] is None, -r["end"], r["url"]), default=None)


def _chain(recs: list, a: dict):
    """The recordings an activity is played from, in order: the one holding its start, then, while ``last + MARGIN_S`` is not
    reached, the ones that carry on from it. -> [] when none holds the start."""
    first = _recording(recs, a["start"], a.get("camera"))
    if first is None:
        return []
    chain = [first]
    while a["last"] + MARGIN_S > chain[-1]["end"]:
        nxt = _next_recording(recs, chain[-1], a.get("camera"))
        if nxt is None:
            break
        chain.append(nxt)
    return chain


def _sample(cands: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Up to ``MIN_PER_KIND`` of each answer group first, one group at a time in turn while there is room (so with more
    groups than ``n / MIN_PER_KIND`` not every group gets its three), then the rest filled uniformly, ``n`` at most. Within one
    group the draw is a uniform random subset."""
    pools: dict[str, list] = defaultdict(list)
    for a in sorted(cands, key=_id_key):
        pools[answer_group(a["kind"])].append(a)
    groups = sorted(pools)
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(pools[g])
    picks: list[dict] = []
    for _ in range(MIN_PER_KIND):
        for g in groups:
            if len(picks) < n and pools[g]:
                picks.append(pools[g].pop())
    rest = [a for g in sorted(pools) for a in pools[g]]
    rng.shuffle(rest)
    picks += rest[:max(0, n - len(picks))]
    rng.shuffle(picks)
    return picks


def _digest(urls) -> str:
    return hashlib.sha256("\n".join(sorted(urls)).encode()).hexdigest()[:16]


def _read_json(f: Path) -> dict:
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def build(client, root, facility_id, day: str, n_per_board: int = 20, seed: int | str = 1, fetch=None, log=print,
          today: date | None = None, tz_name: str = "Asia/Shanghai", now: float | None = None) -> list[Path]:
    """Draw one day's units: one per board with activities, ``<root>/act/<facility>_<day>_<did>/frozen.json`` (read-only).
    -> the files written by this call.

    A board is READY, and drawn, when (a) for every activity of its day the chain of recordings reaches the activity's last
    second and every recording in the chain has its tracks file up ("complete"); or (b) its set of footage and tracks files
    (``<facility>_<day>.media.json``: how many, and a digest of their links) has been unchanged for ``MIN_STABLE_S``, which
    means its uploads have stopped ("stable": the board uploads the smallest file first, so the last recording being up proves
    nothing); or (c) the day is ``FINAL_AFTER_DAYS`` old ("week_old"). The rule is kept in the unit's ``counts.drawn_by``. A
    board that is not ready gets nothing written. A unit that exists is never drawn again, unless its ``frozen.json`` cannot be
    read and nobody has answered it yet.

    The day's activities are asked for on every run until the day is final (a board may be missing from an early pull); the
    footage links only while some board of the day has no unit. A final day is drawn as far as it can be, then closed by
    ``<facility>_<day>.final``: the backend is not asked about it again."""
    base = Path(root) / "act"
    today = today or datetime.now(ZoneInfo(tz_name)).date()
    now = time.time() if now is None else now
    final = (today - date.fromisoformat(day)).days >= FINAL_AFTER_DAYS
    prefix = f"{facility_id}_{day}"
    final_marker, media_file = base / f"{prefix}.final", base / f"{prefix}.media.json"

    def frozen_path(did):
        return base / f"{prefix}_{did}" / "frozen.json"

    def settled(did):
        """The unit exists. A frozen.json that cannot be read (a power cut after a rename without a sync can leave an empty
        one) is drawn again, but only when nobody has answered the unit: answers refer to its items."""
        f = frozen_path(did)
        if not f.exists():
            return False
        try:
            if isinstance(json.loads(f.read_text(encoding="utf-8")).get("items"), list):
                return True
        except (OSError, ValueError, AttributeError):
            pass
        if (f.parent / "act_marks.json").exists() or (f.parent / CHECK_FILE).exists():   # blind answers, or the check page's marks
            log(f"[act] {f.parent.name}: frozen.json is unreadable and the unit has answers: left as it is")
            return True
        log(f"[act] {f.parent.name}: frozen.json is unreadable and the unit has no answers: drawn again")
        os.chmod(f, 0o644)
        f.unlink()
        return False

    def close_day():
        base.mkdir(parents=True, exist_ok=True)
        final_marker.write_text(json.dumps({"closed_at": int(now)}), encoding="utf-8")

    if final_marker.exists():
        log(f"[act] {prefix}: closed, nothing to ask")
        return []
    fetch = fetch or default_fetch
    activities = client.pull_activities(facility_id, day)
    by_did: dict[str, list] = defaultdict(list)
    for a in activities:
        did = str(a.get("did"))
        if _DID_RE.fullmatch(did):
            by_did[did].append(a)
        else:
            log(f"[act] {prefix}: an activity of board {did!r} skipped (not a board number)")
    dids = sorted(by_did, key=int)
    done_boards = {d for d in dids if settled(d)}
    if len(done_boards) == len(dids):
        if final:
            close_day()
        else:
            log(f"[act] {prefix}: every board is frozen")
        return []
    media = client.pull_media(facility_id, day)

    recs: dict[str, list] = defaultdict(list)
    tracks_of: dict[tuple, str] = {}
    files_of: dict[str, list] = defaultdict(list)  # the board's footage and tracks links, for the stability check
    for m in media:
        did, session = str(m.get("did")), m.get("session_id")
        if m.get("kind") in ("footage", "tracks") and isinstance(m.get("url"), str):
            files_of[did].append(m["url"])
        if m.get("kind") == "footage" and video_url_ok(m.get("url")) and _num(m.get("start_ts_wall")) \
                and _num(m.get("end_ts_wall")) and m["end_ts_wall"] > m["start_ts_wall"]:
            recs[did].append({"start": m["start_ts_wall"], "end": m["end_ts_wall"], "url": m["url"], "session": session,
                              "camera": m["camera"] if isinstance(m.get("camera"), str) and m["camera"] else None})
        elif m.get("kind") == "tracks" and isinstance(session, str) and isinstance(m.get("url"), str):
            tracks_of[(did, session)] = m["url"]
    for rs in recs.values():
        rs.sort(key=lambda r: (r["start"], r["url"]))

    seen_before = _read_json(media_file)
    seen_now: dict[str, dict] = dict(seen_before)
    stable: set[str] = set()
    for did in dids:
        n, digest = len(files_of[did]), _digest(files_of[did])
        before = seen_before.get(did)
        if isinstance(before, dict) and before.get("digest") == digest and before.get("n") == n:
            if n > 0 and now - before.get("at", now) >= MIN_STABLE_S:
                stable.add(did)
        else:
            seen_now[did] = {"n": n, "digest": digest, "at": int(now)}  # first seen, or changed: the wait starts again
    base.mkdir(parents=True, exist_ok=True)
    _atomic_json(media_file, seen_now)

    parsed: dict[tuple, dict | None] = {}  # one download per recording session

    def tracks_for(did: str, rec: dict):
        key = (did, rec["session"])
        if key not in parsed:
            url = tracks_of.get(key)
            parsed[key] = None
            if url and url.startswith(IMAGE_PREFIX):
                try:
                    parsed[key] = _read_tracks(fetch(url))
                except (OSError, EOFError, ValueError, zlib.error, http.client.HTTPException) as e:
                    log(f"[act] {prefix}: tracks of {key[0]}/{key[1]} not readable ({e.__class__.__name__})")
        return parsed[key]

    def draw_board(did: str):
        """-> the written frozen.json, or None when the board is not ready yet."""
        acts = by_did[did]
        timed = [a for a in acts if _num(a.get("start")) and _num(a.get("last")) and a["last"] >= a["start"]]
        timed_ids = {id(a) for a in timed}
        complete = bool(timed)  # (a): every activity's chain of recordings reaches its last second, each with its tracks file
        for a in timed:
            chain = _chain(recs.get(did, []), a)
            if not chain or chain[-1]["end"] < a["last"] or any((did, r["session"]) not in tracks_of for r in chain):
                complete = False
                break
        if complete:
            drawn_by = "complete"
        elif did in stable:
            drawn_by = "stable"
        elif final:
            drawn_by = "week_old"
        else:
            log(f"[act] {prefix}: waiting for {did}'s footage")
            return None

        counts = {"pulled": len(acts), "pulled_by_kind": {}, "candidates": 0, "no_video": 0, "truncated": 0,
                  "camera_unknown": 0, "video_without_margin": 0, "drawn_by": drawn_by}
        by_kind: dict[str, int] = defaultdict(int)
        cands = []
        for a in acts:
            kind = str(a.get("kind"))
            by_kind[kind] += 1
            chain = _chain(recs.get(did, []), a) if id(a) in timed_ids else []
            if not chain:
                counts["no_video"] += 1
                continue
            cut = a["last"] > chain[-1]["end"]  # the activity itself runs past the last recording there is
            counts["truncated"] += cut
            counts["camera_unknown"] += any(r["camera"] is None for r in chain)
            counts["video_without_margin"] += chain[0]["start"] > a["start"] - MARGIN_S
            cands.append({**a, "did": did, "kind": kind, "_chain": chain, "_cut": cut})
        counts["pulled_by_kind"] = dict(sorted(by_kind.items()))
        counts["candidates"] = len(cands)

        picks = _sample(cands, n_per_board, random.Random(f"act:{seed}:{facility_id}:{day}:{did}"))
        items, picked = [], defaultdict(int)
        for idx, a in enumerate(picks):
            seen = _seen(a)
            parts = []
            for rec, lo, hi, lo_open in _spans(a, a["_chain"]):
                tr = tracks_for(did, rec)
                boxes = _boxes(tr, rec["start"], seen, lo, hi, lo_open=lo_open) if tr else []
                parts.append({"video_url": rec["url"], "clip_from": round(max(0, lo - rec["start"]), 3),
                              "clip_to": round(hi - rec["start"], 3), "boxes": boxes,
                              "frame_w": tr["w"] if tr else None, "frame_h": tr["h"] if tr else None, "no_box": not boxes})
                prox = _prox(a, rec["start"], lo, hi, lo_open=lo_open)
                if prox is not None:
                    parts[-1]["prox"] = prox
            row = {k: v for k, v in a.items() if k not in ("_chain", "_cut")}
            items.append({"i": idx, "did": did, "kind": a["kind"], "expected": scored_group(a["kind"]), "activity": row,
                          "truncated": a["_cut"], **parts[0], "parts": parts})
            picked[a["kind"]] += 1
        counts["picked"] = dict(sorted(picked.items()))
        counts["drawn"] = len(items)
        counts["no_box"] = sum(1 for it in items if all(p["no_box"] for p in it["parts"]))
        # first_visit_noted: drawn by the code whose page notes a unit's first visit (act_opened.json). A unit drawn before
        # that may have been opened unnoted, so ``follow`` never gives it blue boxes (they could appear halfway through it).
        data = {"facility_id": str(facility_id), "day": day, "did": did, "groups": GROUPS, "drawn_at": int(now),
                "n_per_board": n_per_board, "seed": seed, "first_visit_noted": True, "counts": counts, "items": items}
        unit = frozen_path(did).parent
        unit.mkdir(parents=True, exist_ok=True)
        _atomic_json(frozen_path(did), data)  # written, synced and renamed: a power cut leaves the old file or the whole new one
        os.chmod(frozen_path(did), 0o444)
        log(f"[act] {unit.name}: drew {len(items)} of {len(acts)} activities by '{drawn_by}' ({counts['no_video']} without a "
            f"recording at their start, {counts['truncated']} cut short)")
        return frozen_path(did)

    written, failed = [], []
    for did in dids:
        if did in done_boards:
            continue
        try:
            drawn = draw_board(did)
        except Exception as e:  # one board's bug must not stop the others; the day stays open for another run
            log(f"[act] {prefix}: board {did} skipped: {e.__class__.__name__}: {e}")
            failed.append(did)
            continue
        if drawn is not None:
            written.append(drawn)
    if final and not failed:
        close_day()
    return written


# ------------------------------------------------------------------------------------- scoring --
def _rate(agree: int, scored: int, volume: int = 0) -> dict:
    return {"agree": agree, "scored": scored, "lower": cp_lower(agree, scored), "volume": volume}


def _volumes(fz: dict) -> tuple[dict, int]:
    """The unit's pulled volume per scored group, under the grouping it was drawn with (``frozen_group``), and its total over
    every name."""
    vol: dict[str, int] = defaultdict(int)
    total = 0
    for kind, n in ((fz.get("counts") or {}).get("pulled_by_kind") or {}).items():
        total += int(n)
        e = unit_group(fz, scored_group(kind))
        if e is not None:
            vol[e] += int(n)
    return vol, total


def tally(frozen: dict, marks: dict) -> dict:
    """One unit (one board, one day): agreement per group (``answer_group``). A clip is scored when the system's name has a
    group and the reviewer did not say ``cant_tell`` or ``wrong_person``; it agrees when one of the group's answers is among
    the ticks (owner 2026-12-17: "as long as it matches one of them, it is correct"). ``not_with_baby`` is scored: it
    disagrees with every name that is not ticked beside it. ``lower`` is the one-sided 97.5 % Clopper-Pearson bound: within one
    board, one day and one group the drawn clips are a uniform random subset of those that had a recording, and each still
    agrees or not, so it holds for that row, and only there. The overall share weighs each scored group by its pulled volume
    that day and has no bound; ``covered`` of ``total`` pulled activities are of a scored group. ``ticks``: of the scored
    clips, how many had several ticks, and of the agreeing ones (more ticks make agreeing easier). ``no_name``: how many of the
    clips answered with what the person did (every answer but ``cant_tell`` and ``wrong_person``, whatever the system's name)
    had each answer of ``NO_NAME`` ticked; ``since``: for an answer added later (``_ANSWER_SINCE``), how many of those clips
    were answered while it was a button, so that a unit reviewed before it does not read as "never ticked". ``split``: for a group several answers agree with (mealtime: 喂奶 and 拍嗝), how
    many of its scored clips had each ticked, over the clips answered while they were separate buttons; ``before`` counts the
    others (an answer saved as 喂奶 / 拍嗝 reads as 喂奶, which would say nothing about burping). ``support``: the same scored
    clips by how far the readings back the system's name (``name_support``), as plain counts."""
    answers = marks.get("answers") or {}
    lists = marks.get("lists") or {}
    kinds: dict[str, list[int]] = {}
    out = {"cant_tell": 0, "wrong_person": 0, "not_with_baby": 0, "unscored": 0, "unanswered": 0}
    tk = {"scored": 0, "several": 0, "agree": 0, "agree_several": 0}
    nn = {"counts": {k: 0 for k in NO_NAME}, "of": 0, "since": {k: 0 for k in NO_NAME if k in _ANSWER_SINCE}}
    split = {g: {"of": 0, "counts": {k: 0 for k in a}, "before": 0} for g, a in AGREES.items() if len(a) > 1}
    sup = _support()
    unscored_kinds: dict[str, int] = defaultdict(int)
    for it in frozen["items"]:
        exp = frozen_group(frozen, it)
        if exp is not None:
            kinds.setdefault(exp, [0, 0])  # listed even when nothing is scored yet
        else:
            out["unscored"] += 1
            unscored_kinds[str(it.get("kind"))] += 1
        a = ticks(answers.get(str(it["i"])))
        if a is None:
            out["unanswered"] += 1
            continue
        if a[0] in NOT_SCORED:  # ``ticks`` keeps these alone
            out[a[0]] += 1
            continue
        nn["of"] += 1
        lst = lists.get(str(it["i"]))
        for k in NO_NAME:
            nn["counts"][k] += k in a
        for k in nn["since"]:
            nn["since"][k] += type(lst) is int and lst >= _ANSWER_SINCE[k]
        if "not_with_baby" in a:
            out["not_with_baby"] += 1
        if exp is None:
            continue
        agree, several = agrees(exp, a), len(a) > 1
        if exp in split:
            if type(lst) is not int or lst < _SPLIT_SINCE[exp]:
                split[exp]["before"] += 1
            else:
                split[exp]["of"] += 1
                for k in split[exp]["counts"]:
                    split[exp]["counts"][k] += k in a
        kinds[exp][1] += 1
        kinds[exp][0] += agree
        tk["scored"] += 1
        tk["several"] += several
        tk["agree"] += agree
        tk["agree_several"] += agree and several
        s = sup[name_support(it, frozen)]
        s["scored"] += 1
        s["agree"] += agree
        if "care" in s:
            s["care"] += any(k in CARE_ANSWERS for k in a)
    vol, total = _volumes(frozen)
    per_kind = {k: _rate(v[0], v[1], vol.get(k, 0)) for k, v in sorted(kinds.items())}
    used = {k: r for k, r in per_kind.items() if r["scored"] and r["volume"]}
    covered = sum(r["volume"] for r in used.values())
    if used:
        rate = sum(r["volume"] * r["agree"] / r["scored"] for r in used.values()) / covered
        text = (f"Overall agreement {rate:.1%} (weighted by volume, no bound): each kind counts by how many of its "
                f"activities this board had that day. {covered} of {total} pulled activities ({covered / total:.0%}) are of "
                f"a kind with a scored answer; the rest is left out.")
    else:
        rate, text = None, f"Overall agreement: nothing scored yet ({total} activities pulled)"
    return {"did": frozen.get("did"), "per_kind": per_kind, **out, "unscored_kinds": dict(sorted(unscored_kinds.items())),
            "ticks": tk, "no_name": nn, "split": split, "support": sup,
            "overall": {"rate": rate, "covered": covered, "total": total, "text": text}}


def ticks_text(tk: dict) -> str:
    """How much the agreement leans on several ticks, and the rule that makes it lean."""
    return (f"Several answers ticked: {tk['several']} of {tk['scored']} scored clips, and {tk['agree_several']} of the "
            f"{tk['agree']} agreeing clips. A clip agrees when one of the answers ticked for it matches the system's name "
            f"(on clips the system calls mealtime, 喂奶 and 拍嗝 both match).")


def split_text(split: dict) -> str:
    """For each group several answers agree with: how often each was ticked."""
    labels = dict(KIND_OPTIONS)
    out = []
    for g, s in split.items():
        counts = " · ".join(f"{labels[k]} {n}" for k, n in s["counts"].items())
        both = " and ".join(labels[k] for k in s["counts"])
        before = (f"; {s['before']} more were answered while {' / '.join(labels[k] for k in s['counts'])} was one answer, so "
                  f"they are left out") if s["before"] else ""
        out.append(f"{_GROUP_NAMES.get(g, g)} clips, which {both} both agree with: {counts}, of {s['of']} scored clips{before}.")
    return " ".join(out)


_GROUP_NAMES = {"mealtime": "Mealtime (喂养)"}


def no_name_text(nn: dict) -> str:
    """How often the answers the system has no name for were ticked."""
    if not NO_NAME:
        return ""
    labels = dict(KIND_OPTIONS)
    since = nn.get("since") or {}
    counts = " · ".join(f"{labels[k]} {nn['counts'][k]}" for k in NO_NAME if k not in since)
    later = " · ".join(f"{labels[k]} {nn['counts'][k]} of {n}" for k, n in since.items())
    return (f"Answers the system has no name for: {counts}, of {nn['of']} answered clips (看不清 and the box answer left out)"
            + (f"; {later}, each of the clips answered since it became an answer" if later else "")
            + ". A clip ticked only with these counts against the system's name.")


def support_lines(sup: dict) -> list[str]:
    """The three lines the results lead with: the scored clips by how far the readings back the system's name."""
    def of(c):
        return f"{c['agree']} of {c['scored']} clips agree." if c["scored"] else "no scored clip."

    u = sup["unsure"]
    unsure = (f"{u['scored']} clips; in {u['care']} the reviewer ticked an activity with the baby, in {u['agree']} the name "
              f"itself.") if u["scored"] else "no scored clip."
    return [f"Name backed by its readings: {of(sup['holds'])}",
            f"Name unsure (one reading carries it, the activity's other readings say something else): {unsure}",
            f"No hands-on name (nearby): {of(sup['nearby'])}"]


def support_note(sup: dict) -> str:
    """What the three lines count, and which scored clips they leave out."""
    n = sup["unknown"]["scored"]
    out = ("" if not n else f" {n} scored clip carries no word counts for its name and is left out." if n == 1
           else f" {n} scored clips carry no word counts for their name and are left out.")
    return ("Plain counts of scored clips, not weighted by volume, with no bound. The camera reads the scene about every 20 "
            "seconds and gives one word each time. A name is backed when two or more of the activity's readings carry it "
            "(readings under one answer count together) or when the activity has a single reading; it is unsure when one "
            "reading carries it and the activity's other readings say something else." + out)


def pooled(units: list[tuple[dict, dict]]) -> dict:
    """Finished units (``(frozen, marks)``) pooled over days. NO number here has a bound: days differ in volume and in how many
    were drawn, so a pool of them is not one random subset. Per board and group: the days' rates (agree / scored) weighted by
    each day's pulled volume of that group, over the days with something scored. Per group across boards, and overall: the
    cells' rates weighted by their volume (``volume``: the pulled volume of the days that count; ``pulled``: of all days).
    ``agree`` and ``scored`` are the plain sums, for reading only. A day with nothing
    scored for a group does not count for it; what is left out is reported under ``excluded``."""
    cells: dict[tuple, dict] = {}
    grand = 0
    tk = {"scored": 0, "several": 0, "agree": 0, "agree_several": 0}
    nn = {"counts": {k: 0 for k in NO_NAME}, "of": 0, "since": {k: 0 for k in NO_NAME if k in _ANSWER_SINCE}}
    split = {g: {"of": 0, "counts": {k: 0 for k in a}, "before": 0} for g, a in AGREES.items() if len(a) > 1}
    sup = _support()
    for fz, mk in units:
        t = tally(fz, mk)
        grand += t["overall"]["total"]
        for g, c in t["support"].items():
            for k, n in c.items():
                sup[g][k] += n
        for k in tk:
            tk[k] += t["ticks"][k]
        nn["of"] += t["no_name"]["of"]
        for k in NO_NAME:
            nn["counts"][k] += t["no_name"]["counts"][k]
        for k in nn["since"]:
            nn["since"][k] += t["no_name"]["since"][k]
        for g, s in t["split"].items():
            split[g]["of"] += s["of"]
            split[g]["before"] += s["before"]
            for k, n in s["counts"].items():
                split[g]["counts"][k] += n
        did = str(fz.get("did"))
        vol, _ = _volumes(fz)
        for k in set(t["per_kind"]) | set(vol):
            c = cells.setdefault((did, k), {"did": did, "kind": k, "agree": 0, "scored": 0, "pulled": 0, "volume": 0, "_w": 0.0})
            c["pulled"] += vol.get(k, 0)  # every day's pulled volume of the group, drawn or not
            r = t["per_kind"].get(k)
            if not r:
                continue
            c["agree"] += r["agree"]
            c["scored"] += r["scored"]
            if r["scored"] and r["volume"]:  # a day that counts: its volume is the weight
                c["volume"] += r["volume"]
                c["_w"] += r["volume"] * r["agree"] / r["scored"]
    rows = [{k: v for k, v in c.items() if k != "_w"} | {"rate": c["_w"] / c["volume"] if c["volume"] else None}
            for _, c in sorted(cells.items())]
    used = [c for c in rows if c["rate"] is not None]
    per_kind: dict[str, dict] = {}
    for k in sorted({c["kind"] for c in used}):
        cs = [c for c in used if c["kind"] == k]
        v = sum(c["volume"] for c in cs)
        per_kind[k] = {"rate": sum(c["volume"] * c["rate"] for c in cs) / v, "boards": len(cs), "volume": v}
    covered = sum(c["volume"] for c in used)
    excluded = {"cells": len(rows) - len(used), "volume": grand - covered, "of": grand}
    if used:
        rate = sum(c["volume"] * c["rate"] for c in used) / covered
        text = (f"Overall agreement {rate:.1%} (weighted by volume, no bound): each day's rate for a board and a group counts by "
                f"that group's pulled volume that day. {excluded['volume']} of {grand} pulled activities are left out (names this "
                f"check does not score, or a day, board and group with no scored answer).")
    else:
        rate, text = None, "Overall agreement: nothing scored yet"
    return {"cells": rows, "per_kind": per_kind, "excluded": excluded, "ticks": tk, "no_name": nn, "split": split,
            "support": sup, "overall": {"rate": rate, "text": text}}


# ------------------------------------------------------------------------------------- the store --
class ActStore:
    """The activity units under ``<verify root>/act``: frozen draws, answers, and where footage comes from."""

    def __init__(self, root: Path, open_video=None):
        self.root = Path(root) / "act"
        self.open_video = open_video or default_open_video

    def nights(self) -> list[str]:
        return sorted((p.name for p in self.root.iterdir() if UNIT_RE.match(p.name) and (p / "frozen.json").exists()),
                      reverse=True) if self.root.exists() else []

    def frozen(self, night: str) -> dict | None:
        """The unit's draw; None when there is none, or when frozen.json cannot be read (the list then says "unreadable")."""
        f = self.root / night / "frozen.json" if UNIT_RE.match(night) else None
        try:
            data = json.loads(f.read_text(encoding="utf-8")) if f is not None and f.exists() else None
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and isinstance(data.get("items"), list) else None

    def marks(self, night: str) -> dict:
        f = self.root / night / "act_marks.json"
        if f.exists():
            m = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(m, dict):
                answers = {str(k): t for k, v in dict(m.get("answers") or {}).items() if (t := ticks(v)) is not None}
                lists = {str(k): v for k, v in dict(m.get("lists") or {}).items() if str(k) in answers and type(v) is int}
                texts = m.get("texts") if isinstance(m.get("texts"), dict) else {}
                texts = {str(k): v for k, v in texts.items()
                         if isinstance(v, str) and v and TEXT_ANSWER in answers.get(str(k), ())}  # only beside its answer
                return {"answers": answers, "lists": lists, "texts": texts, "done": m.get("done") is True,
                        "reviewer": str(m.get("reviewer") or ""), "updated_at": m.get("updated_at")}
        return {"answers": {}, "lists": {}, "texts": {}, "done": False, "reviewer": "", "updated_at": None}

    def second(self, night: str, frozen: dict, strict: bool = False) -> dict:
        """The unit's second-look marks (``act_second.json``): per clip of the unit, for each word the model read there
        (``read_words``), one of ``SECOND_MARKS``; and/or a note per clip. Anything else saved there reads as nothing (so
        does a mark saved while a clip took one mark for the record's name, before 2026-12-31). A file that cannot be read
        shows as no marks, so that the pages still open; ``strict`` (a save) raises ValueError instead, so that such a file
        is never written over."""
        out = {"marks": {}, "notes": {}, "reviewer": "", "updated_at": None}
        f = self.root / night / SECOND_FILE
        try:
            m = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            if not isinstance(m, dict):
                raise ValueError("not an object")
        except (OSError, ValueError):
            if strict:
                raise ValueError("the saved second-look marks cannot be read: nothing is written over them") from None
            return out
        words = {str(it["i"]): [w for w, _ in read_words(it)] for it in frozen["items"]}
        marks = m.get("marks") if isinstance(m.get("marks"), dict) else {}
        notes = m.get("notes") if isinstance(m.get("notes"), dict) else {}
        for k, v in marks.items():
            if str(k) in words and isinstance(v, dict):
                kept = {w: v[w] for w in words[str(k)] if isinstance(v.get(w), str) and v[w] in _SECOND}
                if kept:
                    out["marks"][str(k)] = kept
        out["notes"] = {str(k): v for k, v in notes.items() if str(k) in words and isinstance(v, str) and v}
        out["reviewer"], out["updated_at"] = str(m.get("reviewer") or ""), m.get("updated_at")
        return out

    def save_second(self, night: str, frozen: dict, body) -> dict:
        """One clip's second-look marks, as the page sends them: ``i``, ``answer`` (the clip's whole set, one
        ``word:mark`` for each word judged: the word one the model read in this clip, the mark one of ``SECOND_MARKS``, at
        most one mark a word; an empty list for no mark) and, when the note changed, ``text`` (empty clears it; without the
        key the saved note stays). Refused (``NotDone``) until the unit is marked done: before that what the model read
        must not be seen. Writes ``act_second.json`` and a line in ``act_second.log`` only: never the blind answers."""
        at = int(time.time())
        with _ACT_LOCK:
            if not self.marks(night)["done"]:
                raise NotDone()
            if not isinstance(body, dict):
                raise ValueError("the mark must be an object")
            i, a = body.get("i"), body.get("answer")
            if type(i) is not int or not 0 <= i < len(frozen["items"]):
                raise ValueError(f"bad clip number {i!r}")
            words = [w for w, _ in read_words(frozen["items"][i])]
            pairs = [k.rsplit(":", 1) for k in a if isinstance(k, str)] if isinstance(a, list) else None
            if pairs is None or len(pairs) != len(a) or any(len(x) != 2 or x[0] not in words or x[1] not in _SECOND for x in pairs) \
                    or len({x[0] for x in pairs}) != len(pairs):
                raise ValueError(f"bad mark {a!r}: for each word read in this clip one of 对, 不对, 看不清, or none")
            note = _text(body["text"]) if "text" in body else None
            sec, k = self.second(night, frozen, strict=True), str(i)
            old = {"marks": sec["marks"].get(k), "note": sec["notes"].get(k)}
            new = dict(pairs)
            if new:
                sec["marks"][k] = {w: new[w] for w in words if w in new}
            else:
                sec["marks"].pop(k, None)
            if note:
                sec["notes"][k] = note
            elif note is not None:
                sec["notes"].pop(k, None)
            sec["reviewer"] = str(body.get("reviewer") or "")[:40] or sec["reviewer"]
            sec["updated_at"] = at
            _atomic_json(self.root / night / SECOND_FILE, sec)
            with (self.root / night / SECOND_LOG).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"at": at, "i": i, "marks": sec["marks"].get(k), "note": sec["notes"].get(k),
                                     "replaced": old, "reviewer": sec["reviewer"]}, ensure_ascii=False) + "\n")
        return sec

    def check(self, night: str, frozen: dict, strict: bool = False) -> dict:
        """The unit's check-page marks (``act_check.json``), per clip of the unit: ``marks`` (for each word the model read
        there, one of ``SECOND_MARKS``), ``adds`` (activities the reviewer added, of ``ADD_ANSWERS``), ``box`` (of
        ``BOX_ANSWERS``), ``prox`` (which of the clip's 距离 readings were marked wrong: their numbers, ``prox_readings``)
        and ``notes``. Anything else saved there reads as nothing. A file that cannot be read shows as no marks, so that
        the pages still open; ``strict`` (a save) raises ValueError instead, so that such a file is never written over."""
        out = {"marks": {}, "adds": {}, "box": {}, "prox": {}, "notes": {}, "reviewer": "", "updated_at": None}
        f = self.root / night / CHECK_FILE
        try:
            m = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            if not isinstance(m, dict):
                raise ValueError("not an object")
        except (OSError, ValueError):
            if strict:
                raise ValueError("the saved check marks cannot be read: nothing is written over them") from None
            return out
        got = {name: m.get(name) if isinstance(m.get(name), dict) else {} for name in ("marks", "adds", "box", "prox", "notes")}
        for it in frozen["items"]:
            k = str(it["i"])
            v = got["marks"].get(k)
            kept = {w: v[w] for w, _ in read_words(it) if isinstance(v.get(w), str) and v[w] in _SECOND} if isinstance(v, dict) else {}
            if kept:
                out["marks"][k] = kept
            for name, known in (("adds", ADD_ANSWERS), ("box", BOX_ANSWERS),
                                ("prox", [r[0] for r in prox_readings(it) if r[3] is not None])):
                v = got[name].get(k)
                kept = [x for x in known if any(type(y) is type(x) and y == x for y in v)] if isinstance(v, list) else []
                if kept:
                    out[name][k] = kept
            if isinstance(got["notes"].get(k), str) and got["notes"][k]:
                out["notes"][k] = got["notes"][k]
        out["reviewer"], out["updated_at"] = str(m.get("reviewer") or ""), m.get("updated_at")
        return out

    def save_check(self, night: str, frozen: dict, body) -> dict:
        """One clip's check-page answer, as the page sends it: ``i``, ``answer`` (the clip's whole set of tokens,
        ``check_tokens``: at most one mark a word; an empty list for nothing) and, when the note changed, ``text`` (empty
        clears it; without the key the saved note stays); and/or ``done: true``, which closes the unit like a blind one
        (``act_marks.json``). Refused for a unit that was answered blind (the two ways of checking never mix) and for a
        unit that is done. Writes ``act_check.json`` and a line in ``act_check.log``."""
        if not isinstance(body, dict):
            raise ValueError("the answer must be an object")
        has_answer = "i" in body or "answer" in body
        done = body.get("done") is True
        if not has_answer and not done:
            raise ValueError("nothing to save")
        at = int(time.time())
        with _ACT_LOCK:
            m = self.marks(night)
            if m["answers"]:
                raise ValueError("this unit was answered blind: it is not checked on this page")
            if has_answer:
                if m["done"]:
                    raise ValueError("this unit is done: its answers can no longer be changed")
                i, a = body.get("i"), body.get("answer")
                if type(i) is not int or not 0 <= i < len(frozen["items"]):
                    raise ValueError(f"bad clip number {i!r}")
                known = check_tokens(frozen["items"][i])
                if not isinstance(a, list) or any(not isinstance(x, str) or x not in known for x in a) or len(set(a)) != len(a) \
                        or len({known[x][1] for x in a if known[x][0] == "marks"}) != sum(known[x][0] == "marks" for x in a):
                    raise ValueError(f"bad answer {a!r}: for each word read in this clip one of 对, 不对, 看不清, or none; "
                                     f"added activities, the box answers and 距离 readings of this clip, each once")
                note = _text(body["text"]) if "text" in body else None
                ck, k = self.check(night, frozen, strict=True), str(i)
                old = {name: ck[name].get(k) for name in ("marks", "adds", "box", "prox")} | {"note": ck["notes"].get(k)}
                new = {"marks": {}, "adds": [], "box": [], "prox": []}
                for x in known:             # in the tokens' own order, whatever order the page sent
                    if x in a and known[x][0] == "marks":
                        new["marks"][known[x][1]] = known[x][2]
                    elif x in a:
                        new[known[x][0]].append(known[x][1])
                for name, v in new.items():
                    if v:
                        ck[name][k] = v
                    else:
                        ck[name].pop(k, None)
                if note:
                    ck["notes"][k] = note
                elif note is not None:
                    ck["notes"].pop(k, None)
                ck["reviewer"] = str(body.get("reviewer") or "")[:40] or ck["reviewer"]
                ck["updated_at"] = at
                _atomic_json(self.root / night / CHECK_FILE, ck)
                with (self.root / night / CHECK_LOG).open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"at": at, "i": i, **{name: ck[name].get(k) for name in new}, "note": ck["notes"].get(k),
                                         "replaced": old, "reviewer": ck["reviewer"]}, ensure_ascii=False) + "\n")
        if done:
            self.save(night, frozen, {"done": True, "reviewer": body.get("reviewer")})
        return self.check(night, frozen)

    def first_answer_at(self, night: str):
        """When the unit's first answer (or its done mark) was saved, from ``act_marks.log`` and ``act_check.log``; None
        when nobody has answered. A unit with answers whose log cannot be read counts as answered from the start (0)."""
        unit = self.root / night
        firsts = []
        for log, data in ((unit / "act_marks.log", unit / "act_marks.json"), (unit / CHECK_LOG, unit / CHECK_FILE)):
            if not log.exists():
                if data.exists():
                    return 0
                continue
            first = None
            try:
                for line in log.read_text(encoding="utf-8").splitlines():
                    try:
                        o = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(o, dict) and _num(o.get("at")):
                        first = o["at"] if first is None else min(first, o["at"])
            except OSError:
                return 0
            if first is None:
                return 0
            firsts.append(first)
        return min(firsts) if firsts else None

    def mark_opened(self, night: str) -> None:
        """Note when the unit's page is first served (once; a later visit changes nothing)."""
        f = self.root / night / OPENED_FILE
        if not UNIT_RE.match(night) or f.exists():
            return
        try:
            fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except OSError:   # another request wrote it first, or the folder cannot be written
            return
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"at": int(time.time())}, fh)

    def opened_at(self, night: str):
        """When the unit's page was first served; None when never; 0 when the note cannot be read (taken as long ago)."""
        f = self.root / night / OPENED_FILE
        if not f.exists():
            return None
        try:
            at = json.loads(f.read_text(encoding="utf-8")).get("at")
        except (OSError, ValueError, AttributeError):
            return 0
        return at if _num(at) else 0

    def blue(self, night: str) -> dict | None:
        """The unit's blue boxes (``follow.json``): ``{item: {part: entries}}`` when the page shows them, that is when they
        were written before the unit's page was first opened and before its first answer, so no reviewer sees boxes appear
        halfway through a unit. None otherwise, or when there is no readable file."""
        if not UNIT_RE.match(night):
            return None
        f = self.root / night / FOLLOW_FILE
        try:
            data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        except (OSError, ValueError):
            return None
        if not (isinstance(data, dict) and data.get("format") == FOLLOW_FORMAT and isinstance(data.get("items"), dict)
                and _num(data.get("written_at"))):
            return None
        for first in (self.opened_at(night), self.first_answer_at(night)):
            if first is not None and not data["written_at"] < first:
                return None
        return data["items"]

    def save(self, night: str, frozen: dict, body) -> dict:
        """One clip's answer (``i``, ``answer``: the whole set ticked for it, as ``ticks`` reads it, an empty list unticking
        the last and leaving the clip unanswered; and ``list``, the page's ``ANSWER_LIST``: an answer from a page with
        another list is refused, since that page's buttons are not today's; and, when the words of 其它 changed, ``text``:
        kept only while 其它 is ticked for the clip, an empty one clears it, and without the key the saved words stay)
        and/or ``done: true``. A later set for the same clip replaces the earlier one in ``act_marks.json``;
        ``act_marks.log`` keeps every one, with the set it replaced. Once the unit is done it takes no more answers: the
        results show what the system said, so an answer after them would no longer be blind."""
        if not isinstance(body, dict):
            raise ValueError("the answer must be an object")
        has_answer = "i" in body or "answer" in body
        done = body.get("done") is True
        if not has_answer and not done:
            raise ValueError("nothing to save")
        i = body.get("i")
        if has_answer:
            if type(i) is not int or not 0 <= i < len(frozen["items"]):
                raise ValueError(f"bad clip number {i!r}")
            if body.get("list") != ANSWER_LIST:
                raise ValueError("this page shows an older list of answers: reload it, then answer this clip again")
            new = [] if body.get("answer") == [] else ticks(body.get("answer"))
            if new is None:
                raise ValueError(f"bad answer {body.get('answer')!r}: known answers, each once; 看不清 and the box answer "
                                 f"stand alone")
            text = _text(body["text"]) if "text" in body else None
        reviewer = str(body.get("reviewer") or "")[:40]
        at = int(time.time())
        with _ACT_LOCK:
            m = self.marks(night)
            if has_answer and m["done"]:
                raise ValueError("this unit is done: its answers can no longer be changed")
            if has_answer and (self.root / night / CHECK_FILE).exists():
                raise ValueError("this unit is checked on its own page: reload it")
            lines = []
            if has_answer:
                lines.append({"at": at, "i": i, "answer": new, "replaced": m["answers"].get(str(i)), "list": ANSWER_LIST,
                              "reviewer": reviewer or m["reviewer"]})
                if new:
                    m["answers"][str(i)] = new
                    m["lists"][str(i)] = ANSWER_LIST
                else:
                    m["answers"].pop(str(i), None)
                    m["lists"].pop(str(i), None)
                if TEXT_ANSWER not in new or text == "":
                    m["texts"].pop(str(i), None)
                elif text is not None:
                    m["texts"][str(i)] = text
                if TEXT_ANSWER in new:
                    lines[-1]["text"] = m["texts"].get(str(i))
            if done and not m["done"]:
                m["done"] = True
                lines.append({"at": at, "done": True, "reviewer": reviewer or m["reviewer"]})
            if lines:
                m["reviewer"] = reviewer or m["reviewer"]
                m["updated_at"] = at
                _atomic_json(self.root / night / "act_marks.json", m)
                with (self.root / night / "act_marks.log").open("a", encoding="utf-8") as fh:
                    for line in lines:
                        fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        return m


# ------------------------------------------------------------------------------ the second look --
def blind_state(fz: dict, it: dict, answers: dict) -> str:
    """What the blind pass made of a clip: ``agrees`` or ``differs`` (as ``tally`` scores it), or ``unscored`` (a name the
    check does not score, no answer, 看不清 or the box answer)."""
    exp, said = frozen_group(fz, it), ticks(answers.get(str(it["i"])))
    if exp is None or said is None or said[0] in NOT_SCORED:
        return "unscored"
    return "agrees" if agrees(exp, said) else "differs"


def read_words(it: dict) -> list:
    """The action words the model read for the person during a clip, and how many readings gave each: most often first,
    then by the word. This, and nothing the record made of it, is what the second look puts up for judgement."""
    counts = it["activity"].get("actions") if isinstance(it.get("activity"), dict) else None
    return sorted(((w, n) for w, n in counts.items() if isinstance(w, str) and w and type(n) is int and n > 0),
                  key=lambda x: (-x[1], x[0])) if isinstance(counts, dict) else []


def _second_counts() -> dict:
    return {**{k: 0 for k in _SECOND}, "unmarked": 0}


def second_tally(frozen: dict, second: dict) -> dict:
    """A finished unit's second look: every word the model read in a clip (``read_words``) is one judgement, counted by
    its mark (``SECOND_MARKS``, or ``unmarked``): ``total`` over the unit, ``words`` by the word. ``pairs`` is how many
    there are, ``marked`` how many carry a mark. The reviewer saw the model's words when marking, so none of this is a
    blind score: it is shown beside the blind figures and never enters them. It says how often the model's own word was
    right, whatever name the record made of the readings (owner 2026-12-31: "judge if the model's verdict was right")."""
    saved = second.get("marks") or {}
    total, words, pairs = _second_counts(), {}, 0
    for it in frozen["items"]:
        got = saved.get(str(it["i"]))
        got = got if isinstance(got, dict) else {}
        for w, _ in read_words(it):
            m = got.get(w) if got.get(w) in _SECOND else "unmarked"
            pairs += 1
            total[m] += 1
            words.setdefault(w, _second_counts())[m] += 1
    return {"total": total, "words": words, "pairs": pairs, "marked": pairs - total["unmarked"]}


def pooled_second(tallies: list[dict]) -> dict:
    """Finished units' second looks added up: plain sums."""
    out = {"total": _second_counts(), "words": {}, "pairs": 0, "marked": 0}
    for st in tallies:
        out["pairs"] += st["pairs"]
        out["marked"] += st["marked"]
        for k, n in st["total"].items():
            out["total"][k] += n
        for w, c in st["words"].items():
            row = out["words"].setdefault(w, _second_counts())
            for k, n in c.items():
                row[k] += n
    return out


def second_lines(st: dict, head: str = "Second look, the model's words judged one by one") -> list[str]:
    """The second look in words: how many of the model's words were judged, and how many of those were right. ``head``:
    the check page reports its words the same way under its own heading."""
    if not st["marked"]:
        return [f"{head}: no word marked yet."]
    c = st["total"]
    j = c["right"] + c["wrong"]
    rest = ", ".join(x for x in (f"{c['cant_tell']} 看不清" if c["cant_tell"] else "",
                                 f"{c['unmarked']} not marked" if c["unmarked"] else "") if x)
    return [f"{head} (not a blind score): {st['marked']} of {st['pairs']} words marked.",
            (f"The model's word was right in {c['right']} of {j} judged" if j else "No word judged right or wrong")
            + (f"; {rest}" if rest else "") + "."]


def second_reply(sec: dict) -> dict:
    """The second-look marks as the page reads them, in the shape of the blind answers: per clip its set of
    ``word:mark``, and the notes."""
    return {"answers": {k: [f"{w}:{m}" for w, m in v.items()] for k, v in sec["marks"].items()},
            "texts": dict(sec["notes"]), "reviewer": sec["reviewer"]}


# ------------------------------------------------------------------------------ the check page --
def is_check(mk: dict) -> bool:
    """Whether a unit is checked on the check page: every unit but those that hold blind answers (those keep their blind
    page, their blind results and their second look)."""
    return not mk.get("answers")


def prox_readings(it: dict) -> list[tuple]:
    """``(n, part, video_t, level)`` for a clip's 距离 readings as the draw froze them (``_prox``), in the footage's order;
    ``n`` counts them from 0 and is how a flagged reading is saved. A reading without a level keeps its number and can be
    neither shown nor flagged. [] for a clip drawn before the readings were kept."""
    out = []
    for j, p in enumerate(it.get("parts") or []):
        for e in (p.get("prox") if isinstance(p, dict) and isinstance(p.get("prox"), list) else []):
            if isinstance(e, list) and len(e) == 2 and _num(e[0]) and (e[1] is None or (type(e[1]) is int and e[1] in PROX_LEVELS)):
                out.append((len(out), j, e[0], e[1]))
    return out


def check_tokens(it: dict) -> dict:
    """Every token a clip's check answer may hold, in the order they are kept, and what each means: ``word:mark`` ->
    ``("marks", word, mark)``; ``+answer`` -> ``("adds", answer)``; ``!answer`` -> ``("box", answer)``; ``~n`` ->
    ``("prox", n)``, for the 距离 readings that carry a level."""
    out = {f"{w}:{k}": ("marks", w, k) for w, _ in read_words(it) for k in _SECOND}
    out.update({ADD + k: ("adds", k) for k in ADD_ANSWERS})
    out.update({BOX + k: ("box", k) for k in BOX_ANSWERS})
    out.update({f"{PROX}{r[0]}": ("prox", r[0]) for r in prox_readings(it) if r[3] is not None})
    return out


def check_reply(ck: dict) -> dict:
    """The check marks as the page reads them, in the shape of the blind answers: per clip its set of tokens, and the
    notes."""
    answers: dict[str, list] = defaultdict(list)
    for k, v in ck["marks"].items():
        answers[k] += [f"{w}:{m}" for w, m in v.items()]
    for name, sign in (("adds", ADD), ("box", BOX), ("prox", PROX)):
        for k, v in ck[name].items():
            answers[k] += [f"{sign}{x}" for x in v]
    return {"answers": dict(answers), "texts": dict(ck["notes"]), "reviewer": ck["reviewer"]}


def check_tally(frozen: dict, ck: dict) -> dict:
    """A unit checked on the check page, in counts. ``words``: the model's words judged one by one (``second_tally``).
    ``adds``: on how many ``clips`` of ``of`` the reviewer added an activity the model did not say, and how often each.
    ``box``: on how many clips each box answer was ticked. ``prox``: how many 距离 readings the unit's clips carry
    (``readings``, on ``clips`` clips) and how many were marked ``wrong``; a reading nobody flagged counts as not wrong,
    so this is a count of flags, not a judged share. The reviewer saw the model's words: none of this is a blind score."""
    adds = {"clips": 0, "of": len(frozen["items"]), "counts": {k: 0 for k in ADD_ANSWERS}}
    box = {k: 0 for k in BOX_ANSWERS}
    prox = {"readings": 0, "wrong": 0, "clips": 0}
    for it in frozen["items"]:
        k = str(it["i"])
        got = ck["adds"].get(k) or []
        adds["clips"] += bool(got)
        for a in got:
            adds["counts"][a] += 1
        for a in ck["box"].get(k) or []:
            box[a] += 1
        ids = [r[0] for r in prox_readings(it) if r[3] is not None]
        prox["readings"] += len(ids)
        prox["clips"] += bool(ids)
        prox["wrong"] += sum(1 for x in ck["prox"].get(k) or [] if x in ids)
    return {"words": second_tally(frozen, ck), "adds": adds, "box": box, "prox": prox}


def pooled_check(tallies: list[dict]) -> dict:
    """Units checked on the check page added up: plain sums."""
    out = {"words": pooled_second([t["words"] for t in tallies]), "adds": {"clips": 0, "of": 0, "counts": {k: 0 for k in ADD_ANSWERS}},
           "box": {k: 0 for k in BOX_ANSWERS}, "prox": {"readings": 0, "wrong": 0, "clips": 0}}
    for t in tallies:
        for k in ("clips", "of"):
            out["adds"][k] += t["adds"][k]
        for k, v in t["adds"]["counts"].items():
            out["adds"]["counts"][k] += v
        for k, v in t["box"].items():
            out["box"][k] += v
        for k, v in t["prox"].items():
            out["prox"][k] += v
    return out


def check_lines(ct: dict) -> list[str]:
    """The check page's result in words: the model's words, what the reviewer added, 距离, and the box."""
    labels = dict(KIND_OPTIONS)
    added = " · ".join(f"{labels[k]} {v}" for k, v in ct["adds"]["counts"].items() if v)
    p = ct["prox"]
    return second_lines(ct["words"], "Check page, the model's words judged one by one") + [
        f"The reviewer added an activity the model did not say on {ct['adds']['clips']} of {ct['adds']['of']} clips"
        + (f": {added}." if added else "."),
        (f"距离 (how close the model read the person to the baby): marked wrong in {p['wrong']} of {p['readings']} readings, "
         f"on the {p['clips']} clips that kept them. A reading nobody marked counts as not wrong.") if p["readings"]
        else "距离: no clip kept the model's closeness readings.",
        "About the box: " + " · ".join(f"{labels[k].split('（')[0]} {v}" for k, v in ct["box"].items()) + " (clips)."]


# ---------------------------------------------------------------------------------- the pages --
def _blue_entries(blue, i, j) -> list:
    """Clip i, part j's blue entries: ``[t]`` (a moment fed, nothing drawn) or ``[t, x1, y1, x2, y2]``; anything else is
    left out."""
    rows = blue.get(str(i)) if isinstance(blue, dict) else None
    rows = rows.get(str(j)) if isinstance(rows, dict) else None
    return [e for e in rows if isinstance(e, list) and len(e) in (1, 5) and all(_num(x) for x in e)] \
        if isinstance(rows, list) else []


def has_blue(blue) -> bool:
    """Whether any blue box at all would be drawn from these entries (a file whose boxes were all refused draws none)."""
    return isinstance(blue, dict) and any(len(e) == 5 for i, parts in blue.items() if isinstance(parts, dict)
                                          for j in parts for e in _blue_entries(blue, i, j))


def page_data(night: str, fz: dict, done: bool = False, blue: dict | None = None) -> dict:
    """What the reviewer's browser receives: for each clip its parts (a clip over a recording's end goes on in the next one), each
    with its address on this server, start and end, red boxes, blue entries (``ActStore.blue``) and frame size; and the choices.
    Never a link to the picture site, the system's name for the activity, the person, the actions, whether the clip was cut, or
    the expected answer. A finished unit's page also gets ``links``: where to go on (its results, its second look)."""
    items = [{"i": it["i"], "parts": [
        {"video": f"/act/{night}/video/{it['i']}/{j}", "clip_from": p["clip_from"], "clip_to": p["clip_to"], "boxes": p["boxes"],
         "blue": _blue_entries(blue, it["i"], j), "frame_w": p.get("frame_w"), "frame_h": p.get("frame_h"),
         "no_box": bool(p.get("no_box"))}
        for j, p in enumerate(it["parts"])]} for it in fz["items"]]
    has_blue = any(len(e) == 5 for it in items for p in it["parts"] for e in p["blue"])
    return {"night": night, "day": fz["day"], "n": len(items), "done": bool(done), "has_blue": has_blue,
            "options": options_data(), "single": list(NOT_SCORED), "list": ANSWER_LIST,
            "text": {"answer": TEXT_ANSWER, "label": dict(KIND_OPTIONS)[TEXT_ANSWER], "hint": "其它：这个人在做什么？（可不填）"},
            "items": items} | ({"links": [["results", f"/act/{night}/results"], ["second look", f"/act/{night}/second"]]}
                               if done else {})


def _word(w) -> str:
    """One of the system's words as the second look shows it: its gloss, and the word itself."""
    return f"{WORD_LABELS[w]}（{w}）" if w in WORD_LABELS else str(w)


_SECOND_INTRO = ("Second look: this unit is done, so the words the model read for the boxed person during each clip are shown "
                 "(about one reading every 20 seconds). Judge each word: 对 = the person did that at some point in the clip, "
                 "不对 = the person did not, 看不清 = cannot tell. A note is optional. The clips where the blind answer differed "
                 "come first. These marks are saved apart from the blind answers and are not a blind score. Keys: 1 2 3 mark "
                 "the first word, 4 5 6 the second, 7 8 9 the third; ← → move, space replays.")
_SECOND_HEAD = "模型读到这个人在（约每 20 秒读一次）："
_SECOND_NONE = "这段没有存下模型读到的动作，没有可判断的。"


def second_data(night: str, fz: dict, mk: dict, blue: dict | None = None) -> dict:
    """What the browser receives for a finished unit's second look: ``page_data`` (the same footage route and boxes, still
    no link to the picture site and nothing about who the person is) and, for each clip, the words the model read there
    (``read_words``) as rows to judge: each word with the three marks, one mark a word (``options``: ``word:mark``, the
    mark's label, its key, its row; ``rows``: the words as shown). Nothing the record made of the readings is put up: the
    name of the stay ("nearby", or the hands-on name) is the record's, and asked about beside the model's words it read as
    a second, contradicting verdict (owner 2026-12-31: "What do I really need to judge?! your question or what the model
    said?!"). The blind answer is shown for reference. The clips where the blind answer differed come first, then those
    the blind pass did not score, then the agreeing ones. Served only once the unit is done (``handle_get``): the caller
    checks."""
    d = page_data(night, fz, False, blue)
    answers, texts, labels = mk.get("answers") or {}, mk.get("texts") or {}, dict(KIND_OPTIONS)
    info, rank = {}, {}
    for it in fz["items"]:
        i = it["i"]
        rank[i] = ("differs", "unscored", "agrees").index(blind_state(fz, it, answers))
        seen = read_words(it)
        said = ticks(answers.get(str(i)))
        if said is None:
            blind = "盲评时没有作答"
        else:
            blind = "盲评时选的：" + " + ".join(
                labels[k] + (f"：{texts[str(i)]}" if k == TEXT_ANSWER and texts.get(str(i)) else "") for k in said)
        info[i] = {"head": _SECOND_HEAD if seen else _SECOND_NONE, "lines": [blind],
                   "rows": [f"{_word(w)} · 读到 {n} 次" for w, n in seen],
                   "options": [[f"{w}:{k}", label, str(r * 3 + j + 1) if r < 3 else "", r]
                               for r, (w, _) in enumerate(seen) for j, (k, label) in enumerate(SECOND_MARKS)]}
    d["items"] = [it | {"second": info[it["i"]]} for it in sorted(d["items"], key=lambda x: (rank[x["i"]], x["i"]))]
    d["options"] = []
    d["single"] = []
    d["text"] = {"answer": None, "label": "", "hint": "备注（可不填）"}
    d["second"] = {"title": " · second look", "intro": _SECOND_INTRO}
    return d


_CHECK_INTRO = ("Watch the clip: a red box is drawn around one person. ① shows the words the model read for THAT person "
                "during the clip (about one reading every 20 seconds): mark each 对 (the person did that at some point in "
                "the clip), 不对 or 看不清. ② Tick anything the person did that the model did not say; a note is optional. "
                "距离 on the box, where a clip kept it, is how close the model read the person to the baby at that moment "
                "(1 碰着 · 2 伸手可及 · 3 几步 · 4 远 · 5 看不见): click 错 on the box, or press X, when it is wrong. If the "
                "box is empty, loses the person or jumps to someone else, tick the box answer at the bottom. Keys: 1 2 3 "
                "mark the first word, 4 5 6 the second, 7 8 9 the third; the letter in front of an answer ticks it; "
                "← → move, space replays.")
_CHECK_HEAD = "① " + _SECOND_HEAD
_CHECK_NONE = "① " + _SECOND_NONE
_CHECK_ADDS = "② 模型没说到、但这个人做了的（可多选，可不选）"
_CHECK_BOX = "框有问题："


def check_data(night: str, fz: dict, done: bool = False, blue: dict | None = None) -> dict:
    """What the browser receives for a unit checked on the check page: ``page_data`` (the same footage route and boxes,
    still no link to the picture site, nothing about who the person is, and not the name the record made of the stay)
    and, for each clip, the words the model read there as rows to judge (as in ``second_data``); for each part where the
    draw kept them, the 距离 readings (``prox``: ``[video_t, level, n]``, a later part opening with the reading still in
    force); per clip the numbers of the readings that can be flagged (``prox``); and, for the page, the activities the
    reviewer may add, the box answers and the texts of 距离 (``check``). The clips come in their own order."""
    d = page_data(night, fz, done, blue)
    labels = dict(KIND_OPTIONS)
    for it, out in zip(fz["items"], d["items"]):
        seen = read_words(it)
        out["second"] = {"head": _CHECK_HEAD if seen else _CHECK_NONE, "lines": [],
                         "rows": [f"{_word(w)} · 读到 {n} 次" for w, n in seen],
                         "options": [[f"{w}:{k}", label, str(r * 3 + j + 1) if r < 3 else "", r]
                                     for r, (w, _) in enumerate(seen) for j, (k, label) in enumerate(SECOND_MARKS)]}
        readings, last = prox_readings(it), None
        out["prox"] = [r[0] for r in readings if r[3] is not None]
        for j, part in enumerate(out["parts"]):
            mine = [[t, level, m] for m, pj, t, level in readings if pj == j]
            if last is not None and not (mine and mine[0][0] <= part["clip_from"]):
                mine.insert(0, [part["clip_from"], last[1], last[2]])   # the reading still in force when this part opens
            part["prox"] = mine
            last = mine[-1] if mine else last
    d["options"], d["single"] = [], []
    d["text"] = {"answer": None, "label": labels[TEXT_ANSWER], "ask": ADD + TEXT_ANSWER,
                 "hint": "备注（可不填；选了「其它」请写这个人在做什么）"}
    d["second"] = {"title": "", "intro": _CHECK_INTRO}
    d["check"] = {"adds_head": _CHECK_ADDS, "adds": [[ADD + k, labels[k], ADD_KEYS[k]] for k in ADD_ANSWERS],
                  "box_head": _CHECK_BOX, "box": [[BOX + k, labels[k], BOX_KEYS[k]] for k in BOX_ANSWERS],
                  "prox": {"key": PROX_KEY, "label": "距离:", "wrong": "错"}}
    if done:
        d["links"] = [["results", f"/act/{night}/results"]]
    return d


def _pct(x) -> str:
    return "" if x is None else f"{x:.1%}"


def _pct_down(x) -> str:
    """A bound, shown rounded DOWN to 0.1 %: a lower bound must never read higher than it is."""
    return "" if x is None else f"{math.floor(x * 1000) / 10:.1f}%"


def coverage_row(fz: dict) -> dict:
    """What became of the board's activities that day: pulled, with a recording at their start, without, cut short (the
    activity itself outlasted its recordings), drawn clips with no box at all, drawn, and by which rule the board was drawn
    (complete footage, uploads stopped, or the day a week old)."""
    c = fz.get("counts") or {}
    return {"pulled": c.get("pulled", 0), "with_video": c.get("candidates", 0), "no_video": c.get("no_video", 0),
            "truncated": c.get("truncated", 0), "no_box": c.get("no_box", 0), "drawn": c.get("drawn", len(fz.get("items") or [])),
            "drawn_by": c.get("drawn_by", "")}


_COVERAGE_HEAD = "<th>pulled</th><th>with video</th><th>no video</th><th>truncated</th><th>no box</th><th>drawn</th><th>drawn by</th>"


def _coverage_cells(fz: dict) -> str:
    return "".join(f"<td>{html.escape(str(v))}</td>" for v in coverage_row(fz).values())


_UNIT_NOTE = ("A group is the answers a name agrees with (bathing and supporting in the water are one group; feeding and "
              "burping are two, and mealtime, the system's name for the two joined before they were apart, agrees with "
              "喂奶 and 拍嗝 both), or the names this check does not score. The draw takes up to 3 clips of each group while "
              "there is room (with many groups, not every group gets 3), then fills the rest at random. Within one group of "
              "one board and day the clips drawn are a uniform random subset of the clips that had a recording at their "
              "start, so the 97.5 % lower bound holds for that row only. The overall figure weights groups by volume and has "
              "no bound. \"Can't tell\" and \"the box did not stay on one person\" are not scored.")
_POOL_NOTE = ("No bound is shown here: days differ in volume and in how many clips were drawn, so a pool of days is not one "
              "random subset. Bounds appear only on a unit's own page, per group. Each day's rate counts by that day's pulled "
              "volume of the group; a day, board and group with no scored answer is left out and reported. Figures are pooled "
              "over days.")


def index_html(A: ActStore) -> str:
    e = html.escape
    rows, cover, done_units, seconds, checks = [], [], [], [], []
    for night in A.nights():
        fz, mk = A.frozen(night), A.marks(night)
        if fz is None:  # frozen.json cannot be read: say so, and carry on with the other units
            rows.append(f"<tr><td colspan=7><a href='/act/{e(night)}'>{e(night)}</a>: <b class=bad>unreadable</b> "
                        f"<span class=muted>(frozen.json cannot be read{'; it has answers, so it is not redrawn' if mk['answers'] else ''})</span></td></tr>")
            continue
        n = len(fz["items"])
        answered = len(mk["answers"])
        if is_check(mk):   # checked on the check page: its clips with a mark, and no blind figure
            ck = A.check(night, fz)
            answered = len({k for name in ("marks", "adds", "box", "prox", "notes") for k in ck[name]})
            mk = {**mk, "reviewer": mk["reviewer"] or ck["reviewer"]}   # until it is done the name is with its check marks
        if mk["done"] and is_check(mk):
            checks.append(check_tally(fz, ck))
            state = "done"
            res = f"<a href='/act/{e(night)}/results'>results</a>"
        elif mk["done"]:
            done_units.append((fz, mk))
            seconds.append(second_tally(fz, A.second(night, fz)))
            state = "done"
            res = f"<a href='/act/{e(night)}/results'>results</a> · <a href='/act/{e(night)}/second'>second look</a>"
        else:
            state = f"{answered} of {n} answered" if answered else "not started"
            res = "<span class=muted>shown when done</span>"
        rows.append(f"<tr><td><a href='/act/{e(night)}'>{e(fz['day'])}</a></td><td>{e(str(fz.get('facility_id') or ''))}</td>"
                    f"<td>{e(str(fz.get('did') or ''))}</td><td>{answered} of {n}</td><td>{e(state)}</td><td>{res}</td>"
                    f"<td class=muted>{e(mk['reviewer'])}</td></tr>")
        cover.append(f"<tr><td>{e(fz['day'])}</td><td>{e(str(fz.get('did') or ''))}</td>{_coverage_cells(fz)}</tr>")
    p = pooled(done_units)
    cell_rows = "".join(
        f"<tr><td>{e(c['did'])}</td><td>{e(c['kind'])}</td><td>{c['agree']}</td><td>{c['scored']}</td>"
        f"<td>{_pct(c['rate'])}</td><td>{c['pulled']}</td><td>{c['volume']}</td></tr>"
        for c in p["cells"]) or "<tr><td colspan=7 class=muted>no finished units yet</td></tr>"
    kind_rows = "".join(f"<tr><td>{e(k)}</td><td>{_pct(r['rate'])}</td><td>{r['boards']}</td><td>{r['volume']}</td></tr>"
                        for k, r in p["per_kind"].items()) or "<tr><td colspan=4 class=muted>none</td></tr>"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Activity check</title>{_STYLE}</head>
<body><main><p><a href="/">← nightly name check</a></p><h2>Activity check</h2>
<p class=muted>Each morning, for each board, a random sample of yesterday's activities the cameras saw. Open a unit, watch each
clip, and mark what the model read about the person in the red box. Then press "Mark done": results appear only after that,
and a done unit takes no more answers.</p>
<table><tr><th>day</th><th>facility</th><th>board</th><th>answered</th><th>status</th><th>result</th><th>reviewer</th></tr>{''.join(rows)}</table>
<h3>What became of each board's day</h3>
<table><tr><th>day</th><th>board</th>{_COVERAGE_HEAD}</tr>{''.join(cover)}</table>
<h3>All finished units, by board and answer group (pooled over days)</h3>
<table><tr><th>board</th><th>group</th><th>agree</th><th>scored</th><th>agreeing (weighted by volume, no bound)</th><th>pulled (all days)</th><th>pulled on days with a scored answer (the weight)</th></tr>{cell_rows}</table>
<h3>By group, across boards</h3>
<table><tr><th>group</th><th>agreeing (weighted by volume, no bound)</th><th>boards</th><th>pulled</th></tr>{kind_rows}</table>
<p><b>{'<br>'.join(e(x) for x in support_lines(p['support']))}</b></p>
<p class=muted>{e(support_note(p['support']))}</p>
<p>{e(p['overall']['text'])}</p>
<p>{e(ticks_text(p['ticks']))}</p>
<p>{e(no_name_text(p['no_name']))}</p>
<p>{e(split_text(p['split']))}</p>
{f"<p>{'<br>'.join(e(x) for x in second_lines(pooled_second(seconds)))}</p>" if seconds else ""}
<p class=muted>{e(_POOL_NOTE)}</p>
{f"<h3>Units checked with the model's words in sight</h3><p><b>{'<br>'.join(e(x) for x in check_lines(pooled_check(checks)))}</b></p><p class=muted>{len(checks)} finished units. The figures above this heading are from the units answered blind, and count none of these.</p>" if checks else ""}
</main></body></html>"""


def results_html(night: str, fz: dict, mk: dict, blue_shown: bool = False, sec: dict | None = None) -> str:
    e = html.escape
    t = tally(fz, mk)
    sec = sec or {"marks": {}, "notes": {}}
    texts, marked = mk.get("texts") or {}, dict(SECOND_MARKS)
    body = "".join(f"<tr><td>{e(k)}</td><td>{r['agree']}</td><td>{r['scored']}</td>"
                   f"<td>{_pct(r['agree'] / r['scored'] if r['scored'] else None)}</td><td>{_pct_down(r['lower'])}</td>"
                   f"<td>{r['volume']}</td></tr>" for k, r in t["per_kind"].items()) \
        or "<tr><td colspan=6 class=muted>none</td></tr>"
    said = {it["i"]: ticks(mk["answers"].get(str(it["i"]))) for it in fz["items"]}
    miss = "".join(f"<tr><td>{it['i'] + 1}</td><td>{e(str(it['kind']))}</td><td>{e(' + '.join(said[it['i']]))}</td></tr>"
                   for it in fz["items"]
                   if frozen_group(fz, it) is not None and said[it["i"]] is not None and said[it["i"]][0] not in NOT_SCORED
                   and not agrees(frozen_group(fz, it), said[it["i"]]))
    other = " · ".join(f"{e(k)} {t[k]}" for k in ("not_with_baby", "wrong_person", "cant_tell", "unanswered"))
    wrote = [it for it in fz["items"] if TEXT_ANSWER in (said[it["i"]] or ())]
    wrote_rows = "".join(f"<tr><td>{it['i'] + 1}</td><td>{e(str(it['kind']))}</td><td>{e(texts[str(it['i'])])}</td></tr>"
                         for it in wrote if texts.get(str(it["i"])))
    wrote_html = (f"<h3>其它: what the reviewer wrote</h3><p class=muted>其它 was ticked on {len(wrote)} clips, "
                  f"{sum(1 for it in wrote if texts.get(str(it['i'])))} with a text.</p>"
                  f"<table><tr><th>clip</th><th>system said</th><th>text</th></tr>"
                  f"{wrote_rows or '<tr><td colspan=3 class=muted>none</td></tr>'}</table>") if wrote else ""
    second_rows = "".join(
        f"<tr><td>{it['i'] + 1}</td><td>"
        + e(" · ".join(f"{_word(w)} {marked[m]}" for w, m in (sec["marks"].get(str(it["i"])) or {}).items()))
        + f"</td><td>{e(sec['notes'].get(str(it['i']), ''))}</td></tr>"
        for it in fz["items"] if str(it["i"]) in sec["marks"] or str(it["i"]) in sec["notes"])
    st2 = second_tally(fz, sec)
    word_rows = "".join(
        f"<tr><td>{e(_word(w))}</td><td>{c['right']}</td><td>{c['wrong']}</td><td>{c['cant_tell']}</td><td>{c['unmarked']}</td></tr>"
        for w, c in sorted(st2["words"].items(), key=lambda x: (-sum(x[1].values()), x[0])))
    unscored = ", ".join(f"{e(k)} {n}" for k, n in t["unscored_kinds"].items()) or "none"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Activity check results</title>{_STYLE}</head>
<body><main><p><a href="/act">← all units</a></p><h2>Activity check, {e(fz['day'])}, board {e(str(fz.get('did') or ''))}</h2>
<p><b>{'<br>'.join(e(x) for x in support_lines(t['support']))}</b></p>
<p class=muted>{e(support_note(t['support']))}</p>
<p>{e(t['overall']['text'])}</p>
<p>{e(ticks_text(t['ticks']))}</p>
<p>{e(no_name_text(t['no_name']))}</p>
<p>{e(split_text(t['split']))}</p>
<p>{'<br>'.join(e(x) for x in second_lines(st2))}<br><a href='/act/{e(night)}/second'>Second look →</a></p>
<p class=muted>Blue boxes (SAM 3 following the person where the red box is missing): {'shown on this unit' if blue_shown else 'not shown on this unit'}.</p>
<h3>What became of the day</h3>
<table><tr>{_COVERAGE_HEAD}</tr><tr>{_coverage_cells(fz)}</tr></table>
<h3>By answer group</h3>
<table><tr><th>group</th><th>agree</th><th>scored</th><th>share agreeing</th><th>at least (97.5 %, rounded down)</th><th>pulled that day</th></tr>{body}</table>
<p class=muted>{e(_UNIT_NOTE)}</p>
<p class=muted>Not scored or counted apart: {other} · activity names this check does not score: {e(unscored)}.
"Not with the baby" counts against the system unless an answer matching the system's name was ticked too.</p>
<h3>Where the answer differed</h3>
<table><tr><th>clip</th><th>system said</th><th>reviewer said</th></tr>{miss or '<tr><td colspan=3 class=muted>none</td></tr>'}</table>
{wrote_html}
<h3>Second look: the model's words, judged one by one</h3>
<table><tr><th>word the model read</th><th>对</th><th>不对</th><th>看不清</th><th>not marked</th></tr>{word_rows or '<tr><td colspan=5 class=muted>none</td></tr>'}</table>
<h3>Second look: marks and notes by clip</h3>
<table><tr><th>clip</th><th>marks</th><th>note</th></tr>{second_rows or '<tr><td colspan=3 class=muted>none</td></tr>'}</table>
</main></body></html>"""


def check_results_html(night: str, fz: dict, ck: dict, blue_shown: bool = False) -> str:
    """The results of a unit checked on the check page: the model's words judged one by one, what the reviewer added,
    距离 and the box, then each clip's marks. No blind figure: the reviewer saw the model's words while answering."""
    e = html.escape
    ct = check_tally(fz, ck)
    labels, marked = dict(KIND_OPTIONS), dict(SECOND_MARKS)
    word_rows = "".join(
        f"<tr><td>{e(_word(w))}</td><td>{c['right']}</td><td>{c['wrong']}</td><td>{c['cant_tell']}</td><td>{c['unmarked']}</td></tr>"
        for w, c in sorted(ct["words"]["words"].items(), key=lambda x: (-sum(x[1].values()), x[0])))
    add_rows = "".join(f"<tr><td>{e(labels[k])}</td><td>{v}</td></tr>" for k, v in ct["adds"]["counts"].items() if v)
    clip_rows = []
    for it in fz["items"]:
        k = str(it["i"])
        levels = {r[0]: r[3] for r in prox_readings(it)}
        cells = [" · ".join(f"{_word(w)} {marked[m]}" for w, m in (ck["marks"].get(k) or {}).items()),
                 " · ".join(labels[a] for a in ck["adds"].get(k) or []),
                 " · ".join(f"距离:{levels[x]} 错" for x in ck["prox"].get(k) or [] if levels.get(x) is not None),
                 " · ".join(labels[a].split("（")[0] for a in ck["box"].get(k) or []), ck["notes"].get(k, "")]
        if any(cells):
            clip_rows.append(f"<tr><td>{it['i'] + 1}</td>" + "".join(f"<td>{e(c)}</td>" for c in cells) + "</tr>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Activity check results</title>{_STYLE}</head>
<body><main><p><a href="/act">← all units</a></p><h2>Activity check, {e(fz['day'])}, board {e(str(fz.get('did') or ''))}</h2>
<p><b>{'<br>'.join(e(x) for x in check_lines(ct))}</b></p>
<p class=muted>This unit was checked with the model's words in sight, so it has no blind score and no second look. A word
is right when the person did that at some point in the clip.</p>
<p class=muted>Blue boxes (SAM 3 following the person where the red box is missing): {'shown on this unit' if blue_shown else 'not shown on this unit'}.</p>
<h3>What became of the day</h3>
<table><tr>{_COVERAGE_HEAD}</tr><tr>{_coverage_cells(fz)}</tr></table>
<h3>The model's words, judged one by one</h3>
<table><tr><th>word the model read</th><th>对</th><th>不对</th><th>看不清</th><th>not marked</th></tr>{word_rows or '<tr><td colspan=5 class=muted>none</td></tr>'}</table>
<h3>What the reviewer added: the model did not say it</h3>
<table><tr><th>activity</th><th>clips</th></tr>{add_rows or '<tr><td colspan=2 class=muted>none</td></tr>'}</table>
<h3>Marks and notes by clip</h3>
<table><tr><th>clip</th><th>the model's words</th><th>added</th><th>距离</th><th>box</th><th>note</th></tr>{''.join(clip_rows) or '<tr><td colspan=6 class=muted>none</td></tr>'}</table>
</main></body></html>"""


def night_html(data: dict) -> str:
    return _NIGHT.replace("__DATA__", _js(data))


_NIGHT = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Activity check</title>""" + _STYLE + """
<style>
.stage{position:relative;display:inline-block;max-width:100%;background:#000;border-radius:6px;margin-top:8px}
#v{display:block;max-width:100%;max-height:62vh;background:#000}
#c{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}
.choices{display:grid;grid-template-columns:repeat(auto-fill,minmax(14em,1fr));gap:6px;margin:10px 0}
.choices button{text-align:left;padding:8px 12px;font-size:15px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}
.choices button.on{outline:3px solid var(--accent)}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:8px}
.bar button{padding:5px 12px;font-size:14px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}
.bar button.on{outline:2px solid var(--accent)}
.blue{color:#3b82f6;font-weight:600}.red{color:#ef4444;font-weight:600}
#status.bad{color:var(--bad)}
.time{display:flex;align-items:center;gap:10px;margin-top:8px}
#tnow,#tseen{font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
#track{position:relative;flex:1;height:12px;border-radius:6px;background:var(--line);cursor:pointer;touch-action:none}
#now{position:absolute;top:-4px;left:0;width:4px;height:20px;margin-left:-2px;border-radius:2px;background:var(--accent);pointer-events:none}
#prox{position:absolute;left:8px;top:8px;box-sizing:border-box;height:30px;display:flex;justify-content:space-between;align-items:center;gap:10px;
  padding:0 4px 0 8px;background:rgba(8,10,14,.9);border:3px solid #ef4444;border-radius:7px 7px 0 0;color:#fff;font-size:15px;font-weight:700;white-space:nowrap}
#prox[hidden]{display:none}
#prox button{font-size:14px;font-weight:600;padding:1px 11px;border-radius:5px;border:1.5px solid #fff;background:transparent;color:#fff;cursor:pointer}
#prox.on{background:#ef4444}
#prox.on button{background:#fff;color:#ef4444}
#boxline button{padding:4px 10px;font-size:13.5px}
</style></head><body><main>
<div class="bar"><a href="/act">← all units</a><b id="title"></b><span id="progress"></span>
<label class="muted">Your name <input id="reviewer" maxlength="40" style="width:9em"></label><span id="status" class="muted"></span></div>
<p class="muted" id="howto">Watch the clip: a red box is drawn around one person. What is that person doing?
Tick every answer that fits: more than one when what the person does can be read more than one way. Then move on with
"Next".
If the box stays on one person, answer by what THAT person is doing, even if someone else is doing the care.
If the box is empty, loses the person or jumps to someone else, use the answer about the box ("看不清" and the box answer stand alone). Keys: the key in front of an answer ticks or unticks it,
← → move, space replays.</p>
<p class="muted" id="bluenote" hidden>Where the board lost the person between two <span class="red">red boxes</span>, a
<span class="blue">blue box</span> may carry on: a computer followed the same person there. Read the red and the blue box as one box.</p>
<p class="muted" id="donenote" hidden>This unit is marked done: its answers can no longer be changed.</p>
<div class="stage"><video id="v" muted playsinline preload="auto"></video><canvas id="c"></canvas>
<div id="prox" hidden><span id="proxd"></span><button id="proxx"></button></div></div>
<div class="time"><span id="tnow" class="muted"></span><div id="track"><div id="now"></div></div><span id="tseen" class="muted"></span></div>
<div class="bar"><button id="replay">↻ Replay</button><button id="toggle">Pause</button><span class="muted">Speed</span>
<span id="rates"></span></div>
<p class="bad" id="vnote" hidden></p>
<p class="muted" id="nobox" hidden>No box is available for this clip. If you cannot tell who it is, answer "看不清".</p>
<p id="secondlines" class="muted" hidden style="white-space:pre-line;margin:10px 0 4px"></p>
<p id="secondq" hidden style="font-size:16px;font-weight:600;margin:0"></p>
<div class="choices" id="choices"></div>
<input id="text" maxlength=""" + str(TEXT_MAX) + """ hidden style="width:100%;max-width:44em;padding:6px 8px;font-size:15px">
<div class="bar muted" id="boxline" hidden></div>
<div class="bar"><button id="prev">← Back</button><button id="next">Next →</button><button id="done">Mark done</button></div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const v = $("v"), c = $("c"), ctx = c.getContext("2d");
let cur = 0, part = 0, switching = false, finished = false, answers = {}, texts = {}, draft = {}, loaded = false, rate = 1, drawn = -1;
const FROM_START = "▶ play from the start of the clip";
const MARKS = "/act/" + D.night + (D.check ? "/check/marks" : D.second ? "/second/marks" : "/marks");   // where this page's answers are read and saved
$("title").textContent = "Activity check " + D.day + (D.second ? D.second.title : "");
$("text").placeholder = D.text.hint;
function status(t, bad){ $("status").textContent = t; $("status").className = bad ? "bad" : "muted"; }
function item(){ return D.items[cur]; }
function P(){ return item().parts[part]; }  // a clip over a recording's end goes on in the next one: its parts, in order
D.items.forEach(it => it.parts.forEach(p => { p.boxes.sort((a, b) => a[0] - b[0]); p.blue.sort((a, b) => a[0] - b[0]); }));
if (D.has_blue) $("bluenote").hidden = false;
// The answers on offer: the page's own, or on a page whose clips each bring theirs (D.second) the current clip's: there a
// clip's answers come in rows (one row a word, three marks), and at most one answer of a row is ticked.
// On the check page (D.check) a clip's answers are its rows plus ticks that each stand on their own: an activity the
// reviewer adds ("+"), an answer about the box ("!"), a 距离 reading marked wrong ("~").
const free = x => "+!~".includes(x[0]);
const opts = () => !D.second ? D.options : !D.check ? item().second.options
  : item().second.options.concat(D.check.adds, D.check.box, item().prox.map(m => ["~" + m, "", "", -1]));
const row = x => x.slice(0, x.lastIndexOf(":"));
// a clip still to do: no answer yet; on the check page, a word of the model's without a mark
const todo = it => !D.check ? !(String(it.i) in answers)
  : it.second.rows.some((_, r) => !(answers[String(it.i)] || []).some(x => it.second.options.some(o => o[0] === x && o[3] === r)));
function button(o){ const b = document.createElement("button"); b.textContent = (o[2] ? o[2].toUpperCase() + ". " : "") + o[1]; b.dataset.v = o[0];
  b.onclick = () => { b.blur(); toggle(o[0]); }; return b; }
function choices(){ const ch = $("choices"); ch.replaceChildren();
  if (!D.second) return D.options.forEach(o => ch.appendChild(button(o)));
  item().second.rows.forEach((label, r) => { const line = document.createElement("div"), name = document.createElement("span");
    line.style.cssText = "grid-column:1/-1;display:flex;gap:6px;align-items:center;flex-wrap:wrap"; name.textContent = label;
    name.style.cssText = "min-width:14em;font-size:15px"; line.appendChild(name);
    opts().filter(o => o[3] === r).forEach(o => line.appendChild(button(o))); ch.appendChild(line); });
  if (!D.check) return;
  const head = document.createElement("div"); head.textContent = D.check.adds_head;
  head.style.cssText = "grid-column:1/-1;font-size:16px;font-weight:600;margin-top:10px"; ch.appendChild(head);
  D.check.adds.forEach(o => ch.appendChild(button(o))); }
if (!D.second) choices();
if (D.check) { const bl = $("boxline"), head = document.createElement("span"); head.textContent = D.check.box_head; bl.appendChild(head);
  D.check.box.forEach(o => bl.appendChild(button(o))); bl.hidden = false; $("proxx").textContent = D.check.prox.wrong; }
[1, 2, 4].forEach(r => { const b = document.createElement("button"); b.textContent = r + "×"; b.dataset.r = r;
  b.onclick = () => { rate = r; v.playbackRate = r; marks(); }; $("rates").appendChild(b); });
// The text box goes with one answer (D.text.answer) and shows only while that answer is ticked for the clip; on a page whose
// text goes with no answer (null) it always shows. What is being typed is never overwritten by a save's reply. `texts` is
// what the server holds; `draft` the words typed for a clip that no save has carried through yet: they stay in the box, and
// go with every save of their clip until one succeeds.
const words = k => (k in draft ? draft[k] : texts[k] || "");
function marks(){ const k = String(item().i), set = answers[k] || [], tx = $("text");
  if (D.second && drawn !== cur) { drawn = cur; choices(); }
  document.querySelectorAll("#choices button, #boxline button").forEach(b => b.classList.toggle("on", set.includes(b.dataset.v)));
  document.querySelectorAll("#rates button").forEach(b => b.classList.toggle("on", Number(b.dataset.r) === rate));
  tx.hidden = (!!D.done && !(D.check && words(k))) || !(D.text.answer === null || set.includes(D.text.answer));
  tx.readOnly = !!D.done;
  if (D.done && D.check) document.querySelectorAll("#choices button, #boxline button, #proxx").forEach(b => { b.disabled = true; });
  if (document.activeElement !== tx) tx.value = words(k);
  if (D.second) { $("secondq").textContent = item().second.head; $("secondlines").textContent = item().second.lines.join("\\n"); }
  $("progress").textContent = "Clip " + (item().i + 1) + " of " + D.n + (D.second && !D.check ? " (" + (cur + 1) + " in this order)" : "") +
    " · " + Object.keys(answers).length + " answered"; }
// The time bar: the clip's length over all its parts, where it is, and what has been on screen; a click or a drag moves
// there. ``at``: the clip's time now; ``goTo``: where the part being loaded starts, when the reviewer moved into it.
const spans = () => item().parts.map(p => Math.max(0, p.clip_to - p.clip_from));
const total = () => spans().reduce((a, b) => a + b, 0);
const upTo = k => spans().slice(0, k).reduce((a, b) => a + b, 0);   // the clip's time at which part k opens
const mmss = x => Math.floor(x / 60) + ":" + String(Math.floor(x % 60)).padStart(2, "0");
const seenBy = {};
let at = 0, goTo = null, barKey = "";
function timebar(){ const T = total(), n = Math.max(1, Math.ceil(T)), k = String(item().i), seen = seenBy[k] || (seenBy[k] = new Set());
  const key = k + ":" + Math.floor(at * 10) + ":" + seen.size; if (key === barKey) return; barKey = key;
  $("tnow").textContent = mmss(at) + " / " + mmss(T);
  $("now").style.left = (T ? Math.min(at / T, 1) * 100 : 0) + "%";
  const stops = []; let from = null;
  for (let i = 0; i <= n; i++) { const on = i < n && seen.has(i);
    if (on && from === null) from = i;
    if (!on && from !== null) { const a = from / n * 100 + "%", b = i / n * 100 + "%";
      stops.push("var(--line) " + a, "var(--muted) " + a, "var(--muted) " + b, "var(--line) " + b); from = null; } }
  $("track").style.background = stops.length ? "linear-gradient(to right," + stops.join(",") + ")" : "";
  $("tseen").textContent = "seen " + Math.round(Math.min(seen.size, n) / n * 100) + "%"; }
function seek(f){ if (!item()) return; const T = total(), sp = spans(); if (!T) return;
  let x = Math.min(Math.max(f, 0), 1) * T, k = 0;
  while (k < sp.length - 1 && x >= sp[k]) { x -= sp[k]; k++; }
  const t = item().parts[k].clip_from + Math.min(x, sp[k]);
  at = upTo(k) + Math.min(x, sp[k]); finished = false;
  if (k !== part) { goTo = t; setPart(k); }        // that part's file loads, then the clip goes on from there
  else if (switching) goTo = t;
  else { v.currentTime = t; if (v.paused) $("toggle").textContent = "Play"; }
  timebar(); }
const track = $("track"); let dragging = false;
const frac = ev => { const r = track.getBoundingClientRect(); return r.width ? (ev.clientX - r.left) / r.width : 0; };
track.onpointerdown = ev => { dragging = true; if (track.setPointerCapture) track.setPointerCapture(ev.pointerId); seek(frac(ev)); };
track.onpointermove = ev => { if (dragging) seek(frac(ev)); };
track.onpointerup = track.onpointercancel = () => { dragging = false; };
// 距离 on the box (the check page): what the model read of how close the person was, at this moment of the clip; its
// button, a click on the box and the key mark that reading wrong, or take the mark back.
let boxAt = null;
function reading(){ const e = (P().prox || []).filter(e => e[0] <= v.currentTime).pop(); return e && e[1] !== null ? e : null; }
function proxDraw(rect){ const el = $("prox"), e = D.check && !switching ? reading() : null; boxAt = rect;
  if (!e) { el.hidden = true; return; }
  el.hidden = false; $("proxd").textContent = D.check.prox.label + e[1];
  el.className = (answers[String(item().i)] || []).includes("~" + e[2]) ? "on" : "";
  el.style.left = (rect ? rect[0] : 8) + "px"; el.style.top = (rect ? Math.max(0, rect[1] - 30) : 8) + "px";
  el.style.minWidth = (rect ? Math.max(rect[2], 110) : 110) + "px"; }
function proxToggle(){ const e = D.check && !switching ? reading() : null; if (e) toggle("~" + e[2]); }
$("proxx").onclick = proxToggle;
v.onclick = ev => { const r = boxAt; if (r && ev.offsetX >= r[0] && ev.offsetX <= r[0] + r[2] && ev.offsetY >= r[1] && ev.offsetY <= r[1] + r[3]) proxToggle(); };
function begin(){ switching = false; finished = false; $("vnote").hidden = true; const p = P(); v.currentTime = goTo === null ? p.clip_from : goTo; goTo = null;
  v.playbackRate = rate; v.play().catch(() => {}); $("toggle").textContent = "Pause"; }
function setPart(k){ part = k; switching = true; ctx.clearRect(0, 0, c.width, c.height); $("prox").hidden = true; v.src = P().video; v.muted = true; $("nobox").hidden = !P().no_box; }
function finish(){ finished = true; v.pause(); $("toggle").textContent = FROM_START; }  // the clip is over, though the file may be shorter than its end
function load(){ v.pause(); goTo = null; at = 0; setPart(0); marks(); timebar(); }
function replay(){ finished = false; goTo = null; if (part !== 0) setPart(0); else begin(); }  // the first part again; the speed carries over
v.addEventListener("loadedmetadata", begin);
v.addEventListener("ended", () => { if (!switching && part < item().parts.length - 1) setPart(part + 1); else finish(); });
v.addEventListener("error", () => { switching = false; v.pause(); $("toggle").textContent = "Play"; $("vnote").hidden = false;
  $("vnote").textContent = "这一段录像打不开。看不清的话，请选「看不清」作答。（This part of the footage cannot be played; if you cannot tell, answer 看不清.）"; });
$("replay").onclick = replay;
$("toggle").onclick = () => { if (finished || v.ended) replay();  // an ended clip starts again at the first part's clip start, never at 0:00 of a file
  else if (v.paused) { v.play().catch(() => {}); $("toggle").textContent = "Pause"; }
  else { v.pause(); $("toggle").textContent = "Play"; } };
// the entry nearest t when within `within` seconds of it, else null; a blue entry with no box (a moment fed where nothing is
// kept) is returned too, so that nothing is drawn there rather than a box from a neighbouring moment
function nearest(bs, t, within){ if (!bs.length) return null; let lo = 0, hi = bs.length - 1;
  while (lo < hi) { const m = (lo + hi) >> 1; if (bs[m][0] < t) lo = m + 1; else hi = m; }
  let best = bs[lo]; if (lo > 0 && Math.abs(bs[lo - 1][0] - t) < Math.abs(best[0] - t)) best = bs[lo - 1];
  return Math.abs(best[0] - t) <= within ? best : null; }
// The boxes are drawn where the picture is shown: the video keeps its shape inside its element, so scale from the frame the
// boxes were measured in to the displayed picture, plus the bars on either side.
function draw(it){ const w = v.clientWidth, h = v.clientHeight;
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  ctx.clearRect(0, 0, w, h);
  if (!v.videoWidth) return proxDraw(null);
  const r = nearest(it.boxes, v.currentTime, """ + str(BOX_NEAR_S) + """), b = nearest(it.blue, v.currentTime, """ + str(BLUE_NEAR_S) + """);
  if (!r && !(b && b.length === 5)) return proxDraw(null);
  const fw = it.frame_w || v.videoWidth, fh = it.frame_h || v.videoHeight, ar = v.videoWidth / v.videoHeight;
  let dw = w, dh = w / ar; if (dh > h) { dh = h; dw = h * ar; }
  const ox = (w - dw) / 2, oy = (h - dh) / 2, sx = dw / fw, sy = dh / fh;
  // a dark edge under each box: a blue box on blue clothes, or a red one on red, still shows
  const one = (x, color) => { const X = ox + x[1] * sx, Y = oy + x[2] * sy, bw = (x[3] - x[1]) * sx, bh = (x[4] - x[2]) * sy;
    ctx.strokeStyle = "rgba(0,0,0,0.85)"; ctx.lineWidth = 7; ctx.strokeRect(X, Y, bw, bh);
    ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.strokeRect(X, Y, bw, bh); };
  if (r) one(r, "#ef4444");
  if (b && b.length === 5) one(b, "#3b82f6");
  const x = r || b; proxDraw([ox + x[1] * sx, oy + x[2] * sy, (x[3] - x[1]) * sx, (x[4] - x[2]) * sy]); }
function tick(){ const it = item();
  if (it && !switching && v.readyState > 0) { const p = P();
    if (!v.paused && v.currentTime >= p.clip_to) {
      if (part < it.parts.length - 1) { setPart(part + 1); requestAnimationFrame(tick); return; }  // on into the next recording
      v.currentTime = p.clip_to; finish(); }
    at = upTo(part) + Math.min(Math.max(v.currentTime - p.clip_from, 0), spans()[part]);
    // seen = on screen while playing: a second the bar was only dragged across, or a paused picture, is not seen
    if (!v.paused && !dragging) (seenBy[String(it.i)] || (seenBy[String(it.i)] = new Set())).add(Math.min(Math.floor(at), Math.max(0, Math.ceil(total()) - 1)));
    timebar();
    draw(p); }
  requestAnimationFrame(tick); }
async function post(body){ const r = await fetch(MARKS, {method: "POST",
    headers: {"Content-Type": "application/json", "X-Review": "1"}, body: JSON.stringify(Object.assign({reviewer: $("reviewer").value}, body))});
  if (!r.ok) throw new Error(await r.text()); return r.json(); }
// A clip's answer is the set ticked for it; each change saves the whole set. Saves go one at a time, in order: two quick
// ticks must not reach the server the wrong way round and leave a set the reviewer did not pick. Once the last pending save
// has answered, the page shows what the server holds (after a failure, it asks for it again, and takes the reply only if
// no tick was made meanwhile). A clip whose last save failed stays named in the status line until a save of it succeeds,
// and the unit cannot be marked done before then.
let chain = Promise.resolve(), pending = 0, closing = false;
const unsaved = new Set();
function saveState(err){ if (!unsaved.size) return status("Saved");
  status("Not saved" + (err ? " (" + err + ")" : "") + ": clip " + [...unsaved].sort((a, b) => a - b).map(i => i + 1).join(", ") +
    " shows what was saved before. Check it and answer again." +
    ([...unsaved].some(i => String(i) in draft) ? " The words you typed are kept in the box and go with that clip's next save." : ""), true); }
async function resync(){ try { const r = await fetch(MARKS); const m = await r.json();
    if (pending === 0) { answers = m.answers || {}; texts = m.texts || {}; marks(); } }
  catch (e) { status("Not saved, and the saved answers could not be read: reload the page", true); } }
function save(i, set){ pending++;   // the words travel only while they are owed; without them the saved words stay
  const k = String(i), body = {i: i, answer: set, list: D.list}; if (k in draft) body.text = draft[k];
  chain = chain.then(() => post(body)).then(
    m => { if ("text" in body && draft[k] === body.text) delete draft[k];   // carried through, unless retyped meanwhile
      unsaved.delete(i); saveState(); if (--pending === 0) { answers = m.answers || {}; texts = m.texts || {}; marks(); } },
    async e => { unsaved.add(i); saveState(e.message); if (--pending === 0) await resync(); }); }
function toggle(key){ if (D.done) return; if (!loaded) { status("Still loading saved answers…", true); return; }
  if (closing) { status("Marking this unit done: its answers can no longer be changed", true); return; }
  const k = String(item().i), before = answers[k] || [];
  let set;
  if (before.includes(key)) set = before.filter(x => x !== key);         // untick
  else if (D.second && free(key)) set = before.concat([key]);               // the check page's ticks that stand on their own
  else if (D.second) set = before.filter(x => free(x) || row(x) !== row(key)).concat([key]);   // one mark a word
  else if (D.single.includes(key)) set = [key];                          // can't tell / the box answer: alone
  else set = before.filter(x => !D.single.includes(x)).concat([key]);    // an activity clears them
  set = opts().map(o => o[0]).filter(x => set.includes(x));              // the buttons' order
  if (set.length) answers[k] = set; else delete answers[k];
  if (D.text.answer !== null && !set.includes(D.text.answer)) { delete texts[k]; delete draft[k]; }   // the words go with their answer
  marks(); save(item().i, set); }
$("text").onchange = () => { const tx = $("text"), k = String(item().i), set = answers[k] || [], val = tx.value.trim();
  const refuse = why => { status(why, true); tx.value = words(k); };            // said in sight, and the box shows what holds
  if (D.done) return;
  if (!loaded) return refuse("Still loading saved answers…");
  if (closing) return refuse("Marking this unit done: its answers can no longer be changed");
  if (D.text.answer !== null && !set.includes(D.text.answer)) return;            // never words without their answer
  if (words(k) === val) return;
  draft[k] = val;
  save(item().i, set); };
// Enter leaves the box, which saves the words; Enter that confirms a word in an input method does not
$("text").onkeydown = ev => { if (ev.key === "Enter" && !ev.isComposing) $("text").blur(); };
$("prev").onclick = () => { if (cur > 0) { cur--; load(); } };
$("next").onclick = () => { if (cur < D.n - 1) { cur++; load(); } };
$("done").onclick = async () => { if (closing) return; closing = true;   // no tick from here on: it would arrive after done
  await chain;                                                                 // the ticks before it, saved or failed
  if (unsaved.size) { closing = false; return saveState(); }                  // never closed over a change that did not save
  const left = D.items.filter(todo).length, asks = [], ask = D.text.answer !== null ? D.text.answer : D.text.ask;
  const bare = ask ? Object.keys(answers).filter(k => answers[k].includes(ask) && !words(k)).length : 0;
  if (left) asks.push(left + (D.check ? " clip(s) have a word of the model's without a mark." : " clip(s) have no answer."));
  if (bare) asks.push(bare + " clip(s) ticked " + D.text.label + " have no text.");
  if (asks.length && !confirm(asks.join(" ") + " Mark this unit done anyway? It takes no more answers after that.")) {
    closing = false; return; }
  try { await post({done: true}); location.href = "/act"; } catch (e) { closing = false; status("Not saved: " + e.message, true); } };
$("reviewer").onchange = () => { try { localStorage.setItem("reviewer", $("reviewer").value); } catch (e) {} };
try { $("reviewer").value = localStorage.getItem("reviewer") || ""; } catch (e) {}
document.addEventListener("keydown", ev => { if (ev.target.tagName === "INPUT") return; const k = ev.key;
  if (k === "ArrowLeft") return $("prev").onclick(); if (k === "ArrowRight") return $("next").onclick();
  if (k === " ") { ev.preventDefault(); return replay(); }
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;   // a browser shortcut (Ctrl+W, Cmd+1), not an answer
  if (D.check && k.toLowerCase() === D.check.prox.key) return proxToggle();
  const o = opts().find(o => o[2] && o[2] === k.toLowerCase()); if (o) toggle(o[0]); });
fetch(MARKS).then(r => r.json()).then(m => { answers = m.answers || {}; texts = m.texts || {}; if (!$("reviewer").value) $("reviewer").value = m.reviewer || "";
  loaded = true; const first = D.items.findIndex(todo); cur = first < 0 ? 0 : first; load();
  })
  .catch(() => status("Could not load saved answers; reload the page", true));
if (D.done) { $("choices").hidden = !D.check; $("done").hidden = true; $("donenote").hidden = false; }   // a checked unit still shows its marks
// where a finished unit goes on from here; the words and addresses come with the data, so an open unit's page holds none
(D.links || []).forEach(l => { const a = document.createElement("a"); a.textContent = l[0]; a.href = l[1];
  $("donenote").appendChild(document.createTextNode(" · ")); $("donenote").appendChild(a); });
if (D.second) { $("howto").textContent = D.second.intro; if (!D.check) $("done").hidden = true; $("secondq").hidden = false; $("secondlines").hidden = false; }
if (D.n) { load(); tick(); } else { $("choices").textContent = "Nothing was drawn for this unit."; }
</script></main></body></html>"""


# ------------------------------------------------------------------------------ the footage route --
def serve_video(h, A: ActStore, url) -> None:
    """One drawn clip part's footage streamed from the picture site, with the browser's ``Range`` passed on so it can seek.
    ``url`` is that part's own ``video_url`` from ``frozen.json``; the link check stays as a second guard against a
    hand-edited file."""
    if not video_url_ok(url):
        return h._send(403, b"refused", "text/plain")
    rng = h.headers.get("Range")
    rng = rng.strip() if rng is not None and _RANGE.fullmatch(rng.strip()) else None  # one plain range, else from the start
    try:
        up = A.open_video(url, rng)
        status = getattr(up, "status", 200)
        if status not in (200, 206, 416):
            up.close()
            return h._send(502, b"footage could not be fetched", "text/plain")
    except Exception:
        return h._send(502, b"footage could not be fetched", "text/plain")
    try:
        h.send_response(status)
        h.send_header("Content-Type", "video/mp4")
        h.send_header("Accept-Ranges", "bytes")
        for name in ("Content-Length", "Content-Range"):
            if up.headers.get(name):
                h.send_header(name, up.headers.get(name))
        if not up.headers.get("Content-Length"):
            h.close_connection = True
        h.send_header("Cache-Control", "private, max-age=3600")
        h.send_header("X-Content-Type-Options", "nosniff")
        h.send_header("Referrer-Policy", "no-referrer")
        h.end_headers()
        while True:
            chunk = up.read(1 << 16)  # never the whole file in memory
            if not chunk:
                break
            h.wfile.write(chunk)
    except (BrokenPipeError, ConnectionResetError):  # the browser seeked away
        h.close_connection = True
    finally:
        up.close()


def handle_get(h, A: ActStore, parts: list[str]) -> None:
    if parts == ["act"]:
        return h._send(200, index_html(A).encode(), "text/html; charset=utf-8")
    if parts[0] != "act" or len(parts) not in (2, 3, 4, 5):
        return h._send(404, b"not found", "text/plain")
    fz = A.frozen(parts[1])
    if fz is None:
        return h._send(404, b"no such night", "text/plain")
    if parts[2:] == ["check", "marks"]:  # /act/<unit>/check/marks: the check page's saved marks
        if not is_check(A.marks(parts[1])):
            return h._send(404, b"not found", "text/plain")
        return h._json(200, check_reply(A.check(parts[1], fz)))
    if len(parts) == 4 or parts[2:] == ["second"]:  # /act/<unit>/second and /second/marks: only once the unit is done
        if parts[2:] not in (["second"], ["second", "marks"]):
            return h._send(404, b"not found", "text/plain")
        mk = A.marks(parts[1])
        if is_check(mk):
            return h._send(404, NO_SECOND, "text/plain")
        if not mk["done"]:
            return h._send(403, SECOND_LOCKED, "text/plain")
        if len(parts) == 4:
            return h._json(200, second_reply(A.second(parts[1], fz)))
        return h._send(200, night_html(second_data(parts[1], fz, mk, A.blue(parts[1]))).encode(), "text/html; charset=utf-8")
    if len(parts) == 5:  # /act/<unit>/video/<i>/<j>: that clip's part j footage, nothing else
        if parts[2] != "video" or not _ITEM_NO.fullmatch(parts[3]) or not _ITEM_NO.fullmatch(parts[4]):
            return h._send(404, b"not found", "text/plain")
        i, j = int(parts[3]), int(parts[4])
        items = fz["items"]
        if i >= len(items) or items[i].get("i") != i or j >= len(items[i].get("parts") or []):
            return h._send(404, b"no such clip", "text/plain")
        return serve_video(h, A, items[i]["parts"][j].get("video_url"))
    if len(parts) == 2:
        A.mark_opened(parts[1])   # first: what is served now follows the same rule as every later visit
        mk = A.marks(parts[1])
        data = (check_data if is_check(mk) else page_data)(parts[1], fz, mk["done"], A.blue(parts[1]))
        return h._send(200, night_html(data).encode(), "text/html; charset=utf-8")
    if parts[2] == "marks":
        return h._json(200, A.marks(parts[1]))
    if parts[2] == "results":
        mk = A.marks(parts[1])
        if not mk["done"]:
            return h._send(403, b"results are shown when the night is marked done", "text/plain")
        if is_check(mk):
            return h._send(200, check_results_html(parts[1], fz, A.check(parts[1], fz), has_blue(A.blue(parts[1]))).encode(),
                           "text/html; charset=utf-8")
        return h._send(200, results_html(parts[1], fz, mk, has_blue(A.blue(parts[1])), A.second(parts[1], fz)).encode(),
                       "text/html; charset=utf-8")
    return h._send(404, b"not found", "text/plain")


def handle_post(h, A: ActStore, parts: list[str]) -> None:
    """``POST /act/<night>/marks``: one answer, or ``done``. ``POST /act/<night>/second/marks``: one second-look mark, refused
    until the unit is done. ``POST /act/<night>/check/marks``: one clip's check-page answer, or ``done``. The caller has
    checked the host name and the review header."""
    fz = A.frozen(parts[1])
    if fz is None:
        return h._send(404, b"no such night", "text/plain")
    raw = h.headers.get("Content-Length")
    if raw is None or not re.fullmatch(r"[0-9]{1,9}", raw.strip()):  # a missing, negative or odd length: nothing is read
        return h._json(400, {"error": "a plain Content-Length is required"})
    size = int(raw)
    if size > MAX_POST:
        return h._send(413, b"too large", "text/plain")
    second, check = parts[2:] == ["second", "marks"], parts[2:] == ["check", "marks"]
    if second and is_check(A.marks(parts[1])):
        return h._send(404, NO_SECOND, "text/plain")
    if second and not A.marks(parts[1])["done"]:  # before the body is read: a bad one gets the same answer
        return h._send(403, SECOND_LOCKED, "text/plain")
    try:
        body = json.loads(h.rfile.read(size) or b"{}")
        out = (second_reply(A.save_second(parts[1], fz, body)) if second
               else check_reply(A.save_check(parts[1], fz, body)) if check else A.save(parts[1], fz, body))
    except NotDone:
        return h._send(403, SECOND_LOCKED, "text/plain")
    except (ValueError, json.JSONDecodeError) as e:
        return h._json(400, {"error": str(e)})
    return h._json(200, out)
