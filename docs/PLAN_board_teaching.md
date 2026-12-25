# Plan: the nightly machine teaches the boards, so people can step back (#204)

Status: 2026-12-25. Step 1 is installed (`dcf7565`), first nights 12-26. Step 2 runs. Nothing is sent to a board. Measured on DHW (DHWCR = care room, DHWSW = shower room) and office-linaro. Times are Taiwan.

**Goal (owner, 2026-12-25).** In full production there will be few or sporadic human labels. Today's reviewer is there for training and to set a bar. Once the machine's labels are stable and accurate, they improve the boards' labels and people mostly stay out.

The first draft of this plan advised against machine teaching. It assumed a reviewer who corrects every day, so it answered the wrong question. This version replaces it.

## 1. Recommendation

Build it, in this order:

1. **Make the machine safe around people who are not on the list.** They cause about 8 in 10 of its known wrong names at DHW, and the fix is small (section 4).
2. **Set the bar with the reviewer while they are still here** (section 5).
3. **Teach the boards every night**, first at the office, then in one DHW room, then the other (sections 6 and 8).

People keep two jobs: introduce new staff, and judge a small random sample.

## 2. What happens when people stop

DHW's recorded faces were replayed through a copy of the boards' memory program (ReID 0.23.0), with every human label after 12-01 hidden. Scored on 12-01 to 12-24, on 17,818 pictures whose owner is clear from people's checked pictures of other days. The rest of each 100% is "no name". Every figure is the mean of five versions of the replay.

| After 12-01 | DHWCR right / wrong | DHWSW right / wrong |
|---|---|---|
| Reviewer keeps correcting (their real corrections) | 62.5% / 2.6% | 63.3% / 3.1% |
| Nobody corrects, no machine | 57.0% / 4.0% | 59.7% / 3.2% |
| **Nobody corrects, machine teaches** | **66.4% / 3.3%** | **68.3% / 2.5%** |
| Reviewer and machine together | 69.5% / 2.3% | 70.9% / 2.5% |

- On the pictures people labelled themselves, which are mostly the hard ones, machine teaching raises "right" from 31.0% to 36.6% (DHWCR) and from 34.9% to 39.9% (DHWSW). Wrong names there do not clearly change.
- Cost: DHWSW puts a listed name on more people who are not on the list (27.2% of those pictures instead of 23.8%). DHWCR shows no clear change (26.6% and 26.2%).
- Only taking wrong examples away, without teaching, changes nothing (−0.5 to +0.4 points). It is left out of the build. The machine rows above include it; without it they change by less than half a point.

**New staff are the case that matters most.** Four nurses, treated as if they joined on 12-01 with 14 to 20 checked pictures each (two versions of the replay):

| Right / wrong | 12-01 to 12-07 | 12-08 to 12-15 | 12-16 to 12-24 |
|---|---|---|---|
| Reviewer keeps correcting | 45% / 4.5% | 68% / 2.3% | 68% / 1.2% |
| Nobody corrects, no machine | 40% / 4.9% | 36% / 7.5% | 50% / 4.5% |
| **Nobody corrects, machine teaches** | **48% / 4.3%** | **70% / 2.4%** | **69% / 1.6%** |

Five checked pictures are not enough: in the last period 25% of these nurses' pictures carry somebody else's name, and 17% even with machine teaching (measured without the new check of section 4).

**Corrections do teach the boards.** Between mid-November and mid-December the share of the boards' clear-face names that look wrong fell from 21–37% to about 6–10% (DHWCR) and from 34–44% to 5–8% (DHWSW). The identity software did not change in that time. Other board software did, so this is strong evidence, not proof.

## 3. Does the machine stay accurate without fresh labels?

Yes, for the four weeks that could be tested, if it has enough checked pictures of each person.

- No labels after 12-01: right on 70% of the pictures people also judged at DHWCR (70% with labels) and 57% at DHWSW (56% with labels). No decline from week to week. These are mostly the boards' mistakes, so this is not the machine's overall accuracy, which nobody has measured yet (section 5).
- Office, no labels after 11-25: 301 right, 1 wrong.
- Checked clear faces needed per person (labels hidden from 12-08, average of the two rooms): with 6 it is right 56% of the time, with 15 about 65%, with 30 about 70%, with 50 about 72%. All six listed people now have 47 or more.
- **Fixed in step 1:** the machine forgot checked pictures after 60 days, so two months after the last human label it would have named nobody. How much memory matters, with labels hidden after 12-01 (names people also judged, right / wrong): all pictures kept 217 / 30 at DHWCR and 56 / 13 at DHWSW; only the last 14 days 77 / 21 and 17 / 9.

## 4. First build: use people's "not on the list" answers (#227)

Reviewers have marked thousands of pictures as "not on the list". Until 12-25 the sorter used each answer only to skip that one picture and learned nothing from it.

**New check (built, `DESIGN_nightly_regroup.md` F7):** compare the face with the three nearest checked pictures of the person, and with the three nearest faces people marked "not on the list" on earlier days. If the second group is clearly nearer, the name falls. "Clearly" is set per person, from how that person's own checked pictures score.

| Machine names, 12-08 to 12-24 | DHWCR | DHWSW |
|---|---|---|
| Wrong names on people not on the list | 66 → 19 | 22 → 10 |
| Wrong names on another listed person | 18 → 12 | 4 → 3 |
| Right names | 257 → 254 | 67 → 67 |
| Right corrections of the board | 124 → 122 | 25 → 25 |
| Right share of the names people also judged | 75% → 89% | 70% → 82% |
| All names kept | 96% | 96% |

Measured with the finished code on every recorded night. Over the 28 nights from 11-27 the wrong "not on the list" names fall by 42% and 27%, short of the marks in step 1 (half and a third). The shortfall lies before 12-10: 80 of the 96 wrong face names left there are on two nurses, and those pictures match the same nurse's checked pictures of later weeks as well as that nurse's own pictures do. People gave these faces both answers, so most of them are probably not the machine's mistakes. At the office no name changed.

**New staff are not hurt by it.** Each listed person in turn was known by only their first checked pictures: with 5 pictures 104 of 105 right names stay, with 20 pictures 184 of 187. It protects them less: wrong names fall from 70 to 67 with 5 pictures and from 94 to 60 with 20. That is one more reason to start every newcomer with 20 to 30 pictures.

**The check has to run last.** A first version ran before the names from the body model. Those then grew from 296 to 2,105 at DHWCR, and of the ones people had judged 26 were right and 67 wrong: the body model's bar is set by the other people of the night, and the refused strangers were missing from it.

For teaching the check is set stricter (it would refuse a third of a person's own pictures instead of a tenth). Known mistakes among the pictures to be taught fall from 33 of 1,110 to 5 of 1,009 (labels hidden from 12-08), and from 50 of 1,599 to 16 of 1,413 (hidden from 12-01).

**A few hundred such answers are enough.** On the 15 nights from 12-10, both rooms together, the sorter before 12-25 put 73 wrong names on people not on the list. With every marked face (2,144 to 2,950) the check brings that to 21, with a tenth of them (about 250, spread over the weeks) to about 31, with 3% (about 85) to about 49. Right names do not change. So a new site does not need a reviewer who marks every visitor. The office has only 17 such faces, so little changes there.

## 5. The bar for "accurate and stable"

| | Pass |
|---|---|
| **Accurate** | 100 random pictures per room from what the machine would teach, at most 4 wrong. That means at least 91% right with 95% confidence |
| **Stable** | A second sample at least two weeks later passes too, with every label made since the first hidden from the machine |

- **Why about 90%:** wrong look-alikes were mixed into the teaching on purpose, on top of the machine's own mistakes. At 10% nearly all the gain stays. At 30% the wrong-name share is back to where it is without teaching. At 50% it is worse than no teaching (5.5% against 4.0% at DHWCR, 4.5% against 3.2% at DHWSW).
- **Why a random sample:** about a third of the pictures to be taught got no name from the board, so nobody has ever judged them. Daily corrections can't answer for those.
- "Can't tell" answers are left out and replaced by another draw. Their number is reported.
- The same bar can decide when the machine's names may show in the app at DHW (#224).

## 6. How teaching works

- **What:** only pictures with a clear face, named from the face, that pass the strict check and carry no human label. At most 8 per person, room and night, picked to differ from each other. That is about 33 a night at DHWCR and 26 at DHWSW.
- **How:** the server sends picture ids and a person id, never face data. The board uses the face it stored itself (kept 7 days). Sent after the nightly run, not during the day.
- **Where it is kept:** a separate place in the board's memory, at most 15 per person, oldest out first. It never pushes out an example that came from a person, never becomes permanent and never creates a new person. The earlier limits (5 a night, 10 kept) gave less: 64% / 67% right against 69% / 69%, both without the new check.
- **A human answer always wins**, whichever arrives first.
- **No feedback loop:** the machine learns only from human-checked pictures, never from its own names or the board's (already the rule, decision 49).

## 7. Brakes when nobody is watching

- **A nightly health number per board, no people needed:** the share of the board's clear-face names that the machine disputes. If the 7-day average rises 5 points above its level at hand-over, teaching to that board pauses and a person is asked to look.
- **Undo:** one command removes a night's teaching, or all of it, from a board. Human examples stay.
- **A failed monthly sample** (more than 4 wrong in 100) pauses teaching.

| People's work at DHW | Now | After |
|---|---|---|
| Names given | 81 to 365 per working day | 20 to 30 clear pictures per new person, over several days |
| Marked "not on the list" or name taken off | 140 to 566 pictures per day | none (a new site: about 250 clear faces in all, section 4) |
| Random sample | none | 100 pictures per room per month |

## 8. Steps

| # | Step | Who | Passes when |
|---|---|---|---|
| 1 | **Installed 12-25** (passed on the 17 nights from 12-08, short of the marks on all 28, see section 4). Sorter: the new check, and checked pictures no longer expire (`vbb_reid_server` only) | this session | Replay on recorded nights: at least half of the wrong "not on the list" names gone at DHWCR and a third at DHWSW, at most 5% fewer names, no new wrong name at the office |
| 2 | **Running since 12-25, until 01-08.** Copy the two DHW boards' stored face and body numbers to the GPU box once a day for two weeks. Read only, no pictures, no names | this session | Counts match the board (first copy: 39,276 and 12,027 files, none missing). Must start early: boards delete these after 7 days |
| 3 | First random sample, 100 per room, on the check page | reviewer | At most 4 wrong per room |
| 4 | Replay teaching with the boards' real memory from step 2 | this session | With labels hidden, right names no more than 1 point below the reviewer's corrections and wrong names no more than 0.5 point above, **also for pictures without a clear face** |
| 5 | Build teaching (below) | this session, backend team | Each guard has a test that fails without it |
| 6 | Office-linaro, one week | this session | No human example pushed out, undo works, no new wrong names |
| 7 | DHWSW: two weeks with the reviewer, then two weeks where they only judge random samples | owner, reviewer | Second sample passes, health number stays within 5 points |
| 8 | DHWCR the same way, then people step back | owner | Same |

**What step 5 touches**

- **ReID:** a `source` on `IdentityLabel` (`reconciliation.py:57`), and the separate place for machine examples in `_admit_record` (`gallery.py:1814`).
- **vbb:** read the new field, human beats machine, undo command.
- **Backend:** send machine labels, and fix the receipts first. Today a board's "applied" reply can write `corrected_person_id` (`PersonReviewHelper.php:1313`), so a machine label would look like a human one.
- **Contract:** one added optional field, `assign.source`, and the undo command. Nothing is removed.
- Detail: `PLAN_nightly_machine_labels.md` section 5.6 and steps C.1 to C.4, with the limits changed as in section 6 above.

**Owner's choice before step 7:** approve each night, or automatic. Suggestion: approve each night for the first week, then automatic, because daily approval is the work this plan removes. A night that switches itself on in the app is not an approval.

## 9. What could make this wrong

| Risk | Check |
|---|---|
| The replay is not the real board. It used the server's face model, weakened until it matched the boards' results | From 12-01 it stays within 10 points of the real boards in every five-day period. Before that it is far too low, so no result here relies on it. Step 4 uses the boards' own data |
| The replay learns too slowly from few examples, so the gain for new staff may be smaller than shown | Step 4 |
| The machine and the scoring use the same face model | People's own labels show a gain too (section 2). Step 3 is independent |
| **Pictures without a clear face were not tested.** They get about half of the boards' names and hold 63–71% of the wrong ones. Teaching faces may not help them | Step 4 must show it. The rule in section 10 is aimed at these |
| Accuracy without labels was tested for four weeks, not months | Health number and monthly sample |
| Only six listed people and two rooms. More people means more look-alikes | Repeat step 3 at every new site |

## 10. Related, not part of this plan

- **Not naming someone whose face has not been seen lately (#226).** When the board sees no usable face, it would give no name if that person's face was not seen for 60 minutes and at least 5 faces of other listed people were. It removes 22% / 18% of wrong names (DHWCR / DHWSW) and loses 3.2% / 4.6% of names nobody objected to, 25% / 21% at night. At the office it removes 4.3% of names, nearly all of them right. It matters more once nobody corrects those names. Not approved.
- **Naming the four regular DHW strangers in the app (#225)**, if they are staff. No build. They account for roughly a third of the machine's wrong "not on the list" names at DHWCR and few at DHWSW.
- **Taking a wrong board name off in the app (#206).** Not built.

Scripts and data (gpu-ubun, private folder): `/vmdata/vbb_eval/out/v204/`. Sections 2, 5 and 6: `v227_double.py` (the replay), `v227_ownscore.py`, `v227_morescore.py`, `v227_armscore.py`, `v227_taughtlog*.py`, `v227_weekly.py`. Section 3: `v227_quiet.py`, `v227_score.py`, `v227_natural.py`. Section 3, memory: `v227h_run.sh`. Section 4: `v227k_accept.sh` (the finished code on every recorded night), `v227k_fix.py`, `v227s_few.py` (how many answers are enough), `v227u_twin.py` (the two nurses), `v227_near_own.py` (the figures for teaching). Section 7: `v227_work.py`. Section 10: `v204_exact_hold.py`, `v227_four.py`.
