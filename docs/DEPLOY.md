# Deploying and running machine labels

How the pieces were deployed on 2026-11-05, and how to repeat or operate them. Never write a token into this file, a chat or a log.

## What runs where

| Piece | Runs on | How it gets there |
|---|---|---|
| `vbb_reid_server` (the nightly GPU job) | gpu-ubun only, never on a production host | `git pull` on the box |
| `vbb_device` (`/worker/*`, `worker:token`) | Production, `/web/vbb_device_backend` | Normal deploy |
| `vbb_app` (review feed, `nursery:machine-run`) | Production, `/web/vbb_app_backend` | Normal deploy |
| Three tables and one column | Nursery database | By hand, before the code that needs them |

## Order for a new environment or a new database

Apply the database change before deploying code that uses it: the review feed reads `v_person_machine_runs` on every load, so without the tables the review page breaks.

### 1. Database change (applied in production 2026-11-05)

Run this only if the tables are missing. Check first: it prints `false` when they are.

```bash
cd /web/vbb_app_backend && php artisan tinker --execute='var_dump(Schema::connection("nursery")->hasTable("person_machine_runs"));'
```

The file is in `vendor/vbb/nursery/database/migrations/person_machine_labels.sql` once `vbb_app` holds nursery `v0.0.111` or later. If code must not be deployed yet, take the file from git without touching the working tree: `git fetch origin <branch> && git show FETCH_HEAD:vendor/vbb/nursery/database/migrations/person_machine_labels.sql > /tmp/person_machine_labels.sql`. Then apply it:

```bash
cd /web/vbb_app_backend && timeout 120 php artisan tinker --execute='DB::connection("nursery")->statement("SET SESSION lock_wait_timeout = 10"); DB::connection("nursery")->unprepared(file_get_contents("/tmp/person_machine_labels.sql")); DB::connection("nursery")->reconnect(); var_dump(Schema::connection("nursery")->hasColumn("person_sighting_corrections", "machine_run_id"));'
```

`unprepared` hides errors, so empty output proves nothing. Check the result by reading state: the line above must print `bool(true)`, and step 2's schema check must pass. Don't re-run the file once it has worked.

### 2. Deploy the code, then check

Deploy `vbb_app` and `vbb_device`, then:

```bash
cd /web/vbb_app_backend && php artisan nursery:check-schema
```

It must print `OK`, with no 缺表 or 缺列 (missing tables or columns). On 2026-11-05 it printed `OK —— 48 张表全部就位`. This check is only meaningful after the deploy, because it compares the database with the deployed code.

From gpu-ubun, confirm the route is live. No token is needed and nothing changes:

```bash
curl -sS -m 20 -X POST -H 'Content-Type: application/json' -d '{}' https://vbb.yuexingren.cn/worker/runs/register
```

It must return `{"code":401,"message":"worker token required",...}`. An HTML 404 means the route isn't deployed.

### 3. Worker token (one per GPU host, done once)

Issue it on the production host. It is shown only this once; the database keeps only a fingerprint.

```bash
cd /web/vbb_device_backend && php artisan worker:token issue --org=2 --label=gpu-ubun
```

`--org` is the brand of the facilities the host works on (facility 3 was brand 2 in the 2026-11-03 export). A token for the wrong brand gets a 403 on the first run.

Save it on gpu-ubun as `dosomi`, in your own terminal. Paste this one line, then paste the token at the prompt:

```bash
mkdir -p ~/.config/vbb_reid_server && ( umask 077; read -rs -p 'token: ' T; echo; printf '%s\n' "$T" > ~/.config/vbb_reid_server/worker.token ); ls -l ~/.config/vbb_reid_server/worker.token; wc -c < ~/.config/vbb_reid_server/worker.token
```

It must show `-rw-------` and `52`. Keep it in the home folder, because `/vmdata` may ignore file permissions.

List or cancel tokens on the production host:

```bash
cd /web/vbb_device_backend && php artisan worker:token list
cd /web/vbb_device_backend && php artisan worker:token revoke --id=<number>
```

The worker token cannot activate or revert a run. Activation stays on the app host.

### 4. The job on gpu-ubun

The box uses `/home/dosomi/dev/vbb_reid_server` and the shared venv `/home/dosomi/dev/ReID/.venv`. To update the code:

```bash
cd /home/dosomi/dev/vbb_reid_server && git pull --ff-only && /home/dosomi/dev/ReID/.venv/bin/python -m pytest -q
```

Reinstall only if dependencies changed. Test with a run that pushes nothing:

```bash
/home/dosomi/dev/vbb_reid_server/scripts/nightly_run.sh --day <YYYY-MM-DD> --dry-run
```

`scripts/nightly_run.sh` is the nightly job, at 01:00 Shanghai time, which is facility 3's time. It keeps the backend and the CDN off the proxy that login shells configure, and refuses to start if another run holds the lock. Output goes to `/vmdata/vbb_eval/vbb_run/` (`logs/`, `runs/`, `emb/`, `cdn/`).

**Schedule:** installed on the owner's word on 2026-11-05, in `dosomi`'s crontab on gpu-ubun. The first run is 2026-11-06 01:00 Shanghai, for 11-05. The box clock is UTC, so 01:00 Shanghai is written as 17:00. If the box's time zone ever changes, this line must change with it:

```text
# Machine labels, nightly: 01:00 Shanghai. The box clock is UTC, so it is written as 17:00.
# Face only, until 2026-11-06 (owner: "Turn on the body part for our correction job"):
# 0 17 * * * /home/dosomi/dev/vbb_reid_server/scripts/nightly_run.sh
# Face + CLIP-ReID body (vbb-reid-server 0.2.2, "resize": "pil"), from 2026-11-07 01:00 Shanghai:
0 17 * * * VBB_RUN_POINT=/vmdata/vbb_eval/models/point_3_clipreid_body.json VBB_RUN_MODELS=/vmdata/vbb_eval/models/buffalo_l_face_clipreid_body.json /home/dosomi/dev/vbb_reid_server/scripts/nightly_run.sh
```

Body was switched on 2026-11-06 14:45 Shanghai (plan decision 32). The two files it names are read-only. Before the switch, a replay at the frozen line matched E20 on 12,289 of 12,290 labels: none changed person and no E20 picture changed. The 4 that differed are right at the line and come from onnxruntime's CUDA TF32 default, which is not pinned. A dry run of 11-05 also matched. To go back to face only, `crontab /vmdata/vbb_eval/out/crontab_before_body_20261106-064513.txt`. To stop the job, remove those lines with `crontab -e`. Labels already pushed stay inactive unless someone activates them.

gpu-ubun could not reach GitHub on 2026-11-06 (the proxy failed upstream, and a direct connection timed out), so 0.2.2 arrived as a git bundle made on the Mac and fast-forwarded. Check `git -C /home/dosomi/dev/vbb_reid_server log -1` against GitHub main before trusting a pull.

A run stops after 3 hours. Exit 73 means the output folder could not be created, recorded in `~/vbb_run_FAILED`; exit 75 means another run holds the lock; exit 124 means the time limit.

## Operating it

On gpu-ubun, look for failures. These files only exist if something failed, and nothing alerts you:

```bash
cat /vmdata/vbb_eval/vbb_run/FAILED ~/vbb_run_FAILED
```

On the app host, see the runs and act on them:

```bash
cd /web/vbb_app_backend
php artisan nursery:machine-run list --facility=3
php artisan nursery:machine-run show --run=<run_id>
php artisan nursery:machine-run activate --run=<run_id>
php artisan nursery:machine-run revert --run=<run_id> --reason='<why>'
php artisan nursery:machine-run off --facility=3 --reason='<why>'
php artisan nursery:machine-run on --facility=3
```

- `activate` shows that night's labels; nothing shows until then. No facility is switched on before the licence (T18) is settled, the 0.98 bar is closed, and the app shows the machine mark.
- `revert` undoes one bad night. `off` undoes all of a facility's nights, and `on` brings back the ones `off` removed.
- Changes show on the next read of the review page, with no restart.
- `nursery:machine-run expire` runs hourly by itself on the app host's scheduler.

## Checking each night's names (0.2.3)

After each successful nightly run, `nightly_run.sh` draws 20 of that night's machine decisions into `/vmdata/vbb_eval/vbb_run/verify/<facility>_<day>/frozen.json`, read-only. It does this only when `verify/refs.json` exists, and only once per night. A failed draw adds a `verify-build failed` line to `FAILED` without failing the run.

Owner 2026-12-18 (#205): the sample covers every kind of machine decision with a fixed share each (3 corrections of the board's name, 3 agreed names, 3 "nobody we know" calls and 3 confirmed strangers, the last two from the night's `newpeople_<facility>_<day>_<run>.json`; the rest new names). The reviewer still sees only the pictures, and each active confirmed stranger (`newpeople/strangers.json`) appears as an extra choice with its own pictures; "someone else" is the right answer to a "nobody we know" picture. Deploying this version needs a restart of both `verify-serve` servers (ports 8770 and 8771), since the stranger choices (`/sref`) and the scoring by kind run in the server; then reload every open check-page tab.

To review, run this on your own computer and leave it running. It starts the page on gpu-ubun for as long as the ssh session lasts:

```bash
ssh -L 8770:127.0.0.1:8770 dosomi@192.168.0.107 \
  /home/dosomi/dev/ReID/.venv/bin/vbb-reid-server verify-serve --root /vmdata/vbb_eval/vbb_run/verify --port 8770
```

Then open `http://localhost:8770/`. If ssh exits with an error, or the page doesn't load, nothing is served. The page lists the nights: a to-do row on top (nights to check, the correction list, possible unregistered people), one results line, the 14 newest nights with the older ones folded away, and the wrong names 20 to a page (`/?wrong=<page>`). A night shows one picture at a time beside reference pictures of each person, and asks who it is. The machine's name, scores and picture links never reach the page. After "I'm done", the list shows that night's result, totals by face and body and by person, with the 97.5 % lower bound, and the wrong names with their pictures.

For colleagues on the office network (owner 2026-11-23), start the server on the box with `--bind 192.168.0.107` (the box's office address), and anyone on that network opens `http://192.168.0.107:8770/` with no tunnel. There is **no login**: anyone there who has the address sees the pictures and can answer or remove reference pictures. The server listens on that one address only, never on the box's VPN or VM links (`0.0.0.0` is refused), so `localhost` links stop working; away from the office network, tunnel to it with `-L 8770:192.168.0.107:8770`. Two people must not answer the same night at once: each save replaces that night's answers with that page's copy.

Reference pictures (`refs.json`) are built once, and again when the roster changes. They come only from answers the owner gave one picture at a time and blind, never from bulk labels. Each must show exactly one face, agree with its human label if it has one, and not be on the exclude list:

```bash
cd /home/dosomi/dev/vbb_reid_server
/home/dosomi/dev/ReID/.venv/bin/vbb-reid-server verify-refs --export <phase A export> --aliases <aliases.csv> \
  --emb <phase A emb root> --face-model buffalo --facility 3 --answers <answer files…> \
  --exclude a2edee5618ff 36aed033c5b4 07e911a53a04 81e8e70dc82f 83c78b81f9ed 371e6e5c751c \
  --out /vmdata/vbb_eval/vbb_run/verify/refs.json
```

A night that was drawn before a change to `refs.json` keeps the references it was drawn with. Answers live in `marks.json`, with one line per save in `marks.log`, next to each night's `frozen.json`. The same server also shows the correction list's batch review under `/fix` (see below).

Results follow person merges (owner 2026-12-16, plan decision 41): `verify-refs` writes the backend's merges into `refs.json` (`merged`), and the list page reads them when it scores, so a night drawn before a merge counts the two ids as one person. They are as current as the last rebuild of `refs.json`: DHW's nightly, office-linaro's only when rebuilt by hand. Answers from several pages open on one night add up: a save carries only the answers its page changed, and a night marked done stays done.

**Every night, where asked (owner 2026-12-09, plan decision 40).** With `VBB_RUN_REFS_REBUILD=1` and `VBB_REFS_FACE_MODEL=<cached face model>` on its cron line, `nightly_run.sh` rebuilds `refs.json` with `verify-refs --from-backend` after a successful run and before the draw. A picture a reviewer removed is then refilled, and new staff confirmations arrive. DHW's line sets both (face model `de54db40ca91f904`); office-linaro's references come from the owner's answer files and stay by hand. Each day gives its clearest face, the days with the clearest faces first. `refs.json` is replaced whole or not at all, and the old file is kept when the new one would leave fewer than half as many people with pictures. Move the old file aside to replace it anyway. A failure adds a `verify-refs failed` line to `FAILED`, and that night is drawn with the old file. A batch page loaded before the rebuild asks to be reloaded before it saves a removal or a name.

**Names (same decision).** The backend sends no names, so a page shows a person's key, which on DHW is the person id. "✎ name" beside a person (on a night's page, or a batch's person) saves a name in `<verify root>/names.json`, with one line per change in `names.log`. Every page then shows "name · key", a long id as its last four characters. A name is one line of at most 40 characters, two people can't share one, and an empty name clears it. Names stay on the box, and anyone who can open the page can change them. A damaged `names.json` is never saved over: the pages show keys, and the list page says why.

**Possible unregistered people (preview, plan decision 42).** Run by hand only; nothing about it is nightly. It groups the clear faces of the last nights that the nightly labeler left unnamed and that look like no listed person, so a reviewer can say whether a group is one person and whether that person is on the list. It changes no label and sends nothing to the backend:

```bash
/home/dosomi/dev/ReID/.venv/bin/vbb-reid-server newpeople-build --backend https://vbb.yuexingren.cn \
  --token-file <worker token file> --facility <facility> --emb <emb root> \
  --runs <the nightly run's --out folder> --verify-root <verify root> --day auto --nights 7
```

The files live in `<verify root>/newpeople/`: `preview.json` (read by `verify-serve` at `/new`), and the answers in `marks.json` with one line per save in `marks.log`. A rebuild keeps the earlier preview and its answers in the same folder under the old build time (`preview_<built_at>.json`, `marks_<built_at>.json`, `marks_<built_at>.log`), so an answer never points at other groups. A page loaded before the rebuild asks to be reloaded before it saves. A damaged or stale `marks.json` is never saved over. The command reads each night's run record and label file from `--runs`, its faces from the face cache, and the sightings and references from the backend; a night that lacks one of them is listed with its status and adds nothing. No restart of `verify-serve` is needed to see a new preview, but the first deploy of this version does need one. The page is in Chinese by default, with a switch to English at its top (owner 2026-12-16): the choice is kept in the browser (`localStorage` key `lang`), and its texts are in `TEXT` in `newpeople_page.py`.

**Confirmed new people get a fixed id in the nightly run (#175).** After a reviewer has judged the groups on `/new`, run by hand `newpeople-confirm --facility <facility> --emb <emb root> --runs <runs folder> --verify-root <verify root>` (add `--dry-run` to see the result and write nothing, `--test-runs` on DHW). It gives each group the reviewer called one new person (`one=yes`, `who=new`, groups linked by "same as" joined) an id of its own, and writes `<verify root>/newpeople/strangers.json` (the old file is kept as `strangers.json.prev`). It prints counts and the last 4 characters of each id, never a full id. A reviewer's later answers take effect only when it is run again. Until that file exists the nightly run does nothing new: its payload, counts and files are exactly what they were. Once it exists, `run` (the job passes `--verify-root`) labels the night's still-unnamed pictures that look like a confirmed person as that stranger (state `stranger`, up to `--stranger-nights` nights read, default 7), and leaves `newpeople_<facility>_<day>_<run>.json` in the runs folder. A failure in this step is logged, counted as `stranger_error` and listed in `guard_failures`; the names go out as before. `--strangers-only` pushes only those stranger rows: the names are still decided and written to the local files but are not sent (counted as `withheld`), and `--dry-run` still sends nothing. With `VBB_RUN_STRANGERS_ONLY=1` and `VBB_RUN_TEST=1` on the cron line, `nightly_run.sh` runs `--strangers-only --earlier-test-runs` instead of `--dry-run --earlier-test-runs` (DHW's line; the variable does nothing without `VBB_RUN_TEST=1`). The run is then a real one, so the script draws that night's check page without `--test-runs` (`verify-build` reads either the dry runs or the others, never both). `newpeople-report --runs <runs folder> --facility <facility> --day auto --days 7` prints, per night, the rows per stranger and per camera how many stranger cards there were before and after. **The first real push waits for the backend's stranger support:** until it is deployed, run only with `--dry-run`, or leave `strangers.json` absent.

## Learning only from reviewed pictures (0.2.4; on by default since 0.2.5, owner 2026-11-13)

`run` and `shadow` learn only from renamed pictures someone looked at (plan decision 34, `vetting.py`). `--no-label-check` learns from every renamed picture, as before; it exists for the comparison arm of a replay. `scripts/nightly_run.sh` passes `--verify-root $ROOT/verify`, so the owner's check-page answers count too. A picture counts if it carries the backend's `reviewed` mark, or if the owner answered it on the check page. `--verify-root` points at the check page's folder: `refs.json` and each finished night's answers settle the pictures they cover. A reviewed picture teaches the face only if it shows one clear face. Otherwise it only seeds that day's body match. Each run's JSON reports `label_check` counts (`reviewed`, `answered`, `not_reviewed`, `answer_disagrees`, and `no_face` / `two_faces` / `poor_face` for reviewed pictures without a clear face). A picture where the machine disagrees with a staff name nobody looked at goes to the correction list, never to the check page.

Nothing is marked until the backend release with `reviewed_ids` is deployed and the app's users have a build that sends it. Renames from before count as not reviewed, so until then the job has little to learn from and names few people: expected under the owner's rule. The facility 3 replay compares both arms on an export taken after the app's users have reviewed with the new build. The `reviewed` count in a run with the check on shows how many there are. If that count is missing or zero, the export carries no marks (too early, or its `extras` column is missing): stop, the comparison would show nothing. Use a cache built from the uploaded pictures, as the nightly job's own `emb` is. In a cache built with `--lan-crops` the board's crops replace the uploaded picture, which is the one staff looked at.

There is no separate replay before or after: the owner dropped it (2026-11-13). The nightly check page measures the job as it runs, rule included.

Every confirmed picture is learned from (owner 2026-11-13). That includes a tech-team answer on the check page, or in the correction list's batch review, for a picture no user renamed: the job finds its face in that night's cache. An answer also wins over a rename to someone else that nobody looked at. A run never learns from an answer saved after it started. `refs.json` pictures from before the nightly cache have no face there, and count as `no_face`.

## Correction list (0.2.5)

Owner 2026-11-13 (plan decision 35): one list that grows night by night, separate from the check page. `scripts/nightly_run.sh` runs `corrections` after `verify-build`, same skips. It writes `<root>/verify/corrections/list.json`, keyed by sighting id. A picture joins when the machine disagrees with a name nobody confirmed (the board's, or a staff name nobody looked at), and leaves once a person confirms it. The rules are at the top of `corrections.py`. Reviewers work through it in batches on the check page's server (next section). The file holds the uploaded picture's link, so it stays on the box like the check page's files.

To look at it on the box:

```bash
cd /vmdata/vbb_eval/vbb_run/verify/corrections
python3 -c 'import json,collections; d=json.load(open("list.json")); i=d["items"].values(); print(collections.Counter(x["status"] for x in i), collections.Counter(x.get("closed_reason") for x in i if x["status"]=="closed"), len(d["held"]), "waiting")'
```

It fails if the night's log has no `[corrections]` line, or if `$ROOT/FAILED` gains a `corrections failed` line. When the check page is in use and tonight's wasn't drawn, the log says the list waits; that is not a failure.

## Reviewing the correction list (0.2.6)

Owner 2026-11-19 (plan decision 37). Open `http://localhost:8770/fix` through the same tunnel as the check page; a server started before 0.2.6 must be restarted first. The page lists each person the machine named, with how many pictures wait for review. A batch shows up to 24 of that person's open pictures under their reference pictures (`refs.json`). Tap a picture that isn't that person and say who it is: another person with reference pictures, someone else, or can't tell. Then press Submit, and the next batch loads.

- A picture counts as seen once it has loaded and stayed at least half on screen for 0.6 s, while the tab is visible. Seen and unmarked confirms the machine's name. A picture that never reached the screen records nothing and stays on the list. A mark on an unseen picture is refused.
- Answers go to `<root>/verify/corrections/answers.json`, with one line per batch in `answers.log`. Only the page server writes them. The nightly `corrections` step reads them and closes each answered picture as `review_right`, `review_wrong` or `review_cant_tell`. Until then an answered picture is hidden from the batches.
- The job learns from these answers like check-page answers (`vetting.load_trusted`): the person the answer names, from the next run on. Can't tell names nobody.
- Nothing is written to the backend: the app's names stay as they are. Writing answers back needs a backend route, planned once the list's accuracy is confirmed (owner 2026-11-19).
- These answers never count toward the check page's accuracy: the list is chosen for disagreeing, not drawn at random.
- A submitted batch can't be undone from the page.

## Activity check (#67, owner 2026-11-28)

A second page on the same server (`verify-serve`, same address, no login): each morning one reviewer watches a random sample of camera-seen activities (`v_person_activities`), with a red box around the person, and says what the boxed person is doing. The page never shows what the system said. The per-kind agreement is the first measured accuracy of the activity layer.

Needs the backend's `/worker/activities/pull` and `/worker/media/pull` (`vbb_device` with `vbb/nursery` holding `pullMachineActivities`), so deploy those first. Facility 5 has its own root and token on the box (`VBB_RUN_ROOT=/vmdata/vbb_eval/vbb_run_f5`, `VBB_RUN_TOKEN_FILE=~/.config/vbb_reid_server/worker_f5.token`) and its own check page (`verify-serve` on port 8771, root `vbb_run_f5/verify`); every line below sets both, or the run uses facility 3's token and root.

**The unit** is one board's day: `$VBB_RUN_ROOT/verify/act/<facility>_<day>_<did>/` with `frozen.json` (read-only), `act_marks.json` and `act_marks.log`. A board is its own unit so that its day is drawn once its own footage is complete, whatever the other boards have uploaded.

**Schedule.** 08:00 Shanghai, after the boards' 00:30–06:30 uploads. The box clock is UTC, so 08:00 Shanghai is written as 00:00. The activity layer is on only for boards 73 and 74, which are in facility 5; `VBB_ACT_FACILITIES` (default `5`) lists the facilities:

```text
# Activity check draw: 08:00 Shanghai. The box clock is UTC, so it is written as 00:00.
0 0 * * * VBB_RUN_ROOT=/vmdata/vbb_eval/vbb_run_f5 VBB_RUN_TOKEN_FILE=/home/dosomi/.config/vbb_reid_server/worker_f5.token /home/dosomi/dev/vbb_reid_server/scripts/act_build.sh
```

Each run goes over yesterday and the 7 days before it (`act-build --day auto --back 7`), newest first. For each day:

- the day's activities are asked for on every run until the day is closed (a board whose activities were not rebuilt yet at 08:00 shows up on a later run); the footage links are asked for only while some board of the day has no unit;
- a board whose unit exists is skipped, never redrawn (except a `frozen.json` that cannot be read, which is drawn again only if the unit has no `act_marks.json`; `/act` lists such a unit as "unreadable");
- a board is READY, and drawn, when (a) for every activity of its day the chain of recordings (of that board and camera) reaches the activity's last second, and every recording in the chain has its tracks file up ("complete"); or (b) the board's set of footage and tracks files (how many, and a digest of their links, kept in `act/<facility>_<day>.media.json`) has been unchanged for 20 hours (boards upload only 00:30–06:30, so 20 h is longer than the 18 h between two upload windows), which means its uploads have stopped ("stable"; the board uploads the smallest file first, so "the last recording is up" does not mean the day is complete; the first run only records the set, and a board with no files at all is never taken for stable); or (c) the day is 7 or more days old (Shanghai, "week_old"), when whatever is left is drawn, with no clips if nothing had a recording, so it stops being retried;
- otherwise the log says `waiting for <did>'s footage` and nothing is written for it; the next run tries again;
- a day 7 or more days old is closed after it is drawn (`act/<facility>_<day>.final`): the backend is not asked about it again. To redraw a unit, a person deletes its folder, and the day's `.final` and `.media.json` files.

**Run it once by hand** (one named day, or the default sweep):

```bash
export VBB_RUN_ROOT=/vmdata/vbb_eval/vbb_run_f5 VBB_RUN_TOKEN_FILE=$HOME/.config/vbb_reid_server/worker_f5.token
/home/dosomi/dev/vbb_reid_server/scripts/act_build.sh --day 2026-11-27
/home/dosomi/dev/vbb_reid_server/scripts/act_build.sh
```

The log is `logs/act_<time>.log`, and a failure adds a line to `FAILED`, as for the nightly job.

**What is drawn.** Per board, activities whose start lies inside a footage recording of that board and camera (one whose camera the backend did not name is also accepted, and counted under `camera_unknown`). Preference: a camera known to be that camera's, then a recording that began at least 5 seconds earlier, then the one that reaches furthest. An activity that runs past that recording's end (a recording is a 30-minute segment) goes on in the next recording of the same board and camera when that one starts within 5 seconds of the previous end, for as many parts as it takes to reach 5 seconds past the activity's last second; the page plays the parts one after the other. Only when a needed next recording is missing, or starts later than that, is the activity `truncated` (counted, never shown to the reviewer; cutting only the 5-second margin is not truncation). Only an activity whose start no recording holds is counted under `no_video`. The draw is stratified by group: the answers a name agrees with (bathing and supporting in the water are one group; feeding and burping are two, and `mealtime`, the activity record's name for its rows from before it kept them apart, agrees with 喂奶 and 拍嗝 both) or `unscored` for the names this check does not score. `frozen.json` keeps the grouping it was drawn under (`groups`: 2); a unit without it was drawn while feeding and burping were one group (named `feeding`, then `mealtime`) and reads both as `mealtime`, its pulled volumes included. Up to 3 clips of each group are drawn in turn while there is room (with more than 6 groups, not every group gets 3 of the 20), then the rest is filled at random. Within one board, day and group the draw is a uniform random subset. The boxes come from the footage's `footage_tracks` file, thinned to 5 a second of video time; a clip part without one is shown with a note. When two of the activity's tracks are in one frame, the box goes to the one seen latest at or before that frame.

**Review.** Open `/act` on the check page's address. A clip's answer is the set of answers ticked for it (owner 2026-12-17: "one activity may be judged in different ways"): any of the fourteen activity answers together, while 看不清 and the box answer stand alone, and unticking the last makes the clip unanswered again. 按摩 / 抚触, 玩耍 and 清洁护理 were added the same day (owner), and 喂奶 / 拍嗝 became two answers, 喂奶 and 拍嗝 (owner: two activities, since compliance checks that burping follows feeding; 喂养 is their category, `mealtime` in code); an answer saved as 喂奶 / 拍嗝 before reads as 喂奶. Each button shows the key that ticks it: 1 to 9 and 0 tick what they ticked before, Q, W and E the three added answers, R 拍嗝; a key pressed with Ctrl, Cmd or Alt ticks nothing. Ticking does not move on to the next clip: the reviewer presses "Next" or the right-arrow key. Each change saves the clip's whole set, one save at a time and in order, to `act_marks.json` (a later set for a clip replaces the earlier one), with every change as a line in `act_marks.log` holding the new set and the one it replaced. A clip whose change could not be saved stays named on the page, showing what was saved before, until a save of it succeeds; the unit cannot be marked done before then, and no tick is taken once "Mark done" is pressed. An answer saved before this version reads as one tick. Each answer carries the page's answer-list number (`ANSWER_LIST`: 3 since 喂奶 and 拍嗝 became two answers, 4 since 拍照 and 其它), and is saved with it in `act_marks.json` (`lists`) and `act_marks.log`; an answer from a page with another number is refused with "reload it", so a tab opened before a deploy that changed the answers can no longer save one under an old meaning. Deploying this version needs a restart of `verify-serve`; then reload every open `/act` tab. Rolling back to a version before an added answer: it reads a clip holding one of them as unanswered, and the next save of that unit writes `act_marks.json` without it; `act_marks.log` still has every set. Rolling back past this version also makes every clip of a unit frozen by it under `mealtime` count as a disagreement, with no volume: the older code does not know that group. "Mark done" opens the unit's results and closes it: a done unit takes no more answers. A clip part streams through `/act/<unit>/video/<i>/<j>` (part j of clip i), which plays only that drawn part's footage from the picture site (`evidence/…mp4`): no link to the picture site reaches the browser, and there is no route that plays a link someone types in. Redirects from the picture site are refused before they are followed.

**Reading the numbers.** A clip agrees when one of the answers ticked for it matches the system's name (owner 2026-12-17: "as long as it matches one of them, it is correct"; 喂奶 and 拍嗝 both match the system's feeding activity); "not with the baby" counts against the system unless an answer matching the system's name was ticked too. The system has no name for 按摩 / 抚触, 玩耍 or 清洁护理 (`NO_NAME`, worked out from the names the check scores), so a clip ticked only with them counts against the system's name; a unit's results and `/act` count how many answered clips had each ticked, which says whether the camera should learn them. A clip the activity record calls feeding agrees with 喂奶, one it calls burping with 拍嗝; a clip it calls mealtime (its rows from before it kept them apart) agrees when 喂奶, 拍嗝 or both are ticked, and both pages count how many of those scored clips had each ticked, over the clips answered with 喂奶 and 拍嗝 as separate buttons (answer list 3 or later); clips answered while 喂奶 / 拍嗝 was one answer are reported apart, since their 喂奶 says nothing about burping. Units frozen before 45db05a call that group `feeding`, units frozen by it `mealtime`; both read as `mealtime`, so they pool together. **Deploy order (#93):** deploy the version that keeps feeding and burping apart only after the app server has renamed the activity record's old rows (`vbb_nursery` `database/migrations/mealtime_kinds.sql`, step 1), and before the next `act-build`: from then on every `feeding` row is 喂奶 alone. Drawn earlier, a unit would score a joined row as 喂奶 alone. More ticks make agreeing easier, so a unit's results and `/act` both say how many scored clips had several ticks, and how many of the agreeing clips did. The review page itself says nothing about how answers are scored. A unit's page shows, per answer group, agree / scored with the 97.5 % lower bound (rounded down to 0.1 %; it holds because the draw within one board, day and group is a uniform random subset of the clips that had a recording), and an overall figure weighted by each group's pulled volume, with no bound; it also says how much of the volume has no scored answer. `/act` pools finished units over days with NO bound anywhere: each day's rate for a board and group counts by that day's pulled volume of the group (days with nothing scored are left out and reported), and across boards and overall the cells count by their volume. Both pages show what became of each board's day: pulled, with video, no video, truncated, no box, drawn, and drawn by (complete, stable or week_old, also kept in `counts.drawn_by` of `frozen.json`). In `/act`'s board and group rows, "pulled (all days)" is everything the board had of that group, and "pulled on days with a scored answer (the weight)" is the part that weighs in the average. One board's failure while drawing is logged and the board skipped; the other boards are drawn, and a week-old day is closed only when none failed.

**The name and its readings (#103, owner 2026-12-23).** One activity is one known person's unbroken stay with a baby; its name is one field of it and counts only as far as the activity's readings back it. The camera reads the scene about every 20 seconds and gives one word each time, and the record names the activity by the hands-on word most readings gave, even when that is one reading of several. A unit's results and `/act` therefore lead with the scored clips in three groups, as plain counts (not weighted by volume, no bound): the name is backed by its readings (two or more readings carry it, readings under one answer counting together, or the activity has a single reading) and how many of those clips agree; the name is unsure (one reading carries it and the activity's other readings say something else), with how many of those clips had an activity with the baby ticked and how many the name itself; and no hands-on name (nearby). A scored clip frozen without word counts for its name is in none of the three and is counted in the note under them. The volume-weighted figure and the per-group table are unchanged below. The rule is `name_support` in `act.py`, its only copy: the page works it out from the name and word counts frozen with each clip, so it also covers units reviewed before this change. A new page needs a `verify-serve` restart to show.

**拍照 and 其它 (#105, owner 2026-12-23).** Two more activity answers, keys T and Y (owner 2026-12-17: "taking a photo of the baby, there was no such option", "the action itself is not in the list"). The system has no name for either, so they are counted and scored like 按摩 / 抚触, 玩耍 and 清洁护理: a clip ticked only with them counts against the system's name. In the "name unsure" line (#103), 拍照 counts as an activity with the baby; 其它 alone does not, since its words can name anything. Both pages count them only over the clips answered since they became answers (answer list 4 or later), so a unit reviewed before reads "0 of 0", not "never ticked". 其它 may come with a few words of the reviewer's own: a text box shows while 其它 is ticked for the clip, at most 200 characters on one line, optional ("Mark done" reminds of a 其它 without words, it does not refuse). The words are saved with the clip in `act_marks.json` (`texts`) and `act_marks.log`, kept only while 其它 stays ticked, and listed on the unit's results. Words whose save failed stay in the box, keep the clip named as not saved (so the unit cannot be marked done), and go with the next save of that clip. The label is written 其它, not with the character for "he": no label names the person's sex, and the test for that reads characters. Deploying this needs a `verify-serve` restart, then a reload of every open `/act` tab (the answer list is now 4: an answer from a page still open with list 3 is refused with "reload it").

**The second look (#104, owner 2026-12-17: "show the model's verdict, so the reviewer can also mark if the model's verdict is correct or not ... the current score may not reflect the real accuracy"; reshaped 2026-12-31 after the owner's "What do I really need to judge?! your question or what the model said?!").** Once a unit is marked done, and only then, `/act/<unit>/second` opens (linked from `/act`, from the unit's results and from the finished unit's own page; before that the page, its saved marks and a save are all refused with 403; an open unit's page holds no link). It plays the same clips; under each it lists the action words the model read for the boxed person during the clip (about one reading every 20 seconds), one row a word with how many readings gave it, and the reviewer's blind answer for reference. The clips where the blind answer differed come first, then those the blind pass did not score, then the agreeing ones. **Only the model's words are judged**: each word gets 对 (the person did that at some point in the clip), 不对 or 看不清 (keys 1 2 3 for the first word, 4 5 6 the second, 7 8 9 the third, further words by click; pressing a mark again unmarks), and the clip may get a note. The name the record makes of a stay ("nearby", or the hands-on name) is not shown and not asked about: beside the model's words it read as a second, contradicting verdict. A clip with no word counts kept has nothing to judge. Marks and notes go to `act_second.json` (`marks`: clip, then word, then mark) and `act_second.log` in the unit's folder: `act_marks.json`, `act_marks.log` and `frozen.json` are never written by it. A mark saved before 2026-12-31 (one a clip) reads as no mark; its note stays. An `act_second.json` that cannot be read shows as no marks and refuses every save (400) until it is repaired from `act_second.log`: it is never written over. There is no "done" for the second look; a mark can be changed at any time. The unit's results and `/act` show it under the blind figures, never among them: how many of the model's words were marked and how many of the judged ones were right, and on the results a table by word. The reviewer saw the model's words while marking, so this is not a blind score. The model's sentence and the order of the readings are not shown: the backend sends the page only the word counts.

**The check page (#115, owner 2027-01-01: "The purpose of this review page is to judge the correctness of the model"; "show what the model read, the reviewer judge its correctness ... Add the 'how close the person was to the baby' reading ... allow the reviewer to add more activity labels and comments ... add a scrub line on the clip").** A unit nobody has answered blind is checked in one pass: `/act/<unit>` shows, under each clip, ① the action words the model read for the boxed person, each marked 对, 不对 or 看不清 (keys 1 to 9, as in the second look); ② the activities the reviewer may add because the model did not say them (every activity answer; keys Q W E R A S D F G H T Y), with one optional note; and at the bottom the two answers about the box (keys Z and C). Where a clip kept them, the red box carries 距离, the closeness level the model read at that moment (1 contact to 5 out of sight), with one button 错: the button, a click on the box or key X marks the reading on screen wrong, or takes the mark back; where no box is drawn the label sits in the clip's corner. A reading nobody marks counts as not wrong, so the result for 距离 is a count of flags, not a judged share. The marks go to `act_check.json` and `act_check.log` beside `frozen.json` (`GET` and `POST /act/<unit>/check/marks`); "Mark done" closes the unit as before (`act_marks.json`). Such a unit has no blind score and no second look (`/act/<unit>/second` answers 404): its results show the model's words judged one by one, what the reviewer added, 距离 and the box, and `/act` lists these units under their own heading, outside the blind figures. The name the record made of the readings, the person and the picture site's links are still never sent. The two ways never mix: a unit that holds blind answers keeps its blind page, results and second look and takes no check marks, and a unit the check page has begun takes no blind answer. The answer list is now 5, so a blind page left open from before says to reload. 距离 needs the readings the backend sends with each activity (`readings`: `[second, action, level]`, #116); the draw freezes where each falls in the footage (`prox` on each part), so only units drawn after the backend sends them show it, and a unit drawn before never will. The label shows the latest reading until the next one: the readings include the windows in which the person had stepped away in the middle of the stay, so the label follows them; where the model gave no reading of the person for a stretch (a stay bridges up to two minutes of that), the label keeps the reading before it. A finished unit's own page still shows its marks and its note, and changes nothing. If a unit's `frozen.json` cannot be read, the nightly draw leaves the unit alone once it holds check marks, as it does for blind answers.

**The time bar (#115).** Every `/act` page shows, under the clip, its length over all its parts, the current time, a bar that a click or a drag moves (into another part too) and, shaded, the seconds that have played, with the share seen: a second the bar was only dragged across, or a paused picture, does not count. Nothing of it is saved.

## Gap check (#69, owner 2026-12-01)

A third page on the facility 5 check page (`/follow`), for one hand check of SAM 3's following. The trial `follow_trial.py --save-boxes` (runs A and B, 2026-12-01, through Ultralytics' SAM 3) saved, as numbers, what SAM 3 followed across the gaps between two red boxes of one activity. The page shows a fixed list of those gaps: the red box where the board had it and, inside the gap, a blue box where SAM 3's forward and backward runs agree. The reviewer says whether the blue box ever went to someone else. The answers decide, per gap length, whether SAM 3 may draw a box on its own.

**The folder.** Everything stays in one private folder outside the page's root, never under `vbb_run_f5/verify` (the office network reaches that root through the page): `/home/dosomi/follow_check`, mode 700, holding the trial's `follow_boxes_A.json` and `follow_boxes_B.json` (mode 600), then `follow_list.json` (mode 400), `follow_marks.json` and `follow_marks.log` (mode 600). Both commands below refuse a folder that is a link, belongs to another user, is open to anyone else, or lies inside the root.

**Build the list once:**

```bash
/home/dosomi/dev/ReID/.venv/bin/vbb-reid-server follow-check-build --backend https://vbb.yuexingren.cn \
  --token-file /home/dosomi/.config/vbb_reid_server/worker_f5.token --facility 5 \
  --dir /home/dosomi/follow_check --root /vmdata/vbb_eval/vbb_run_f5/verify
```

It reads every `follow_boxes_*.json` in the folder and refuses a file of another format, a run that did not end with code 0, another facility, or a day from 2026-11-29 on (those days are kept for the final reading). It takes only gaps where both runs hold, since a box would be drawn only on those, in this order: every gap of 60 s or more; every gap where the agreed box sits on a track the labels give to someone else; every gap where a kept box is not where the base linking rules put their box; every gap where a kept box sits on a track seen beside the red box at the same moment; then 12 drawn at random from the rest (seed 1). The order is mixed. Each gap's recording is the board's footage that began at the saved start, from the backend's footage list (one call per day). If a gap has no such recording, or two, nothing is written and the command names those gaps: the list is built once, so it is never built without one. The clip runs from 5 s before the gap to 5 s after it. A list that exists is never built again, because the answers refer to its clips.

**Serve it** by adding `--follow-dir /home/dosomi/follow_check` to the facility 5 `verify-serve` line (port 8771, root `vbb_run_f5/verify`), then restarting that server. Without the option, `/follow` does not exist.

**Review.** Open `/follow` on the check page's address. The browser gets only each clip's address on this server, its times and the boxes: not why a gap was picked, its day, board or activity, nor a link to the picture site. Three answers: the blue box did not go to someone else / did / can't tell. "Mark done" opens `/follow/results` and closes the list. The results apply the reading fixed before the runs, per gap length: one gap where the blue box went to someone else rules out SAM 3 drawing alone for that length; otherwise more than a third "can't tell" (an unanswered gap counts as one) leaves the length undecided.

**Afterwards** the whole folder is deleted once the owner has given the hand check's answer.

**The final reading (#78, owner 2026-12-06, plan #49).** The same check, once, on the days kept unread (from 2026-11-29 on). The trial runs with `--final-reading` and the flags of runs A and B, saving its boxes into a new private folder (`/home/dosomi/follow_final`, mode 700, outside the root). Then:

```bash
/home/dosomi/dev/ReID/.venv/bin/vbb-reid-server follow-check-build --final-reading --backend https://vbb.yuexingren.cn \
  --token-file /home/dosomi/.config/vbb_reid_server/worker_f5.token --facility 5 \
  --dir /home/dosomi/follow_final --root /vmdata/vbb_eval/vbb_run_f5/verify
```

With `--final-reading` the build takes only days from 2026-11-29 on (any earlier day stops it; without the flag those days stop it), draws 4 gaps per gap length at random (fewer where a length has fewer) from the gaps where both runs hold and at least one box inside is kept, and shows as the blue box only the kept boxes: exactly what the activity check would draw. The list records `"mode": "final"`. It is served and read as above, with `--follow-dir /home/dosomi/follow_final`.

## Blue boxes on the activity check (#80, owner 2026-12-06, plan #49)

Where the red box is missing between two red boxes of one activity, SAM 3 follows the person across the gap and the activity check draws a **blue** box there. The rules are the ones the owner hand-checked (#69), with gaps of 1 to 180 s (owner 2026-12-16: "fill gaps up to 3 min"; the hand checks reached 2 min 12 s, so 2:12 to 3:00 has had no hand check of its own); both runs (forward from the last measured red box before the gap, backward from the first one after it) must start on their box and end on the other red box; inside the gap the two runs' shapes must overlap 0.5 or more; the box (around the largest piece of the pixels both take) is refused on a board track another person's activity lists, on a track the board named only as other people, or over two board tracks. Settings: picture size 1008, frames 0.2 s apart, Ultralytics' SAM 3 in half precision (the trial's follower, `follow_trial.Sam3Follower`), as in the hand check (#69) and the final reading (#79). Given the same followed shapes, `follow` keeps exactly the boxes the trial kept (`tests/test_follow.py`).

**Before it is switched on:** the final reading (#79) has passed. The follower stays Ultralytics' SAM 3 (owner 2026-12-09; the owner takes care of its licence). `follow.py`, `link.py` and the trial files are committed together then. On the deploy, restart the page server (`verify-serve`) right after the pull and before the next `act-build`: a unit drawn by this version is given blue boxes on the understanding that its page notes the first visit, and the old server does not.

**When.** `scripts/act_build.sh` runs `follow-build` after `act-build`, for the same days (yesterday and the 7 before, or a `--day`/`--back` given by hand), with its own limit (`VBB_FOLLOW_MAX_TIME`, default 75m; the step itself begins no unit, recording or gap after 60 minutes, begins no recording once 8 GB were fetched in the run (every byte read counts, also of a recording then left out or cut short), and leaves out a recording over 4 GB). These limits are per facility: each facility in `VBB_ACT_FACILITIES` gets its own run. A failure adds a line to `FAILED`.

**What it does.** For each unit of those days with a readable `frozen.json`, no `follow.json`, and nobody who has opened its page or answered it yet (a unit drawn before this version is never given blue boxes: the page did not note first visits then, so it may have been opened unnoted): it reads the day's activities and file links (the reads `act-build` makes) and every board track file the day's activities are played from; rebuilds each clip part's red boxes, which must equal the frozen ones (else that part gets no blue box: the record or the track file changed since the draw) and the trial's (the page draws every listed track; the trial left out a listed track that was not on screen when the activity says it was seen, which can be a number from another tracker run, so where the two differ that part gets no blue box); downloads each recording it needs into `/tmp/act_follow` and deletes it when done (the folder is made mode 700, closed to every other account; one that is a link, belongs to another user or lies inside the page's root stops the run, and one run at a time holds it); and writes `follow.json` (read-only) beside `frozen.json`: per clip part, every moment fed with its kept box or none, plus counts. Before any recording it runs a drawn-clip self-test (a block followed forward and backward must stay boxed at 0.8 overlap on every frame); a follower that fails it stops the run (`FAILED`). It follows nothing while another program holds 500 MiB or more of GPU memory, or when that cannot be told, and checks again before each recording; either way the run ends with `FAILED`, so a morning without blue boxes is seen. A unit not finished (out of time or allowance, its records that could not be read, a recording that could not be fetched or opened, an error while following) gets no file and is tried on the next run, while nobody has opened or answered it; trouble in one unit does not stop the others, and anything but time or allowance still ends the run with `FAILED`. The run's first unit alone keeps what was followed when time or the allowance runs out (its other gaps counted as not followed), so one heavy unit cannot hold up the rest morning after morning. The scratch folder must hold nothing else; a signal from `timeout` cleans it up.

**What the page shows.** The first time a unit's page is served, `/act` notes the moment in `act_opened.json` beside `frozen.json`. It draws a unit's blue boxes only when `follow.json` was written before that first visit and before the unit's first answer (from `act_marks.log`), so no reviewer sees boxes appear halfway through a unit; a unit opened or answered first stays red only. A blue box is drawn for the fed moment nearest the playing time when within 0.3 s, and only where that moment kept a box. The page then shows a one-line note, the "box did not stay on one person" answer reads 框没有一直框住同一个人（红框或蓝框：空框、跟丢、跳到别人身上）, and the unit's results say whether any blue box was shown.

**Run it by hand** (after `act-build`, with the same root, token and facility):

```bash
export VBB_RUN_ROOT=/vmdata/vbb_eval/vbb_run_f5 VBB_RUN_TOKEN_FILE=$HOME/.config/vbb_reid_server/worker_f5.token
/home/dosomi/dev/vbb_reid_server/scripts/act_build.sh --day 2026-12-05
```

A unit's `follow.json` `counts` say what became of its gaps (followed, both runs hold, blue boxes, refused and why, left out and why). To follow a unit again, a person deletes its `follow.json` (only while nobody has opened or answered it: the page would not show the new one).

## Known gaps

- `vbb_contracts` is not merged: `machine_labels.md` is on its `claude/wonderful-hawking-vpm3va` branch, and it belongs to someone else.
- The app's composer lock still names an older nursery, because the vendored copy is updated by hand. A `composer install` on the host would silently revert it.
