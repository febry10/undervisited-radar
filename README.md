# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500, 15 paid
places). Python 3.13, stdlib only. Entrypoint: `main.py` at the repo root.

## Task

Read one snapshot JSON `{"snapshot_date", "games": [...]}` from
`/input/<id>.in` and write `{"ranked": [...]}` to `/output/<id>.out`: at most
10 ids of games with under 25,000 total visits, likeliest to reach 100,000
visits within the next 30 days, likeliest first. An empty list is a valid
answer (and the only passing answer on a week where nothing breaks out).
When `/input` does not exist (local testing only), the snapshot is read from
stdin and the answer is written to stdout.

## Approach

Fitted and validated on the kit's 12 public practice snapshots (3 quiet,
3 normal, 3 viral, 3 no-breakout weeks), with their true 30-day outcomes.

1. **Exponential extrapolation of the recent trajectory.** For each eligible
   game, estimate its 30-day visit gain as
   `G = L * ((1+r)^30 - 1) / r`, where
   - `L` is the median of the last 5 daily counts — a spike-resistant level
     (a single huge day is a spike that fades within days, not growth);
   - `r` is the Theil–Sen slope of log(daily visits) over the nonzero days,
     shrunk toward a 0.08/day prior when history is short;
   - new games (≤ 4 nonzero days) have no usable slope, so `r` uses a
     0.08/day prior and `L` is the mean of their nonzero days — a launch
     at ~1,000 visits/day is the only signal they carry.
   A breakout needs roughly +75k visits in 30 days (~2,500/day sustained),
   so `G` is compared against `need = 100,000 - visits`.
2. **Breakout probability.** A small logistic regression turns the
   prediction into P(breakout), using `log(G/need)`, the favorites ratio
   (shrunk toward 0.05 — small games' ratios are noisy), average session
   length, platform drift (2nd-week / 1st-week daily visits of established
   games: viral weeks drift up, quiet weeks drift down), the slope, a
   new-game flag, log level, new-game interactions, last-day vs level,
   recent acceleration, and **spike decay**: `log(last day / best of the
   last 3 days)`. A spike that peaked two days ago and is fading scores
   well below 0 on decay and is pushed down hard (its fitted weight is the
   second largest in the model); a genuine grower's last day sits at its
   recent peak. Weights were fitted offline on the practice data
   (IRLS logistic regression) and are embedded in `main.py` as constants.
3. **List construction.** Rank by probability; include games with
   P ≥ 0.16, at most 10. Output `[]` when the week looks like a no-breakout
   week: on a full snapshot, the total probability mass over all eligible
   games — the expected breakout count — is under 2.5, **or** no candidate
   reaches P ≥ 0.45 **and** fewer than two candidates reach P ≥ 0.20.
   A real breakout week almost always shows several plausible growers and
   a healthy total probability mass; a no-breakout week shows at most one
   fluky candidate (usually a new launch with good favorites/session
   numbers that fizzles) and its total mass stays low.

## What the data showed

- Sustained growers are the reliable signal: games at ≥ 600 visits/day
  with a log-slope ≥ 0.15 broke out 13/20 times in practice; at 300–600
  visits/day, 11/31.
- Favorites ratio and session length carry real staying-power signal
  (breakouts' median favorites ratio ≈ 0.06–0.09 vs ≈ 0.05 overall), but
  they are secondary to trajectory and level, and noisy for small games.
- About 15% of breakouts are unpredictable by design: flat games that
  start rising only after the snapshot, and a few new launches whose latent
  growth is invisible. The model accepts missing those.
- One-day spikes (e.g. a flat ~250/day game jumping to 7,498 on the last
  day) gained almost nothing in the following 30 days — hence the
  median-based level and the robust slope.

## Validation (leave-one-case-out, kit checker)

Mock-judged with the kit's checker on all 13 dev examples; see the
submission report for per-case scores. Leave-one-case-out on the 12
practice snapshots: mean nDCG 0.65, 10/12 cases at or above the 0.4 bar,
all 3 no-breakout weeks correctly answered with an empty list. Run
against the 13 dev examples with the final fitted weights, 11/13 pass
(mean score 0.69). The worked example (ex1) outputs exactly `["g114"]`.

Revision history: the first submitted version of this entry (mean nDCG
0.58, 8/12 LOCO) was reworked after a diagnostics pass over its weakest
practice cases — a fading spike had taken the top pick in one case, and
1–3-day launches were crowding out established growers. Adding the
spike-decay feature and the expected-count empty gate, then refitting,
produced the numbers above; the two cases that still fail (a quiet week
whose breakouts were a latent-growth launch and an undervalued steady
grower) are the kind the simulation makes partly invisible by design.

## Run

```sh
python3 main.py < snapshot.json   # local test: answer on stdout
```

The grader runs it per case with `/input/<id>.in` mounted and collects
`/output/<id>.out`. The input/output directories can be overridden with
the `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` environment variables
(the kit's local process driver passes the mounts that way); the
`/input` and `/output` paths remain the fallback. A malformed snapshot
(a non-object payload, or a missing/non-list `games` field) is answered
with an empty ranking instead of raising, so one bad input file can
never abort the whole batch run. Runtime is well under the 2 s cap
(~0.1 s per case); output is deterministic (ties broken by game id).
