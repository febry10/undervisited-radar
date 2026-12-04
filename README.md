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
   new-game flag, log level, new-game interactions, last-day vs level, and
   recent acceleration. Weights were fitted offline on the practice data
   (IRLS logistic regression) and are embedded in `main.py` as constants.
3. **List construction.** Rank by probability; include games with
   P ≥ 0.16, at most 10. Output `[]` when the week looks like a no-breakout
   week: no candidate reaches P ≥ 0.45 **and** fewer than two candidates
   reach P ≥ 0.20. A real breakout week almost always shows several
   plausible growers; a no-breakout week shows at most one fluky candidate
   (usually a new launch with good favorites/session numbers that fizzles).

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
practice snapshots: mean nDCG 0.58, 8/12 cases at or above the 0.4 bar,
all 3 no-breakout weeks correctly answered with an empty list. The
worked example (ex1) outputs exactly `["g114"]`.

## Run

```sh
python3 main.py < snapshot.json   # local test: answer on stdout
```

The grader runs it per case with `/input/<id>.in` mounted and collects
`/output/<id>.out`. Runtime is well under the 2 s cap (~0.1 s per case);
output is deterministic (ties broken by game id).
