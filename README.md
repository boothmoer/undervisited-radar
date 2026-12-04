# Undervisited Radar

A Roblox breakout predictor for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

The program reads one snapshot of Roblox game records from
`/input/<id>.in` and writes its ranked shortlist of the games most likely
to pass 100,000 visits within the next 30 days to `/output/<id>.out`
(JSON `{"ranked": [...]}`).

## Method

A logistic-regression ranker fitted on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts). Each game is scored from:

- **Recent level** — visits on the last day and the median of the last
  7 days.
- **Growth shape** — log-slopes of the 14-day daily-visits series,
  linear slope, last-7/first-7 growth, and the log-series noise around
  its trend (smooth steady growers score high; one-day spikes score low).
- **Quality signals** — favorites share, average session length, age.
- **Headroom** — how much the game still needs to reach 100,000 visits.
- **New launches** (≤ 4 days old) get their own level/favorites terms,
  since their 14-day series is mostly zeros.

A **week-type gate** looks at the whole platform's drift: when total
daily visits are flat-to-down and the median game's last-7/first-7 ratio
is below 1, the week looks like a no-breakout week and the program
answers with an empty list (any pick on such a week scores 0). Otherwise
it lists the games whose breakout probability exceeds 0.2, best first,
at most 10.

Deterministic (pure arithmetic, ties broken by game id), no network, no
randomness, no dependencies; runs in ~0.2 s per snapshot.

## Validation (kit checker, all 13 public examples)

| case | score | bar | result |
| ---- | ----- | --- | ------ |
| ex1  | 1.00  | 1   | pass   |
| p01  | 0.17  | 0.4 | fail (quiet week, 2 breakouts) |
| p02  | 0.17  | 0.4 | fail (quiet week, 2 breakouts) |
| p03  | 0.77  | 0.4 | pass   |
| p04  | 0.53  | 0.4 | pass   |
| p05  | 0.55  | 0.4 | pass   |
| p06  | 0.48  | 0.4 | pass   |
| p07  | 0.64  | 0.4 | pass   |
| p08  | 0.86  | 0.4 | pass   |
| p09  | 0.55  | 0.4 | pass   |
| p10  | 1.00  | 0.4 | pass (no-breakout week, empty list) |
| p11  | 1.00  | 0.4 | pass (no-breakout week, empty list) |
| p12  | 1.00  | 0.4 | pass (no-breakout week, empty list) |

11/13 pass, mean score 0.67. Two runs of the same snapshot produce
byte-identical output.

## Run

```sh
node main.ts   # reads /input/<id>.in, writes /output/<id>.out
```

`UVR_INPUT_DIR` / `UVR_OUTPUT_DIR` override the directories for local
testing. Node.js 22+ (type stripping) required.

## License

MIT
