// Undervisited Radar — Roblox breakout predictor (make.fun bounty
// u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
//
// Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
// /output/<id>.out. stdin is closed and stdout is not read; the program
// takes its input from the file and writes its answer to the file.
//
// Method: a logistic-regression ranker fitted on the 12 public practice
// snapshots (2325 eligible games, 68 breakouts). Features are the game's
// recent level (last day / median of last 7 days), its 14-day growth
// shape (log slopes, linear slope, last-7/first-7 growth, spike ratio,
// log-series noise), quality signals (favorites share, session length,
// age) and how much it still needs to reach 100k visits. New launches
// (<= 4 days old) get their own level/favorites terms because their
// 14-day series is mostly zeros. A week-type gate looks at the whole
// platform's drift: when total daily visits are flat-to-down AND the
// median game's last-7/first-7 ratio is below 1, the week looks like a
// no-breakout week and the program answers with an empty list (any pick
// on such a week scores 0). Otherwise it lists the games whose breakout
// probability exceeds 0.2, best first, at most 10.
//
// Deterministic: pure arithmetic, ties broken by game id. No network,
// no randomness, no dependencies. Runs in milliseconds.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.UVR_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.UVR_OUTPUT_DIR ?? '/output';

// Logistic weights fitted on the 12 practice snapshots (ridge lambda 1).
// Order matches FEATURES below; each feature is z-scored with MEANS/SDS.
const INTERCEPT = -6.033227389185421;
const FEATURES = [
  'logLastDay', 'logMed7', 'r7c', 'r7sq', 'r14c', 'relSlope7', 'fav',
  'logSess', 'logAge', 'logSpike', 'logGrowth', 'logNeed', 'noise',
  'isNew', 'newLastDay', 'newFav',
] as const;
const WEIGHTS = [
  1.5556473256888477, 0.32796723513605003, 1.4715892195753686,
  -0.2471468898057995, -0.5091539994882103, 0.9903180625899545,
  0.25971494870742223, 0.5158238886229582, -0.305507112088851,
  -0.8071565419818566, 0.7758763051470643, 0.11673202881100855,
  -2.3950298024856465, 0.3909280304339829, 0.38616646611769684,
  0.14859864646972748,
];
const MEANS = [
  4.727516067341359, 4.084460925793641, 0.07586434324797628,
  0.029721953325872557, 0.09546997926700009, 0.08584114479103584,
  0.0523256063504468, 2.45946315859219, 3.5727746340272803,
  0.6072122929080058, 0.5766976221604064, 11.446982157075968,
  0.3658056638149438, 0.12731182795698925, 0.739440983812983,
  0.006589531512922754,
];
const SDS = [
  1.5710085786189376, 1.9268975857252753, 0.1548113521335747,
  0.0475670684008164, 0.144617846766001, 0.22763002522153516,
  0.029315632385092414, 0.6191803817418217, 1.5817431155028097,
  0.38624038628797186, 0.9103611978360302, 0.07147674885333805,
  0.410796452272619, 0.33332195610135823, 1.9706495986035093,
  0.020405007578216713,
];

const PICK_THRESHOLD = 0.2;
const MAX_PICKS = 10;
// Week gate: a week where nothing breaks out drifts down platform-wide.
const GATE_AGG = 1.08;
const GATE_MEDIAN = 0.95;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function mean(a: number[]): number {
  let s = 0;
  for (const v of a) s += v;
  return a.length === 0 ? 0 : s / a.length;
}

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

// Slope of log(d + 1) against the day index (least squares).
function logSlope(arr: number[]): number {
  const m = arr.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < m; i++) {
    const y = Math.log(arr[i] + 1);
    sx += i; sy += y; sxx += i * i; sxy += i * y;
  }
  const den = m * sxx - sx * sx;
  return den === 0 ? 0 : (m * sxy - sx * sy) / den;
}

// Slope of d against the day index (least squares).
function linSlope(arr: number[]): number {
  const m = arr.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < m; i++) {
    sx += i; sy += arr[i]; sxx += i * i; sxy += i * arr[i];
  }
  const den = m * sxx - sx * sx;
  return den === 0 ? 0 : (m * sxy - sx * sy) / den;
}

function features(g: Game): Record<string, number> {
  const d = g.daily_visits;
  const n = d.length;
  const last7 = mean(d.slice(-7));
  const first7 = mean(d.slice(0, Math.min(7, n)));
  const lastDay = d[n - 1] ?? 0;
  const r7 = logSlope(d.slice(-7));
  const r14 = logSlope(d);
  const s7 = linSlope(d.slice(-7));
  const mx = Math.max(...d);
  const sorted7 = [...d.slice(-7)].sort((a, b) => a - b);
  const med7 = sorted7[Math.floor(sorted7.length / 2)] ?? 0;

  // Noise of the log series around its own trend (last 7 days): smooth,
  // steadily growing games have low noise; spike and launch games high.
  const lg = d.slice(-7).map((x) => Math.log(x + 1));
  const m7 = mean(lg);
  let sxx = 0, sxy = 0;
  for (let i = 0; i < lg.length; i++) {
    const c = i - (lg.length - 1) / 2;
    sxx += c * c;
    sxy += c * (lg[i] - m7);
  }
  const b = sxx === 0 ? 0 : sxy / sxx;
  const a0 = m7 - b * (lg.length - 1) / 2;
  let ss = 0;
  for (let i = 0; i < lg.length; i++) ss += (lg[i] - (a0 + b * i)) ** 2;
  const noise = Math.sqrt(ss / Math.max(1, lg.length));

  const isNew = g.days_since_release <= 4 ? 1 : 0;
  const spike = mx / Math.max(1, last7);
  const fav = Math.min(g.favorites / Math.max(1, g.visits), 0.15);
  const sess = clamp(g.avg_session_min, 1, 40);
  const r7c = clamp(r7, -0.1, 0.35);

  return {
    logLastDay: Math.log(lastDay + 1),
    logMed7: Math.log(med7 + 1),
    r7c,
    r7sq: r7c * r7c,
    r14c: clamp(r14, -0.1, 0.35),
    relSlope7: s7 / Math.max(1, last7),
    fav,
    logSess: Math.log(sess),
    logAge: Math.log(Math.max(1, g.days_since_release)),
    logSpike: Math.log(clamp(spike, 1e-9, 4)),
    logGrowth: clamp(Math.log(last7 / Math.max(1, first7)), -1, 2),
    logNeed: Math.log(Math.max(1, 100000 - g.visits)),
    noise: Math.min(noise, 1.2),
    isNew,
    newLastDay: isNew * Math.log(lastDay + 1),
    newFav: isNew * fav,
  };
}

function breakoutProbability(f: Record<string, number>): number {
  let z = INTERCEPT;
  for (let j = 0; j < FEATURES.length; j++) {
    z += WEIGHTS[j] * ((f[FEATURES[j]] - MEANS[j]) / SDS[j]);
  }
  const c = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-c));
}

// Platform drift: aggregate daily visits (all games) last 7 vs first 7,
// and the median game's own last-7/first-7 ratio.
function weekGate(games: Game[]): boolean {
  const tot = new Array(14).fill(0);
  for (const g of games) {
    g.daily_visits.forEach((v, i) => {
      if (i < 14) tot[i] += v;
    });
  }
  const first = mean(tot.slice(0, 7));
  const last = mean(tot.slice(-7));
  const aggAll = first > 0 ? last / first : 1;
  const ratios = games
    .map((g) => {
      const f = mean(g.daily_visits.slice(0, 7));
      const l = mean(g.daily_visits.slice(-7));
      return f > 0 ? l / f : 1;
    })
    .sort((a, b) => a - b);
  const medRatio = ratios[Math.floor(ratios.length / 2)] ?? 1;
  return aggAll < GATE_AGG && medRatio < GATE_MEDIAN;
}

function main(): void {
  const files = readdirSync(INPUT_DIR).filter((f) => f.endsWith('.in')).sort();
  if (files.length === 0) throw new Error(`no .in file in ${INPUT_DIR}`);
  const file = files[0];
  const id = file.slice(0, -3);
  const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
  const games: Game[] = snapshot.games ?? [];

  const noBreakoutWeek = weekGate(games);

  const scored = games
    .filter((g) => g.visits < 25000)
    .map((g) => ({ id: String(g.id), p: breakoutProbability(features(g)) }))
    .sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  const ranked = noBreakoutWeek
    ? []
    : scored.filter((s) => s.p > PICK_THRESHOLD).slice(0, MAX_PICKS).map((s) => s.id);

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, `${id}.out`), `${JSON.stringify({ ranked })}\n`);
}

main();
