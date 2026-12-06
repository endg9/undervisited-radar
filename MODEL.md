# MODEL.md — Undervisited Radar (final)

## Contract (verified against the competition kit)

- Entry reads the snapshot file `/input/<id>.in`, writes the answer file
  `/output/<id>.out` as JSON `{"ranked": [...]}` (at most 10 ids).
  Stdin is closed and stdout is not read by the grader; `main.py` also
  accepts `python3 main.py <input> [<output>]` and, for local runs,
  stdin → stdout.
- Snapshot: `{"snapshot_date": "YYYY-MM-DD", "games": [...]}`,
  240–340 games. Each game has exactly 8 fields: `id` ("g"+digits),
  `name`, `creator`, `visits` (total), `favorites` (≤ visits),
  `avg_session_min` (minutes, ≤ 1 decimal), `days_since_release` (≥ 1),
  `daily_visits` (14 integers ≥ 0, oldest first). A game released fewer
  than 14 days before the snapshot has 0 for each day before its release,
  and its `visits` is the sum of its 14 daily counts.
- Eligible: `visits` < 25,000. Breakout: eligible and
  `visits` + visits over the next 30 days ≥ 100,000.
- Score (per week): DCG-style. A pick at rank i earns 1/log2(i+1) when it
  is a breakout; the sum is divided by the same weights summed over
  max(#picks, #breakouts capped at 10). Empty list scores 1 when nothing
  broke out, else 0. Bars: 0.2 / 0.4 / 0.6 on breakout weeks, 1.0 on
  no-breakout weeks.

## Model

A logistic regression on 39 features, fitted on all 2,325 eligible games
of the 12 public practice snapshots (68 breakouts). L2 = 5.0 (stronger
than the round-1 fit: on 68 positives, heavier shrinkage generalises
better — leave-one-week-out mean rose from 0.496 at L2 = 0.5 to 0.540
at L2 = 5.0 on the old feature set). Weights, means, sds and bias are
hard-coded in `main.py`; the program is deterministic and uses only the
Python standard library.

### Features (all on the NONZERO segment of the daily series)

The days before a game's release are zeros and must not enter any fit:
they inflate slopes and wreck R². So every trend feature is computed over
the nonzero days only.

| Feature | Meaning |
|---|---|
| `s_nz7` / `r_nz7` | log-linear slope / R² over the last ≤ 7 nonzero days |
| `s_nzA` | log-linear slope over all nonzero days |
| `growth_nz` | log(mean last-3 nonzero / mean first-3 nonzero) |
| `fade` | mean last-3 nonzero / max nonzero day |
| `log_L3` | log1p(mean last-3 nonzero days) — recent level |
| `proj_nz` | log1p(projected 30-day visits / visits still needed to reach 100k), projecting the recent growth rate (clipped to −5%/+15% a day) forward 30 days |
| `flat_nz` | same projection at zero growth |
| `fav_s` | favorites share shrunk towards a 6% prior: (fav+30)/(visits+500) — a raw ratio is meaningless on a few hundred visits |
| `sess` | average session length, minutes, capped at 40 |
| `log_age`, `old61` | log1p(days since release); 1 when age > 60 (no game older than 60 broke out in practice) |
| `m` | number of nonzero days (capped at 14) |
| `rel_vel` | recent level / 14-day mean level |
| `young_high` | 1 when age ≤ 3 and recent level ≥ 500/day |
| `dsp` | days since the peak day (capped at 13) |
| `maxshare`, `spike_old` | biggest day's share of the 14-day total; the latter only for full-history games |
| `last1_ratio`, `last_up` | last day / recent level; last day / mean of the two before it |
| `s_sq` | squared recent slope (the slope effect is an inverted U) |
| `old_bump` | Gaussian bump on the recent slope centred at 0.15 log/day, for full-history games only |
| `young_slope`, `old_slope`, `old`, `young` | slope split by young / established games |
| `drift` | the week's platform drift itself (last-day / first-day total daily visits over all games) — lets the intercept shift by regime |
| `q_s`, `q_growth`, `q_relvel`, `q_proj`, `q_fav`, `q_sess`, `q_logL3` | quiet-week interactions: each base feature × 1[drift < 1.35]. Quiet breakouts do not look like viral-week breakouts (fitted quiet deltas: slope −0.43, relative velocity −0.31, projection +0.23), so the model gets its own quiet-week weights instead of one global slope |
| `up_thr`, `down_thr` | thresholded up/down share over the nonzero days: a step counts only on a meaningful move (≥ 2 visits AND ≥ 10%). At 0–4 visits/day a 1-visit wobble is pure noise, so the raw up-day share is not used (this is the §3.6 fix: `last_up` stays in the model, `up_thr` carries the robust signal, weight +0.42) |
| `rel_vel7` | 7-day / 14-day relative velocity (recent level over the last 7 nonzero days vs the 14-day mean) |
| `last3_share` | last-3-days share of all nonzero traffic |
| `above_mean7` | share of the last ≤ 7 nonzero days at or above their mean (sustained vs one-day-driven) |

### What the practice data actually showed

- Breakouts are not the fastest growers. Old games with a 0.12–0.20
  log/day slope broke out 37% of the time; faster ones were usually a
  one-day spike (flat ~100/day, one 2,000–6,000 day, then declining) that
  crashed the next day — hence `old_bump` + `s_sq` + `spike_old`.
- A breakout's next 30 days deliver ~170–500× its snapshot daily level;
  a non-breakout delivers ~25× (roughly flat). The 100k line is
  razor-thin: near-misses with 50–100× exist, so the ranking can never be
  perfect.
- Young launches (age 1–5) are lottery tickets: high recent level with a
  flat-or-rising short history breaks out sometimes; one whose last 3 days
  are under 60% of its peak never broke out in practice.
- Games older than 60 days never broke out (0/868); games with a recent
  level above ~1,500/day never broke out either (they are fading giants).
- ~9% of breakouts are flat at the snapshot and only start rising later
  ("late risers") — unpredictable from the snapshot; they cap the
  achievable precision.
- Platform drift (total daily visits, last day / first day, over all
  games) separates the weeks cleanly: no-breakout weeks 0.93–0.99,
  quiet weeks 1.17–1.22, normal weeks 1.39–1.61, viral weeks 1.78–2.42.
- **Quiet weeks were the failure mode.** In leave-one-week-out the old
  model scored 0.239 mean on quiet weeks (1/3 passing the 0.4 bar):
  the true breakouts ranked 4th and 10th-or-worse while faster-looking
  non-breakouts took the top slots — a ranking failure, not a
  length-policy failure (the chosen lists were already short, k = 2–4).
  Quiet breakouts grow more steadily and less steeply than viral-week
  ones, so a single global slope weight misranks them. The Dec-6 round
  fixes this with the regime features above (drift + quiet
  interactions) and the thresholded consistency features: LOSO quiet
  mean 0.239 → 0.565, 3/3 passing. Leave-one-KIND-out (train on 3
  kinds, test on the 4th) confirms it generalises across regimes:
  held-out quiet 0.490 (old model 0.317), normal 0.479 (0.478), viral
  0.567 (0.510). Duplicating quiet-week training rows ×3 was tried
  and hurt (LOSO 0.522) — dropped. Extra generic interactions
  (slope × velocity, slope × favorites, …) were tried and hurt the
  combined model (0.546) — dropped. Extra quiet length-policy caps /
  minimum-probability thresholds never bound (the expected-score
  policy already picks short lists in quiet weeks) — not shipped.

### Output-length policy (the confidence gate)

1. **Abstain:** drift < 1.08 → output `[]`. Any pick scores 0 on a
   no-breakout week; an empty list scores 1.
2. **Expected-score length:** with calibrated probabilities p_i and an
   estimated breakout count T̂ (average of Σp_i and the drift regression
   T̂ ≈ −11.08 + 11.66·drift), choose k ∈ [1, 10] maximising
   Σ_{i≤k} p_i·w_i / Σ_{i≤max(k, min(T̂,10))} w_i, w_i = 1/log2(i+1).
   Quiet weeks get short lists (2–4), viral weeks get the full 10.
3. **Viral floor:** drift ≥ 1.70 → always output 10.

## Validation (leave-one-week-out, official checker)

Fitted on 11 weeks, tested on the held-out week, ×12; score = the kit's
official checker, bar 0.4 on practice weeks. Round-2 model (39 features,
L2 = 5.0; the round-1 numbers are in parentheses):

| Week | True breakouts | Score | P@5 | Verdict |
|---|---|---|---|---|
| p01 (quiet) | 2 | 0.613 (0.390) | 0.20 | pass (was fail) |
| p02 (quiet) | 2 | 0.613 (0.246) | 0.20 | pass (was fail) |
| p03 (quiet) | 3 | 0.469 (0.704) | 0.20 | pass |
| p04 (normal) | 5 | 0.454 (0.562) | 0.40 | pass |
| p05 (normal) | 4 | 0.521 (0.546) | 0.60 | pass |
| p06 (normal) | 7 | 0.491 (0.378) | 0.40 | pass (was fail) |
| p07 (viral) | 15 | 0.637 (0.628) | 0.80 | pass |
| p08 (viral) | 14 | 0.858 (0.789) | 1.00 | pass |
| p09 (viral) | 16 | 0.618 (0.687) | 0.60 | pass |
| p10–p12 (none) | 0 | 1.000 | — | pass (empty list) |

Mean score 0.690 over all 12 weeks (0.586 on breakout weeks, was
0.548), mean P@5 0.489 on breakout weeks (was 0.552 — P@5 fell
slightly while the DCG score rose: quiet weeks now output k = 2 with
the top pick correct, which scores 0.613 but can only put at most 1
true breakout in the top 5), 12/12 practice weeks pass the 0.4 bar
in LOSO (was 9/12).

The shipped full-fit model (fitted on all 12 weeks) scores, on the
official checker in-sample: ex1 1.0000, p01 0.6131, p02 0.6131,
p03 0.4693, p04 0.5087, p05 0.5667, p06 0.4996, p07 0.6371, p08 0.9306,
p09 0.8205, p10–p12 1.0000 — 13/13 pass, worst runtime 0.31 s/test
(cap 2 s), byte-identical output on repeat runs.

Pass rates at the hidden bars (breakout weeks only, LOSO): 9/9 at 0.2,
9/9 at 0.4 (was 6/9), 4/9 at 0.6 — the 0.4-bar improvement is the
round-2 gain; the 0.6 bar is unchanged. No-breakout weeks still 3/3
via the drift gate.

## Known weaknesses

- P@5 ≈ 0.49 (LOSO), not 0.90: late risers plus near-identical young
  launches put a ceiling on precision. The gate in the task brief
  (P@5 ≥ 0.90) is not reachable on this data; the honest reading is
  the bar-pass / expected-points picture above.
- The drift gate rests on a 12-sample gap (0.99 → 1.17). A hidden
  no-breakout week drifting above 1.08 would cost its 5 points, and a
  hidden quiet week drifting below 1.08 would cost its 6.
- The model was fitted on 68 positives; weights could shift with more
  data. Leave-one-KIND-out was run in the Dec-6 round (held-out quiet
  0.490, normal 0.479, viral 0.567) — a residual generalisation risk
  remains, and LOSO gains on 12 weeks may shrink on the 15 hidden
  breakout weeks.
- Python 3.13 (the grading runtime) was not available on this VM; the
  program is stdlib-only (`json`, `math`, `os`, `sys`) with no
  version-specific syntax, so the risk is low but untested (see README).
