#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads ONE JSON snapshot of Roblox games and writes a ranked shortlist of
game ids: the eligible games (total visits < 25,000) most likely to pass
100,000 visits within the 30 days after the snapshot.

CONTRACT (make.fun program/v1, see RULES.txt in the competition kit):
  * input : the snapshot file, /input/<id>.in
            ({"snapshot_date": "YYYY-MM-DD", "games": [...]})
  * output: the answer file, /output/<id>.out, JSON {"ranked": [...]}
            (at most 10 ids, each an eligible game of this snapshot)
  * stdin is closed and stdout is not read by the grader.

Invocation (first match wins):
  1. `python3 main.py <input-path> [<output-path>]`
  2. a single *.in file under /input (writes /output/<id>.out)
  3. stdin -> stdout (local development only)

The program is offline and deterministic: the same input always produces
byte-identical output. Standard library only. See MODEL.md for the model,
its calibration on the 12 public practice snapshots, and its limits.
"""

import json
import math
import os
import sys

MAX_TOTAL_VISITS = 25_000
TOP_K = 10

# --- week classification ---------------------------------------------------
# Platform drift = total daily visits on the last day / first day, over ALL
# games of the snapshot. On the 12 practice snapshots this separates the
# weeks where nothing broke out (0.93-0.99) from weeks where games broke
# out (1.17-2.42) with a wide gap; the gate sits in the middle of it.
DRIFT_GATE = 1.08
# A drift at or above this means a viral week (11-18 breakouts in practice):
# always output the full shortlist of 10.
VIRAL_DRIFT = 1.70
# A drift below this means a quiet week (1.17-1.22 in practice): the
# quiet-interaction features (q_*) switch on, letting the model score
# quiet weeks with different slope/growth weights than viral weeks.
QUIET_DRIFT_HI = 1.35
# Training-mean drift, used only when _features() is called without a
# drift (offline analysis); the live path in rank_games() always passes
# the week's real drift.
DRIFT_MEAN = 1.4332986237061582
T_DRIFT_A = -11.077709
T_DRIFT_B = 11.664841

# --- fitted model ----------------------------------------------------------
# Logistic regression (standardised features, L2 = 5.0) fitted on all 2,325
# eligible games of the 12 public practice snapshots (68 breakouts).
# 39 features: the original 26 plus regime (drift / quiet-interaction)
# and thresholded-consistency features added in the Dec-6 improvement
# round (see MODEL.md). Features are computed by _features() below, in
# this exact order. _features() takes the week's platform drift so the
# quiet-interaction features can be computed; drift=None (offline
# analysis only) fills drift with its training mean and the quiet
# interactions with 0.
FEATURES = [
    "s_nz7", "r_nz7", "s_nzA", "growth_nz", "fade", "log_L3", "proj_nz",
    "flat_nz", "fav_s", "sess", "log_age", "old61", "m", "rel_vel",
    "young_high", "dsp", "maxshare", "spike_old", "last1_ratio", "s_sq",
    "old_bump", "young_slope", "old_slope", "old", "young", "last_up",
    "drift", "q_s", "q_growth", "q_relvel", "q_proj", "q_fav", "q_sess",
    "q_logL3", "up_thr", "down_thr", "rel_vel7", "last3_share",
    "above_mean7",
]
WEIGHTS = [
    -0.3076443807458645, -0.09273070889514222, 0.6153848304204224,
    0.41638839433077957, 0.5022145708460564, 0.9680988430211442,
    0.6996738341535942, -0.12005822937139349, 0.38438035419138017,
    0.39986988840960913, -0.08448816272746862, -0.6133818167069218,
    0.0028539616237028345, 0.5249414288386549, -0.02393712942140427,
    0.10158042293746816, 0.05499436503479124, -0.3894573605435502,
    0.26232332546432596, -0.3440783143610154, 0.025882724209255668,
    -0.15271082356513568, -0.2675748480123152, 0.19269837490089067,
    -0.19269837490089067, -0.35974115369992327, 0.3699278832302577,
    -0.4250109588227815, 0.1528910906242771, -0.31318014350124107,
    0.23101567090286013, -0.09226176025531048, -0.23983065184187352,
    -0.0365395113971988, 0.42201271052338474, 0.12394385712994524,
    -0.17367995876159956, -0.10186033310031548, -0.07334425770326342,
]
MEANS = [
    0.015291677008927886, 0.39341488790940793, 0.01598563820026616,
    0.19190933380787498, 0.6657320818703404, 4.750242819366396,
    0.26633935158705985, 0.08995649027969747, 0.05391700196049442,
    13.879956989247326, 3.6516849955654798, 0.37333333333333335,
    11.931612903225806, 1.9295042021614819, 0.03612903225806452,
    5.462795698924731, 0.20590270507484632, 0.11460058334631672,
    1.009325821820289, 0.023037635880906335, 0.10464031775337362,
    -0.0011667264890655872, 0.016458403497993473, 0.7436559139784946,
    0.2563440860215054, 1.376806479227382, 1.4332986237061582,
    -0.0050616436625344485, -0.012084266870073763, 0.9409419198081871,
    0.10687154754445852, 0.027508805188685592, 7.190193548387094,
    2.4557855902783583, 0.3117214314956237, 0.3241218685734798,
    1.1108199419050253, 0.35174475606993294, 0.44455709165387014,
]
SDS = [
    0.15100927287806187, 0.32997416352854947, 0.10017538114710006,
    0.8208057791468376, 0.22324936748710209, 1.5601697388941813,
    0.5336369168855796, 0.12560463410799072, 0.0242183638092732,
    7.675151527226806, 1.480906495544965, 0.4836895239257903,
    4.0277599340967605, 2.3106019832824987, 0.18661116066881106,
    4.712191090378182, 0.18319944135857952, 0.12218073617704699,
    0.2913216435901995, 0.05774821864194532, 0.22309735691764346,
    0.07924916366090146, 0.12839379129674006, 0.43661401212433715,
    0.43661401212433715, 3.2867439658674082, 0.4603449747275057,
    0.10483542513371742, 0.5053418913431474, 1.9151644128971717,
    0.35447451428025134, 0.03198143588231961, 8.926613499232952,
    2.617734929624511, 0.1804538716955183, 0.1777139646644588,
    0.29620782080906416, 0.2664281523962454, 0.14775699082974453,
]
BIAS = -5.8857822388254455

# DCG rank weights: a pick at rank i (1-based) earns 1 / log2(i + 1).
_RANK_W = [1.0 / math.log2(i + 2) for i in range(TOP_K)]


# ---------------------------------------------------------------------------
# Input normalisation (exact schema first, aliases only as fallback)
# ---------------------------------------------------------------------------

def _norm_key(key):
    return str(key).lower().replace("_", "").replace("-", "").replace(" ", "")


def _lookup(obj, aliases):
    if not isinstance(obj, dict):
        return None
    by_norm = {}
    for k, v in obj.items():
        by_norm.setdefault(_norm_key(k), v)
    for alias in aliases:
        if alias in by_norm and by_norm[alias] is not None:
            return by_norm[alias]
    return None


# Exact field names of the real snapshot, confirmed against the kit's
# practice snapshots (8 fields per game, 14 daily counts).
ID_ALIASES = ("id", "gameid", "placeid", "universeid")
TOTAL_ALIASES = ("visits", "totalvisits", "totalvisit", "visitcount",
                 "lifetimevisits")
FAVORITES_ALIASES = ("favorites", "favourites", "favoritecount",
                     "favouritecount", "favoritescount", "likes")
SESSION_ALIASES = ("avgsessionmin", "averagesessionlength", "sessionlength",
                   "avgsessionlength", "averagesession", "session",
                   "averagesessiontime", "sessiontime")
AGE_ALIASES = ("dayssincerelease", "agedays", "age", "daysold",
               "dayssincelaunch", "days")
DAILY_ALIASES = ("dailyvisits", "visitsdaily", "daily", "history",
                 "visithistory", "dailyvisit", "visits14d", "last14days",
                 "traffic", "visitsbyday", "dailyvisitcounts")


def _to_number(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace(",", "").replace("_", "")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _parse_daily(value):
    """Normalise the daily-visits field into a list of floats, oldest first.

    Accepted shapes: list of numbers; list of dicts with a visits-like
    value; dict of date/label -> visits (sorted by key, natural sort so
    day2 comes before day10). Anything else yields an empty list.
    """
    if value is None:
        return []
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            num = _to_number(v)
            if num is not None:
                items.append((str(k), num))
        items.sort(key=lambda kv: _natural_key(kv[0]))
        return [num for _, num in items]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            if isinstance(item, dict):
                num = None
                for alias in ("visits", "dailyvisits", "value", "count",
                              "totalvisits"):
                    hit = _lookup(item, (alias,))
                    if hit is not None:
                        num = _to_number(hit)
                        break
                if num is None:
                    for v in item.values():
                        num = _to_number(v)
                        if num is not None:
                            break
                if num is not None:
                    out.append(num)
            else:
                num = _to_number(item)
                if num is not None:
                    out.append(num)
        return out
    num = _to_number(value)
    return [num] if num is not None else []


def _natural_key(text):
    """Split a label into text/number chunks so day2 sorts before day10."""
    parts, buf, is_num = [], "", None
    for ch in text:
        digit = ch.isdigit()
        if is_num is None or digit == is_num:
            buf += ch
        else:
            parts.append((1, int(buf)) if is_num else (0, buf))
            buf, is_num = ch, digit
        is_num = digit
    if buf:
        parts.append((1, int(buf)) if is_num else (0, buf))
    return parts


def _extract_games(payload):
    if isinstance(payload, list):
        return [g for g in payload if isinstance(g, dict)]
    if isinstance(payload, dict):
        for key in ("games", "data", "snapshot", "results", "items",
                    "list", "entries", "places"):
            val = _lookup(payload, (key,))
            if isinstance(val, list):
                return [g for g in val if isinstance(g, dict)]
            if isinstance(val, dict):
                return [v for v in val.values() if isinstance(v, dict)]
        if any(isinstance(v, dict) for v in payload.values()):
            return [v for v in payload.values() if isinstance(v, dict)]
        return [payload]
    return []


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _ols(xs, ys):
    """Least-squares slope and R^2 of y on x. Returns (slope, r2)."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    sst = sum((y - my) ** 2 for y in ys)
    if sst == 0:
        return slope, 0.0
    sse = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    return slope, max(0.0, 1.0 - sse / sst)


def _features(game, drift=None):
    """All features are computed on the NONZERO segment of the daily series:
    the days before a game's release are zeros and must not enter any fit
    (they inflate slopes and wreck R^2). Returns None when the game has no
    usable identity or total visits (eligibility cannot be verified).
    `drift` is the week's platform drift (see _platform_drift); it feeds
    the regime features (drift itself + the quiet interactions q_*).
    """
    game_id = _lookup(game, ID_ALIASES)
    if game_id is None:
        return None
    total = _to_number(_lookup(game, TOTAL_ALIASES))
    if total is None or total <= 0:
        return None
    daily = [max(0.0, d) for d in _parse_daily(_lookup(game, DAILY_ALIASES))]
    n = len(daily)
    nz = [v for v in daily if v > 0]
    m = len(nz)
    if m == 0:
        return None
    age = _to_number(_lookup(game, AGE_ALIASES))
    if age is None:
        # No age field: infer from the length of the nonzero history.
        age = float(m)
    fav_raw = _to_number(_lookup(game, FAVORITES_ALIASES))
    fav_raw = fav_raw if fav_raw is not None else 0.0
    sess_raw = _to_number(_lookup(game, SESSION_ALIASES))
    sess = min(40.0, sess_raw) if sess_raw is not None else 0.0

    last3 = sum(nz[-3:]) / min(3, m)
    mean14 = sum(daily) / n if n else 0.0
    first3 = sum(nz[:3]) / min(3, m)

    k = min(7, m)
    if k >= 2:
        s_nz7, r_nz7 = _ols(list(range(k)),
                            [math.log1p(v) for v in nz[-k:]])
    else:
        s_nz7, r_nz7 = 0.0, 0.0
    if m >= 2:
        s_nzA, _r_nzA = _ols(list(range(m)), [math.log1p(v) for v in nz])
    else:
        s_nzA = 0.0

    growth_nz = math.log((last3 + 1.0) / (first3 + 1.0))
    fade = last3 / max(nz)
    need = 100000.0 - total
    # Projected 30-day visits if the recent (nonzero) growth rate holds,
    # growth clipped to [-5%, +15%] a day: the projection is what a breakout
    # has to clear (visits + 30 days >= 100,000).
    g = min(0.15, max(-0.05, s_nz7))
    if abs(g) < 1e-9:
        proj = last3 * 30.0
    else:
        proj = last3 * (1.0 + g) * (((1.0 + g) ** 30 - 1.0) / g)
    proj_nz = math.log1p(max(0.0, proj / max(1.0, need)))
    flat_nz = math.log1p(max(0.0, (last3 * 30.0) / max(1.0, need)))
    # Favorites share, shrunk towards a 6% prior: a raw ratio is meaningless
    # on a game with a few hundred visits.
    fav_s = (fav_raw + 30.0) / (total + 500.0)
    peak_i = max(range(n), key=lambda i: daily[i]) if n else 0
    dsp = float(min(13, (n - 1) - peak_i)) if n else 0.0
    maxshare = (max(daily) / sum(daily)) if n and sum(daily) > 0 else 0.0

    old = 1.0 if m == 14 else 0.0
    young = 1.0 if m < 14 else 0.0
    young_high = 1.0 if (age <= 3 and last3 >= 500) else 0.0
    last_up = (nz[-1] / (sum(nz[-3:-1]) / 2.0)) \
        if m >= 3 and sum(nz[-3:-1]) > 0 else 1.0

    # Thresholded up/down shares: a day counts as "up" only on a
    # meaningful rise (>= 2 visits AND >= 10%). At 0-4 visits/day a
    # 1-visit wobble is pure noise, so the raw up-day share is not used.
    if m >= 3:
        steps = m - 1
        ups = sum(1 for a, b in zip(nz[:-1], nz[1:])
                  if b - a >= 2 and b >= 1.10 * a)
        downs = sum(1 for a, b in zip(nz[:-1], nz[1:])
                    if a - b >= 2 and b <= 0.90 * a)
        up_thr = ups / steps
        down_thr = downs / steps
    else:
        up_thr, down_thr = 0.0, 0.0
    # 7-day / 14-day relative velocity and the last-3-days share of all
    # nonzero traffic: sustained risers keep most of their traffic
    # recent; one-day spikes do not.
    if m >= 7 and sum(daily) > 0:
        rel_vel7 = (sum(nz[-7:]) / 7.0) / (sum(daily) / n)
    else:
        rel_vel7 = 1.0
    last3_share = (sum(nz[-3:]) / sum(nz)) if nz and sum(nz) > 0 else 0.0
    if m >= 2:
        k7 = min(7, m)
        seg7 = nz[-k7:]
        mu7 = sum(seg7) / len(seg7)
        above_mean7 = sum(1 for v in seg7 if v >= mu7) / len(seg7)
    else:
        above_mean7 = 0.0
    # Regime features: the week's drift itself, plus quiet-week
    # interactions (q_* = feature x 1[drift < 1.35]). Quiet breakouts do
    # not look like viral-week breakouts — in quiet weeks the slope and
    # relative-velocity weights flip sign — so the model gets its own
    # quiet-week deltas instead of one global slope weight.
    if drift is None:
        drift_feat = DRIFT_MEAN
        q_s = q_growth = q_relvel = q_proj = 0.0
        q_fav = q_sess = q_logL3 = 0.0
    else:
        drift_feat = drift
        q = 1.0 if drift < QUIET_DRIFT_HI else 0.0
        q_s = s_nz7 * q
        q_growth = growth_nz * q
        q_relvel = (last3 / mean14 if mean14 > 0 else 0.0) * q
        q_proj = proj_nz * q
        q_fav = fav_s * q
        q_sess = sess * q
        q_logL3 = math.log1p(last3) * q  # log_L3, the recent level

    return {
        "id": str(game_id),
        "s_nz7": s_nz7, "r_nz7": r_nz7, "s_nzA": s_nzA,
        "growth_nz": growth_nz, "fade": fade,
        "log_L3": math.log1p(last3), "proj_nz": proj_nz,
        "flat_nz": flat_nz, "fav_s": fav_s, "sess": sess,
        "log_age": math.log1p(age),
        "old61": 1.0 if age > 60 else 0.0, "m": float(min(m, 14)),
        "rel_vel": last3 / mean14 if mean14 > 0 else 0.0,
        "young_high": young_high, "dsp": dsp, "maxshare": maxshare,
        "spike_old": maxshare * old,
        "last1_ratio": (daily[-1] / last3) if last3 > 0 else 0.0,
        "s_sq": s_nz7 * s_nz7,
        # Smooth bump on the recent slope for established games: in the
        # practice data, old games with a 0.12-0.20 log/day slope broke out
        # 37% of the time, while faster ones were usually one-day spikes
        # that crashed the next day.
        "old_bump": math.exp(-((s_nz7 - 0.15) / 0.08) ** 2) * old,
        "young_slope": s_nz7 * young, "old_slope": s_nz7 * old,
        "old": old, "young": young, "last_up": last_up,
        "drift": drift_feat, "q_s": q_s, "q_growth": q_growth,
        "q_relvel": q_relvel, "q_proj": q_proj, "q_fav": q_fav,
        "q_sess": q_sess, "q_logL3": q_logL3,
        "up_thr": up_thr, "down_thr": down_thr, "rel_vel7": rel_vel7,
        "last3_share": last3_share, "above_mean7": above_mean7,
    }


def _prob(feat):
    z = BIAS
    for name, w, mu, sd in zip(FEATURES, WEIGHTS, MEANS, SDS):
        z += w * (feat[name] - mu) / sd
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


# ---------------------------------------------------------------------------
# Ranking + output-length policy
# ---------------------------------------------------------------------------

def _platform_drift(games):
    """Total daily visits, last day / first day, over ALL games."""
    totals = []
    for game in games:
        daily = _parse_daily(_lookup(game, DAILY_ALIASES))
        if not daily:
            continue
        if len(daily) > len(totals):
            totals.extend([0.0] * (len(daily) - len(totals)))
        for i, v in enumerate(daily):
            totals[i] += v
    if len(totals) < 2 or totals[0] <= 0 or totals[-1] <= 0:
        return 1.0
    return totals[-1] / totals[0]


def rank_games(payload):
    """Return the ranked shortlist of game ids (at most TOP_K)."""
    games = _extract_games(payload)
    drift = _platform_drift(games)
    if drift < DRIFT_GATE:
        # A week where nothing breaks out: any pick scores 0, an empty
        # list scores 1. Abstain.
        return []
    scored = []
    for game in games:
        total = _to_number(_lookup(game, TOTAL_ALIASES))
        if total is None or total >= MAX_TOTAL_VISITS:
            continue
        feat = _features(game, drift)
        if feat is None:
            continue
        scored.append((_prob(feat), feat["id"]))
    if not scored:
        return []
    # Deterministic order: probability desc, then id asc as tie-break.
    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [p for p, _ in scored]
    t_sum = sum(probs)
    t_drift = max(0.0, T_DRIFT_A + T_DRIFT_B * drift)
    t_hat = 0.5 * t_sum + 0.5 * t_drift
    # Choose the output length that maximises the expected DCG score:
    # gain(k) = sum of p_i * w_i over the top k, divided by the ideal
    # denominator for max(k, estimated breakouts). Extra picks past the
    # true breakouts only dilute the score, so quiet weeks get short lists.
    best_k, best_e, cum = 0, 0.0, 0.0
    for k in range(1, min(TOP_K, len(scored)) + 1):
        cum += probs[k - 1] * _RANK_W[k - 1]
        denom_n = max(k, min(int(round(t_hat)), TOP_K))
        denom = sum(_RANK_W[:denom_n])
        expected = cum / denom if denom else 0.0
        if expected > best_e:
            best_e, best_k = expected, k
    if drift >= VIRAL_DRIFT:
        best_k = max(best_k, min(TOP_K, len(scored)))
    return [game_id for _p, game_id in scored[:best_k]]


# ---------------------------------------------------------------------------
# Entry point: file in / file out (argv or /input mount, stdin fallback)
# ---------------------------------------------------------------------------

def _resolve_paths(argv):
    """Return (input_path, output_path) or (None, None) for stdin/stdout."""
    if len(argv) >= 2:
        in_path = argv[1]
        out_path = argv[2] if len(argv) >= 3 else None
        return in_path, out_path
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(
            name for name in os.listdir(in_dir) if name.endswith(".in"))
    except OSError:
        names = []
    if len(names) == 1:
        stem = names[0][:-3]
        return (os.path.join(in_dir, names[0]),
                os.path.join(out_dir, stem + ".out"))
    if len(names) > 1:
        # Several cases mounted: take the first, deterministically.
        stem = names[0][:-3]
        return (os.path.join(in_dir, names[0]),
                os.path.join(out_dir, stem + ".out"))
    return None, None


def main(argv=None):
    argv = list(sys.argv) if argv is None else argv
    in_path, out_path = _resolve_paths(argv)
    try:
        if in_path is not None:
            with open(in_path, "r", encoding="utf-8") as fh:
                raw = fh.read()
        else:
            raw = sys.stdin.read()
    except OSError as exc:
        print(f"error: cannot read input: {exc}", file=sys.stderr)
        return 2
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"error: invalid JSON on input: {exc}", file=sys.stderr)
        return 2
    answer = json.dumps({"ranked": rank_games(payload)}) + "\n"
    try:
        if out_path is not None:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(answer)
        else:
            sys.stdout.write(answer)
    except OSError as exc:
        print(f"error: cannot write output: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
