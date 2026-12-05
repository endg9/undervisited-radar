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
# Expected number of breakouts from the drift, least-squares fit on the 12
# practice snapshots (T ~= -11.08 + 11.66 * drift).
T_DRIFT_A = -11.077709
T_DRIFT_B = 11.664841

# --- fitted model ----------------------------------------------------------
# Logistic regression (standardised features, L2 = 0.5) fitted on all 2,325
# eligible games of the 12 public practice snapshots (68 breakouts).
# Features are computed by _features() below, in this exact order.
FEATURES = [
    "s_nz7", "r_nz7", "s_nzA", "growth_nz", "fade", "log_L3", "proj_nz",
    "flat_nz", "fav_s", "sess", "log_age", "old61", "m", "rel_vel",
    "young_high", "dsp", "maxshare", "spike_old", "last1_ratio", "s_sq",
    "old_bump", "young_slope", "old_slope", "old", "young", "last_up",
]
WEIGHTS = [
    -0.334914, -0.06054, 0.615226, 0.654371, 0.371565, 0.677515,
    0.726771, -0.073009, 0.353318, 0.258298, 0.002493, -0.456281,
    0.11824, 0.404415, -0.003261, 0.13428, -0.057398, -0.4128,
    0.364686, -0.488626, 0.036297, -0.153291, -0.29929, 0.138385,
    -0.138385, -0.39217,
]
MEANS = [
    0.015292, 0.393415, 0.015986, 0.191909, 0.665732, 4.750243,
    0.266339, 0.089956, 0.053917, 13.879957, 3.651685, 0.373333,
    11.931613, 1.929504, 0.036129, 5.462796, 0.205903, 0.114601,
    1.009326, 0.023038, 0.10464, -0.001167, 0.016458, 0.743656,
    0.256344, 1.376806,
]
SDS = [
    0.151009, 0.329974, 0.100175, 0.820806, 0.223249, 1.56017,
    0.533637, 0.125605, 0.024218, 7.675152, 1.480906, 0.48369,
    4.02776, 2.310602, 0.186611, 4.712191, 0.183199, 0.122181,
    0.291322, 0.057748, 0.223097, 0.079249, 0.128394, 0.436614,
    0.436614, 3.286744,
]
BIAS = -4.959866958761657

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


def _features(game):
    """All features are computed on the NONZERO segment of the daily series:
    the days before a game's release are zeros and must not enter any fit
    (they inflate slopes and wreck R^2). Returns None when the game has no
    usable identity or total visits (eligibility cannot be verified).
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
    if not games:
        return 1.0
    n_days = 0
    totals = []
    for g in games:
        daily = _parse_daily(_lookup(g, DAILY_ALIASES))
        if daily:
            n_days = max(n_days, len(daily))
    if n_days == 0:
        return 1.0
    totals = [0.0] * n_days
    for g in games:
        daily = _parse_daily(_lookup(g, DAILY_ALIASES))
        for i, v in enumerate(daily):
            totals[i] += v
    if totals[0] <= 0 or totals[-1] <= 0:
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
        feat = _features(game)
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
