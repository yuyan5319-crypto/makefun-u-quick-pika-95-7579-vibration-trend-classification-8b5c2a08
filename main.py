"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the
matching .out file in MAKEFUN_OUTPUT_DIR.

Method (log10 amplitudes, everything scale-free):
  1. Drop low "floor" readings (inactive periods log a much lower floor
     level, separated from the active level by a clear gap in sorted logs).
  2. Drop isolated single-reading glitches (both neighbours disagree).
  3. Rules A/B: fewer than 15 active readings, or active span < 14 days,
     -> insufficient_data.
  4. Bin the cleaned active readings into 3-day bins and take the 75th
     percentile per bin: this tracks the upper operating level and is
     immune to floor contamination, daily cycles and stray low readings.
  5. Spike: one episode of bins elevated well above baseline that later
     returns toward baseline; a brief restart transient (few elevated
     readings, short elevation) does not count.  Step/rise: a
     constant-then-constant split of the bin levels; a flat post segment
     is a step, a post segment that keeps climbing is a sustained rise.
  6. Rule C: a clear departure with only 2-5 elevated readings at the very
     end, whose midpoint-to-end distance is under 7 days, is
     insufficient_data (a restart transient, a return to an earlier high
     regime, or a lone glitch does not trigger it).
  7. Onsets are refined on the raw cleaned readings: a least-squares
     split for steps, a walk back to the baseline departure for spikes,
     and for rises an envelope-threshold crossing, corrected by a line
     fit when the rise is slow and gradual.
"""

import json
import math
import os
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def _pct(sorted_vals, q):
    """Linear-interpolated percentile of an already sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _floor_split(y):
    """Return a boolean mask of active readings.

    The inactive floor is a cluster far below the active level: scanning
    the sorted log values from the bottom, the first gap of at least
    0.18 dex marks the split, provided the upper side really sits well
    above the lower cluster's centre.  With no such gap everything is
    active (e.g. a flat series with no inactive periods).
    """
    order = sorted(range(len(y)), key=lambda i: y[i])
    vals = [y[i] for i in order]
    active = [True] * len(y)
    for k in range(len(vals) - 1):
        gap = vals[k + 1] - vals[k]
        if gap >= 0.18 and k + 1 <= 0.7 * len(vals):
            lower_med = median(vals[:k + 1])
            if vals[k + 1] - lower_med >= 0.35:
                for i in order[:k + 1]:
                    active[i] = False
                break
    return active


def _remove_glitches(t, y):
    """Drop isolated single readings that disagree with both sides.

    A reading is a glitch when the median of up to three neighbours on
    each side (within 10 days) sits at least 0.30 dex away on both sides
    while the two sides agree with each other.  Step onsets and restart
    transients survive: their right-hand neighbours share the new level
    (step) or the transient spans several readings.
    """
    n = len(y)
    keep = [True] * n
    for i in range(n):
        left = [y[j] for j in range(max(0, i - 3), i)
                if t[i] - t[j] <= 10.0]
        right = [y[j] for j in range(i + 1, min(n, i + 4))
                 if t[j] - t[i] <= 10.0]
        if len(left) >= 2 and len(right) >= 2:
            lm = median(left)
            rm = median(right)
            if abs(lm - rm) < 0.30:
                if (y[i] - lm > 0.30 and y[i] - rm > 0.30) or \
                   (lm - y[i] > 0.30 and rm - y[i] > 0.30):
                    keep[i] = False
    return keep


def _bin_levels(t, y, width):
    """Non-overlapping time bins.

    Returns a list of (bin_index, centre, p75 level, count, t_first,
    t_last).  Empty bins are omitted; bin_index keeps time order so gaps
    do not create false adjacency.
    """
    if not t:
        return []
    t0 = t[0]
    buckets = {}
    for ti, yi in zip(t, y):
        b = int((ti - t0) // width)
        buckets.setdefault(b, []).append((ti, yi))
    out = []
    for b in sorted(buckets):
        pts = buckets[b]
        vals = sorted(yi for _, yi in pts)
        out.append((b, sum(ti for ti, _ in pts) / len(pts),
                    _pct(vals, 0.75), len(pts), pts[0][0], pts[-1][0]))
    return out


def _sigmas(t, y, width):
    """Noise scales (dex): sigma_raw from successive differences of the
    cleaned active readings, sigma_bin for bin levels from within-bin
    upper-half spreads divided by sqrt(bin size)."""
    diffs = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)
             if t[i + 1] - t[i] <= 3.0]
    sigma_raw = (median(diffs) / 0.954) if diffs else 0.05
    sigma_raw = min(0.25, max(0.01, sigma_raw))
    buckets = {}
    t0 = t[0]
    for ti, yi in zip(t, y):
        buckets.setdefault(int((ti - t0) // width), []).append(yi)
    sbs = []
    for vals in buckets.values():
        if len(vals) >= 3:
            sv = sorted(vals)
            sbs.append((_pct(sv, 0.90) - _pct(sv, 0.50)) / 1.28
                       / math.sqrt(len(vals)))
    sigma_bin = median(sbs) if sbs else sigma_raw / 2.0
    return sigma_raw, min(0.20, max(0.005, sigma_bin))


def _hampel_clean(levels, sigma_bin):
    """Replace isolated one-bin excursions (e.g. a restart transient that
    lands in a single bin) by the median of their neighbours.  A bin is
    only replaced when BOTH neighbours sit on the same side of it, so a
    genuine step edge (neighbours on opposite sides) is never touched."""
    out = list(levels)
    h = max(0.12, 4.0 * sigma_bin)
    for i in range(1, len(levels) - 1):
        lo = min(levels[i - 1], levels[i + 1])
        hi = max(levels[i - 1], levels[i + 1])
        mid = median([levels[i - 1], levels[i + 1]])
        if levels[i] - hi > h:
            out[i] = mid
        elif lo - levels[i] > h:
            out[i] = mid
    return out


def _const_split(levels):
    """Best constant-then-constant split of the bin levels (L2, prefix
    sums).  Returns (delta, k): post median minus pre median at split k."""
    B = len(levels)
    if B < 5:
        return None
    pre = [0.0]
    pre2 = [0.0]
    for v in levels:
        pre.append(pre[-1] + v)
        pre2.append(pre2[-1] + v * v)

    def cost(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = pre[b] - pre[a]
        q = pre2[b] - pre2[a]
        return max(0.0, q - s * s / m)

    best = None
    for k in range(2, B - 1):
        c = cost(0, k) + cost(k, B)
        if best is None or c < best[0]:
            best = (c, k)
    k = best[1]
    return median(levels[k:]) - median(levels[:k]), k


def _sse_split_onset(t, y, lo_t, hi_t):
    """Best two-mean split inside [lo_t, hi_t]; onset = midpoint of the
    bracketing readings.  Falls back to the window midpoint."""
    idx = [i for i in range(len(t)) if lo_t <= t[i] <= hi_t]
    if len(idx) < 4:
        return (lo_t + hi_t) / 2.0
    ys = [y[i] for i in idx]
    ts = [t[i] for i in idx]
    pre = [0.0]
    pre2 = [0.0]
    for v in ys:
        pre.append(pre[-1] + v)
        pre2.append(pre2[-1] + v * v)
    m = len(ys)
    best_k, best_cost = 2, None
    for k in range(2, m - 1):
        n1, n2 = k, m - k
        s1, s2 = pre[k], pre[m] - pre[k]
        q1, q2 = pre2[k], pre2[m] - pre2[k]
        cost = (q1 - s1 * s1 / n1) + (q2 - s2 * s2 / n2)
        if best_cost is None or cost < best_cost:
            best_cost, best_k = cost, k
    return (ts[best_k - 1] + ts[best_k]) / 2.0


def _rise_split(bins):
    """Best constant-then-line split of the bin levels.

    Prefix sums give O(1) constant and linear SSE per segment, so the
    scan is O(B).  Returns (k, slope) with k the first post-change bin
    index, or None when there are too few bins.
    """
    B = len(bins)
    if B < 7:
        return None
    T = [b[1] for b in bins]
    L = [b[2] for b in bins]
    n = B
    pT = [0.0]
    pT2 = [0.0]
    pL = [0.0]
    pL2 = [0.0]
    pTL = [0.0]
    for ti, li in zip(T, L):
        pT.append(pT[-1] + ti)
        pT2.append(pT2[-1] + ti * ti)
        pL.append(pL[-1] + li)
        pL2.append(pL2[-1] + li * li)
        pTL.append(pTL[-1] + ti * li)

    def const_cost(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = pL[b] - pL[a]
        q = pL2[b] - pL2[a]
        return max(0.0, q - s * s / m)

    def line_cost(a, b):
        m = b - a
        if m < 2:
            return const_cost(a, b)
        sx = pT[b] - pT[a]
        sy = pL[b] - pL[a]
        sxx = pT2[b] - pT2[a]
        sxy = pTL[b] - pTL[a]
        syy = pL2[b] - pL2[a]
        den = m * sxx - sx * sx
        if abs(den) < 1e-12:
            return const_cost(a, b)
        slope = (m * sxy - sx * sy) / den
        icept = (sy - slope * sx) / m
        sse = syy - 2 * icept * sy - 2 * slope * sxy \
            + m * icept * icept + 2 * icept * slope * sx \
            + slope * slope * sxx
        return max(0.0, sse)

    best = None
    for k in range(3, B - 3):
        cost = const_cost(0, k) + line_cost(k, B)
        if best is None or cost < best[0]:
            # slope of the post segment
            m = B - k
            sx = pT[B] - pT[k]
            sy = pL[B] - pL[k]
            sxx = pT2[B] - pT2[k]
            sxy = pTL[B] - pTL[k]
            den = m * sxx - sx * sx
            slope = (m * sxy - sx * sy) / den if abs(den) > 1e-12 else 0.0
            best = (cost, k, slope)
    return best


def _line_crossing(fine, clean, cross):
    """Crossing time of the least-squares line fitted to the bin levels
    from the crossing bin onward with the pre-change upper envelope
    (median of the pre bins plus 3/4 of their p90-p10 spread).  Returns
    None when the post segment does not rise."""
    pre = clean[:cross] if cross >= 4 else clean[:4]
    if len(pre) < 3 or cross >= len(clean) - 1:
        return None
    sp = sorted(pre)
    env = median(pre) + 0.75 * (_pct(sp, 0.90) - _pct(sp, 0.10))
    xs = [b[1] for b in fine[cross:]]
    ys = clean[cross:]
    m = len(xs)
    mx = sum(xs) / m
    my = sum(ys) / m
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    if slope <= 0:
        return None
    icept = my - slope * mx
    t = (env - icept) / slope
    if not (fine[0][4] <= t <= fine[cross][5]):
        # crossing must not precede the series or postdate the bin where
        # the departure was first seen
        if t > fine[cross][5]:
            return None
        t = max(t, fine[0][4])
    return t


def _gate_ok(ct, onset):
    """Confirmation: >=6 readings spanning >=10d before onset, >=7
    readings spanning >=14d at/after onset."""
    pre = [x for x in ct if x < onset]
    post = [x for x in ct if x >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0 or post[-1] - post[0] < 14.0:
        return False
    return True


def classify(ts, vs):
    y_all = [math.log10(v) for v in vs]
    n = len(ts)

    # ---- active readings (drop the low inactive floor) ----
    active = _floor_split(y_all)
    at = [ts[i] for i in range(n) if active[i]]
    ay = [y_all[i] for i in range(n) if active[i]]

    # ---- Rules A / B (glitches still count as active readings) ----
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # ---- glitch removal for level estimation ----
    keep = _remove_glitches(at, ay)
    ct = [at[i] for i in range(len(at)) if keep[i]]
    cy = [ay[i] for i in range(len(at)) if keep[i]]
    if len(ct) < 15:  # glitch purge ate too much; fall back to active set
        ct, cy = at, ay

    span = ct[-1] - ct[0]
    # fine bins stay narrow enough that a multi-day spike still fills
    # a good share of its bin even on a very long series
    fw = 3.0 if span <= 180 else max(3.0, min(7.0, span / 60.0))
    fine = _bin_levels(ct, cy, fw)
    if len(fine) < 3:
        return "no_change", None
    levels = [b[2] for b in fine]

    sigma_raw, sigma_bin = _sigmas(ct, cy, fw)
    thr_bin = max(0.07, 3.0 * sigma_bin)
    thr_raw = max(0.08, 3.0 * sigma_raw)

    # reference baseline: lower of the early-reading median and the
    # 25th percentile of bin levels (guards against a transient in the
    # first readings and against operating-level blocks)
    base = min(median(cy[:8]), _pct(sorted(levels), 0.25))

    # ---- spike: one elevated episode that later returns to baseline ----
    peak = max(levels)
    peak_delta = peak - base
    spike_onset = None
    if peak_delta >= max(0.08, 1.5 * thr_bin):
        hi = base + 0.6 * peak_delta
        lo_rec = base + 0.5 * peak_delta
        runs = []
        cur = None  # [first_list_idx, last_list_idx]
        last_elev_pos = -1
        for pos, b in enumerate(fine):
            if b[2] > hi:
                if cur is None:
                    cur = [pos, pos]
                elif b[1] - fine[last_elev_pos][1] <= 14.0:
                    cur[1] = pos
                else:
                    runs.append(tuple(cur))
                    cur = [pos, pos]
                last_elev_pos = pos
            else:
                if cur is not None:
                    runs.append(tuple(cur))
                    cur = None
        if cur is not None:
            runs.append(tuple(cur))
        if len(runs) == 1:
            a, b = runs[0]
            if b - a + 1 <= 0.4 * len(fine):
                et = [ct[k] for k in range(len(ct))
                      if fine[a][4] - 1e-9 <= ct[k] <= fine[b][5] + 1e-9
                      and cy[k] > base + 0.5 * peak_delta]
                rec = [lv for lv in levels[b + 1:] if lv <= lo_rec]
                # Genuine spike, not a brief restart transient: several
                # elevated readings, or a multi-day elevation.
                if rec and len(rec) >= 2 and len(et) >= 4 \
                        and et[-1] - et[0] >= 2.0 \
                        and (len(et) >= 6 or et[-1] - et[0] >= 5.0):
                    # onset: first reading that departs from baseline
                    # (quarter-peak threshold) and stays elevated
                    thr_q = base + 0.25 * peak_delta
                    first = None
                    for k in range(len(ct)):
                        if ct[k] >= fine[a][4] - 1e-9 \
                                and cy[k] > thr_q \
                                and median(cy[k:k + 3]) > thr_q:
                            first = k
                            break
                    if first is None:
                        first = min(k for k in range(len(ct))
                                    if cy[k] > base + 0.5 * peak_delta
                                    and ct[k] >= fine[a][4] - 1e-9)
                    # walk back to where the departure left the baseline:
                    # a ramping spike starts rising before any bin looks
                    # elevated, so the first clearly elevated reading is
                    # not the onset
                    near = base + 0.15 * peak_delta
                    while first > 0 and cy[first - 1] > near:
                        first -= 1
                    spike_onset = (ct[first - 1] + ct[first]) / 2.0 \
                        if first > 0 else ct[0]
    if spike_onset is not None:
        if _gate_ok(ct, spike_onset):
            return "spike_recovery", spike_onset
        return "insufficient_data", None

    # ---- step / rise ----
    clean = _hampel_clean(levels, sigma_bin)
    bend_c = median(clean[-3:])
    if bend_c - base < thr_bin:
        return _tail_or_no_change(at, ct, cy, base, thr_raw, fine)

    cs = _const_split(clean)
    if cs is None:
        return "no_change", None
    _delta, k = cs
    post_levels = clean[k:]
    # Rise or step?  Compare the post segment's level just after the
    # transition (skipping the first, often mixed, bin) with its level
    # at the end, using 3-bin medians: a step's plateau is flat within
    # bin noise, a rise keeps climbing.  A single 2-bin comparison is
    # too noisy: post-step bins scatter by ~0.05 dex.
    post_start = median(post_levels[1:4]) if len(post_levels) > 3 \
        else median(post_levels[:2])
    post_end = median(clean[-3:])
    is_rise = (post_end - post_start) > max(0.10, 0.75 * thr_bin)

    if is_rise:
        # onset: first bin that departs above the pre-change upper
        # envelope (p75 of the early bins) and stays above for two more
        # bins.  Operating levels can sit well above the median baseline,
        # so the envelope -- not the median -- is the reference.
        rs = _rise_split(fine)
        kr = rs[1] if rs is not None else k
        pre_n = min(max(3, kr), 10)
        base_hi = _pct(sorted(clean[:pre_n]), 0.75)
        thresh = base_hi + thr_bin
        cross = None
        for j in range(len(clean) - 2):
            if clean[j] > thresh and clean[j + 1] > thresh \
                    and clean[j + 2] > thresh:
                cross = j
                break
        if cross is None:
            first_t = fine[min(kr, len(fine) - 1)][4]
        else:
            first_t = fine[cross][4]
        j = next(i for i in range(len(ct)) if ct[i] >= first_t - 1e-9)
        onset = (ct[j - 1] + ct[j]) / 2.0 if j > 0 else ct[0]
        label = "sustained_rise"
        if cross is not None:
            # A slow linear rise crosses the envelope threshold days
            # after its true onset.  When a line fitted to the post
            # segment, crossed with the pre-change upper envelope,
            # lands much earlier than the threshold crossing, trust the
            # line: the rise was gradual, not abrupt.
            t_line = _line_crossing(fine, clean, cross)
            if t_line is not None and onset - t_line > 4.0:
                onset = t_line
    else:
        lo_t = fine[max(0, k - 2)][4]
        hi_t = fine[min(len(fine) - 1, k + 1)][5]
        onset = _sse_split_onset(ct, cy, lo_t, hi_t)
        label = "step_stable"

    if not _gate_ok(ct, onset):
        return _tail_or_no_change(at, ct, cy, base, thr_raw, fine)
    return label, onset


def _tail_or_no_change(at, ct, cy, base, thr_raw, fine):
    """No confirmed change found: check Rule C (unjudgeable tail), else
    no_change.  A restart transient, a return to an earlier high regime,
    or a lone glitch does not trigger Rule C."""
    # tail run: cleaned active readings at the end above base + thr_raw
    run = 0
    for k in range(len(ct) - 1, -1, -1):
        if cy[k] > base + thr_raw:
            run += 1
        else:
            break
    if 2 <= run <= 5:
        tail = cy[len(ct) - run:]
        # restart transient: tail decays back toward baseline at its end
        if tail[-1] <= base + 0.5 * thr_raw:
            return "no_change", None
        # return to an earlier high regime: some earlier fine bin sits at
        # about the tail level
        tail_lv = median(tail)
        earlier = [lv for _, _, lv, _, _, _ in fine[:-2]]
        if any(abs(lv - tail_lv) <= 0.5 * thr_raw for lv in earlier):
            return "no_change", None
        # Rule C timing, on the FULL active timestamps (glitches kept)
        first_tail_t = ct[len(ct) - run]
        idx = at.index(first_tail_t) if first_tail_t in at else None
        if idx is not None and idx > 0:
            mid = (at[idx - 1] + at[idx]) / 2.0
            if at[-1] - mid < 7.0:
                return "insufficient_data", None
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
