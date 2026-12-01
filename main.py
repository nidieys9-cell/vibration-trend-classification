#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads .in files (UTF-8 JSON lines with keys timestamps/values) from
MAKEFUN_INPUT_DIR (default /input) and writes matching .out files
(keys label/onset_time) to MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log10 amplitude space, so multiplicative changes are additive):
  1. Drop low "floor" readings logged during inactive periods (absolute
     threshold, with a log-gap fallback for very low baselines).
  2. Drop isolated sensor glitches (a reading far from both neighbours).
  3. Apply rules A/B (too few active readings / too short an active span)
     -> insufficient_data.
  4. Estimate the baseline level from the earliest part of the series
     (a low quantile of the running median over the first third of the
     span, cross-checked against the overall low quantile and the first
     readings), so an early change cannot masquerade as the baseline.
  5. If the end of the series stays elevated: a changepoint scan fits a
     step model (flat then flat) and an anchored quadratic rise model
     (flat then a curve through the baseline) at every candidate onset
     and keeps the better fit; the scan's boundary is the onset.
  6. Else look for a spike (elevation that recovers) on a half-day
     binned series, then for a tail-only departure of 2-5 readings
     (rule C) -> insufficient_data.
  7. Otherwise no_change.

Only the Python standard library is used. No randomness, no I/O outside
the input/output directories, so repeated runs are byte-identical.
"""

import json
import math
import os
import sys

FLOOR_ABS = 0.15          # inactive floor readings sit below this value
FLOOR_GAP_DEX = 0.3       # log gap used by the low-baseline fallback
FLOOR_SPLIT_MIN = 0.12    # a fallback split must sit at or above this value
MIN_ACTIVE = 15           # rule A
MIN_SPAN_DAYS = 14.0      # rule B
MIN_ONSET_READINGS = 6    # readings strictly before onset
RM_WIN = 7                # running-median window (readings)


# ---------------------------------------------------------------- helpers

def _median(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return a[m]
    return 0.5 * (a[m - 1] + a[m])


def _quantile(a, q):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
    if n == 1:
        return a[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    f = pos - lo
    return a[lo] * (1.0 - f) + a[hi] * f


def _runmed(y, w=RM_WIN):
    n = len(y)
    h = w // 2
    out = []
    for i in range(n):
        lo = i - h
        if lo < 0:
            lo = 0
        hi = i + h + 1
        if hi > n:
            hi = n
        out.append(_median(y[lo:hi]))
    return out


def _level_at(t, y, t0, half=2.0, k=5):
    """Median level of readings near time t0 (time window, else nearest k)."""
    vals = [y[i] for i in range(len(t)) if abs(t[i] - t0) <= half]
    if len(vals) < 3:
        # nearest k readings by time
        idx = sorted(range(len(t)), key=lambda i: abs(t[i] - t0))[:k]
        vals = [y[i] for i in idx]
    return _median(vals)


def _dbg(*a):
    if os.environ.get("M_DEBUG"):
        print("[dbg]", *a, file=sys.stderr)


def _clamp_onset(x, t0, t1):
    if x < t0:
        return t0
    if x > t1:
        return t1
    return x


# ---------------------------------------------------------------- cleaning

def _floor_flags(v):
    """True for readings that look like active (non-floor) measurements."""
    n = len(v)
    act = [x >= FLOOR_ABS for x in v]
    if sum(act) >= MIN_ACTIVE:
        return act
    # Too few readings above the absolute floor: maybe the whole series
    # runs on a very low baseline. Split on the largest log gap instead,
    # but only when the low cluster really looks like floor values and
    # the split sits above the floor value range (an internal gap inside
    # the floor cluster must not masquerade as the split).
    logs = sorted(math.log10(x) for x in v if x > 0)
    if len(logs) >= 2:
        bg, bi = 0.0, -1
        for i in range(len(logs) - 1):
            g = logs[i + 1] - logs[i]
            if g > bg:
                bg, bi = g, i
        if bg >= FLOOR_GAP_DEX and bi >= 0:
            thr = 10.0 ** (0.5 * (logs[bi] + logs[bi + 1]))
            low_med = 10.0 ** _median(logs[:bi + 1])
            if thr >= FLOOR_SPLIT_MIN and low_med < 0.08:
                return [x >= thr for x in v]
    # No clean log-gap split. If no reading even reaches the
    # absolute floor threshold, the whole series is floor values:
    # a genuine baseline never runs below 0.28 (floor values cap
    # at 0.12), so there are no active readings at all.
    if max(v) < FLOOR_ABS:
        return [False] * n
    return [True] * n


def _glitch_keep(y):
    """Keep every reading except isolated single-reading outliers.

    A reading is a glitch when both neighbouring sides agree with each
    other but the reading itself is far from them. At a real step edge
    the two sides disagree, so steps/spikes/rises survive.
    """
    n = len(y)
    keep = [True] * n
    for i in range(n):
        left = y[max(0, i - 3):i]
        right = y[i + 1:i + 4]
        if len(left) >= 2 and len(right) >= 2:
            lm, rm = _median(left), _median(right)
            if abs(lm - rm) < 0.15 and abs(y[i] - 0.5 * (lm + rm)) > 0.40:
                keep[i] = False
        elif len(left) >= 3:
            if abs(y[i] - _median(left)) > 0.60:
                keep[i] = False
        elif len(right) >= 3:
            if abs(y[i] - _median(right)) > 0.60:
                keep[i] = False
    return keep


def _bin_dense(t, y):
    """Bin into 1-day bins when sampling is denser than ~1 reading/day.

    With dense sampling a 7-reading running median spans minutes, so
    daily/weekly cycles leak into it; 1-day bins restore a ~7-day
    running-median window and keep the onset error under a day.
    Returns (times, values, binned_flag).
    """
    n = len(t)
    if n < 8:
        return t, y, False
    gaps = sorted(t[i + 1] - t[i] for i in range(n - 1))
    med_gap = gaps[len(gaps) // 2]
    if med_gap >= 0.5:
        return t, y, False
    bins = {}
    for ti, yi in zip(t, y):
        b = int(ti // 1.0)
        bins.setdefault(b, []).append((ti, yi))
    keys = sorted(bins)
    tb = []
    yb = []
    for k in keys:
        pts = bins[k]
        tb.append(_median([p[0] for p in pts]))
        yb.append(_median([p[1] for p in pts]))
    return tb, yb, True


def _bin_half_day(t, y):
    """Bin into 0.5-day bins (median time/value) for spike detection.

    A short spike is only a couple of 1-day bins wide, so the coarse
    series can hide it; half-day bins keep multi-day structure visible
    while still smoothing dense sampling. Sparse series are nearly
    unchanged (at most one reading per bin).
    """
    bins = {}
    for ti, yi in zip(t, y):
        b = int(ti // 0.5)
        bins.setdefault(b, []).append((ti, yi))
    keys = sorted(bins)
    tb = []
    yb = []
    for k in keys:
        pts = bins[k]
        tb.append(_median([p[0] for p in pts]))
        yb.append(_median([p[1] for p in pts]))
    return tb, yb


# ---------------------------------------------------------------- changepoint scan

RISE_MARGIN = 0.85   # a rise must beat the step model's SSE by this factor
E_END_FLOOR = 0.05     # smallest end elevation that counts as persistent


def _scan_change(tc, rm, l0, s_rm, cand=None):
    """Fit step vs anchored-quadratic-rise models at every onset.

    For each candidate boundary i (onset between tc[i-1] and tc[i]):
      step model: pre segment at the anchor level, post segment at
        the end plateau.
      rise model: pre segment at the anchor level, post segment
        y = anchor + b*u + c*u^2 with u = t - tc[i] (anchored at the
        baseline, so the fit reads the departure's start, not a
        mid-rise slope extrapolated back).
    The anchor is the median of the last 4 pre readings: the level
    the series is at when the change begins. A pre-segment mean is
    dragged down by an early low block (or up by a restart
    transient) and then the rise looks as if it started early.
    The boundary score is the winning model's post-segment SSE plus
    a pre penalty in two parts. First, a count of pre readings
    sitting further than max(0.05, 3*s_rm, 0.25*D) from the anchor,
    at 0.01 each, where D is the total departure: the threshold
    scales with D so an earlier operating level (up to ~0.18 dex
    away) does not count when the departure is large. Second, a
    swallowed-change penalty: walk back from the boundary over the
    trailing run of readings sitting above the first half of the
    pre segment's mean level plus a tolerance (max(0.12, 0.30*D)),
    and charge the squared excess. A late boundary swallows the
    change into the pre segment, so its trailing readings sit at
    the new level while the first half is still at baseline; a
    recovered spike or a recurring operating level does not, because
    the trailing readings are back at baseline (spike) or within
    tolerance (operating level). A plain SSE of the pre segment
    against one anchor level cannot do this job: the anchor jumps
    between operating levels, so it punishes true onsets for the
    series' own bimodality, and a robust scale of the pre segment
    inflates itself on a swallowed step and lets it through.
    The rise/step comparison uses post-segment SSE only (the pre
    part is common to both).
    A rise model is only accepted when its fitted curve actually
    gains at least 40% of the departure over the post span and is
    still rising at the end: a drift-plus-step fits a quadratic that
    flattens to match the plateau, while a real rise (linear,
    accelerating, two-stage, or slowing) is still climbing.
    Returns (kind, onset, index) for the best-scoring model, or None
    when no candidate satisfies the confirmation counts. cand
    optionally restricts the candidate index range (used for the
    refinement pass on long series). Post fits use prefix sums; the
    pre count is O(n) per candidate, so long series are thinned
    first (see _scan_change_full).
    """
    n = len(tc)
    if n < 13:
        return None
    end_level = _median(rm[-7:])
    # prefix sums of t^k and t^k * y for k = 0..4, plus y and y^2
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pt3 = [0.0] * (n + 1)
    pt4 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    pt2y = [0.0] * (n + 1)
    for i in range(n):
        ti = tc[i]
        yi = rm[i]
        t2 = ti * ti
        pt[i + 1] = pt[i] + ti
        pt2[i + 1] = pt2[i] + t2
        pt3[i + 1] = pt3[i] + t2 * ti
        pt4[i + 1] = pt4[i] + t2 * t2
        py[i + 1] = py[i] + yi
        py2[i + 1] = py2[i] + yi * yi
        pty[i + 1] = pty[i] + ti * yi
        pt2y[i + 1] = pt2y[i] + t2 * yi

    lo_i, hi_i = cand if cand is not None else (0, n)
    best = None  # (score, kind, onset, index)
    t_start = tc[0]
    t_end = tc[-1]
    for i in range(max(1, lo_i), min(n, hi_i)):
        m_post = n - i
        if i < 6 or m_post < 7:
            continue
        if tc[i - 1] - t_start < 10.0 or t_end - tc[i] < 14.0:
            continue
        anchor = _median(rm[max(0, i - 4):i])
        # --- pre penalty 1: count pre readings far from the anchor.
        thr = max(0.05, 3.0 * s_rm, 0.25 * (end_level - l0))
        n_out = 0
        for j in range(i):
            if abs(rm[j] - anchor) > thr:
                n_out += 1
        sse_pre = 0.010 * n_out
        # --- pre penalty 2: trailing run of pre readings sitting
        # above the first half's mean level plus tolerance. A late
        # boundary swallows the change, so its trailing readings
        # sit at the new level; a recovered spike or an operating
        # level leaves the trailing readings at baseline / within
        # tolerance. Walk back only over the elevated trailing run
        # (a dip back to baseline stops it), and charge the squared
        # excess over the tolerance line.
        half = max(1, i // 2)
        first_mean = sum(rm[:half]) / half
        base = first_mean + max(0.12, 0.30 * (end_level - l0))
        j = i - 1
        while j >= 0 and rm[j] > base:
            d = rm[j] - base
            sse_pre += d * d
            j -= 1
        # --- step model post SSE (end plateau level)
        sse_step_post = ((py2[n] - py2[i])
                         - 2.0 * end_level * (py[n] - py[i])
                         + m_post * end_level * end_level)
        # --- rise model post SSE: fit y = anchor + b*u + c*u^2
        t0 = tc[i]
        m = m_post
        st = pt[n] - pt[i]
        st2 = pt2[n] - pt2[i]
        st3 = pt3[n] - pt3[i]
        st4 = pt4[n] - pt4[i]
        sy = py[n] - py[i]
        sy2 = py2[n] - py2[i]
        sty = pty[n] - pty[i]
        st2y = pt2y[n] - pt2y[i]
        su = st - m * t0
        su2 = st2 - 2.0 * t0 * st + m * t0 * t0
        su3 = st3 - 3.0 * t0 * st2 + 3.0 * t0 * t0 * st - m * t0 ** 3
        su4 = (st4 - 4.0 * t0 * st3 + 6.0 * t0 * t0 * st2
               - 4.0 * t0 ** 3 * st + m * t0 ** 4)
        suy = sty - t0 * sy
        su2y = st2y - 2.0 * t0 * sty + t0 * t0 * sy
        # z = y - anchor over the post segment
        szz = sy2 - 2.0 * anchor * sy + m * anchor * anchor
        suz = suy - anchor * su
        su2z = su2y - anchor * su2
        sse_rise_post = None
        b = c = None
        det = su2 * su4 - su3 * su3
        if su2 > 0 and abs(det) > 1e-12 * (su2 * su4 + 1e-30):
            b = (su4 * suz - su3 * su2z) / det
            c = (su2 * su2z - su3 * suz) / det
            sse_rise_post = szz - b * suz - c * su2z
        elif su2 > 0:
            b = suz / su2
            c = 0.0
            sse_rise_post = szz - b * suz
        if sse_rise_post is None or sse_rise_post < 0.0:
            if sse_rise_post is not None and sse_rise_post > -1e-9:
                sse_rise_post = 0.0
            else:
                continue
        # --- compare on the post segment (the pre part is common);
        # the rise must beat the step by a clear margin (it has one
        # extra parameter), must actually gain over the post span, and
        # must still be rising at the end: a drift-plus-step fits a
        # quadratic that flattens to match the plateau, while a real
        # rise (linear, accelerating, two-stage, or slowing) is still
        # climbing at the end.
        rise_gain = None
        slope_end = None
        if b is not None:
            u_end = t_end - t0
            rise_gain = b * u_end + c * u_end * u_end
            slope_end = b + 2.0 * c * u_end
        gain_ok = (rise_gain is not None
                   and rise_gain >= 0.4 * (end_level - anchor)
                   and slope_end is not None and rise_gain > 0
                   and slope_end >= 0.35 * rise_gain / max(1.0, t_end - t0))
        if gain_ok and sse_rise_post < RISE_MARGIN * sse_step_post:
            kind = "sustained_rise"
            score = sse_pre + sse_rise_post
        else:
            kind = "step_stable"
            score = sse_pre + sse_step_post
        onset = 0.5 * (tc[i - 1] + tc[i])
        if best is None or score < best[0]:
            best = (score, kind, onset, i)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _rescan_rise_onset(tc, rm, l0):
    """Re-scan a sustained rise's onset with the anchor fixed at the
    global baseline l0. The main scan's local anchor (the median of
    the last 4 pre readings) jumps between operating levels, so the
    boundary it picks is noisy: an early boundary's curve can start
    from an elevated anchor and still fit, and a late boundary's
    pre penalty is measured against an elevated anchor too. With
    the anchor fixed at the baseline, the pre segment's SSE against
    l0 penalises a late boundary (its early-rise readings sit above
    the baseline), and an early boundary's anchored curve must rise
    from the baseline immediately, so the flat stretch before the
    true onset costs real SSE. The fit is the same anchored
    quadratic as the scan's rise model, scored by total SSE
    (pre vs l0 plus post). The pre term counts only the squared
    excess of a pre reading above l0 + 0.10 dex: recurring
    operating levels sit up to ~0.18 dex above the low baseline,
    and counting their full deviation would make the score grow
    with the number of high-block readings in the pre segment and
    bias the boundary early (a longer pre segment holds more of
    them); the 0.10 dex allowance keeps that bias small while
    still charging a pre segment that has genuinely left the
    baseline. Returns (onset, index) or None.
    """
    n = len(tc)
    if n < 13:
        return None
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pt3 = [0.0] * (n + 1)
    pt4 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    pt2y = [0.0] * (n + 1)
    for i in range(n):
        ti = tc[i]
        yi = rm[i]
        t2 = ti * ti
        pt[i + 1] = pt[i] + ti
        pt2[i + 1] = pt2[i] + t2
        pt3[i + 1] = pt3[i] + t2 * ti
        pt4[i + 1] = pt4[i] + t2 * t2
        py[i + 1] = py[i] + yi
        py2[i + 1] = py2[i] + yi * yi
        pty[i + 1] = pty[i] + ti * yi
        pt2y[i + 1] = pt2y[i] + t2 * yi
    best = None  # (score, onset, index)
    t_start = tc[0]
    t_end = tc[-1]
    for i in range(1, n):
        m_post = n - i
        if i < 6 or m_post < 7:
            continue
        if tc[i - 1] - t_start < 10.0 or t_end - tc[i] < 14.0:
            continue
        sse_pre = 0.0
        for j in range(i):
            d = abs(rm[j] - l0) - 0.10
            if d > 0.0:
                sse_pre += d * d
        t0 = tc[i]
        m = m_post
        st = pt[n] - pt[i]
        st2 = pt2[n] - pt2[i]
        st3 = pt3[n] - pt3[i]
        st4 = pt4[n] - pt4[i]
        sy = py[n] - py[i]
        sy2 = py2[n] - py2[i]
        sty = pty[n] - pty[i]
        st2y = pt2y[n] - pt2y[i]
        su = st - m * t0
        su2 = st2 - 2.0 * t0 * st + m * t0 * t0
        su3 = st3 - 3.0 * t0 * st2 + 3.0 * t0 * t0 * st - m * t0 ** 3
        su4 = (st4 - 4.0 * t0 * st3 + 6.0 * t0 * t0 * st2
               - 4.0 * t0 ** 3 * st + m * t0 ** 4)
        suy = sty - t0 * sy
        su2y = st2y - 2.0 * t0 * sty + t0 * t0 * sy
        szz = sy2 - 2.0 * l0 * sy + m * l0 * l0
        suz = suy - l0 * su
        su2z = su2y - l0 * su2
        sse_rise_post = None
        det = su2 * su4 - su3 * su3
        if su2 > 0 and abs(det) > 1e-12 * (su2 * su4 + 1e-30):
            b = (su4 * suz - su3 * su2z) / det
            c = (su2 * su2z - su3 * suz) / det
            sse_rise_post = szz - b * suz - c * su2z
        elif su2 > 0:
            b = suz / su2
            sse_rise_post = szz - b * suz
        if sse_rise_post is None or sse_rise_post < 0.0:
            if sse_rise_post is not None and sse_rise_post > -1e-9:
                sse_rise_post = 0.0
            else:
                continue
        score = sse_pre + sse_rise_post
        if best is None or score < best[0]:
            best = (score, 0.5 * (tc[i - 1] + tc[i]), i)
    if best is None:
        return None
    return best[1], best[2]


def _shape_g(name, f):
    if name == "linear":
        return f
    if name == "accel":
        return f ** 1.5
    return math.log1p(2.0 * f) / math.log1p(2.0)  # slowing


_SHAPES = ("linear", "accel", "slowing")


def _fit_shape_onset(tc, series, l0, cand=None, shapes=None):
    """Fit the rise shape family at every candidate onset.

    For each candidate boundary i (onset between tc[i-1] and tc[i])
    and each shape g in {linear, accel, slowing}, fit the amplitude
    D by least squares on the post segment (y = l0 + D*g) and score
    by total SSE: the post fit plus a pre term charging the squared
    excess of pre readings above l0 + 0.10 dex (recurring operating
    levels sit up to ~0.18 dex above the low baseline, so the
    allowance keeps them from dragging the boundary early). The
    shapes match the rise forms in the brief (linear, accelerating,
    two-stage -- which is linear in slope -- and slowing), so the
    fit reads the departure's start off the whole curve instead of
    extrapolating a local slope. Returns (onset, index, shape) or
    None. cand optionally restricts the candidate index range (used
    for the refinement pass on long series); shapes optionally
    restricts the shape family (refinement reuses the coarse pass's
    winning shape). The pre term uses prefix sums, so it is O(1)
    per candidate.
    """
    n = len(tc)
    if n < 13:
        return None
    pre_pen = [0.0] * (n + 1)
    for j in range(n):
        d = abs(series[j] - l0) - 0.10
        pre_pen[j + 1] = pre_pen[j] + (d * d if d > 0.0 else 0.0)
    lo_i, hi_i = cand if cand is not None else (0, n)
    names = shapes if shapes is not None else _SHAPES
    best = None  # (score, onset, index, shape)
    t_start = tc[0]
    t_end = tc[-1]
    for i in range(max(1, lo_i), min(n, hi_i)):
        m_post = n - i
        if i < 6 or m_post < 7:
            continue
        if tc[i - 1] - t_start < 10.0 or t_end - tc[i] < 14.0:
            continue
        sse_pre = pre_pen[i]
        L = t_end - tc[i]
        if L <= 0:
            continue
        for name in names:
            sg = sgy = sse0 = 0.0
            for j in range(i, n):
                g = _shape_g(name, (tc[j] - tc[i]) / L)
                z = series[j] - l0
                sg += g * g
                sgy += g * z
                sse0 += z * z
            if sg <= 0:
                continue
            D = sgy / sg
            if D <= 0:
                continue
            score = sse_pre + sse0 - D * sgy
            if best is None or score < best[0]:
                best = (score, 0.5 * (tc[i - 1] + tc[i]), i, name)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _fit_shape_onset_full(tc, series, l0):
    """Shape fit with thinning for very long series, then refine."""
    n = len(tc)
    if n <= 400:
        return _fit_shape_onset(tc, series, l0)
    k = (n + 399) // 400
    idx = list(range(0, n, k))
    tcs = [tc[j] for j in idx]
    srs = [series[j] for j in idx]
    r = _fit_shape_onset(tcs, srs, l0)
    if r is None:
        return None
    j = idx[r[1]]
    lo = max(0, j - 2 * k)
    hi = min(n, j + 2 * k + 1)
    r2 = _fit_shape_onset(tc, series, l0, cand=(lo, hi),
                           shapes=(r[2],))
    if r2 is None:
        return r
    return r2


def _scan_change_full(tc, rm, l0, s_rm):
    """Scan with thinning for very long series, then refine."""
    n = len(tc)
    if n <= 400:
        return _scan_change(tc, rm, l0, s_rm)
    k = (n + 399) // 400
    idx = list(range(0, n, k))
    tcs = [tc[j] for j in idx]
    rms = [rm[j] for j in idx]
    r = _scan_change(tcs, rms, l0, s_rm)
    if r is None:
        return None
    j = idx[r[2]]
    lo = max(0, j - 2 * k)
    hi = min(n, j + 2 * k + 1)
    r2 = _scan_change(tc, rm, l0, s_rm, cand=(lo, hi))
    if r2 is None:
        return r
    return r2


# ---------------------------------------------------------------- onset finders

def _step_onset(t, y, pre, post, hi_idx):
    """Onset of a step/spike: midway crossing, walked back to the 25% level.

    Anchored at hi_idx (the persistent 70% crossing) so a restart
    transient at the start of the series cannot be mistaken for the
    transition. The walk-back to the 25% level puts the onset near where
    the transition begins, even for a finite ramp.
    """
    thr_mid = pre + 0.5 * (post - pre)
    thr_lo = pre + 0.25 * (post - pre)
    n = len(t)
    a = min(hi_idx, n - 1)
    if y[a] < thr_mid:
        while a < n and not (y[a] >= thr_mid
                             and _median(y[a:a + 3]) >= thr_mid):
            a += 1
        if a >= n:
            return t[min(hi_idx, n - 1)]
    else:
        while a > 0 and y[a - 1] >= thr_mid:
            a -= 1
    while a > 0 and y[a - 1] > thr_lo:
        a -= 1
    if a == 0:
        return t[0]
    return 0.5 * (t[a - 1] + t[a])


def _rise_onset(t, y, l0, d_dex):
    """Onset of a sustained rise.

    Primary: fit a line to the low envelope (25th percentile over an
    11-reading window, which tracks the low operating level and ignores
    high-level blocks) across the mid-rise band, and extrapolate it
    back to the baseline. A threshold walk-back is biased late by the
    rise's own shape (a slow start stays below any threshold for a
    long time), while the line fit reads the rise's slope and projects
    it back to where the departure began.

    Fallback: walk back from the 70% crossing on a trailing median
    until the level is back at its own trailing level and near the
    global baseline (glob now 0.10*D, since the walk stops at the
    level where the rise has only just begun).
    """
    n = len(t)
    env = [_quantile(y[max(0, i - 5):min(n, i + 6)], 0.25)
           for i in range(n)]
    lo = l0 + 0.10 * d_dex
    hi = l0 + 0.70 * d_dex
    pts = [(t[i], env[i]) for i in range(n) if lo <= env[i] <= hi]
    if len(pts) >= 5:
        m = len(pts)
        sx = sum(p[0] for p in pts)
        sy = sum(p[1] for p in pts)
        sxx = sum(p[0] ** 2 for p in pts)
        sxy = sum(p[0] * p[1] for p in pts)
        den = m * sxx - sx * sx
        if den > 0:
            b = (m * sxy - sx * sy) / den
            if b > 0:
                a = (sy - b * sx) / m
                t0 = (l0 - a) / b
                if t[0] <= t0 <= pts[0][0]:
                    return t0
    # --- fallback walk-back on a trailing median
    tb = [_median(y[max(0, i - 6):i + 1]) for i in range(n)]
    bar = max(0.02, 0.03 * d_dex)
    glob = l0 + 0.10 * d_dex
    thr_hi = l0 + 0.7 * d_dex
    start = None
    for i in range(n):
        if tb[i] >= thr_hi and _median(tb[i:i + 5]) >= thr_hi:
            start = i
            break
    if start is None:
        start = n - 1
    consec = 0
    i = start
    while i > MIN_ONSET_READINGS:
        base = _median(tb[max(0, i - 4):i])
        if tb[i] <= base + bar and tb[i] <= glob:
            consec += 1
            if consec >= 2:
                j1 = min(i + 1, n - 1)
                j2 = min(i + 2, n - 1)
                return 0.5 * (t[j1] + t[j2])
        else:
            consec = 0
        i -= 1
    return t[max(MIN_ONSET_READINGS, i)]


# ---------------------------------------------------------------- classifier

def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None

    # --- floor split (rule A/B count active readings, glitches included)
    act = _floor_flags(v)
    ta_all = [t[i] for i in range(n) if act[i]]
    va_all = [v[i] for i in range(n) if act[i]]
    if len(ta_all) < MIN_ACTIVE:
        return "insufficient_data", None
    if ta_all[-1] - ta_all[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None

    # --- glitch removal (cleaned series for shape analysis)
    ya = [math.log10(x) for x in va_all]
    keep = _glitch_keep(ya)
    ta = [ta_all[i] for i in range(len(ta_all)) if keep[i]]
    y = [ya[i] for i in range(len(ya)) if keep[i]]
    if len(ta) < 7:
        ta, y = ta_all, ya
    if len(ta) < 7:
        return "insufficient_data", None

    # --- floor runs (for restart-transient tests), in original indices
    floor_runs = []  # (end_time, ) runs of >=3 consecutive floor readings
    i = 0
    while i < n:
        if not act[i]:
            j = i
            while j + 1 < n and not act[j + 1]:
                j += 1
            if j - i + 1 >= 3:
                floor_runs.append(t[j])
            i = j + 1
        else:
            i += 1

    def _after_floor_gap(ts, max_active_between=3):
        """True when ts starts within a few active readings after a floor run."""
        for end_t in floor_runs:
            if end_t < ts:
                between = sum(1 for x in ta_all if end_t < x < ts)
                if between <= max_active_between:
                    return True
        return False

    # --- coarse series (bin dense input so cycles stay smoothed)
    tc, yc, binned = _bin_dense(ta, y)
    nc = len(tc)
    span = tc[-1] - tc[0]
    rm = _runmed(yc)

    # --- baseline and noise. The baseline is the low operating level,
    # so it must be read from the earliest part of the series: a
    # first-half median or an overall low quantile both sit at the
    # post-change level when the change comes early (onset ~0.2*span).
    early_cut = tc[0] + 0.35 * span
    early_rm = [rm[i] for i in range(nc) if tc[i] <= early_cut]
    if len(early_rm) < 6:
        early_rm = rm[:max(6, nc // 3)]
    l0_a = _quantile(early_rm, 0.25)
    l0_b = _quantile(rm, 0.25)
    l0_c = _median(yc[:8])
    l0 = _median([l0_a, l0_b, l0_c])
    diffs = [abs(yc[i + 1] - yc[i]) for i in range(nc - 1)]
    s = 1.4826 * _median(diffs) / math.sqrt(2.0) if diffs else 0.02
    s = max(0.005, min(s, 0.15))
    s_rm = max(0.008, 0.4 * s)

    end_level = _median(yc[-7:])
    d_end = end_level - l0
    e_end = l0 + max(E_END_FLOOR, 4.0 * s_rm)
    _dbg("L0=%.3f end=%.3f D=%.3f e_end=%.3f s=%.3f nc=%d binned=%s"
         % (l0, end_level, d_end, e_end, s, nc, binned))

    peak = max(rm)
    peak_idx = rm.index(peak)
    peak_thr = l0 + max(0.15, 4.0 * s_rm)
    # A short (3-day) spike is diluted by a 7-reading running median, so
    # spike detection uses a 3-reading median instead.
    rm3 = _runmed(yc, 3)
    peak3 = max(rm3)
    peak3_idx = rm3.index(peak3)

    # --- spike series: half-day bins of the cleaned raw series. A
    # short spike is only a couple of 1-day bins wide, so the coarse
    # series can hide it; the spike check runs on this series.
    ts, ys = _bin_half_day(ta, y)
    ns = len(ts)
    rm3s = _runmed(ys, 3) if ns else []

    def _spike_check():
        """Return ('spike_recovery', onset) or None.

        Runs on the half-day spike series: a genuine multi-reading,
        multi-day elevation that peaks and then recovers toward the
        earlier baseline. Pre-onset counts use raw active readings,
        not binned points (a binned series can start a spike at
        index 5 while dozens of raw readings precede it).

        Tries candidate peaks (local maxima of the 3-reading median
        above the peak threshold) tallest first: the tallest bump in
        a series can be a restart transient, and a genuine spike
        sitting below it must still get its chance instead of the
        whole check giving up on the first candidate.
        """
        if ns < 7:
            return None
        cand = []
        for i in range(ns):
            if rm3s[i] < peak_thr:
                continue
            left = rm3s[i - 1] if i > 0 else -1e18
            right = rm3s[i + 1] if i + 1 < ns else -1e18
            if rm3s[i] >= left and rm3s[i] >= right:
                cand.append(i)
        cand.sort(key=lambda i: -rm3s[i])
        picked = []
        for i in cand:
            # Peaks of one bump sit days apart at most: two maxima
            # within a week of each other are the same elevation
            # walked from a slightly different peak, not a second
            # spike. (A genuine spike is a single elevation.)
            if all(abs(ts[i] - ts[j]) >= 7.0 for j in picked):
                picked.append(i)
            if len(picked) >= 5:
                break
        for pk_i in picked:
            r = _spike_at(pk_i)
            if r is not None:
                return r
        return None

    def _spike_at(pk_i):
        """Test one candidate peak (index into the half-day series)."""
        pk = rm3s[pk_i]
        half = l0 + 0.5 * (pk - l0)
        # Walk the elevation on the raw half-day bins (ys), not on
        # the 3-reading median: the median dilutes a short spike
        # (its above-half span shrinks to a bin or two when the
        # spike covers only a few bins), while the raw bins keep
        # its true width. Start from the highest raw bin near the
        # median peak. Glitches were already removed, and the
        # dip allowance below absorbs a noisy bin.
        pk_y = max(range(max(0, pk_i - 1), min(ns, pk_i + 2)),
                   key=lambda j: ys[j])
        lo = pk_y
        dips = 0
        while lo > 0:
            if ys[lo - 1] >= half:
                lo -= 1
                dips = 0
            elif dips < 2 and lo - 2 >= 0 and ys[lo - 2] >= half:
                lo -= 1
                dips += 1
            else:
                break
        hi = pk_y
        dips = 0
        while hi < ns - 1:
            if ys[hi + 1] >= half:
                hi += 1
                dips = 0
            elif dips < 2 and hi + 2 < ns and ys[hi + 2] >= half:
                hi += 1
                dips += 1
            else:
                break
        elev_n = hi - lo + 1
        elev_span = ts[hi] - ts[lo]
        # A genuine elevation is compact: its readings cluster
        # within a few days. Scattered high readings bridged by the
        # dip allowance can span weeks without ever forming a
        # multi-day elevation; require the median gap between
        # consecutive elevated bins to stay short.
        gaps = [ts[j + 1] - ts[j] for j in range(lo, hi)]
        med_gap = _median(gaps) if gaps else 0.0
        rec_thr = l0 + 0.4 * (pk - l0)
        rec_n = sum(1 for j in range(pk_i, ns) if rm3s[j] <= rec_thr)
        # Recovery must be real: the level after the peak has to dip
        # back close to the baseline, not just settle on a new plateau
        # (a step with overshoot "recovers" to its plateau instead).
        post = rm3s[pk_i + 2:]
        post_min = min(post) if len(post) >= 5 else None
        recovered = (end_level <= l0 + 0.6 * (pk - l0)
                     and post_min is not None
                     and post_min <= l0 + 0.45 * (pk - l0))
        n_pre_raw = sum(1 for x in ta_all if x < ts[lo])
        pre_ok = n_pre_raw >= MIN_ONSET_READINGS and (ts[lo] - ta_all[0]) >= 10.0
        # A restart transient peaks at its start and decays; a spike
        # rises to its peak. Only call it a transient when the peak
        # sits at the very start of the elevation (within 15% of its
        # length -- a fast-rising spike peaks a bin or two in) and the
        # elevation begins right after a restart (series start or a
        # floor gap).
        peak_pos = (pk_y - lo) / max(1, hi - lo)
        transient = (peak_pos < 0.15
                     and ((ts[lo] - ts[0]) < 4.0
                          or _after_floor_gap(ts[lo])))
        # Recurring operating levels also make repeated elevated runs;
        # a spike is a single elevation. Count distinct elevated runs
        # across the series and reject when there are two or more --
        # but only runs nearly as tall as the spike itself: a
        # recurring operating level sits at most ~0.18 dex above the
        # baseline while a genuine spike peaks at least ~0.26 dex
        # above it, so a run below 80% of the spike's height is an
        # operating level, not a second spike. A run at the very
        # start of the series is a restart transient, not a
        # recurrence either; so is a run that peaks at its very
        # start right after a floor gap.
        runs = 0
        j = 0
        run_thr = l0 + 0.8 * (pk - l0)
        while j < ns:
            if rm3s[j] >= half:
                k = j
                while k + 1 < ns and rm3s[k + 1] >= half:
                    k += 1
                if (ts[k] - ts[j] >= 2.0 and k - j + 1 >= 4
                        and max(rm3s[j:k + 1]) >= run_thr
                        and (ts[j] - ts[0]) >= 4.0):
                    rpk = max(range(j, k + 1), key=lambda m: rm3s[m])
                    rpos = (rpk - j) / max(1, k - j)
                    if not (rpos < 0.15 and _after_floor_gap(ts[j])):
                        runs += 1
                j = k + 1
            else:
                j += 1
        recurring = runs >= 2
        if (elev_n >= 3 and elev_span >= 0.9 and rec_n >= 3
                and med_gap <= 2.0
                and recovered and pre_ok and not transient
                and not recurring):
            onset = _step_onset(ts, ys, l0, pk, pk_y)
            if onset is None:
                onset = ts[lo]
            onset = _clamp_onset(onset, tc[0], tc[-1])
            return "spike_recovery", onset
        return None

    def _rule_c():
        """Rule C: a tail-only departure of 2-5 readings. Returns
        'insufficient_data', 'no_change' (small bump / restart
        transient / return to an earlier high regime), or None when
        the tail does not match the pattern. Checked before the
        persistent-elevation scan as well as after it: a late tail
        jump lifts the end level, so the scan would otherwise fit a
        rise from too early an onset and 'confirm' a change that has
        only 2-5 elevated readings behind it."""
        tail_thr = l0 + max(0.10, 4.0 * s_rm)
        tail = [i for i in range(max(0, nc - 8), nc) if yc[i] >= tail_thr]
        if len(tail) < 2:
            return None
        first_elev = tail[0]
        tail_count = sum(1 for i in range(first_elev, nc)
                         if yc[i] >= tail_thr)
        if not 2 <= tail_count <= 5:
            return None
        tail_level = _median([yc[i] for i in range(first_elev, nc)
                              if yc[i] >= tail_thr])
        # Sustained-elevation guard: a genuine small step whose post
        # level hovers near the tail threshold has only 2-5 of the
        # last 8 readings above it, but the elevation extends well
        # before that. Count readings near the tail level itself in
        # the last 20: if >=8 sit at the tail level, the departure is
        # sustained, not tail-only. (A recurring high operating level
        # below the tail level does not count.)
        near = sum(1 for i in range(max(0, nc - 20), nc)
                   if abs(yc[i] - tail_level)
                   <= max(0.08, 0.30 * (tail_level - l0)))
        if near >= 8:
            return None
        # Magnitude: a genuine rule-C departure lifts the tail
        # clearly above the level just before it. Flat series end
        # in a high operating phase or a cycle peak only ~0.1 dex
        # up, so require >= 0.14 dex against the preceding median.
        pre_tail = [yc[i] for i in range(max(0, first_elev - 5),
                                         first_elev)]
        if pre_tail and tail_level - _median(pre_tail) < 0.14:
            return "no_change"
        # exclusions: a restart transient (follows a floor gap and
        # decays) or a return to an earlier high regime.
        tail_vals = [yc[i] for i in range(first_elev, nc)
                     if yc[i] >= tail_thr]
        decaying = (len(tail_vals) >= 2
                    and tail_vals[-1] < tail_vals[0] - 0.08)
        transient = (_after_floor_gap(tc[first_elev])
                     and (tc[-1] - tc[first_elev]) < 4.0 and decaying)
        regime = False
        reg_tol_c = max(3.0 * s_rm, 0.30 * (tail_level - l0))
        reg_stab_c = max(0.04, 0.30 * (tail_level - l0))
        for j in range(0, max(0, first_elev - 5)):
            win = yc[j:j + 7]
            if len(win) >= 5 and abs(_median(win) - tail_level) < reg_tol_c:
                h = len(win) // 2
                if abs(_median(win[:h]) - _median(win[h:])) > reg_stab_c:
                    continue
                between = rm[j + 7:first_elev]
                if between and min(between) < l0 + 0.5 * (tail_level - l0):
                    regime = True
                    break
        if not transient and not regime:
            return "insufficient_data"
        return None

    # A spike recovers only partly, so its end level can still look
    # elevated: when the end sits well below the peak, check for a spike
    # before treating the end elevation as a step or a rise.
    if peak3 >= peak_thr and d_end < 0.65 * (peak3 - l0):
        spike = _spike_check()
        _dbg("spike-first check ->", spike)
        if spike is not None:
            return spike

    # Rule C before the persistent scan: a tail-only departure lifts
    # the end level and would otherwise be fitted as a rise.
    rc = _rule_c()
    if rc is not None:
        return rc, None

    # ================= persistent end elevation: step or sustained rise
    if end_level >= e_end:
        d = d_end
        scan = _scan_change_full(tc, rm, l0, s_rm)
        if scan is not None:
            kind, onset, s_idx = scan
            if kind == "sustained_rise":
                # Re-scan the onset with the anchor fixed at the
                # baseline (see _rescan_rise_onset): the scan's
                # local anchor makes the boundary noisy, and the
                # re-scan reads it off the baseline instead.
                scan_onset = onset
                rs = _rescan_rise_onset(tc, rm, l0)
                if rs is not None:
                    _dbg("rise onset rescanned %.2f -> %.2f"
                         % (onset, rs[0]))
                    onset, s_idx = rs
                # Shape-family fit: fits the rise forms in the
                # brief (linear / accelerating / slowing) over the
                # whole post segment, which reads the departure's
                # start off the curve instead of extrapolating a
                # local slope. When the series is already sitting
                # on a high operating level just before the fitted
                # onset, the global-anchor fits (rescan and shape)
                # both read that block as the rise's start and land
                # early, while the scan's local anchor does not;
                # average the three estimators then. Otherwise the
                # shape fit is the most accurate of the three.
                sf = _fit_shape_onset_full(tc, rm, l0)
                if sf is not None:
                    shape_onset = sf[0]
                    pre = [rm[i] for i in range(nc)
                           if shape_onset - 10.0 <= tc[i] <= shape_onset]
                    if pre and _median(pre) > l0 + 0.08:
                        onset = (scan_onset + onset + shape_onset) / 3.0
                    else:
                        # Hedge the two global-anchor fits against
                        # each other: either one alone can land days
                        # off when the rise's shape is ambiguous,
                        # while their average stays inside tolerance
                        # more often than either alone.
                        onset = 0.5 * (onset + shape_onset)
                    _dbg("rise onset shape=%.2f -> %.2f"
                         % (shape_onset, onset))
                # No extrapolation refine after the re-scan: the
                # re-scan's boundary already reads the departure off
                # the baseline, and extrapolating the fitted curve
                # further back systematically overshoots (it moved
                # accurate onsets days early while still leaving
                # late accel onsets outside tolerance).
        else:
            # Fallback (too few points for the scan): the old
            # 50%-to-90% transition-time test plus the envelope onset.
            rm_s = [_median(rm[max(0, i - 1):min(nc, i + 2)])
                    for i in range(nc)]
            thr_hi = l0 + 0.7 * d
            hi_idx = None
            for i in range(nc):
                if rm_s[i] >= thr_hi and _median(rm_s[i:i + 5]) >= thr_hi:
                    tail = rm_s[i:]
                    frac = sum(1 for x in tail if x >= thr_hi) / len(tail)
                    if frac >= 0.75 and _median(tail) >= thr_hi:
                        hi_idx = i
                        break
            if hi_idx is None:
                hi_idx = nc - 1
            t_hi = tc[hi_idx]

            def _walk_back(thr):
                i = hi_idx
                dips = 0
                while i > 0:
                    if rm_s[i - 1] >= thr:
                        i -= 1
                        dips = 0
                    elif dips < 3 and i - 2 >= 0 and rm_s[i - 2] >= thr:
                        i -= 1
                        dips += 1
                    else:
                        break
                return tc[i]

            def _walk_fwd(thr):
                i = hi_idx
                while i < nc - 1 and rm_s[i] < thr:
                    i += 1
                return tc[i] if rm_s[i] >= thr else None

            t50 = _walk_back(l0 + 0.5 * d)
            t90 = _walk_fwd(l0 + 0.9 * d)
            if t90 is not None:
                is_step = (t90 - t50) < 0.25 * (tc[-1] - t50)
            else:
                w = min(10.0, span / 8.0)
                before = _level_at(tc, yc, t_hi - w)
                after = _level_at(tc, yc, t_hi + w)
                is_step = ((after - before) / d if d > 0 else 0.0) >= 0.55
            _dbg("fallback hi_idx=%d t_hi=%.1f t50=%.1f t90=%s is_step=%s"
                 % (hi_idx, t_hi, t50, t90, is_step))
            if is_step:
                pre = _median(rm[max(0, hi_idx - 8):hi_idx]) if hi_idx > 0 else l0
                onset = _step_onset(tc, yc, pre, end_level, hi_idx)
                kind = "step_stable"
            else:
                onset = _rise_onset(tc, yc, l0, d)
                kind = "sustained_rise"
            if onset is None:
                onset = t_hi
        onset = _clamp_onset(onset, tc[0], tc[-1])
        _dbg("kind=%s onset=%.2f" % (kind, onset))

        # --- regime return: the end level already occurred earlier as a
        # sustained level (with a dip below in between), so the end
        # elevation is a recurring operating level, not a new change.
        # Tolerances scale with the departure: a fixed 0.08 dex match
        # and 0.15 dex dip wrongly fire on small departures (a two-level
        # switch of ~0.1 dex looks like an earlier regime) and wrongly
        # miss on large ones.
        onset_idx = 0
        while onset_idx < nc and tc[onset_idx] < onset:
            onset_idx += 1
        regime = False
        reg_tol = max(3.0 * s_rm, 0.30 * d)
        reg_dip = l0 + 0.30 * d
        reg_stab = max(0.04, 0.30 * d)
        for j in range(0, max(0, onset_idx - 4)):
            win = yc[j:j + 7]
            if len(win) >= 5 and abs(_median(win) - end_level) < reg_tol:
                # the window must be a stable level, not a decaying
                # restart transient (first half well above second half)
                h = len(win) // 2
                if abs(_median(win[:h]) - _median(win[h:])) > reg_stab:
                    continue
                between = rm[j + 7:onset_idx]
                if between and min(between) < reg_dip:
                    regime = True
                    break
        if regime:
            _dbg("regime return -> no_change")
            return "no_change", None

        # --- confirmation: enough post-onset readings / span?
        # A confirmed change needs >=7 readings at/after onset spanning
        # >=14 days; anything shorter is a tail-only departure.
        n_post = sum(1 for x in ta if x >= onset)
        span_post = ta[-1] - onset
        _dbg("n_post=%d span_post=%.1f" % (n_post, span_post))
        if n_post <= 5 or span_post < 14.0:
            return "insufficient_data", None
        # --- a brief elevation that decays right after a restart is a
        # transient, not a change (only for short post-onset spans).
        if span_post < 7.0 and _after_floor_gap(onset):
            early = _level_at(tc, yc, onset + 1.5)
            if end_level < early - 0.10:
                return "no_change", None
        # --- drift guard: a small gradual climb from the very start is
        # drift, not a change (only for small departures).
        if d < 0.25:
            pre_idx = [i for i in range(nc) if tc[i] < onset]
            if len(pre_idx) >= 8:
                mid = tc[pre_idx[0]] + 0.5 * (tc[pre_idx[-1]] - tc[pre_idx[0]])
                first = _median([yc[i] for i in pre_idx if tc[i] <= mid])
                second = _median([yc[i] for i in pre_idx if tc[i] > mid])
                if second - first > 0.35 * d:
                    return "no_change", None
        return kind, onset

    # ================= no persistent end elevation: spike, rule C, or flat
    spike = _spike_check()
    if spike is not None:
        return spike

    # ================= rule C: tail-only departure of 2-5 readings
    rc = _rule_c()
    if rc is not None:
        return rc, None

    return "no_change", None


# ---------------------------------------------------------------- entry point

def _process(indir, outdir):
    os.makedirs(outdir, exist_ok=True)
    for name in sorted(os.listdir(indir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(indir, name)
        out_path = os.path.join(outdir, stem + ".out")
        label, onset = "no_change", None
        t0 = t1 = None
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            if len(t) == len(v) and len(t) >= 4:
                t0, t1 = t[0], t[-1]
                label, onset = classify(t, v)
        except Exception:
            label, onset = "no_change", None
        if onset is not None:
            onset = round(float(onset), 4)
            if t0 is not None:
                onset = _clamp_onset(onset, t0, t1)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    _process(indir, outdir)


if __name__ == "__main__":
    main()
