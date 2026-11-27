"""Repeated short flares within the event season.

A lensing event happens once. A flare star flares repeatedly: short spikes
(each under ~12 h) that return to baseline in between, at unrelated times.

Outside the main event, the season is searched for further short, isolated,
significant bumps:

* short: found at a window of at most ``max_duration`` days;
* isolated: the flux on both flanks is consistent with baseline, so a long
  excursion (e.g. the host-star event around a wide-orbit planet) is not
  counted;
* significant: the same trials-corrected threshold as ``detect_bump``,
  sqrt(2 ln n_trials) + margin, with the errors rescaled by the robust
  scatter of the data so real-data noise does not inflate it.

The main event is masked over |t - t0| < max(k * timescale, max_duration), so
caustic spikes belonging to the event itself are never counted.
"""

import numpy as np

from .pspl import _clean

__all__ = ["count_repeat_bumps", "repeats_from_fit", "empty_repeats"]


def empty_repeats():
    return {"n_repeat_bumps": np.nan}


def _robust_scale(z):
    """Factor to rescale errors by: robust std of z, never below 1."""
    mad = np.median(np.abs(z - np.median(z)))
    return max(1.4826 * mad, 1.0)


def count_repeat_bumps(time, flux, flux_err, t0, mask_halfwidth,
                       max_duration=0.5, windows=(0.02, 0.05, 0.1, 0.25, 0.5),
                       threshold_margin=1.0, flank_sigma=3.0):
    """Number of short, isolated, significant bumps outside |t - t0| < mask_halfwidth."""
    time, flux, flux_err = _clean(time, flux, flux_err)
    order = np.argsort(time)
    time, flux, flux_err = time[order], flux[order], flux_err[order]

    keep = np.abs(time - t0) >= mask_halfwidth
    t, f, e = time[keep], flux[keep], flux_err[keep]
    n = len(t)
    if n < 20:
        return 0

    z = (f - np.median(f)) / e
    z = z / _robust_scale(z)

    dt = np.diff(t)
    cadence = np.median(dt[dt > 0]) if np.any(dt > 0) else np.nan
    if not np.isfinite(cadence):
        return 0

    # Significance of every window position, at every short window size.
    csum = np.concatenate(([0.0], np.cumsum(z)))
    best_sig = np.full(n, -np.inf)       # best significance of a window starting at i
    best_len = np.zeros(n, dtype=int)    # its length in points
    n_trials = 0.0
    for w_days in windows:
        if w_days > max_duration:
            continue
        w = int(round(w_days / cadence))
        if w < 1 or w > n:
            continue
        n_trials += n / w
        sig = (csum[w:] - csum[:-w]) / np.sqrt(w)
        span = t[w - 1:] - t[: n - w + 1]
        sig[span > 1.5 * w_days + cadence] = -np.inf     # window spans a gap
        better = sig > best_sig[: n - w + 1]
        best_sig[: n - w + 1][better] = sig[better]
        best_len[: n - w + 1][better] = w
    if n_trials < 1:
        return 0
    threshold = np.sqrt(2.0 * np.log(n_trials)) + threshold_margin

    # Peel off bumps one at a time, strongest first.
    used = np.zeros(n, dtype=bool)
    count = 0
    while True:
        cand = np.where(~used[: len(best_sig)], best_sig, -np.inf)
        i = int(np.argmax(cand))
        if not np.isfinite(cand[i]) or cand[i] <= threshold:
            break
        j = i + best_len[i]
        t_lo, t_hi = t[i], t[j - 1]
        near = (t >= t_lo - max_duration) & (t <= t_hi + max_duration)
        used |= near
        # Isolated: flanks [max_duration, 3 max_duration] away are at baseline.
        flank = (((t >= t_lo - 3 * max_duration) & (t < t_lo - max_duration))
                 | ((t > t_hi + max_duration) & (t <= t_hi + 3 * max_duration)))
        n_f = int(np.sum(flank))
        if n_f >= 3 and abs(np.sum(z[flank])) / np.sqrt(n_f) < flank_sigma:
            count += 1
    return count


def repeats_from_fit(time, flux, flux_err, lens_info, k=2.0, max_duration=0.5):
    """``count_repeat_bumps`` around t0 and timescale of the selected lens model."""
    out = empty_repeats()
    use_fspl = lens_info["finite_source"] or not np.isfinite(lens_info["t0_fit_raw"])
    if use_fspl:
        t0, rho = lens_info["t0_fit_fspl_raw"], lens_info["rho_fit_fspl"]
        timescale = lens_info["t_star_fspl"] if rho > 1.0 else lens_info["tE_fit_fspl"]
    else:
        t0, timescale = lens_info["t0_fit_raw"], lens_info["tE_fit"]
    if not (np.isfinite(t0) and np.isfinite(timescale) and timescale > 0):
        return out
    halfwidth = max(k * timescale, max_duration)
    out["n_repeat_bumps"] = count_repeat_bumps(time, flux, flux_err, t0, halfwidth,
                                               max_duration=max_duration)
    return out
