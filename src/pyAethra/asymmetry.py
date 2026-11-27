"""Asymmetry of an event about t0 of the selected PSPL/FSPL fit.

The light curve is mirrored about t0. Distance from t0 is split into bins; in
each bin, the mean residual from the (symmetric) PSPL/FSPL fit after t0 is
compared with the mean residual before t0, so only asymmetry the fit cannot
explain counts. Only bins with data on both sides are used, so seasonal or
daily gaps do not bias it.

    asym     = sum(after - before) / sum(after + before)    in [-1, 1]
    asym_snr = sum(after - before) / its uncertainty

A PSPL/FSPL event is symmetric (asym ~ 0). Positive asym means more light
after t0 than the fit predicts; negative means more before. asym_snr says
whether the difference is real: for faint or sparsely sampled events it goes
to ~0 rather than guessing.

Output only: the score makes no decisions. Parallax, binaries and planets
also make real lensing events asymmetric.
"""

import numpy as np

from .pspl import _clean, fspl_magnification, pspl_magnification, solve_fs_fb

__all__ = ["event_asymmetry", "asymmetry_from_fit", "empty_asymmetry"]


def empty_asymmetry():
    return {"asym": np.nan, "asym_snr": np.nan}


def _binned_mean(x, y, w, edges):
    """Weighted mean of y and its error in each bin of x; nan where a bin is empty."""
    n = len(edges) - 1
    idx = np.searchsorted(edges, x, side="right") - 1
    ok = (idx >= 0) & (idx < n)
    sw = np.bincount(idx[ok], weights=w[ok], minlength=n)
    swy = np.bincount(idx[ok], weights=w[ok] * y[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return swy / sw, 1.0 / np.sqrt(sw)


def event_asymmetry(time, flux, flux_err, t0, r_max, r_min=0.0, n_bins=10, min_bins=3,
                    model=None):
    """Asymmetry of the light curve about ``t0`` for r_min <= |t - t0| < r_max (days).

    The baseline is the median flux outside r_max (all points if none).

    ``model`` (optional, same length as ``time``): a symmetric model, e.g. the
    selected PSPL/FSPL fit. The after-minus-before difference is then taken on
    the residuals (flux - model). Without it, a steep event sampled at slightly
    different times on the two sides gives a spurious, highly significant
    difference at high SNR; with it, only what the model cannot explain counts.
    Returns {"asym", "asym_snr"} (nan if t0/r_max are unusable or fewer than
    ``min_bins`` distance bins have data on both sides).
    """
    out = {"asym": np.nan, "asym_snr": np.nan}
    if model is not None:
        model = np.asarray(model, dtype=float)
        keep = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
        model = model[keep]
    time, flux, flux_err = _clean(time, flux, flux_err)
    if not (np.isfinite(t0) and np.isfinite(r_max) and r_max > r_min >= 0 and len(time)):
        return out

    W = r_max
    dt = time - t0
    outside = np.abs(dt) > W
    baseline = np.median(flux[outside]) if np.any(outside) else np.median(flux)
    excess = flux - baseline
    resid = excess if model is None else flux - model
    w = 1.0 / flux_err**2

    edges = np.linspace(r_min, W, n_bins + 1)
    after, s_after = _binned_mean(dt, excess, w, edges)
    before, s_before = _binned_mean(-dt, excess, w, edges)
    r_after, _ = _binned_mean(dt, resid, w, edges)
    r_before, _ = _binned_mean(-dt, resid, w, edges)
    both = np.isfinite(after) & np.isfinite(before)
    if np.sum(both) < min_bins:
        return out

    # Error rescaling: if the scatter outside the window is larger than the
    # quoted errors say (underestimated or correlated noise), inflate the
    # uncertainty by sqrt(chi2_red) there. Never deflate.
    scale = 1.0
    if np.sum(outside) > 1:
        chi2_red_out = np.sum((excess[outside] / flux_err[outside]) ** 2) / (np.sum(outside) - 1)
        scale = np.sqrt(max(chi2_red_out, 1.0))

    diff = np.sum(r_after[both] - r_before[both])
    total = np.sum(after[both] + before[both])
    sigma = scale * np.sqrt(np.sum(s_after[both] ** 2 + s_before[both] ** 2))
    out["asym"] = float(np.clip(diff / total, -1.0, 1.0)) if total > 0 else np.nan
    out["asym_snr"] = float(diff / sigma)
    return out


def asymmetry_from_fit(time, flux, flux_err, lens_info, k=2.0, n_bins=10, min_bins=3):
    """Asymmetry about t0 of the selected PSPL/FSPL fit, for |t - t0| < k * timescale.

    ``lens_info`` is the dict from ``fit_pspl_candidate``. FSPL is used when
    ``finite_source`` is set or PSPL failed; with rho > 1 the timescale is
    t_star, as in the FFP gate.
    """
    out = empty_asymmetry()
    time, flux, flux_err = _clean(time, flux, flux_err)

    use_fspl = lens_info["finite_source"] or not np.isfinite(lens_info["t0_fit_raw"])
    if use_fspl:
        t0, u0, tE = (lens_info[k_] for k_ in ("t0_fit_fspl_raw", "u0_fit_fspl", "tE_fit_fspl"))
        rho = lens_info["rho_fit_fspl"]
        timescale = lens_info["t_star_fspl"] if rho > 1.0 else tE
    else:
        t0, u0, tE = (lens_info[k_] for k_ in ("t0_fit_raw", "u0_fit", "tE_fit"))
        timescale = tE
    if not (np.all(np.isfinite([t0, u0, tE, timescale])) and timescale > 0):
        return out

    # The selected PSPL/FSPL fit on these arrays (Fs, Fb re-solved): the
    # after-minus-before difference is taken on the residuals from it.
    A = fspl_magnification(time, t0, u0, tE, rho) if use_fspl else pspl_magnification(time, t0, u0, tE)
    if not np.all(np.isfinite(A)):
        return out
    Fs, Fb = solve_fs_fb(A, flux, flux_err)
    if not (np.isfinite(Fs) and np.isfinite(Fb)):
        return out
    model = Fs * A + Fb

    out.update(event_asymmetry(time, flux, flux_err, t0, k * timescale,
                               n_bins=n_bins, min_bins=min_bins, model=model))
    return out