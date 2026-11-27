"""Stellar-flare models and flare-vs-lens model comparison.

Two models are fitted in flux space:

* Pitkin: Gaussian rise, exponential decay (Pitkin et al. 2014). Free shape,
  with independent rise and decay timescales.
* Davenport: the empirical template of Davenport et al. (2014). Fixed shape,
  with a single timescale, the FWHM.

Amplitude and baseline are linear, so they are solved analytically at every
step, as Fs and Fb are in the lens fits.

Intended to run only on objects that would otherwise be labelled microlensing
or ffp, on the same arrays as the PSPL/FSPL fit, so that the BICs are directly
comparable.
"""

import numpy as np
from scipy.optimize import least_squares

from .pspl import (
    _chi2_summary,
    _clean,
    _t0_pad,
    fspl_magnification,
    pspl_magnification,
    solve_fs_fb,
)

__all__ = [
    "pitkin_shape",
    "davenport_shape",
    "fit_pitkin",
    "fit_davenport",
    "flare_vs_lens",
    "empty_flare",
]

# Free parameters: t_peak, tau_rise, tau_decay, amplitude, baseline.
_N_PARAMS_PITKIN = 5
# Free parameters: t_peak, fwhm, amplitude, baseline.
_N_PARAMS_DAVENPORT = 4
# Lens models counted the same way: (t0, tE, u0, Fs, Fb), FSPL adds rho.
_N_PARAMS_PSPL = 5
_N_PARAMS_FSPL = 6

# Davenport et al. (2014) template, with time in units of the FWHM.
_DAVENPORT_RISE = (1.941, -0.175, -2.246, -1.125)
_DAVENPORT_DECAY = (0.6890, -1.600, 0.3030, -0.2783)

# Asymmetry = (t_half_decay - t_half_rise) / (t_half_decay + t_half_rise), where
# t_half is the time from peak to half maximum. Positive = rises faster than it decays.
_DAVENPORT_ASYMMETRY = 0.407  # fixed by the template's shape


def _pitkin_asymmetry(tau_rise, tau_decay):
    t_half_rise = np.sqrt(2.0 * np.log(2.0)) * tau_rise
    t_half_decay = np.log(2.0) * tau_decay
    return (t_half_decay - t_half_rise) / (t_half_decay + t_half_rise)


# ---------------------------------------------------------------------------
# Unit-amplitude flare shapes
# ---------------------------------------------------------------------------

def pitkin_shape(t, t_peak, tau_rise, tau_decay):
    """Gaussian rise before t_peak, exponential decay after."""
    dt = np.asarray(t, dtype=float) - t_peak
    rise = np.exp(-0.5 * (np.minimum(dt, 0.0) / tau_rise) ** 2)
    decay = np.exp(-np.maximum(dt, 0.0) / tau_decay)
    return rise * decay


def davenport_shape(t, t_peak, fwhm):
    """Quartic rise over one FWHM before t_peak, double-exponential decay after."""
    x = (np.asarray(t, dtype=float) - t_peak) / fwhm
    c1, c2, c3, c4 = _DAVENPORT_RISE
    a1, k1, a2, k2 = _DAVENPORT_DECAY
    x_decay = np.maximum(x, 0.0)
    return np.where(
        x < -1.0,
        0.0,
        np.where(
            x < 0.0,
            1.0 + x * (c1 + x * (c2 + x * (c3 + x * c4))),
            a1 * np.exp(k1 * x_decay) + a2 * np.exp(k2 * x_decay),
        ),
    )


# ---------------------------------------------------------------------------
# Shared fit helpers
# ---------------------------------------------------------------------------

def _bic(chi2, n_params, n_points):
    return chi2 + n_params * np.log(n_points)


def _prepare(time, flux, flux_err):
    """Clean and time-sort the arrays. Returns None if there is too little data."""
    time, flux, flux_err = _clean(time, flux, flux_err)
    if len(time) < 10 or np.ptp(time) <= 0:
        return None
    order = np.argsort(time)
    return time[order], flux[order], flux_err[order]


def _peak_starts(time, flux, t_peak_seed):
    """Reference time and starting t_peak offsets.

    t_peak is fitted as an offset from t_ref. scipy's finite-difference step
    scales with |x|, which at BJD ~ 2.46e6 is ~0.04 d: larger than the
    shortest timescales allowed here.

    The cusp makes the cost non-smooth in t_peak, so the observed peak and its
    neighbours are all tried. ``t_peak_seed`` (e.g. the PSPL t0) adds a start.
    """
    i_peak = int(np.argmax(flux))
    t_ref = time[i_peak]
    neighbours = np.clip([i_peak - 1, i_peak, i_peak + 1], 0, len(time) - 1)
    dt_starts = list(time[neighbours] - t_ref)
    if t_peak_seed is not None and np.isfinite(t_peak_seed):
        dt_starts.append(t_peak_seed - t_ref)
    return t_ref, dt_starts


def _solve_linear(shape, flux, flux_err):
    """Amplitude and baseline, or None unless the amplitude is finite and positive."""
    amplitude, baseline = solve_fs_fb(shape, flux, flux_err)
    if not (np.isfinite(amplitude) and np.isfinite(baseline)) or amplitude <= 0:
        return None
    return amplitude, baseline


def _fit_nonlinear(shape_from_p, flux, flux_err, starts, lower, upper, n_refine):
    """Rank a grid of starts by cost, refine the best few, return the best fit."""

    def residuals(p):
        shape = shape_from_p(p)
        linear = _solve_linear(shape, flux, flux_err)
        if linear is None:
            return np.full_like(flux, 1e6)
        amplitude, baseline = linear
        return (flux - (amplitude * shape + baseline)) / flux_err

    starts = [np.clip(x0, lower + 1e-9, upper - 1e-9) for x0 in starts]
    starts.sort(key=lambda x0: np.sum(residuals(x0) ** 2))

    best = None
    for x0 in starts[:n_refine]:
        try:
            res = least_squares(residuals, x0=x0, bounds=(lower, upper), max_nfev=2000)
        except Exception:
            continue
        if res.success and (best is None or res.cost < best.cost):
            best = res
    return best


def _summary(time, flux, flux_err, shape, t_peak, n_params, decay_sigma):
    """Common result fields, or None if the amplitude is not positive."""
    linear = _solve_linear(shape, flux, flux_err)
    if linear is None:
        return None
    amplitude, baseline = linear
    excess = amplitude * shape
    chi2, chi2_red = _chi2_summary(excess + baseline, flux, flux_err, n_params)
    return {
        "t_peak": float(t_peak),
        "amplitude": float(amplitude),
        "baseline": float(baseline),
        "chi2": float(chi2),
        "chi2_red": float(chi2_red),
        "bic": float(_bic(chi2, n_params, len(flux))),
        "n_points": len(flux),
        "n_decay_points": int(np.sum((time > t_peak) & (excess > decay_sigma * flux_err))),
    }


# ---------------------------------------------------------------------------
# Model fits
# ---------------------------------------------------------------------------

def fit_pitkin(time, flux, flux_err, t_peak_seed=None,
               tau_rise_bounds=(0.01, 1.5), tau_decay_bounds=(0.01, 3.0),
               n_refine=3, decay_sigma=3.0):
    """Fit the Pitkin model by least squares. Taus are in days.

    tau_rise <= tau_decay is enforced by construction, using the parameter s
    in [0, 1], which places log tau_rise between its lower bound and
    min(log tau_decay, its upper bound).

    Returns a dict, or None if there are too few points or no fit converged.
    """
    prepared = _prepare(time, flux, flux_err)
    if prepared is None:
        return None
    time, flux, flux_err = prepared

    log_r_lo, log_r_hi = np.log10(tau_rise_bounds)
    log_d_hi = np.log10(tau_decay_bounds[1])
    log_d_lo = max(np.log10(tau_decay_bounds[0]), log_r_lo)
    if log_r_hi <= log_r_lo or log_d_hi <= log_d_lo:
        raise ValueError(
            f"Invalid Pitkin tau bounds: rise={tau_rise_bounds}, decay={tau_decay_bounds}"
        )

    t_ref, dt_starts = _peak_starts(time, flux, t_peak_seed)

    def unpack(p):
        dt_peak, log_decay, s = p
        log_rise = log_r_lo + s * (min(log_decay, log_r_hi) - log_r_lo)
        return t_ref + dt_peak, 10.0 ** log_rise, 10.0 ** log_decay

    pad = _t0_pad(time)
    lower = np.array([-pad, log_d_lo, 0.0])
    upper = np.array([pad, log_d_hi, 1.0])
    starts = [
        np.array([dt, np.log10(tau_decay), s])
        for dt in dt_starts
        for tau_decay in (0.03, 0.1, 0.3, 1.0)
        for s in (0.2, 0.6)
    ]

    best = _fit_nonlinear(
        lambda p: pitkin_shape(time, *unpack(p)),
        flux, flux_err, starts, lower, upper, n_refine,
    )
    if best is None:
        return None

    t_peak, tau_rise, tau_decay = unpack(best.x)
    result = _summary(
        time, flux, flux_err, pitkin_shape(time, t_peak, tau_rise, tau_decay),
        t_peak, _N_PARAMS_PITKIN, decay_sigma,
    )
    if result is None:
        return None
    result.update({"tau_rise": float(tau_rise), "tau_decay": float(tau_decay)})
    return result


def fit_davenport(time, flux, flux_err, t_peak_seed=None,
                  fwhm_bounds=(0.01, 3.0), n_refine=3, decay_sigma=3.0):
    """Fit the Davenport template by least squares. The FWHM is in days.

    Returns a dict, or None if there are too few points or no fit converged.
    """
    prepared = _prepare(time, flux, flux_err)
    if prepared is None:
        return None
    time, flux, flux_err = prepared

    log_lo, log_hi = np.log10(fwhm_bounds)
    if log_hi <= log_lo:
        raise ValueError(f"Invalid Davenport FWHM bounds: {fwhm_bounds}")

    t_ref, dt_starts = _peak_starts(time, flux, t_peak_seed)

    def unpack(p):
        dt_peak, log_fwhm = p
        return t_ref + dt_peak, 10.0 ** log_fwhm

    pad = _t0_pad(time)
    lower = np.array([-pad, log_lo])
    upper = np.array([pad, log_hi])
    starts = [
        np.array([dt, np.log10(fwhm)])
        for dt in dt_starts
        for fwhm in (0.03, 0.1, 0.3, 1.0)
    ]

    best = _fit_nonlinear(
        lambda p: davenport_shape(time, *unpack(p)),
        flux, flux_err, starts, lower, upper, n_refine,
    )
    if best is None:
        return None

    t_peak, fwhm = unpack(best.x)
    result = _summary(
        time, flux, flux_err, davenport_shape(time, t_peak, fwhm),
        t_peak, _N_PARAMS_DAVENPORT, decay_sigma,
    )
    if result is None:
        return None
    result["fwhm"] = float(fwhm)
    return result


# ---------------------------------------------------------------------------
# Comparison with the lens models
# ---------------------------------------------------------------------------

def empty_flare():
    """Result columns for an object with no flare fit."""
    return {
        "is_flare": False,
        "flare_model": None,
        "flare_delta_bic": np.nan,
        "flare_delta_chi2": np.nan,
        "bic_lens": np.nan,
        "chi2_red_local_flare": np.nan,
        "chi2_red_local_lens": np.nan,
        "n_local_points": np.nan,
        "t_peak_pitkin": np.nan,
        "tau_rise_pitkin": np.nan,
        "tau_decay_pitkin": np.nan,
        "amplitude_pitkin": np.nan,
        "baseline_pitkin": np.nan,
        "chi2_red_pitkin": np.nan,
        "bic_pitkin": np.nan,
        "n_decay_points_pitkin": np.nan,
        "t_peak_davenport": np.nan,
        "fwhm_davenport": np.nan,
        "amplitude_davenport": np.nan,
        "baseline_davenport": np.nan,
        "chi2_red_davenport": np.nan,
        "bic_davenport": np.nan,
        "n_decay_points_davenport": np.nan,
        "flare_asymmetry": np.nan,
    }


def _lens_fit_stats(A, flux, flux_err, n_params):
    """(BIC, chi2, model flux, baseline flux) of a lens magnification curve.

    Fs and Fb are re-solved on these arrays. The baseline is Fs + Fb (A -> 1).
    """
    if not np.all(np.isfinite(A)):
        return None
    Fs, Fb = solve_fs_fb(A, flux, flux_err)
    if not (np.isfinite(Fs) and np.isfinite(Fb)):
        return None
    model = Fs * A + Fb
    chi2 = np.sum(((flux - model) / flux_err) ** 2)
    return float(_bic(chi2, n_params, len(flux))), float(chi2), model, Fs + Fb


def _flare_model_flux(name, fit, time):
    """(model flux, baseline) of a fitted flare model on ``time``."""
    if name == "pitkin":
        shape = pitkin_shape(time, fit["t_peak"], fit["tau_rise"], fit["tau_decay"])
    else:
        shape = davenport_shape(time, fit["t_peak"], fit["fwhm"])
    return fit["amplitude"] * shape + fit["baseline"], fit["baseline"]


def _local_chi2_red(model, flux, flux_err, window, n_params):
    """Reduced chi2 of ``model`` on the points in ``window``; nan if dof <= 0."""
    dof = int(np.sum(window)) - n_params
    if dof <= 0:
        return np.nan
    return float(np.sum(((flux[window] - model[window]) / flux_err[window]) ** 2) / dof)


def flare_vs_lens(time, flux, flux_err, lens_info,
                  delta_bic_min=10.0, delta_chi2_min=10.0, good_fit_chi2=2.5,
                  min_decay_points=2, decay_sigma=3.0,
                  tau_rise_bounds=(0.01, 1.5), tau_decay_bounds=(0.01, 3.0),
                  fwhm_bounds=(0.01, 3.0), local_fit_chi2=2.5):
    """Compare the better flare model to the better lens model on the same data.

    ``lens_info`` is the dict returned by ``fit_pspl_candidate``. The lens
    chi2 values are recomputed here, on exactly the arrays the flare sees.

    Both flare models are always fitted and reported. ``flare_model`` is the
    one with the lower BIC, and
    ``flare_delta_bic = min(BIC_PSPL, BIC_FSPL) - BIC_flare_model``: positive
    favours the flare. ``is_flare`` requires, for that model, all of:
      * flare_delta_bic > delta_bic_min
      * flare_delta_chi2 > delta_chi2_min, where flare_delta_chi2 is the chi2
        of the lower-BIC lens model minus that of the flare model. Davenport
        has one parameter fewer than PSPL, so at N points it gains ln N in
        BIC without fitting any better; this gate stops a tie from passing.
      * reduced chi2 < good_fit_chi2
      * at least min_decay_points points after the peak where the model's
        excess over baseline is above decay_sigma * flux_err
      * chi2_red_local_flare < local_fit_chi2: both models are scored on the
        same event window, the points where either model is more than one
        median flux error above its own baseline. Over a whole season a day of
        large residuals barely moves the reduced chi2, so a flare could win
        while describing the event badly (e.g. a caustic crossing).

    Ties, and objects without a usable fit, stay with the lens.
    """
    out = empty_flare()
    time, flux, flux_err = _clean(time, flux, flux_err)
    # The flare fits time-sort internally; sort here too so model arrays line up.
    order = np.argsort(time, kind="stable")
    time, flux, flux_err = time[order], flux[order], flux_err[order]

    t_peak_seed = lens_info.get("t0_fit_raw", np.nan)
    pitkin = fit_pitkin(time, flux, flux_err, t_peak_seed=t_peak_seed,
                        tau_rise_bounds=tau_rise_bounds,
                        tau_decay_bounds=tau_decay_bounds,
                        decay_sigma=decay_sigma)
    davenport = fit_davenport(time, flux, flux_err, t_peak_seed=t_peak_seed,
                              fwhm_bounds=fwhm_bounds,
                              decay_sigma=decay_sigma)

    if pitkin is not None:
        out.update({
            "t_peak_pitkin": pitkin["t_peak"],
            "tau_rise_pitkin": pitkin["tau_rise"],
            "tau_decay_pitkin": pitkin["tau_decay"],
            "amplitude_pitkin": pitkin["amplitude"],
            "baseline_pitkin": pitkin["baseline"],
            "chi2_red_pitkin": pitkin["chi2_red"],
            "bic_pitkin": pitkin["bic"],
            "n_decay_points_pitkin": pitkin["n_decay_points"],
        })
    if davenport is not None:
        out.update({
            "t_peak_davenport": davenport["t_peak"],
            "fwhm_davenport": davenport["fwhm"],
            "amplitude_davenport": davenport["amplitude"],
            "baseline_davenport": davenport["baseline"],
            "chi2_red_davenport": davenport["chi2_red"],
            "bic_davenport": davenport["bic"],
            "n_decay_points_davenport": davenport["n_decay_points"],
        })

    fits = {name: fit for name, fit in (("pitkin", pitkin), ("davenport", davenport))
            if fit is not None}
    if not fits:
        return out
    out["flare_model"] = min(fits, key=lambda name: fits[name]["bic"])
    fit = fits[out["flare_model"]]
    out["flare_asymmetry"] = (
        _pitkin_asymmetry(fit["tau_rise"], fit["tau_decay"])
        if out["flare_model"] == "pitkin" else _DAVENPORT_ASYMMETRY
    )

    lens_stats = []
    pspl_params = [lens_info.get(k, np.nan) for k in ("t0_fit_raw", "u0_fit", "tE_fit")]
    if np.all(np.isfinite(pspl_params)):
        t0, u0, tE = pspl_params
        stats = _lens_fit_stats(
            pspl_magnification(time, t0, u0, tE), flux, flux_err, _N_PARAMS_PSPL
        )
        if stats is not None:
            lens_stats.append(stats + (_N_PARAMS_PSPL,))
    fspl_params = [lens_info.get(k, np.nan) for k in
                   ("t0_fit_fspl_raw", "u0_fit_fspl", "tE_fit_fspl", "rho_fit_fspl")]
    if np.all(np.isfinite(fspl_params)):
        t0, u0, tE, rho = fspl_params
        stats = _lens_fit_stats(
            fspl_magnification(time, t0, u0, tE, rho), flux, flux_err, _N_PARAMS_FSPL
        )
        if stats is not None:
            lens_stats.append(stats + (_N_PARAMS_FSPL,))

    if not lens_stats:
        return out

    bic_lens, chi2_lens, lens_model, lens_base, n_params_lens = min(
        lens_stats, key=lambda stats: stats[0]
    )
    out["bic_lens"] = bic_lens
    out["flare_delta_bic"] = bic_lens - fit["bic"]
    out["flare_delta_chi2"] = chi2_lens - fit["chi2"]

    # --- local fit quality, both models on the same event window ---
    flare_model, flare_base = _flare_model_flux(out["flare_model"], fit, time)
    sigma = np.median(flux_err)
    window = ((flare_model - flare_base) > sigma) | ((lens_model - lens_base) > sigma)
    n_params_flare = _N_PARAMS_PITKIN if out["flare_model"] == "pitkin" else _N_PARAMS_DAVENPORT
    out["n_local_points"] = int(np.sum(window))
    out["chi2_red_local_flare"] = _local_chi2_red(flare_model, flux, flux_err, window, n_params_flare)
    out["chi2_red_local_lens"] = _local_chi2_red(lens_model, flux, flux_err, window, n_params_lens)

    out["is_flare"] = bool(
        out["flare_delta_bic"] > delta_bic_min
        and out["flare_delta_chi2"] > delta_chi2_min
        and np.isfinite(fit["chi2_red"])
        and fit["chi2_red"] < good_fit_chi2
        and fit["n_decay_points"] >= min_decay_points
        and np.isfinite(out["chi2_red_local_flare"])
        and out["chi2_red_local_flare"] < local_fit_chi2
    )
    return out
