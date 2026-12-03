"""Point-source (PSPL) and finite-source (FSPL) point-lens models and fitting.

FSPL uses the exact uniform-source magnification of Witt & Mao (1994),
evaluated with scipy's elliptic integrals only (no VBMicrolensing).
Both models are fitted to every candidate; the finite-source fit is
*reported* always and *selected* only when the data require it.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ellipe, ellipk, elliprf, elliprj

__all__ = [
    "pspl_magnification",
    "fspl_magnification",
    "solve_fs_fb",
    "fit_pspl",
    "fit_fspl",
    "fit_pspl_candidate",
]

# Beyond this many source radii the finite-source correction is
# ~rho^2/(8u^2) < 1e-6, so the cheaper point-source formula is used.
_FS_SWITCH_U_OVER_RHO = 500.0
# Within |u/rho - 1| < this, the elliptic-integral form loses precision
# (Pi(n|m) diverges as n -> 1). There the magnification is interpolated
# linearly between the analytic u == rho limit and the Witt & Mao value at
# the band edge; checked against direct quadrature to < 2e-5 relative.
_FS_LIMB_BAND = 1e-4


# ---------------------------------------------------------------------------
# Magnification models
# ---------------------------------------------------------------------------

def pspl_magnification(t, t0, u0, tE):
    tau = (t - t0) / tE
    u = np.sqrt(u0**2 + tau**2)
    return (u**2 + 2) / (u * np.sqrt(u**2 + 4))


def _pspl_from_u(u):
    return (u**2 + 2) / (u * np.sqrt(u**2 + 4))


def _ellip_pi(n, m):
    """Complete elliptic integral of the third kind, Pi(n | m), via Carlson."""
    return elliprf(0.0, 1.0 - m, 1.0) + (n / 3.0) * elliprj(0.0, 1.0 - m, 1.0, 1.0 - n)


def _witt_mao(u, rho):
    """Uniform-source point-lens magnification (Witt & Mao 1994), u != rho.

    Elliptic integrals use the parameter convention m = k^2 (as scipy does).
    """
    d = u - rho
    s = u + rho
    root = np.sqrt(4.0 + d**2)
    a1 = 0.5 * s * root / rho**2
    a2 = -d * (4.0 + 0.5 * (u**2 - rho**2)) / (rho**2 * root)
    a3 = 2.0 * d**2 * (1.0 + rho**2) / (rho**2 * s * root)
    n = 4.0 * u * rho / s**2
    m = 4.0 * n / (4.0 + d**2)
    return (a1 * ellipe(m) + a2 * ellipk(m) + a3 * _ellip_pi(n, m)) / np.pi


def _witt_mao_equal(u):
    """Analytic limit of the Witt & Mao expression at u == rho."""
    u2 = u**2
    return (2.0 / u + (1.0 + u2) / u2 * (np.pi / 2.0 + np.arcsin((u2 - 1.0) / (u2 + 1.0)))) / np.pi


def fspl_magnification(t, t0, u0, tE, rho):
    """Finite (uniform) source, point lens magnification.

    Exact for any rho, including rho >> 1. Uses the PSPL formula where
    u > 500 rho (agreement < 1e-6).
    """
    t = np.asarray(t, dtype=float)
    tau = (t - t0) / tE
    u = np.sqrt(u0**2 + tau**2)
    A = np.empty_like(u)

    delta = u / rho - 1.0
    far = u > _FS_SWITCH_U_OVER_RHO * rho
    limb = np.abs(delta) < _FS_LIMB_BAND
    near = ~(far | limb)

    A[far] = _pspl_from_u(u[far])
    A[near] = _witt_mao(u[near], rho)
    if np.any(limb):
        d = delta[limb]
        A_eq = _witt_mao_equal(rho)
        A_edge = _witt_mao(rho * (1.0 + np.where(d >= 0, 1.0, -1.0) * _FS_LIMB_BAND), rho)
        A[limb] = A_eq + (A_edge - A_eq) * np.abs(d) / _FS_LIMB_BAND
    return A


# ---------------------------------------------------------------------------
# Linear flux solve
# ---------------------------------------------------------------------------

def solve_fs_fb(A, flux, flux_err):
    w = 1.0 / flux_err**2
    S_AA = np.sum(w * A * A)
    S_A1 = np.sum(w * A)
    S_11 = np.sum(w)
    S_AF = np.sum(w * A * flux)
    S_1F = np.sum(w * flux)
    M = np.array([[S_AA, S_A1], [S_A1, S_11]])
    b = np.array([S_AF, S_1F])
    try:
        Fs, Fb = np.linalg.solve(M, b)
    except np.linalg.LinAlgError:
        Fs, Fb = np.nan, np.nan
    return Fs, Fb


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _clean(time, flux, flux_err):
    time     = np.asarray(time,     dtype=float)
    flux     = np.asarray(flux,     dtype=float)
    flux_err = np.asarray(flux_err, dtype=float)
    valid = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
    return time[valid], flux[valid], flux_err[valid]


def _initial_guess(time, flux):
    """Data-driven (t0, tE) starting point shared by PSPL and FSPL."""
    peak_idx      = np.argmax(flux)
    t0_guess      = time[peak_idx]
    baseline_flux = np.median(np.sort(flux)[:max(10, len(flux) // 5)])
    peak_flux     = np.max(flux)
    half_level    = baseline_flux + 0.5 * (peak_flux - baseline_flux)
    above_half    = time[flux >= half_level]
    tE_guess      = (
        max((above_half.max() - above_half.min()) / 2.0, 1.0)
        if len(above_half) >= 2
        else max(np.ptp(time) / 20.0, 1.0)
    )
    return t0_guess, tE_guess


def _t0_pad(time):
    return max(5.0, min(20.0, 0.25 * np.ptp(time)))


def _chi2_summary(model_flux, flux, flux_err, n_params):
    chi2 = np.sum(((flux - model_flux) / flux_err) ** 2)
    dof = len(flux) - n_params
    return chi2, (chi2 / dof if dof > 0 else np.nan)

def _bound_notes(time, names, values, lower, upper, skip=()):
    """Warnings for a fit that stopped on a parameter bound or put t0 outside the data.

    ``skip`` holds (name, "lower"/"upper") pairs where sitting on the bound is
    physically fine (e.g. FSPL rho at its lower bound = point source).
    """
    notes = []
    for name, v, lo, hi in zip(names, values, lower, upper):
        # Positive scale parameters (tE, u0) are compared relative to the
        # bound itself (1%); t0 and log10_rho relative to the allowed range.
        if name != "t0" and lo > 0:
            at_lo, at_hi = v <= lo * 1.01, v >= hi * 0.99
        else:
            tol = 1e-3 * (hi - lo)
            at_lo, at_hi = v - lo <= tol, hi - v <= tol
        f = ".2f" if name == "t0" else ".4g"
        if (name, "lower") not in skip and at_lo:
            notes.append(f"{name}={v:{f}} at lower bound {lo:{f}}")
        if (name, "upper") not in skip and at_hi:
            notes.append(f"{name}={v:{f}} at upper bound {hi:{f}}")
    t0 = values[0]
    if not (time.min() <= t0 <= time.max()):
        notes.append(f"t0={t0:.2f} outside the data ({time.min():.2f} to {time.max():.2f})")
    return notes


# ---------------------------------------------------------------------------
# PSPL fit
# ---------------------------------------------------------------------------

def fit_pspl(time, flux, flux_err, tE_seeds=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
             u0_seeds=(0.05, 0.3, 1.0), tE_window=None, n_refine=3):
    """Fit a PSPL model in flux space. Fs/Fb are solved analytically.

    Multi-start. t0 starts at the brightest point. tE is started at each of
    ``tE_seeds`` (days), at the half-max guess from the data, and at
    ``tE_window / 2`` when given (the detector's best window); u0 at each of
    ``u0_seeds``. All starts are ranked by their starting cost and the best
    ``n_refine`` are refined; the lowest-chi2 solution is kept.

    A single data-driven start fails on short events in long seasons: noise
    points above half-max spread across the season make the tE guess tens of
    days, and the fit drifts to a flat solution on the t0/u0 bounds.
    """
    time, flux, flux_err = _clean(time, flux, flux_err)

    if len(time) < 10 or np.ptp(time) <= 0:
        return None

    t0_guess, tE_guess = _initial_guess(time, flux)

    def residuals(p):
        t0, tE, u0 = p
        if tE <= 0 or u0 <= 0:
            return np.full_like(flux, 1e6)
        A = pspl_magnification(time, t0, u0, tE)
        Fs, Fb = solve_fs_fb(A, flux, flux_err)
        if not np.isfinite(Fs) or not np.isfinite(Fb):
            return np.full_like(flux, 1e6)
        return (flux - (Fs * A + Fb)) / flux_err

    t0_pad = _t0_pad(time)
    lower = np.array([t0_guess - t0_pad, 0.1, 1e-3])
    upper = np.array([t0_guess + t0_pad, max(100.0, np.ptp(time)), 2.0])

    tE_starts = list(tE_seeds) + [tE_guess]
    if tE_window is not None and np.isfinite(tE_window) and tE_window > 0:
        tE_starts.append(0.5 * tE_window)
    starts = [np.clip(np.array([t0_guess, tE, u0], dtype=float), lower + 1e-9, upper - 1e-9)
              for tE in tE_starts for u0 in u0_seeds]
    starts.sort(key=lambda x0: np.sum(residuals(x0) ** 2))

    best = None
    for x0 in starts[:n_refine]:
        try:
            res = least_squares(residuals, x0=x0, bounds=(lower, upper), max_nfev=50000)
        except Exception:
            continue
        if res.success and (best is None or res.cost < best.cost):
            best = res

    if best is None:
        return None

    t0_fit, tE_fit, u0_fit = best.x
    A_fit          = pspl_magnification(time, t0_fit, u0_fit, tE_fit)
    Fs_fit, Fb_fit = solve_fs_fb(A_fit, flux, flux_err)

    if not np.isfinite(Fs_fit) or not np.isfinite(Fb_fit):
        return None

    chi2, chi2_red = _chi2_summary(Fs_fit * A_fit + Fb_fit, flux, flux_err, 3)

    return {"t0_fit": t0_fit, "tE_fit": tE_fit, "u0_fit": u0_fit,
            "chi2_pspl": chi2, "chi2_red_pspl": chi2_red, "n_points": len(flux),
            "Fs": float(Fs_fit), "Fb": float(Fb_fit),
            "bound_notes": _bound_notes(time, ("t0", "tE", "u0"), best.x, lower, upper)}


# ---------------------------------------------------------------------------
# FSPL fit
# ---------------------------------------------------------------------------

def fit_fspl(time, flux, flux_err, pspl_seed=None,
             rho_seeds=(0.01, 0.1, 1.0, 3.0),
             rho_bounds=(1e-4, 20.0), tE_min=0.01, u0_max=10.0):
    """Fit a uniform-source FSPL model in flux space (Fs/Fb analytic).

    Free parameters are (t0, tE, u0, log10 rho). The fit is started from
    each value in ``rho_seeds`` and the lowest-chi2 solution is kept, so a
    fit started near rho -> 0 cannot trap a flat-topped (rho > 1) event in
    the point-source minimum. ``pspl_seed`` (the fit_pspl result) supplies
    t0/tE/u0 starting values and adds one extra start at the PSPL solution.
    """
    time, flux, flux_err = _clean(time, flux, flux_err)

    if len(time) < 10 or np.ptp(time) <= 0:
        return None

    t0_data, tE_data = _initial_guess(time, flux)
    if pspl_seed is not None:
        t0_base, tE_base, u0_base = pspl_seed["t0_fit"], pspl_seed["tE_fit"], pspl_seed["u0_fit"]
    else:
        t0_base, tE_base, u0_base = t0_data, tE_data, 0.3

    t0_pad = _t0_pad(time)
    log_rho_lo, log_rho_hi = np.log10(rho_bounds[0]), np.log10(rho_bounds[1])
    lower = np.array([t0_data - t0_pad, tE_min, 0.0, log_rho_lo])
    upper = np.array([t0_data + t0_pad, max(100.0, np.ptp(time)), u0_max, log_rho_hi])

    def residuals(p):
        t0, tE, u0, log_rho = p
        if tE <= 0 or u0 < 0:
            return np.full_like(flux, 1e6)
        A = fspl_magnification(time, t0, u0, tE, 10.0**log_rho)
        if not np.all(np.isfinite(A)):
            return np.full_like(flux, 1e6)
        Fs, Fb = solve_fs_fb(A, flux, flux_err)
        if not np.isfinite(Fs) or not np.isfinite(Fb):
            return np.full_like(flux, 1e6)
        return (flux - (Fs * A + Fb)) / flux_err

    # Starting points. For rho > 1 the event duration is ~2 rho tE, so tE is
    # scaled down to keep the seeded duration close to the observed one, and
    # u0 is placed inside the source disk.
    starts = []
    if pspl_seed is not None:
        starts.append([t0_base, tE_base, u0_base, log_rho_lo + 1.0])
    for rho in rho_seeds:
        tE_s = tE_base / max(rho, 1.0)
        u0_s = u0_base if rho < u0_base else 0.5 * rho
        starts.append([t0_base, tE_s, u0_s, np.log10(rho)])

    best = None
    for x0 in starts:
        x0 = np.clip(np.asarray(x0, dtype=float), lower + 1e-9, upper - 1e-9)
        try:
            res = least_squares(residuals, x0=x0, bounds=(lower, upper), max_nfev=20000)
        except Exception:
            continue
        if not res.success:
            continue
        if best is None or res.cost < best.cost:
            best = res

    if best is None:
        return None

    t0_fit, tE_fit, u0_fit, log_rho_fit = best.x
    rho_fit = 10.0**log_rho_fit
    A_fit = fspl_magnification(time, t0_fit, u0_fit, tE_fit, rho_fit)
    Fs_fit, Fb_fit = solve_fs_fb(A_fit, flux, flux_err)

    if not np.isfinite(Fs_fit) or not np.isfinite(Fb_fit):
        return None

    chi2, chi2_red = _chi2_summary(Fs_fit * A_fit + Fb_fit, flux, flux_err, 4)

    # u0 = 0 (lens crosses the source centre) and rho at its lower bound
    # (point source) are physical, so only the other bounds are flagged.
    bound_notes = _bound_notes(
        time, ("t0", "tE", "u0", "log10_rho"), best.x, lower, upper,
        skip={("u0", "lower"), ("log10_rho", "lower")},
    )

    return {"t0_fit": t0_fit, "tE_fit": tE_fit, "u0_fit": u0_fit,
            "rho_fit": rho_fit, "t_star_fit": rho_fit * tE_fit,
            "chi2_fspl": chi2, "chi2_red_fspl": chi2_red, "n_points": len(flux),
            "Fs": float(Fs_fit), "Fb": float(Fb_fit), "bound_notes": bound_notes}


# ---------------------------------------------------------------------------
# Candidate wrapper: run both, decide whether finite source is detected
# ---------------------------------------------------------------------------

def _empty_candidate():
    return {
        "t0_fit_raw": np.nan, "u0_fit": np.nan, "tE_fit": np.nan,
        "chi2_pspl": np.nan, "chi2_red_pspl": np.nan,
        "source_flux_pspl": np.nan, "blend_flux_pspl": np.nan,
        "t0_fit_fspl_raw": np.nan, "u0_fit_fspl": np.nan, "tE_fit_fspl": np.nan,
        "rho_fit_fspl": np.nan, "t_star_fspl": np.nan, "chi2_red_fspl": np.nan,
        "chi2_fspl": np.nan, "n_points": np.nan,
        "source_flux_fspl": np.nan, "blend_flux_fspl": np.nan,
        "finite_source_delta_chi2": np.nan, "finite_source": False,
        "fit_model": None,
        "is_candidate": False, "is_ffp_candidate": False,
        "fit_warnings": [],
    }


def _slf_fit(fitter, time, flux, err, finite):
    if len(time) < 10 or np.ptp(time) <= 0:
        return None
    try:
        result = fitter.fit(time, flux, err)
    except RuntimeError:
        return None  # No usable automatic start.
    if not result.optimizer_success or not np.isfinite(result.chi2):
        return None
    t0, tE, u0 = map(float, result.params[:3])
    model = "fspl" if finite else "pspl"
    chi2, reduced = _chi2_summary(result.model_flux, flux, err, 4 if finite else 3)
    notes = []
    if not time.min() <= t0 <= time.max():
        notes.append(f"t0={t0:.2f} outside the data ({time.min():.2f} to {time.max():.2f})")
    fit = {"t0_fit": t0, "tE_fit": tE, "u0_fit": abs(u0), "n_points": len(time),
           f"chi2_{model}": chi2, f"chi2_red_{model}": reduced, "bound_notes": notes,
           "Fs": float(result.fs), "Fb": float(result.fb)}
    if finite:
        rho = float(result.params[3])
        if rho >= 99.0:
            notes.append(f"rho={rho:.4g} at upper bound 100")
        fit.update(rho_fit=rho, t_star_fit=tE * rho)
    return fit


def _slf_classes():
    try:
        from singlelensfitter import PSPLFitter, FSPLFitter
    except ImportError as exc:
        raise ImportError("The singlelensfitter backend requires SingleLensFitter>=0.3.0 "
                          "and Python 3.10 or newer.") from exc
    return PSPLFitter, FSPLFitter


def fit_pspl_candidate(time, flux, flux_err, good_fit_chi2=2.5, ffp_tE_max=2.0,
                       rho_seeds=(0.01, 0.1, 1.0, 3.0),
                       fs_delta_chi2_min=None, fs_u0_rho_max=2.0,
                       fs_min_crossing_points=3,
                       tE_seeds=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0), tE_window=None, fit_backend="singlelensfitter"):
    """Fit PSPL and FSPL to every candidate and report both.

    The default ``singlelensfitter`` backend uses its own automatic starts;
    ``tE_seeds``, ``tE_window`` and ``rho_seeds`` control the SciPy fits.

    ``finite_source`` is True only when all three hold:
      * delta_chi2 = chi2_PSPL - chi2_FSPL exceeds ``fs_delta_chi2_min``
        (default None -> ln N, i.e. the BIC penalty for one extra parameter);
      * the lens passes over or near the source: u0 < fs_u0_rho_max * rho;
      * the source crossing is sampled: at least ``fs_min_crossing_points``
        points within |t - t0| < t_star.

    Candidate gate: the reduced chi2 of the selected model (FSPL if
   ``finite_source`` or PSPL failed, otherwise PSPL) must be below
   ``good_fit_chi2``. The FFP timescale comes from the same model.

    FFP gate: timescale of the selected model. If FSPL is selected with
    rho > 1, tE is degenerate with rho and Fs, so t_star (>= tE) is used.
    """
    out = _empty_candidate()

    time_c, flux_c, err_c = _clean(time, flux, flux_err)
    if fit_backend == "scipy":
        pspl = fit_pspl(time_c, flux_c, err_c, tE_seeds=tE_seeds, tE_window=tE_window)
        fspl = fit_fspl(time_c, flux_c, err_c, pspl_seed=pspl, rho_seeds=rho_seeds)
    elif fit_backend == "singlelensfitter":
        point, finite = _slf_classes()
        pspl = _slf_fit(point(), time_c, flux_c, err_c, False)
        fspl = _slf_fit(finite(), time_c, flux_c, err_c, True)
    else:
        raise ValueError(f"Unknown fit_backend: {fit_backend!r}")

    if pspl is not None:
        out.update({
            "t0_fit_raw": pspl["t0_fit"],
            "u0_fit": pspl["u0_fit"],
            "tE_fit": pspl["tE_fit"],
            "chi2_pspl": pspl["chi2_pspl"],
            "chi2_red_pspl": pspl["chi2_red_pspl"],
            "n_points": pspl["n_points"],
            "source_flux_pspl": pspl["Fs"],
            "blend_flux_pspl": pspl["Fb"],
        })
        out["fit_warnings"] += [f"PSPL fit on bound: {n}" for n in pspl["bound_notes"]]
    if fspl is not None:
        out.update({
            "t0_fit_fspl_raw": fspl["t0_fit"],
            "u0_fit_fspl":     fspl["u0_fit"],
            "tE_fit_fspl":     fspl["tE_fit"],
            "rho_fit_fspl":    fspl["rho_fit"],
            "t_star_fspl":     fspl["t_star_fit"],
            "chi2_red_fspl":   fspl["chi2_red_fspl"],
            "chi2_fspl": fspl["chi2_fspl"],
            "n_points": fspl["n_points"],
            "source_flux_fspl": fspl["Fs"],
            "blend_flux_fspl": fspl["Fb"],
        })
        out["fit_warnings"] += [f"FSPL fit on bound: {n}" for n in fspl["bound_notes"]]

    # --- finite-source selection ---
    finite_source = False
    if pspl is not None and fspl is not None:
        delta_chi2 = pspl["chi2_pspl"] - fspl["chi2_fspl"]
        out["finite_source_delta_chi2"] = delta_chi2
        threshold = np.log(fspl["n_points"]) if fs_delta_chi2_min is None else fs_delta_chi2_min
        n_crossing = int(np.sum(np.abs(time_c - fspl["t0_fit"]) < fspl["t_star_fit"]))
        finite_source = bool(
            delta_chi2 > threshold
            and fspl["u0_fit"] < fs_u0_rho_max * fspl["rho_fit"]
            and n_crossing >= fs_min_crossing_points
        )
    elif pspl is None and fspl is not None:
        # PSPL failed outright (e.g. flat-topped event); FSPL is the only
        # model, but without a null model the source size is not "detected".
        finite_source = False
    out["finite_source"] = finite_source

    # --- candidate gate: reduced chi2 of the selected model ---
    use_fspl = finite_source or pspl is None
    out["fit_model"] = (None if pspl is None and fspl is None
                        else "FSPL" if use_fspl else "PSPL")
    chi2_sel = out["chi2_red_fspl"] if use_fspl else out["chi2_red_pspl"]
    is_candidate = bool(np.isfinite(chi2_sel) and chi2_sel < good_fit_chi2)

    # --- FFP gate: timescale of the selected model ---
    if finite_source:
        timescale = out["t_star_fspl"] if out["rho_fit_fspl"] > 1.0 else out["tE_fit_fspl"]
    elif pspl is not None:
        timescale = out["tE_fit"]
    else:
        timescale = out["tE_fit_fspl"]
    is_ffp_candidate = bool(is_candidate and np.isfinite(timescale) and timescale < ffp_tE_max)

    out["is_candidate"] = is_candidate
    out["is_ffp_candidate"] = is_ffp_candidate
    return out
