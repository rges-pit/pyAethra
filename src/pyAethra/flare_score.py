"""Flare score: how many independent signs of a flare an event shows.

Each sign is True (fired), False (tested, did not fire) or None (could not be
tested). ``flare_score`` is the number of signs that fired, out of
``flare_signs_tested``. Output only: the score does not change the label.

Signs
-----
* fit      : the flare model fits better than the selected PSPL/FSPL fit:
             flare_delta_bic > delta_bic_min and flare_delta_chi2 >
             delta_chi2_min. The quality gates of ``is_flare`` are not
             applied, so a flare model that fits better but not well still
             counts here.
* asymmetry: significant asymmetry of a real size about t0 of the selected
             PSPL/FSPL fit: |asym_snr| > asym_snr_min and |asym| >= asym_min.
             PSPL/FSPL events are symmetric. The size cut matters: bright
             lensing events reach high asym_snr from tiny residual
             mismatches (RMDC26: median |asym| 0.01; flare sets 0.15-0.20).
             Absolute values are used because the sign is measured on
             residuals from the PSPL/FSPL fit and is not a reliable direction.
* short    : timescale of the selected PSPL/FSPL fit < max_timescale (days).
             Flares last at most ~12 h.
* repeats  : at least one further short, isolated bump in the event season.
             A lensing event happens once; a flare star flares again.
"""

import numpy as np

__all__ = ["FLARE_SIGNS", "empty_flare_score", "flare_score", "format_flare_signs"]

FLARE_SIGNS = ("fit", "asymmetry", "short", "repeats")


def empty_flare_score():
    return {"flare_score": np.nan, "flare_signs_tested": np.nan, "flare_signs": ""}


def _selected_timescale(lens_info):
    """Timescale of the selected PSPL/FSPL fit (as in the FFP gate)."""
    use_fspl = lens_info["finite_source"] or not np.isfinite(lens_info["t0_fit_raw"])
    if not use_fspl:
        return lens_info["tE_fit"]
    if lens_info["rho_fit_fspl"] > 1.0:
        return lens_info["t_star_fspl"]
    return lens_info["tE_fit_fspl"]


def _signs(lens_info, flare_info, asym_info, rep_info,
           delta_bic_min, delta_chi2_min, asym_snr_min, asym_min, max_timescale):
    signs = {}

    dbic, dchi2 = flare_info["flare_delta_bic"], flare_info["flare_delta_chi2"]
    signs["fit"] = (bool(dbic > delta_bic_min and dchi2 > delta_chi2_min)
                    if np.isfinite(dbic) and np.isfinite(dchi2) else None)

    a, a_snr = asym_info["asym"], asym_info["asym_snr"]
    signs["asymmetry"] = (bool(abs(a_snr) > asym_snr_min and abs(a) >= asym_min)
                          if np.isfinite(a) and np.isfinite(a_snr) else None)

    ts = _selected_timescale(lens_info)
    signs["short"] = bool(ts < max_timescale) if np.isfinite(ts) and ts > 0 else None

    n_rep = rep_info["n_repeat_bumps"]
    signs["repeats"] = bool(n_rep >= 1) if np.isfinite(n_rep) else None
    return signs


def flare_score(lens_info, flare_info, asym_info, rep_info,
                delta_bic_min=10.0, delta_chi2_min=10.0, asym_snr_min=3.0, asym_min=0.2,
                max_timescale=0.5):
    """Returns (columns dict, signs dict). See the module docstring."""
    signs = _signs(lens_info, flare_info, asym_info, rep_info,
                   delta_bic_min, delta_chi2_min, asym_snr_min, asym_min, max_timescale)
    tested = [k for k in FLARE_SIGNS if signs[k] is not None]
    fired = [k for k in FLARE_SIGNS if signs[k]]
    out = {
        "flare_score": len(fired),
        "flare_signs_tested": len(tested),
        "flare_signs": ",".join(fired),
    }
    return out, signs


def format_flare_signs(out, signs):
    """One line for the run log, e.g. '2/4 fired: fit=yes, asymmetry=no, short=yes, repeats=no'."""
    word = {True: "yes", False: "no", None: "n/a"}
    parts = ", ".join(f"{k}={word[signs[k]]}" for k in FLARE_SIGNS)
    return f"{out['flare_score']}/{out['flare_signs_tested']} fired: {parts}"