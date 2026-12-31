"""Main per-DataFrame pipeline driver."""

import os
import platform
import subprocess
import time
import traceback
import warnings
from collections import Counter

import numpy as np
from tqdm.auto import tqdm
import pandas as pd

from .achromatic import achromatic_test_from_event
from .alerts import write_alert
from .asymmetry import asymmetry_from_fit, empty_asymmetry
from .repeats import empty_repeats, repeats_from_fit
from .detection import recurrent_bump_veto
from .flare import empty_flare, flare_vs_lens
from .flare_score import empty_flare_score, flare_score, format_flare_signs
from .global_detection import detect_bump_global
from .logs import fmt, open_run_log
from .photometry import flux_to_mag, resolve_flux
from .pspl import _singopt_classes, _clean, _empty_candidate, fit_pspl_candidate
from .schema import OUTPUT_COLUMNS
from .seasons import analyze_season_scan, assign_seasons
from .variability import periodic_veto_from_other_seasons, in_season_periodic_veto

__all__ = ["run_pipeline_from_dataframe"]

def _label_summary(counts):
    """Live label counts for the progress bar."""
    labels = ("microlensing", "ffp", "flare", "variable star", "flat")
    summary = " ".join(f"{label}={counts[label]}" for label in labels)
    if counts["skipped"]:
        summary += f" skipped={counts['skipped']}"
    return summary

def _empty_result(obj_name):
    """Return a zeroed-out result row for objects with insufficient data."""
    return {
        "name": obj_name, "label": "flat",
        "scan_candidate": False, "best_season": np.nan, "current_season": np.nan,
        "is_flat": True,
        "chi2_flat": np.nan, "dof_flat": np.nan, "chi2_red_flat": np.nan,
        "bump_flag": False, "bump_snr": np.nan,  "n_above_noise": 0,
        "t0_fit": np.nan, "u0_fit": np.nan, "tE_fit": np.nan,
        "chi2_pspl": np.nan, "chi2_red_pspl": np.nan,
        "t0_fit_fspl": np.nan, "u0_fit_fspl": np.nan, "tE_fit_fspl": np.nan,
        "rho_fit_fspl": np.nan, "t_star_fspl": np.nan, "chi2_red_fspl": np.nan,
        "chi2_fspl": np.nan, "n_points": np.nan,
        "source_mag_pspl": np.nan, "blend_mag_pspl": np.nan,
        "source_mag_fspl": np.nan, "blend_mag_fspl": np.nan,
        "fit_model": None,
        "finite_source": False,
        "finite_source_delta_chi2": np.nan,
        "RA": np.nan, "Dec": np.nan,
        "period": np.nan, "period_amplitude": np.nan,
        "baseline_flux": np.nan, "peak_flux": np.nan,
        "baseline_mag": np.nan, "peak_mag": np.nan,
        "periodic": False, "recurrent": False, "chromatic": False,
        "n_seasons": np.nan, "is_achromatic": np.nan,
        "season_candidate": False,
        "alert_notes": "",
        **empty_flare(),
        **empty_asymmetry(),
        **empty_repeats(),
        "repeat_flare": False,
        **empty_flare_score(),
    }

def _first_finite(df, col):
    """First finite value of `col` for this object, or nan if absent."""
    if col is None or col not in df.columns:
        return np.nan
    vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    return float(vals[0]) if len(vals) else np.nan

def _classify(scan_candidate, any_veto, is_ffp, is_flare=False):
    """Collapse the bump/veto/PSPL/flare flags into a single label."""
    if not scan_candidate:
        return "flat"
    if any_veto:
        return "variable star"
    if is_flare:
        return "flare"
    return "ffp" if is_ffp else "microlensing"


# ---------------------------------------------------------------------------
# Settings, config checks, per-step error handling
# ---------------------------------------------------------------------------

def _settings(config):
    """Every setting the run uses, with defaults filled in (written to the log)."""
    _sf = config.get("secondary_filters", config.get("secondary_filter", None))
    return {
        "time_col": config.get("time_col"),
        "group_col": config.get("group_col"),
        "filter_col": config.get("filter_col"),
        "target_filter": config.get("target_filter", "F146"),
        "primary_filter": config.get("primary_filter", "F146"),
        "secondary_filters": [_sf] if isinstance(_sf, str) else list(_sf or []),
        "min_points": config.get("min_points", 10),
        "min_points_above_noise": config.get("min_points_above_noise", 3),
        "noise_sigma": config.get("noise_sigma", 3.0),
        "season_gap_days": config.get("season_gap_days", 100),
        "fit_backend": config.get("fit_backend", "singopt"),
        "ffp_tE_max": config.get("ffp_tE_max", 2.0),
        "good_fit_chi2": config.get("good_fit_chi2", 2.5),
        "current_season": config.get("current_season", None),
        "season_edges": config.get("season_edges", "auto"),
        # NOTE: the periodic vetoes hardcode fap_threshold=1e-6 rather than
        # reading config["fap_threshold"]. See README "Known quirks".
        "fap_threshold": 1e-6,
        "chromatic_min_points": config.get("chromatic_min_points", 5),
        "zero_point": config.get("zero_point", 0.0),
        "recurrent_snr_floor": config.get("recurrent_snr_floor", 25.0),
        "global_bin_days": config.get("global_bin_days", 1.0),
        "global_window_days": tuple(config.get("global_window_days", (20.0, 50.0, 100.0, 200.0, 400.0))),
        "fspl_rho_seeds": tuple(config.get("fspl_rho_seeds", (0.01, 0.1, 1.0, 3.0))),
        "pspl_tE_seeds": tuple(config.get("pspl_tE_seeds", (0.1, 0.3, 1.0, 3.0, 10.0, 30.0))),
        "fs_delta_chi2_min": config.get("fs_delta_chi2_min", None),  # None -> ln N (BIC)
        "fs_u0_rho_max": config.get("fs_u0_rho_max", 2.0),
        "fs_min_crossing_points": config.get("fs_min_crossing_points", 3),
        # In-season periodic veto: runs only when there is no off-event season.
        "in_season_periodic": config.get("in_season_periodic", True),
        "periodic_min_period": config.get("periodic_min_period", 0.02),
        "periodic_amp_frac": config.get("periodic_amp_frac", 0.1),
        "in_season_min_cycles": config.get("in_season_min_cycles", 3.0),
        "in_season_n_segments": config.get("in_season_n_segments", 3),
        "in_season_coherence_min": config.get("in_season_coherence_min", 0.5),
        "in_season_max_phase_diff": config.get("in_season_max_phase_diff", 0.25),
        "ra_col": config.get("ra_col", "ra_deg"),
        "dec_col": config.get("dec_col", "dec_deg"),
        "flare_fit": config.get("flare_fit", True),
        "flare_delta_bic_min": config.get("flare_delta_bic_min", 10.0),
        "flare_delta_chi2_min": config.get("flare_delta_chi2_min", 10.0),
        "flare_min_decay_points": config.get("flare_min_decay_points", 2),
        "flare_decay_sigma": config.get("flare_decay_sigma", 3.0),
        "flare_tau_rise_bounds": tuple(config.get("flare_tau_rise_bounds", (0.01, 1.5))),
        "flare_tau_decay_bounds": tuple(config.get("flare_tau_decay_bounds", (0.01, 3.0))),
        "flare_fwhm_bounds": tuple(config.get("flare_fwhm_bounds", (0.01, 3.0))),
        "local_fit_chi2": config.get("local_fit_chi2", 2.5),
        "asym_window_tE": config.get("asym_window_tE", 2.0),
        "asym_flare_snr": config.get("asym_flare_snr", 3.0),
        "repeat_min_bumps": config.get("repeat_min_bumps", 3),
        "repeat_max_duration": config.get("repeat_max_duration", 0.5),
        "flare_score_asym_min": config.get("flare_score_asym_min", 0.2),
        "flare_score_max_timescale": config.get("flare_score_max_timescale", 0.5),
        "alert_dir": config.get("alert_dir", "alerts"),
        "progress": config.get("progress", True),
    }


def _config_problems(s, df):
    """Problems that would hit every object. Returns a list of messages."""
    problems = []
    if s["fit_backend"] in ("singopt", "singlelensfitter"):
        try:
            _singopt_classes()
        except ImportError as exc:
            problems.append(str(exc))
    elif s["fit_backend"] != "scipy":
        problems.append(f"Unknown fit_backend: {s['fit_backend']!r}")
    if not s["time_col"]:
        problems.append("time_col is not set")
    for key in ("time_col", "group_col", "filter_col"):
        col = s[key]
        if col and col not in df.columns:
            problems.append(f"{key}={col!r} is not a column (available: {list(df.columns)})")
    # A multi-object table with no rows at all in the detection band is a
    # config mistake (e.g. target_filter 'W149' on 2026 data), not a data issue.
    fc, gc = s["filter_col"], s["group_col"]
    if gc and fc and fc in df.columns and s["target_filter"] not in set(df[fc].unique()):
        problems.append(f"target_filter={s['target_filter']!r} not found in column {fc!r} "
                        f"(values: {sorted(map(str, df[fc].unique()))})")
    for key in ("flare_tau_rise_bounds", "flare_tau_decay_bounds", "flare_fwhm_bounds"):
        bounds = s[key]
        if len(bounds) != 2 or not (0 < bounds[0] < bounds[1]):
            problems.append(f"{key}={bounds!r} must be (low, high) with 0 < low < high")
    cs = s["current_season"]
    if cs is not None and not isinstance(cs, (int, np.integer)):
        problems.append(f"current_season={cs!r} must be an integer or null")
    return problems


class _Skip(Exception):
    """Raised inside _process_object when an object cannot be classified."""


def _try(step, notes, fallback, func, *args, **kwargs):
    """Run one pipeline step. On an exception, add a note and return ``fallback``."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        notes.append(f"{step} failed: {type(exc).__name__}: {exc}")
        return fallback


_NO_GLOBAL = {"global_flag": False, "global_snr": np.nan, "global_threshold": np.nan,
              "global_window": np.nan, "global_duration_days": np.nan}


def _chromatic_line(info):
    """One-line summary of the achromatic test for the run log."""
    parts = []
    primary = info.get("primary")
    if primary and primary["summary"]:
        sp = primary["summary"]
        parts.append(f"{primary['band']} peak {fmt(sp['peak_time'], '.2f')} "
                     f"(dflux {fmt(sp['delta_flux'])}, sig {fmt(sp['significance'], '.1f')})")
    elif primary:
        parts.append(f"{primary['band']}: {primary['reason']}")
    for band in info.get("bands", []):
        vote = {True: "confirm", False: "disagree", None: "abstain"}[band["vote"]]
        sb = band["summary"]
        if sb:
            parts.append(f"{band['band']}: {vote} ({band['reason']}; dflux {fmt(sb['delta_flux'])}, "
                         f"sig {fmt(sb['significance'], '.1f')}, dt {fmt(band['dt'], '.2f')} d)")
        else:
            parts.append(f"{band['band']}: {vote} ({band['reason']})")
    if "half_window" in info:
        parts.append(f"window +/-{fmt(info['half_window'], '.1f')} d, tol {fmt(info['time_tol'], '.1f')} d")
    if "reason" in info:
        parts.append(f"result: {info['reason']}")
    return " | ".join(parts) or "not run"


# ---------------------------------------------------------------------------
# One object
# ---------------------------------------------------------------------------

def _process_object(obj_name, obj_df_all, s, notes, debug=False):
    """Classify one object.

    Returns (row, log_lines). Problems in a step are added to ``notes`` and the
    step falls back to a neutral result: a veto that fails counts as not fired,
    a failed lens fit leaves the fit values NaN, a failed flare fit keeps the
    lens label. Raises _Skip if the object cannot be classified at all.
    """
    time_col = s["time_col"]
    obj_df_all = obj_df_all.sort_values(time_col).copy()
    n_seasons = int(obj_df_all["season_id"].nunique())
    ra, dec = _first_finite(obj_df_all, s["ra_col"]), _first_finite(obj_df_all, s["dec_col"])

    filter_col = s["filter_col"]
    if filter_col is not None and filter_col in obj_df_all.columns:
        obj_df_primary = obj_df_all[obj_df_all[filter_col] == s["target_filter"]].copy()
    else:
        obj_df_primary = obj_df_all.copy()

    if len(obj_df_primary) == 0:
        if debug:
            tqdm.write(f"[{obj_name}] SKIP — no rows in primary band '{s['target_filter']}'")
        notes.append(f"no rows in primary band '{s['target_filter']}'")
        row = {**_empty_result(obj_name), "n_seasons": n_seasons, "RA": ra, "Dec": dec}
        return row, [("data", f"{n_seasons} season(s), {len(obj_df_all)} points, none in primary band")]

    season_rows = []
    for season_id, season_df in obj_df_primary.groupby("season_id"):
        t = season_df[time_col].to_numpy()
        f = season_df["_flux"].to_numpy()
        e = season_df["_flux_err"].to_numpy()
        result = _try(f"season scan S{season_id}", notes, None,
                      analyze_season_scan, t, f, e, min_points=s["min_points"],
                      noise_sigma = s["noise_sigma"])
        if result is None:
            continue
        season_rows.append({"season": season_id, "time": t, "flux": f, "flux_err": e,
                            "n_pts": len(season_df), **result})

    if not season_rows:
        raise _Skip("season scan failed in every season: " + " | ".join(notes))

    best = max(season_rows, key=lambda r: r["bump_snr"] if np.isfinite(r["bump_snr"]) else -np.inf)

    # Whole-curve scan at long windows only. The per-season scan cannot see
    # an event whose rise, peak and fall are split across seasonal gaps;
    # this one cannot see a sub-day event. The union keeps each detector in
    # the regime it is good at.
    glob = _try("global scan", notes, _NO_GLOBAL, detect_bump_global,
                obj_df_primary[time_col].to_numpy(),
                obj_df_primary["_flux"].to_numpy(),
                obj_df_primary["_flux_err"].to_numpy(),
                bin_days=s["global_bin_days"], window_days=s["global_window_days"])

    # Require a run of consecutive points above the noise in the event season.
    # Applies to the per-season detection only; global candidates are unaffected.
    enough_above_noise = best["n_above_noise"] >= s["min_points_above_noise"]
    season_candidate = bool(best["bump_flag"] and best["is_non_flat"] and enough_above_noise)
    scan_candidate = bool(season_candidate or glob["global_flag"])
    event_delta_flux = best["peak_flux"] - best["baseline_flux"]

    # The vetoes only separate "variable star" from the lens labels, so they
    # cannot change the label of a non-candidate, which is always "flat".
    period_info = {}  # strongest period found (reported even when no veto)
    periodic_veto, recurrent_veto, veto_chromatic = False, False, False
    veto_period, veto_fap = np.nan, np.nan
    veto_reason = "skipped: not a candidate"
    bump_seasons, n_excursions, is_achromatic = [], 0, np.nan
    chromatic_info = {}  # details behind the achromatic test, for the log

    if scan_candidate:
        periodic_veto, veto_period, veto_fap, veto_reason = _try(
            "periodic veto", notes, (False, np.nan, np.nan, "veto failed"),
            periodic_veto_from_other_seasons,
            obj_df_primary=obj_df_primary, best_season=best["season"],
            time_col=time_col, mag_col="_flux", err_col="_flux_err", season_col="season_id",
            min_points=max(40, s["min_points"]), fap_threshold=s["fap_threshold"],
            min_period=s["periodic_min_period"], max_period=50, min_cycles=4, ceiling_fraction=0.7,
            event_delta_flux=event_delta_flux, amp_frac=s["periodic_amp_frac"], info=period_info,
        )

        recurrent_veto, bump_seasons, n_excursions = _try(
            "recurrent veto", notes, (False, [], 0),
            recurrent_bump_veto, season_rows, snr_floor=s["recurrent_snr_floor"],
        )
        # To disable the recurrent veto, uncomment the line below:
        # recurrent_veto = False

        is_achromatic = _try(
            "chromatic test", notes, None, achromatic_test_from_event,
            obj_df=obj_df_all, time_col=time_col, flux_col="_flux", flux_err_col="_flux_err",
            filter_col=filter_col, t0_guess_raw=best["t0_guess_raw"],
            best_window_days=best["best_window"], primary_filter=s["primary_filter"],
            secondary_filters=s["secondary_filters"], min_points=s["chromatic_min_points"],
            info=chromatic_info,
        )
        veto_chromatic = (is_achromatic is False)

    pspl_info = _empty_candidate()
    if scan_candidate:
        fitted = _try(
            "PSPL/FSPL fit", notes, None, fit_pspl_candidate,
            best["time"], best["flux"], best["flux_err"],
            fit_backend=s["fit_backend"], good_fit_chi2=s["good_fit_chi2"], ffp_tE_max=s["ffp_tE_max"],
            rho_seeds=s["fspl_rho_seeds"], fs_delta_chi2_min=s["fs_delta_chi2_min"],
            fs_u0_rho_max=s["fs_u0_rho_max"], fs_min_crossing_points=s["fs_min_crossing_points"],
            tE_seeds=s["pspl_tE_seeds"], tE_window=best["best_window"],
        )
        if fitted is not None:
            pspl_info = fitted
            pspl_ok = np.isfinite(pspl_info["t0_fit_raw"])
            fspl_ok = np.isfinite(pspl_info["t0_fit_fspl_raw"])
            if not (pspl_ok and fspl_ok):
                n_clean = len(_clean(best["time"], best["flux"], best["flux_err"])[0])
                reason = (f"only {n_clean} usable points (need 10)" if n_clean < 10
                          else "no fit converged")
                if not pspl_ok and not fspl_ok:
                    notes.append(f"PSPL/FSPL fit failed: {reason}")
                elif not fspl_ok:
                    notes.append(f"FSPL fit failed: {reason} (PSPL only)")
                else:
                    notes.append(f"PSPL fit failed: {reason} (FSPL only)")

    # No off-event season to test (e.g. a single short season): look for
    # coherent periodicity in the event season's own PSPL residuals.
    if (s["in_season_periodic"] and scan_candidate and not periodic_veto
            and veto_reason == "not enough off-event data"):
        periodic_veto, veto_period, veto_fap, veto_reason = _try(
            "in-season periodic veto", notes, (periodic_veto, veto_period, veto_fap, veto_reason),
            in_season_periodic_veto,
            best["time"], best["flux"], best["flux_err"],
            t0=pspl_info["t0_fit_raw"], u0=pspl_info["u0_fit"], tE=pspl_info["tE_fit"],
            event_delta_flux=event_delta_flux, fap_threshold=s["fap_threshold"],
            min_period=s["periodic_min_period"], max_period=50, ceiling_fraction=0.7,
            amp_frac=s["periodic_amp_frac"], info=period_info,
            min_cycles=s["in_season_min_cycles"], n_segments=s["in_season_n_segments"],
            coherence_min=s["in_season_coherence_min"],
            max_phase_diff=s["in_season_max_phase_diff"],
        )
    # Asymmetry score (no effect on the label): core = event shape,
    # wing = tilted baseline around a short event (e.g. wide-orbit host).
    # Asymmetry about t0 of the selected PSPL/FSPL fit (output only).
    asym_info = empty_asymmetry()
    if scan_candidate:
        asym_info = _try(
            "asymmetry", notes, empty_asymmetry(), asymmetry_from_fit,
            best["time"], best["flux"], best["flux_err"], pspl_info,
            k=s["asym_window_tE"],
        )
        # Short isolated flares elsewhere in the event season (counted for every
        # candidate; used as a gate for ffp only, below).
    rep_info = empty_repeats()
    if scan_candidate:
        rep_info = _try(
            "repeat bumps", notes, empty_repeats(), repeats_from_fit,
            best["time"], best["flux"], best["flux_err"], pspl_info,
            k=s["asym_window_tE"], max_duration=s["repeat_max_duration"],
        )

    if debug:
        season_summary = ", ".join(
            f"S{r['season']}(n={r['n_pts']},snr={r['bump_snr']:.1f},bump={r['bump_flag']})"
            for r in season_rows
        )
        tqdm.write(
            f"[{obj_name}] "
            f"n_seasons={n_seasons} | "
            f"scan_candidate={scan_candidate} "
            f"(season={season_candidate}, global={glob['global_flag']}"
            f"@snr={glob['global_snr']:.1f}/thr={glob['global_threshold']:.1f}"
            f",win={glob['global_window']:.0f}d,dur={glob['global_duration_days']:.0f}d) "
            f"(bump={best['bump_flag']}, non_flat={best['is_non_flat']}, "
            f"best_snr={best['bump_snr']:.2f}, best_season=S{best['season']}) | "
            f"vetoes: periodic={periodic_veto}({veto_reason}), "
            f"recurrent={recurrent_veto}({n_excursions} excursions, seasons={bump_seasons}), "
            f"chromatic={veto_chromatic}(is_achromatic={is_achromatic}) | "
            f"seasons: [{season_summary}]"
        )

    any_veto = bool(periodic_veto or recurrent_veto or veto_chromatic)

    # Flare fit only for objects that would otherwise be microlensing or ffp.
    flare_info = empty_flare()
    if s["flare_fit"] and scan_candidate and not any_veto:
        flare_info = _try(
            "flare fit", notes, empty_flare(), flare_vs_lens,
            best["time"], best["flux"], best["flux_err"], pspl_info,
            delta_bic_min=s["flare_delta_bic_min"], delta_chi2_min=s["flare_delta_chi2_min"],
            good_fit_chi2=s["good_fit_chi2"], min_decay_points=s["flare_min_decay_points"],
            decay_sigma=s["flare_decay_sigma"], tau_rise_bounds=s["flare_tau_rise_bounds"],
            tau_decay_bounds=s["flare_tau_decay_bounds"], fwhm_bounds=s["flare_fwhm_bounds"],
            local_fit_chi2=s["local_fit_chi2"],
        )
        loc_f, loc_l = flare_info["chi2_red_local_flare"], flare_info["chi2_red_local_lens"]
        if loc_f > s["local_fit_chi2"] and loc_l > s["local_fit_chi2"]:
            notes.append(f"neither lens nor flare model fits the event (local chi2_red "
                         f"lens {loc_l:.1f} / flare {loc_f:.1f}), possible anomaly (binary/caustic)")

    is_ffp = pspl_info["is_ffp_candidate"]
    asym_snr = asym_info["asym_snr"]

    if is_ffp and np.isfinite(asym_snr) and asym_snr < -s["asym_flare_snr"]:
        notes.append(f"FFP significantly asymmetric (asym_snr {asym_snr:.1f}): "
                     f"slower rise than decline, not a point-lens or flare shape")

    # A lensing event happens once; a flare star flares repeatedly.
    n_rep = rep_info["n_repeat_bumps"]
    repeat_flare = bool(is_ffp and not any_veto and np.isfinite(n_rep)
                        and 1 + n_rep >= s["repeat_min_bumps"])

    ident = _classify(scan_candidate, any_veto, is_ffp,
                      flare_info["is_flare"] or repeat_flare)

    # Flare score (output only): how many flare signs fired, for events
    # labelled microlensing, ffp or flare.
    # Flare score (output only): how many flare signs fired, for events
    # labelled microlensing, ffp or flare.
    fscore_info, fscore_signs = empty_flare_score(), None
    if ident in ("microlensing", "ffp", "flare"):
        fscore_info, fscore_signs = _try(
            "flare score", notes, (empty_flare_score(), None), flare_score,
            pspl_info, flare_info, asym_info, rep_info,
            delta_bic_min=s["flare_delta_bic_min"], delta_chi2_min=s["flare_delta_chi2_min"],
            asym_snr_min=s["asym_flare_snr"], asym_min=s["flare_score_asym_min"],
            max_timescale=s["flare_score_max_timescale"],
        )

    t0_output = (
        pspl_info["t0_fit_raw"] - 2450000
        if np.isfinite(pspl_info["t0_fit_raw"]) else np.nan
    )

    t0_fspl_output = (
        pspl_info["t0_fit_fspl_raw"] - 2450000
        if np.isfinite(pspl_info["t0_fit_fspl_raw"]) else np.nan
    )

    zero_point = s["zero_point"]
    row = {
        "name":             obj_name,
        "label":               ident,
        "scan_candidate":   scan_candidate,
        "periodic":    periodic_veto,
        "recurrent":   recurrent_veto,
        "chromatic":   veto_chromatic,
        "n_seasons":        n_seasons,
        "best_season":      best["season"],
        "current_season":   s["current_season"],
        "is_flat":          not best["is_non_flat"],
        "chi2_flat":        best["chi2_flat"],
        "dof_flat":         best["dof_flat"],
        "chi2_red_flat":    best["chi2_red_flat"],
        "bump_flag":        best["bump_flag"],
        "bump_snr":         best["bump_snr"],
        "n_above_noise": best["n_above_noise"],
        "season_candidate": season_candidate,
        "t0_fit":           t0_output,
        "u0_fit":           pspl_info["u0_fit"],
        "tE_fit":           pspl_info["tE_fit"],
        "chi2_pspl":        pspl_info["chi2_pspl"],
        "chi2_red_pspl":    pspl_info["chi2_red_pspl"],
        "t0_fit_fspl":   t0_fspl_output,
        "u0_fit_fspl":   pspl_info["u0_fit_fspl"],
        "tE_fit_fspl":   pspl_info["tE_fit_fspl"],
        "rho_fit_fspl":  pspl_info["rho_fit_fspl"],
        "t_star_fspl":   pspl_info["t_star_fspl"],
        "chi2_red_fspl": pspl_info["chi2_red_fspl"],
        "chi2_fspl": pspl_info["chi2_fspl"],
        "n_points": pspl_info["n_points"],
        # Source / blend flux of each model as magnitudes; nan when the flux
        # is <= 0 (negative blending), which the alert writes as null.
        "source_mag_pspl": float(flux_to_mag(pspl_info["source_flux_pspl"], zero_point)),
        "blend_mag_pspl": float(flux_to_mag(pspl_info["blend_flux_pspl"], zero_point)),
        "source_mag_fspl": float(flux_to_mag(pspl_info["source_flux_fspl"], zero_point)),
        "blend_mag_fspl": float(flux_to_mag(pspl_info["blend_flux_fspl"], zero_point)),
        "fit_model": pspl_info["fit_model"],
        "finite_source": pspl_info["finite_source"],
        "finite_source_delta_chi2": pspl_info["finite_source_delta_chi2"],
        "baseline_flux":    best["baseline_flux"],
        "peak_flux":        best["peak_flux"],
        "baseline_mag":     float(flux_to_mag(best["baseline_flux"], zero_point)),
        "peak_mag":         float(flux_to_mag(best["peak_flux"], zero_point)),
        **flare_info,
        **asym_info,
        **rep_info,
        "repeat_flare": repeat_flare,
        **fscore_info,
        "RA": ra,
        "Dec": dec,
        "period": period_info.get("period", np.nan),
        "period_amplitude": period_info.get("amplitude_mag", np.nan),
        "alert_notes": "; ".join(f"WARNING: {n}" for n in notes),
    }

    # --- lines for the run log ---
    season_summary = ", ".join(
        f"S{r['season']}(n={r['n_pts']}, snr={fmt(r['bump_snr'], '.1f')}, bump={r['bump_flag']})"
        for r in season_rows
    )
    lines = [
        ("data", f"{n_seasons} season(s), best S{best['season']} "
                 f"({best['n_pts']} points), {len(obj_df_primary)} primary-band points in total"),
        ("seasons", season_summary),
        ("scan", f"season={season_candidate} (bump={best['bump_flag']}, "
                 f"non_flat={best['is_non_flat']}, snr {fmt(best['bump_snr'], '.1f')}), "
                 f"above_noise={best['n_above_noise']}/{s['min_points_above_noise']}), "
                 f"global={glob['global_flag']} (snr {fmt(glob['global_snr'], '.1f')}, "
                 f"thr {fmt(glob['global_threshold'], '.1f')}, "
                 f"window {fmt(glob['global_window'], '.0f')} d, "
                 f"duration {fmt(glob['global_duration_days'], '.0f')} d)"),
    ]
    if scan_candidate:
        lines += [
            ("vetoes", f"periodic={periodic_veto} ({veto_reason}) | "
                       f"recurrent={recurrent_veto} ({n_excursions} excursion(s), seasons {list(bump_seasons)}) | "
                       f"chromatic={veto_chromatic} (is_achromatic={is_achromatic})"),
            ("chromatic", _chromatic_line(chromatic_info)),
            ("period", f"{fmt(row['period'])} d, amplitude {fmt(row['period_amplitude'])} mag"),
            ("PSPL", f"t0={fmt(pspl_info['t0_fit_raw'], '.4f')} tE={fmt(row['tE_fit'])} "
                     f"u0={fmt(row['u0_fit'])} chi2_red={fmt(row['chi2_red_pspl'])}"),
            ("FSPL", f"t0={fmt(pspl_info['t0_fit_fspl_raw'], '.4f')} tE={fmt(row['tE_fit_fspl'])} "
                     f"u0={fmt(row['u0_fit_fspl'])} rho={fmt(row['rho_fit_fspl'])} "
                     f"chi2_red={fmt(row['chi2_red_fspl'])} | finite_source={row['finite_source']} "
                     f"(dchi2 {fmt(row['finite_source_delta_chi2'])})"),
            ("asym", f"{fmt(asym_info['asym'])} (snr {fmt(asym_info['asym_snr'], '.1f')})"),
        ]
        if flare_info["flare_model"] is not None:
            lines.append(("flare", f"{flare_info['flare_model']}, "
                                   f"dBIC={fmt(flare_info['flare_delta_bic'])}, "
                                   f"dchi2={fmt(flare_info['flare_delta_chi2'])}, "
                                   f"is_flare={flare_info['is_flare']}"))
        if fscore_signs is not None:
            lines.append(("flare score", format_flare_signs(fscore_info, fscore_signs)))
    return row, lines


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_pipeline_from_dataframe(df, config, debug=False, log=None, object_name=None):
    """
    Run the microlensing pipeline on a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain config['time_col'], plus either
        config['flux_col']/config['flux_err_col'] (used as-is) or
        config['mag_col']/config['err_col'] (converted to flux on entry).
    config : dict
        See example_run.ipynb (Configuration cell) for all keys.
    debug : bool
        If True, print a per-object breakdown of which vetoes fired and why.
    log : RunLog, optional
        Run log to write to. If None, a new log is opened in
        config['log_dir'] (default 'log') for this call.
    object_name : str, optional
        Name for the object when config['group_col'] is None.

    Every object is written to the log as it finishes, and every non-flat
    object's alert is written to config['alert_dir'] (default 'alerts').

    Returns
    -------
    pd.DataFrame with OUTPUT_COLUMNS plus veto/diagnostic columns.
    """
    if log is None:
        with open_run_log(config, "<DataFrame>") as own_log:
            result_df = _run(df, config, debug, own_log, object_name)
        result_df.attrs["log_path"] = str(own_log.path)
        return result_df
    return _run(df, config, debug, log, object_name)


def _run(df, config, debug, log, object_name):
    s = _settings(config)
    log.settings(s)

    problems = _config_problems(s, df)
    if problems:
        raise ValueError("config problem(s):\n  - " + "\n  - ".join(problems))

    time_col, group_col = s["time_col"], s["group_col"]
    current_season = s["current_season"]

    working = df.copy()
    # Single conversion boundary: mag input -> flux here, flux input passes
    # through untouched. Everything downstream is flux-only.
    working["_flux"], working["_flux_err"] = resolve_flux(working, config)

    # Survey-wide season numbering: assigned ONCE on the pooled timestamps of
    # all objects and filters, so season N is the same stretch of time for
    # every object. Seasons after current_season are dropped (simulates
    # running mid-mission).
    working["season_id"] = assign_seasons(
        working[time_col].to_numpy(), gap_days=s["season_gap_days"],
        current_season=current_season, season_edges=s["season_edges"],
    )
    if current_season is not None:
        working = working[working["season_id"] <= current_season]

    grouped = ([(object_name or "single_object", working)] if group_col is None
               else working.groupby(group_col))

    results = []
    counts = Counter()
    n_objects = 1 if group_col is None else working[group_col].nunique()
    bar = tqdm(grouped, total=n_objects, desc="Objects", unit="obj",
               disable=not s["progress"])

    for obj_name, obj_df_all in bar:
        if len(obj_df_all) == 0:
            continue
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        notes = []

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                row, lines = _process_object(obj_name, obj_df_all, s, notes, debug=debug)
            except Exception as exc:
                if isinstance(exc, _Skip):
                    reason, tb = str(exc), None
                else:
                    reason, tb = f"unexpected error: {type(exc).__name__}: {exc}", traceback.format_exc()
                log.object_skipped(obj_name, reason, tb=tb, elapsed=time.perf_counter() - wall_start)
                counts["skipped"] += 1
                bar.set_postfix_str(_label_summary(counts), refresh=False)
                continue

        row["cpu_seconds"] = time.process_time() - cpu_start

        alert_path = None
        if row["label"] != "flat":
            try:
                alert_path = write_alert(row, s["alert_dir"])
            except Exception as exc:
                notes.append(f"alert write failed: {type(exc).__name__}: {exc}")

        log.object(obj_name, row["label"], lines, notes, caught=caught,
                   alert_path=alert_path, elapsed=time.perf_counter() - wall_start)
        results.append(row)
        counts[row["label"]] += 1
        bar.set_postfix_str(_label_summary(counts), refresh=False)

    result_df = pd.DataFrame(results)
    for col in OUTPUT_COLUMNS:
        if col not in result_df.columns:
            result_df[col] = np.nan
    result_df = result_df[OUTPUT_COLUMNS]
    result_df.attrs["log_path"] = str(log.path)
    return result_df

def _cpu_model():
    """CPU model name, or a fallback if the system does not report one."""
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _print_runtime(results, wall_seconds, cpu_seconds):
    """Print run time and machine details so runs can be compared between machines."""
    groups = {
        "flat": ["flat"],
        "variable star": ["variable star"],
        "microlensing/ffp/flare": ["microlensing", "ffp", "flare"],
    }
    means = []
    for name, labels in groups.items():
        values = results.loc[results["label"].isin(labels), "cpu_seconds"]
        means.append(f"{name} {values.mean():.2f} s" if len(values) else f"{name} n/a")

    threads = ", ".join(
        f"{var}={os.environ.get(var, 'not set')}"
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    )
    print("\nRuntime")
    print(f"  Wall time:  {wall_seconds / 3600:.3f} h")
    print(f"  CPU time:   {cpu_seconds / 3600:.3f} CPU-hours")
    print(f"  Mean CPU per object:  {' | '.join(means)}")
    print("Machine")
    print(f"  CPU:      {_cpu_model()} ({os.cpu_count()} cores)")
    print(f"  OS:       {platform.platform()}")
    print(f"  Python:   {platform.python_version()}, NumPy {np.__version__}")
    print(f"  Threads:  {threads}")


def run_and_report(input_path, config, debug=False, output_csv=None):
    from pyAethra import load_and_run

    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    results = load_and_run(input_path, config, debug=debug)
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start

    n = len(results)
    print(f"\nPipeline complete — {n} object(s) processed.")
    print(f"  periodic:    {results['periodic'].sum()}")
    print(f"  recurrent:   {results['recurrent'].sum()}")
    print(f"  chromatic:   {results['chromatic'].sum()}")
    counts = results["label"].value_counts()
    for label in ("microlensing", "ffp", "flare", "variable star", "flat"):
        print(f"  {label:<15} {int(counts.get(label, 0))}")
    if "scan_candidate" in results.columns:
        print(f"  scan_candidate:   {results['scan_candidate'].sum()}")

    if output_csv:
        results.to_csv(output_csv, index=False)
        print(f"  Saved → {output_csv}")

    _print_runtime(results, wall_seconds, cpu_seconds)
    print(f"  Log:      {results.attrs.get('log_path', 'n/a')}")
    return results
