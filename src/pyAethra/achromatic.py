"""Achromaticity test: compare the primary detection band to secondary bands."""

import numpy as np

__all__ = ["achromatic_test_from_event"]


def achromatic_test_from_event(
    obj_df, time_col, flux_col, flux_err_col, filter_col, t0_guess_raw, best_window_days,
    primary_filter="F146", secondary_filters=None, min_points=4, info=None,
):
    """
    Test whether the event is achromatic by comparing the primary detection
    band against one or more secondary bands.

    Works entirely in flux: a brightening is a POSITIVE delta, and the event
    peak is the flux maximum.

    secondary_filters can be a string (one band) or a list of strings
    (multiple bands, e.g. ["F087", "F213"]). Missing or too-sparse bands
    abstain (nan) rather than veto.

    If ``info`` is a dict, it is filled with the details behind the result
    (for the run log): "reason" when the test cannot run, "half_window" and
    "time_tol" in days, "primary" (band summary), and "bands", one entry per
    secondary band with its vote and the reason for it.

    Return values
    -------------
    True  : primary brightens AND at least one secondary confirms,
            none clearly disagree.
    False : primary brightens BUT at least one secondary clearly disagrees
            (wrong direction or peak time offset > tolerance) -> chromatic veto.
    nan   : cannot make a statement (no filter col, no t0, primary too sparse,
            or all secondaries abstained).
    """
    if info is None:
        info = {}

    if filter_col is None or filter_col not in obj_df.columns:
        info["reason"] = "no filter column"
        return np.nan

    if not np.isfinite(t0_guess_raw):
        info["reason"] = "no t0 guess"
        return np.nan

    if secondary_filters is None:
        info["reason"] = "no secondary filters configured"
        return np.nan
    if isinstance(secondary_filters, str):
        secondary_filters = [secondary_filters]


    window = best_window_days
    if not np.isfinite(window) or window <= 0:
        window = 5.0
    half_window = max(2.0, 1.5 * window)
    time_tol    = max(2.0, half_window)
    info["half_window"] = half_window
    info["time_tol"] = time_tol

    def summarize(df_band):
        """Return (summary dict, None), or (None, reason) if the band is too sparse to judge."""
        t = df_band[time_col].to_numpy(dtype=float)
        f = df_band[flux_col].to_numpy(dtype=float)
        e = df_band[flux_err_col].to_numpy(dtype=float)

        valid = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0)
        t, f, e = t[valid], f[valid], e[valid]
        if len(t) < min_points:
            return None, f"too few points: {len(t)} < {min_points}"

        event_mask = np.abs(t - t0_guess_raw) <= half_window
        base_mask  = np.abs(t - t0_guess_raw) >  half_window
        if event_mask.sum() < 2 or base_mask.sum() < 3:
            return None, (f"too few points in event/baseline: "
                          f"{int(event_mask.sum())} (need 2) / {int(base_mask.sum())} (need 3)")

        baseline_flux    = np.median(f[base_mask])
        baseline_scatter = 1.4826 * np.median(np.abs(f[base_mask] - baseline_flux))
        if not np.isfinite(baseline_scatter) or baseline_scatter <= 0:
            baseline_scatter = np.std(f[base_mask])

        event_time = t[event_mask]
        event_flux = f[event_mask]
        event_err  = e[event_mask]

        # Brightening = flux MAXIMUM (was argmin in magnitudes).
        i_peak = np.argmax(event_flux)
        delta  = event_flux[i_peak] - baseline_flux

        local_err = np.median(event_err)
        denom = max(local_err, baseline_scatter, 0.1 * np.median(e))

        return {
            "peak_time":    event_time[i_peak],
            "delta_flux":   delta,
            "significance": delta / denom,
        }, None

    # -- primary band ---------------------------------------------------------
    df_primary = obj_df[obj_df[filter_col] == primary_filter].copy()
    s_primary, why = summarize(df_primary)
    info["primary"] = {"band": primary_filter, "summary": s_primary, "reason": why}
    if s_primary is None:
        info["reason"] = f"primary band {primary_filter}: {why}"
        return np.nan
    if s_primary["delta_flux"] <= 0:
        info["reason"] = f"primary band {primary_filter} does not brighten"
        return False

    # -- secondary bands ------------------------------------------------------
    band_votes = []
    info["bands"] = []

    def vote(filt, value, reason, s=None, dt=np.nan):
        band_votes.append(value)
        info["bands"].append({"band": filt, "vote": value, "reason": reason,
                              "summary": s, "dt": dt})

    for filt in secondary_filters:
        if filt not in obj_df[filter_col].values:
            vote(filt, None, "band missing")
            continue

        s, why = summarize(obj_df[obj_df[filter_col] == filt].copy())

        if s is None:
            vote(filt, None, why)
            continue

        dt = s["peak_time"] - s_primary["peak_time"]

        if s["delta_flux"] <= 0:
            vote(filt, False, "dims instead of brightens", s, dt)
            continue

        if abs(dt) > time_tol:
            vote(filt, False, f"peak offset {abs(dt):.2f} d > tol {time_tol:.2f} d", s, dt)
            continue

        if s["significance"] < 2.0:
            vote(filt, None, f"significance {s['significance']:.2f} < 2", s, dt)
            continue

        vote(filt, True, "brightens at the same time", s, dt)

    # -- combine votes --------------------------------------------------------
    if any(v is False for v in band_votes):
        return False
    if any(v is True for v in band_votes):
        return True
    info["reason"] = "all secondary bands abstained"
    return np.nan
