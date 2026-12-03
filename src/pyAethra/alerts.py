"""RogueDB alert output: one JSON file per non-flat object.

Reads the results DataFrame from ``run_pipeline_from_dataframe`` and writes
the FSPL fit values only. Fields with no source yet are ``null``.
"""

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["ALERT_FIELDS", "build_alert", "write_alert", "write_alerts"]

ALERT_FIELDS = [
    "alert_datetime",
    "objname",
    "lightcurve_file",
    "RA",
    "Dec",
    "classification",
    "FFP_candidate",
    "alert_notes",
    "alert_origin",
    "fit_model",        # "PSPL" or "FSPL": the selected fit
    "t0",
    "tE",
    "u0",
    "rho",              # null unless finite_source is selected
    "chi2_red",
    "delta_chi2_flat",
    "n_points",
    "peak_mag",
    "baseline_mag",
    "source_mag",
    "blend_mag",
    "period",
    "period_amplitude",
    "flare_model",
    "flare_delta_bic",
    "flare_score",
]

# pyAethra label -> RogueDB classification. "flat" is absent on purpose:
# flat objects do not produce an alert.
_CLASSIFICATION = {
    "microlensing": "Microlensing",
    "ffp": "Microlensing",
    "variable star": "Variable",
    "flare": "Flare",
}

# The pipeline reports t0 as (raw time - 2450000); add it back for full BJD.
_T0_OFFSET = 2450000.0
# Results-table columns for each model's fit values.
_FIT_COLUMNS = {
    "PSPL": {"t0": "t0_fit", "tE": "tE_fit", "u0": "u0_fit",
             "chi2": "chi2_pspl", "chi2_red": "chi2_red_pspl",
             "source_mag": "source_mag_pspl", "blend_mag": "blend_mag_pspl"},
    "FSPL": {"t0": "t0_fit_fspl", "tE": "tE_fit_fspl", "u0": "u0_fit_fspl",
             "chi2": "chi2_fspl", "chi2_red": "chi2_red_fspl",
             "source_mag": "source_mag_fspl", "blend_mag": "blend_mag_fspl"},
}


def _num(x):
    """Plain float, or None for NaN/inf/missing (NaN is not valid JSON)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None

def _int(x):
    """int, or None for NaN/missing."""
    x = _num(x)
    return None if x is None else int(x)


def build_alert(row):
    """Build one alert dict from a results row. Returns None for flat objects."""
    label = row["label"]
    if label not in _CLASSIFICATION:
        return None

    # Selected PSPL/FSPL fit (same rule as the candidate and FFP gates).
    model = row.get("fit_model")
    cols = _FIT_COLUMNS.get(model) if isinstance(model, str) else None
    if cols is None:
        model = None
    fit = ({key: _num(row[col]) for key, col in cols.items()} if cols
           else dict.fromkeys(_FIT_COLUMNS["PSPL"]))

    chi2_flat = _num(row["chi2_flat"])
    n_points = _num(row["n_points"])
    notes = row.get("alert_notes")
    return {
        "alert_datetime": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "objname": str(row["name"]),
        "lightcurve_file": None,
        "RA": _num(row["RA"]),
        "Dec": _num(row["Dec"]),
        "classification": _CLASSIFICATION[label],
        "FFP_candidate": label == "ffp",
        # Pipeline warnings for this object, each starting "WARNING: ".
        "alert_notes": notes if isinstance(notes, str) else "",
        "alert_origin": "pyAethra",
        "fit_model": model,
        "t0": None if fit["t0"] is None else fit["t0"] + _T0_OFFSET,
        "tE": fit["tE"],
        "u0": fit["u0"],
        # rho is only meaningful when the finite-source model was selected.
        "rho": _num(row["rho_fit_fspl"]) if bool(row["finite_source"]) else None,
        "chi2_red": fit["chi2_red"],
        # Evidence for the event over a constant light curve (same season data).
        "delta_chi2_flat": (None if chi2_flat is None or fit["chi2"] is None
                            else chi2_flat - fit["chi2"]),
        "n_points": None if n_points is None else int(n_points),
        "peak_mag": _num(row["peak_mag"]),
        "baseline_mag": _num(row["baseline_mag"]),
        "source_mag": fit["source_mag"],
        "blend_mag": fit["blend_mag"],
        # Strongest Lomb-Scargle period (days) and its peak-to-peak amplitude
        # (mag), reported whether or not the periodic veto fired.
        "period": _num(row["period"]),
        "period_amplitude": _num(row["period_amplitude"]),
        #flare models
        "flare_model": None if row["flare_model"] is None or row["flare_model"] != row["flare_model"] else row[
            "flare_model"],
        "flare_delta_bic": _num(row["flare_delta_bic"]),
        # Flare score: number of flare signs that fired, out of those tested.
        "flare_score": _int(row.get("flare_score")),
    }


def _safe_filename(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))


def write_alert(row, out_dir):
    """Write ``<objname>.json`` for one results row. Returns the path, or None if flat."""
    alert = build_alert(row)
    if alert is None:
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_safe_filename(alert['objname'])}.json"
    path.write_text(json.dumps(alert, indent=2))
    return path


def write_alerts(results_df, out_dir):
    """Write ``<objname>.json`` for every non-flat row. Returns the paths written.

    The pipeline already writes alerts as it runs; use this to rewrite them
    from a results table.
    """
    written = []
    for _, row in results_df.iterrows():
        path = write_alert(row, out_dir)
        if path is not None:
            written.append(path)
    return written
