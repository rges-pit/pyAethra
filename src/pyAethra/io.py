"""Input loaders and the auto-dispatching entry point."""

import glob
import os
import traceback

import pandas as pd

from .logs import open_run_log
from .pipeline import run_pipeline_from_dataframe
from .schema import OUTPUT_COLUMNS

__all__ = ["load_and_run"]

# With one file per object, a file whose columns do not match the config is
# skipped. If this many files in a row fail before any succeeds, the config is
# the likely cause, so the run stops instead of skipping every file.
_STOP_AFTER_FIRST_FAILURES = 3


def _run_one_file(df, config, log, debug, name, state):
    """Run one object's file. Returns the result, or None if it was skipped."""
    try:
        result = run_pipeline_from_dataframe(df, {**config, "group_col": None}, debug=debug,
                                             log=log, object_name=name)
    except Exception as exc:
        state["failures"] += 1
        if not state["succeeded"] and state["failures"] >= _STOP_AFTER_FIRST_FAILURES:
            raise RuntimeError(
                f"the first {state['failures']} files all failed, so this is probably a "
                f"config problem. Last error: {type(exc).__name__}: {exc}"
            ) from exc
        log.object_skipped(name, f"{type(exc).__name__}: {exc}", tb=traceback.format_exc())
        return None
    state["succeeded"] = True
    return result


def _read_table_file(filepath, config):
    """
    Read a single table file into a DataFrame.
    Supports: .parquet, .fits / .fit, .csv, .tsv, and any whitespace-delimited
    text file (including headerless .txt).
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".parquet":
        return pd.read_parquet(filepath)

    if ext in (".fits", ".fit"):
        from astropy.table import Table
        return Table.read(filepath).to_pandas()

    return pd.read_csv(
        filepath,
        sep=config.get("sep", r"\s+"),
        names=config.get("columns"),
        header=config.get("header", None),
        engine="python",
    )


def _file_stem(path, primary_filter, secondary_filter):
    """Strip filter tags and extension to get a matchable object key."""
    base = os.path.basename(path)
    for tag in (f"_{primary_filter}", f"_{secondary_filter}",
                f"-{primary_filter}", f"-{secondary_filter}"):
        base = base.replace(tag, "")
    return os.path.splitext(base)[0]


def _run_single_table(filepath_or_df, config, log, debug=False):
    """One file (or DataFrame) that may contain many objects via group_col."""
    if isinstance(filepath_or_df, pd.DataFrame):
        df = filepath_or_df
        label = "<DataFrame>"
    else:
        label = filepath_or_df
        print(f"Reading {label} …")
        df = _read_table_file(filepath_or_df, config)

    print(f"  {len(df):,} rows, columns: {list(df.columns)}")
    return run_pipeline_from_dataframe(df, config, debug=debug, log=log)


def _run_per_object_files(pattern, config, log, debug=False):
    """One lightcurve per file; filename becomes the object name."""
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[WARNING] No files matched: {pattern!r}")
        log.error(f"no files matched {pattern!r}")
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    print(f"Found {len(files)} file(s) matching {pattern!r}")
    all_results = []
    state = {"failures": 0, "succeeded": False}
    for filepath in files:
        name = os.path.basename(filepath)
        try:
            df = _read_table_file(filepath, config)
        except Exception as exc:
            print(f"  [WARNING] Could not read {filepath}: {exc}")
            log.object_skipped(name, f"could not read {filepath}: {type(exc).__name__}: {exc}")
            continue
        result = _run_one_file(df, config, log, debug, name, state)
        if result is not None:
            all_results.append(result)

    if not all_results:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.concat(all_results, ignore_index=True)[OUTPUT_COLUMNS]


def _run_paired_files(primary_pattern, secondary_pattern, config, log, debug=False):
    """Two per-filter files per object, matched by filename stem."""
    pf = config.get("primary_filter", "F146")
    _sf = config.get("secondary_filters", config.get("secondary_filter"))
    sf = _sf[0] if isinstance(_sf, (list, tuple)) else _sf
    fc = config.get("filter_col")
    if sf is None or fc is None:
        raise ValueError(
            "Paired-file input needs 'secondary_filters' (one band) and "
            "'filter_col' in the config."
        )

    primary_files   = {_file_stem(f, pf, sf): f for f in glob.glob(primary_pattern)}
    secondary_files = {_file_stem(f, pf, sf): f for f in glob.glob(secondary_pattern)}
    all_keys = sorted(set(primary_files) | set(secondary_files))

    if not all_keys:
        print(f"[WARNING] No files matched: {primary_pattern!r} / {secondary_pattern!r}")
        log.error(f"no files matched {primary_pattern!r} / {secondary_pattern!r}")
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    print(f"Found {len(all_keys)} object(s) across paired filter files")
    all_results = []
    state = {"failures": 0, "succeeded": False}
    for key in all_keys:
        pieces = []
        unreadable = []
        for filt, fmap in [(pf, primary_files), (sf, secondary_files)]:
            if key not in fmap:
                continue
            try:
                part = _read_table_file(fmap[key], config)
            except Exception as exc:
                print(f"  [WARNING] Could not read {fmap[key]}: {exc}")
                unreadable.append(f"could not read {fmap[key]}: {type(exc).__name__}: {exc}")
                continue
            part[fc] = filt
            pieces.append(part)
        if not pieces:
            log.object_skipped(key, " | ".join(unreadable) or "no files")
            continue
        df_obj = pd.concat(pieces, ignore_index=True)
        df_obj["name"] = key
        result = _run_one_file(df_obj, config, log, debug, key, state)
        if result is not None:
            all_results.append(result)

    if not all_results:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.concat(all_results, ignore_index=True)[OUTPUT_COLUMNS]


def _dispatch(input_path, config, log, debug=False):
    if isinstance(input_path, pd.DataFrame):
        return _run_single_table(input_path, config, log, debug=debug)

    if isinstance(input_path, tuple):
        if len(input_path) != 2:
            raise ValueError("When input_path is a tuple it must have exactly two elements: "
                             "(primary_glob, secondary_glob).")
        return _run_paired_files(input_path[0], input_path[1], config, log, debug=debug)

    if not isinstance(input_path, str):
        raise TypeError(f"input_path must be a str, tuple, or DataFrame; got {type(input_path).__name__}")

    has_wildcards = any(c in input_path for c in ("*", "?", "["))
    if not has_wildcards:
        return _run_single_table(input_path, config, log, debug=debug)

    return _run_per_object_files(input_path, config, log, debug=debug)


def load_and_run(input_path, config, debug=False):
    """
    Auto-dispatch based on the type / value of input_path.

    Parameters
    ----------
    input_path : str, tuple, or pd.DataFrame
        - pd.DataFrame         → single table; objects identified by group_col
        - tuple of two strings → paired per-filter glob patterns
                                 e.g. ("lc/*_W149.txt", "lc/*_Z087.txt")
        - str (no wildcards)   → single table file (.parquet, .fits, .csv, .txt …)
        - str (with wildcards) → one lightcurve per matched file
    config : dict
        Pipeline configuration. See example_run.ipynb for all keys.
    debug : bool
        If True, print per-object veto breakdown while running.

    The run is logged to config['log_dir'] (default 'log') as
    pyAethra_YYYY-MM-DD_HHMMSS.log, and alerts are written to
    config['alert_dir'] (default 'alerts'), both as each object finishes.

    Returns
    -------
    pd.DataFrame with OUTPUT_COLUMNS. ``results.attrs["log_path"]`` is the log file.
    """
    input_desc = "<DataFrame>" if isinstance(input_path, pd.DataFrame) else repr(input_path)
    with open_run_log(config, input_desc) as log:
        results = _dispatch(input_path, config, log, debug=debug)
    results.attrs["log_path"] = str(log.path)
    return results
