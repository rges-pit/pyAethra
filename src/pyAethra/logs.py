"""Run log: one time-stamped text file per run, written as each object finishes.

The file is ``<log_dir>/pyAethra_YYYY-MM-DD_HHMMSS.log``. It holds a header
(run info, config, settings used), one block per object, and a footer
(runtime, label counts, objects with warnings, skipped objects, alerts).
Every write is flushed, so the file is complete up to the last finished
object even if the run is interrupted.
"""

import platform
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

__all__ = ["RunLog", "open_run_log", "fmt"]

_RULE = "=" * 78
_MAX_NAMES = 50  # names listed per footer line before "... and N more"


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt(x, spec=".4g"):
    """Number for the log; 'nan' for missing or non-finite values."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return format(x, spec) if np.isfinite(x) else "nan"


def _name_list(names):
    names = list(names)
    shown = ", ".join(str(n) for n in names[:_MAX_NAMES])
    if len(names) > _MAX_NAMES:
        shown += f", ... and {len(names) - _MAX_NAMES} more"
    return shown


class RunLog:
    """Writes the run log. Create with ``open_run_log`` rather than directly."""

    def __init__(self, log_dir="log"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        path = self.log_dir / f"pyAethra_{stamp}.log"
        i = 1
        while path.exists():  # two runs started in the same second
            path = self.log_dir / f"pyAethra_{stamp}_{i}.log"
            i += 1
        self.path = path
        self._fh = open(path, "w", encoding="utf-8")
        self._t_start = time.perf_counter()

        self.labels = Counter()
        self.warned = []
        self.skipped = []
        self.alert_dirs = Counter()
        self._settings_written = False
        self._stopped_by_error = False

    def _write(self, text=""):
        self._fh.write(text + "\n")
        self._fh.flush()

    # -- header -------------------------------------------------------------

    def header(self, input_desc, config):
        try:
            from . import __version__
        except ImportError:
            __version__ = "unknown"
        self._write("pyAethra run log")
        self._write(_RULE)
        self._write(f"started   : {_now()}")
        self._write(f"pyAethra  : {__version__}")
        self._write(f"python    : {platform.python_version()}")
        self._write(f"input     : {input_desc}")
        self._write(f"log file  : {self.path}")
        self._write("config (as given):")
        for key, value in config.items():
            self._write(f"    {key}: {value!r}")
        self._write(_RULE)

    def settings(self, settings):
        """Settings actually used, defaults included. Written once per run."""
        if self._settings_written:
            return
        self._settings_written = True
        self._write("settings used (defaults filled in):")
        for key, value in settings.items():
            self._write(f"    {key}: {value!r}")
        self._write(_RULE)

    # -- per object ---------------------------------------------------------

    def object(self, name, label, lines, notes, caught=(), alert_path=None, elapsed=np.nan):
        """One classified object. ``notes`` are pyAethra warnings for this object."""
        status = "WARNING" if notes else "OK"
        self.labels[label] += 1
        if notes:
            self.warned.append(name)
        if alert_path is not None:
            self.alert_dirs[str(Path(alert_path).parent)] += 1

        self._write(f"[{_now()}] {status:<8} {name}  ->  {label}   ({fmt(elapsed, '.2f')} s)")
        for key, text in lines:
            self._write(f"    {key:<9}: {text}")
        if alert_path is not None:
            self._write(f"    {'alert':<9}: {alert_path}")
        for note in notes:
            self._write(f"    {'WARNING':<9}: {note}")
        if caught:
            counts = Counter(f"{w.category.__name__}: {w.message}" for w in caught)
            shown = "; ".join(f"{msg} (x{n})" for msg, n in counts.most_common(3))
            more = f"; +{len(counts) - 3} other kinds" if len(counts) > 3 else ""
            self._write(f"    {'numpy':<9}: {len(caught)} warning(s): {shown}{more}")
        self._write()

    def object_skipped(self, name, reason, tb=None, elapsed=np.nan):
        """An object that could not be classified at all (no row, no alert)."""
        self.skipped.append((name, reason.splitlines()[0] if reason else ""))
        took = f"   ({fmt(elapsed, '.2f')} s)" if np.isfinite(elapsed) else ""
        self._write(f"[{_now()}] SKIPPED  {name}{took}")
        lines = reason.splitlines() or [""]
        self._write(f"    {'WARNING':<9}: {lines[0]}")
        for line in lines[1:]:
            self._write(f"                {line}")
        if tb:
            for line in tb.rstrip().splitlines():
                self._write(f"        {line}")
        self._write()

    # -- run level ----------------------------------------------------------

    def error(self, message, tb=None):
        """An error that stops the run (e.g. a config problem)."""
        self._stopped_by_error = True
        self._write(f"[{_now()}] ERROR    {message}")
        if tb:
            for line in tb.rstrip().splitlines():
                self._write(f"        {line}")
        self._write()

    def close(self):
        if self._fh.closed:
            return
        n_done = sum(self.labels.values())
        self._write(_RULE)
        self._write(f"finished  : {_now()}" + ("  (run stopped by an error)" if self._stopped_by_error else ""))
        self._write(f"runtime   : {fmt(time.perf_counter() - self._t_start, '.1f')} s")
        self._write(f"objects   : {n_done + len(self.skipped)} "
                    f"({n_done} classified, {len(self.skipped)} skipped)")
        labels = ("microlensing", "ffp", "flare", "variable star", "flat")
        self._write("labels    : " + ", ".join(f"{lab} {self.labels.get(lab, 0)}" for lab in labels))
        self._write(f"warnings  : {len(self.warned)} object(s)"
                    + (f": {_name_list(self.warned)}" if self.warned else ""))
        self._write(f"skipped   : {len(self.skipped)} object(s)"
                    + (f": {_name_list(f'{n} ({r})' for n, r in self.skipped)}" if self.skipped else ""))
        n_alerts = sum(self.alert_dirs.values())
        where = ", ".join(f"{d}/" for d in self.alert_dirs) or "-"
        self._write(f"alerts    : {n_alerts} written to {where}")
        self._write(_RULE)
        self._fh.close()


@contextmanager
def open_run_log(config, input_desc):
    """Open the run log, write the header, and always write the footer.

    An exception that escapes the run is written to the log as an ERROR,
    with its traceback, and then re-raised.
    """
    log = RunLog(config.get("log_dir", "log"))
    log.header(input_desc, config)
    try:
        yield log
    except Exception as exc:
        log.error(f"run stopped: {type(exc).__name__}: {exc}", traceback.format_exc())
        raise
    finally:
        log.close()
        print(f"Log written to {log.path}")
