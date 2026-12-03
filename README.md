# pyAethra

**A**utomated **E**vent **T**racker and c**H**aracterizer for **R**oman **A**lerts

A configurable pipeline for detecting **microlensing events** in photometric
light curves. It works with any dataset that has a time column plus either
flux/flux-error or magnitude/magnitude-error columns (names are configurable),
automatically handling file-format detection, multi-object grouping,
observing-season splitting, and multi-band ("achromatic") vetoes.

The pipeline is **flux-native**: magnitudes are converted to flux once on entry
and every statistic downstream is computed in flux space. Magnitudes are
reconstructed only for reporting.

## What it does

For each object the pipeline:

1. Assigns every observation to an observing **season**. Seasons are numbered
   once across the whole input (all objects, all bands), so season *N* is the
   same stretch of time for every object. With `current_season` set, later
   seasons are dropped to simulate a run part-way through the survey.
2. Scans each season for a brightening **bump** (trials-corrected rolling flux
   significance over windows from 0.1 to 50 days) and checks the curve is
   **non-flat** (reduced χ² + consecutive outliers). The best season is the one
   with the highest bump significance. A season bump counts only if at least
   `min_points_above_noise` consecutive points (3 by default) sit more than
   `noise_sigma` × their own error above the season median. A second scan over the whole light
   curve at long windows (20–400 days) catches long events that span season
   gaps.
3. Applies three **checks** to reject variable stars:
   - **periodic** — significant Lomb–Scargle periodicity (periods down to
     `periodic_min_period`, 0.02 d by default, which covers δ Scuti stars) in
     any off-event season, at an amplitude comparable to the event. With no
     off-event season available (e.g. a single short season), the PSPL
     residuals of the event season are searched instead, and the signal must
     repeat coherently across segments of the season so binary-lens structure
     is not mistaken for pulsation,
   - **recurrent** — bumps in more than one *excursion* (non-contiguous bump
     seasons), or one run of more than three contiguous bump seasons. A
     shorter contiguous run is one excursion and does **not** veto, so a
     long-tE event split across a season gap survives,
   - **chromatic** — the brightening disagrees across photometric bands
     (opposite direction, or peak times offset beyond a tolerance).
4. Fits both a **point-source point-lens (PSPL)** and a **finite-source
   point-lens (FSPL)** model to every candidate using SingleLensFitter. Finite-source effects are *selected* only when the
   data require them (see [Finite source](#finite-source)).
5. Fits two **stellar-flare models** (Pitkin and Davenport) to every candidate
   that passed the checks, and compares them with the PSPL/FSPL fits on the
   same data (see [Flare modelling](#flare-modelling)).
6. Flags short-timescale **free-floating-planet (FFP)** candidates. An FFP
   candidate with repeated short bumps in the same season is labelled `flare`.
7. Reports two **scores** that never change the label: the
   [asymmetry](#asymmetry) of the event about its peak, and a
   [flare score](#flare-score) counting independent signs of a flare.
8. Writes one JSON **alert** per non-flat object
   (see [Alerts](#alerts)).
9. Writes one **log** file per run.

Each object gets a single label in the `label` column: `microlensing`, `ffp`,
`flare`, `variable star`, or `flat`. The result is a `pandas.DataFrame`, one
row per object, with the columns listed in
[`OUTPUT_COLUMNS`](https://github.com/rges-pit/pyAethra/blob/main/src/pyAethra/schema.py).

## Installation

For the most up-to-date version:

```bash
git clone https://github.com/rges-pit/pyAethra.git
cd pyAethra
pip install -e .
```

(Note: don't forget the `.` after the `-e`.)

Or the stable version:

```bash
pip install pyAethra
```

Requires Python ≥ 3.10. SingleLensFitter is installed automatically and fits the PSPL and FSPL models by default.

### Troubleshooting: installing on macOS

SingleLensFitter contains C++ code that is compiled during the install. If
`pip install` fails with

```
fatal error: 'vector' file not found
```

the compiler cannot find the standard C++ headers. This usually means Apple's
Command Line Tools are missing or out of date (common after a macOS update).
SingleLensFitter also needs OpenMP, which Apple's compiler does not include.

1. Install the Command Line Tools:

   ```bash
   xcode-select --install
   ```

   If they are reported as already installed, they may be stale. Reinstall them:

   ```bash
   sudo rm -rf /Library/Developer/CommandLineTools
   xcode-select --install
   ```

2. Install OpenMP into your conda environment:

   ```bash
   conda install -c conda-forge llvm-openmp
   ```

3. Retry the install from the same terminal:

   ```bash
   pip install pyAethra
   ```

## Quick start

```python
from pyAethra import load_config, load_and_run

config = load_config("config.yaml")
results = load_and_run("data.parquet", config)
print(results)
```

See [`examples/config.yaml`](https://github.com/rges-pit/pyAethra/blob/main/examples/config.yaml)
for a fully commented template, and
[`examples/example_run.ipynb`](https://github.com/rges-pit/pyAethra/blob/main/examples/example_run.ipynb)
for a complete run on the RMDC26 beginner tier read directly from Hugging Face.

The config can also be a plain dict:

```python
config = {
    "time_col": "bjd",
    "mag_col":  "mag",
    "err_col":  "mag_err",
    "group_col": "name",   # column identifying each object in the table
}
```

If your data is already in flux, give the flux columns instead — nothing else
changes:

```python
config = {
    "time_col":     "bjd",
    "flux_col":     "flux_uJy",
    "flux_err_col": "flux_err_uJy",
    "group_col":    "name",
    "zero_point":   23.9,      # AB zero point for µJy; used for the reported magnitudes
}
```

`load_and_run` auto-dispatches on the input type:

| `input_path`                                | Interpreted as |
|---------------------------------------------|----------------|
| `pd.DataFrame`                              | One table; objects split by `group_col` |
| `"data.parquet"` / `.fits` / `.csv` / `.txt`| One table file |
| `"lc/*.txt"` (glob)                         | One light curve per matched file |
| `("lc/*_F146.txt", "lc/*_F087.txt")`        | Paired per-filter files matched by filename stem |

You can also call the per-DataFrame driver directly:

```python
from pyAethra import run_pipeline_from_dataframe
results = run_pipeline_from_dataframe(df, config)
```

Or run and print a summary of the veto counts and label tally in one call:

```python
from pyAethra.pipeline import run_and_report
results = run_and_report("data.parquet", config, output_csv="results.csv")
```

## Configuration from a YAML file

Rather than writing the `config` dict inline, keep all settings in a YAML file
and version it alongside your results, so every run records exactly how it was
configured.

```python
from pyAethra import load_config, load_and_run

config = load_config("config.yaml")
results = load_and_run("data.parquet", config)
```

Keys you omit fall back to the built-in defaults; YAML `null` maps to Python
`None` (e.g. `group_col: null` means one object per file).

From the command line:

```bash
pyAethra data.parquet --config config.yaml -o results.csv
```

CLI flags override values in the YAML file. Run `pyAethra --help` for the full
option list.

## Configuration reference

### Required

`time_col` is always required, plus **one** photometry pair.

| Key            | Meaning |
|----------------|---------|
| `time_col`     | Time column (e.g. BJD) |
| `mag_col`      | Magnitude column (converted to flux on entry) |
| `err_col`      | Magnitude-uncertainty column |
| `flux_col`     | Flux column — used instead of `mag_col` when present in the data; passed through untouched |
| `flux_err_col` | Flux-uncertainty column — required whenever `flux_col` is used |

If both pairs are configured, the flux columns are used when they exist in the
data and the magnitude columns otherwise, so one config can serve datasets in
either form.

### Grouping & input parsing

| Key        | Default    | Meaning |
|------------|------------|---------|
| `group_col`| `None`     | Column whose unique values identify each source. `None` = one object per file/DataFrame. |
| `ra_col`   | `"ra_deg"` | Right-ascension column, copied to the `RA` output. Missing column → `NaN`. |
| `dec_col`  | `"dec_deg"`| Declination column, copied to the `Dec` output. Missing column → `NaN`. |
| `sep`      | `r"\s+"`   | Separator regex for text files (`","` for CSV). |
| `header`   | `None`     | Header row index for text files; `None` = no header. |
| `columns`  | `None`     | Column names to assign when there is no header row. |

### Seasons

| Key               | Default  | Meaning |
|-------------------|----------|---------|
| `season_gap_days` | `100`    | Day gap that separates observing seasons. |
| `season_edges`    | `"auto"` | `"auto"` finds seasons from gaps longer than `season_gap_days`; or a list of season start times (season 1 first). |
| `current_season`  | `None`   | Keep seasons `1..N` and drop later ones (simulates running mid-mission). `None` runs on all seasons. If the data contain fewer than `N` seasons, they are assumed to end in season `N`. |

### Photometry

| Key          | Default | Meaning |
|--------------|---------|---------|
| `zero_point` | `0.0`   | Zero point for the mag ↔ flux conversion and for every reported magnitude (`baseline_mag`, `peak_mag`, `source_mag_pspl`/`_fspl`, `blend_mag_pspl`/`_fspl`). Use `23.9` for flux in µJy (AB). For magnitude input it cancels out. |

### Filters / achromatic test

| Key                | Default  | Meaning |
|--------------------|----------|---------|
| `filter_col`       | `None`   | Band column. `None` skips the achromatic test. |
| `target_filter`    | `"F146"` | Band used for event detection and fitting. |
| `primary_filter`   | `"F146"` | Primary band in the achromatic test. |
| `secondary_filters`| `None`   | One band (str) or several (list) to compare against. `secondary_filter` (singular) is accepted as an alias. |
| `chromatic_min_points` | `5` | Min points per band for the achromatic test. |

### Detection

| Key                  | Default | Meaning |
|----------------------|---------|---------|
| `min_points`         | `10`    | Minimum points per season to analyse. |
| `min_points_above_noise` | `3` | Minimum run of consecutive points above the noise for a season bump to count. Applies to the per-season scan only, not the whole-light-curve scan. |
| `noise_sigma`        | `3.0`   | A point is above the noise when (flux − season median) / flux error exceeds this. |
| `global_bin_days`    | `1.0`   | Bin width (days) for the whole-light-curve scan. |
| `global_window_days` | `[20, 50, 100, 200, 400]` | Window widths (days) for the whole-light-curve scan. |
| `recurrent_snr_floor` | `25.0`  | Minimum `bump_snr` for a season to count as a bump season in the recurrent check. |

### Periodicity

| Key                        | Default | Meaning |
|----------------------------|---------|---------|
| `periodic_min_period`      | `0.02`  | Shortest period (days) searched; covers δ Scuti stars. |
| `periodic_amp_frac`        | `0.1`   | A period vetoes only if its amplitude is at least this fraction of the event Δflux. |
| `in_season_periodic`       | `True`  | Search the PSPL residuals of the event season when there is no off-event season. |
| `in_season_min_cycles`     | `3.0`   | Minimum cycles in the event season for the in-season search. |
| `in_season_n_segments`     | `3`     | Segments the event season is split into for the coherence check. |
| `in_season_coherence_min`  | `0.5`   | Minimum ratio of smallest to largest segment amplitude. |
| `in_season_max_phase_diff` | `0.25`  | Maximum phase difference (cycles) between a segment and the whole-season fit. |


### Fitting

| Key                      | Default | Meaning |
|--------------------------|---------|---------|
| `good_fit_chi2`          | `2.5`   | Reduced-χ² threshold for an acceptable fit of the selected model (PSPL, or FSPL when finite source is selected). Also used for the flare model. |
| `ffp_tE_max`             | `2.0`   | Max timescale (days) to flag a free-floating-planet candidate. |
| `fit_backend`            | `"singlelensfitter"` | Single-lens fitter for PSPL and FSPL. `"scipy"` uses the built-in SciPy fitter (and the two seed settings below). |
| `fit_backend` | `singlelensfitter` | Single-lens fitter. Select `scipy` to use the previous implementation. |
| `pspl_tE_seeds`          | `[0.1, 0.3, 1.0, 3.0, 10.0, 30.0]` | Starting values of tE (days) for the SciPy PSPL fit; the lowest-χ² result is kept. |
| `fspl_rho_seeds`         | `[0.01, 0.1, 1.0, 3.0]` | Starting values of ρ for the SciPy FSPL fit; the lowest-χ² result is kept. |
| `fs_delta_chi2_min`      | `None`  | Δχ² (PSPL − FSPL) needed to select finite source. `None` = ln N (the BIC penalty for one extra parameter). |
| `fs_u0_rho_max`          | `2.0`   | Finite source only if u₀ < this × ρ. |
| `fs_min_crossing_points` | `3`     | Minimum points within \|t − t₀\| < t★ (the source crossing must be sampled). |

### Flare modelling

| Key                      | Default        | Meaning |
|--------------------------|----------------|---------|
| `flare_fit`              | `True`         | Fit the flare models. `False` skips them; no object is then labelled `flare`. |
| `flare_delta_bic_min`    | `10.0`         | ΔBIC (PSPL/FSPL − flare) needed for `flare`. |
| `flare_delta_chi2_min`   | `10.0`         | Δχ² (PSPL/FSPL − flare) needed for `flare`. |
| `flare_min_decay_points` | `2`            | Minimum points after the peak where the flare model is above `flare_decay_sigma` × the flux error. |
| `flare_decay_sigma`      | `3.0`          | Significance used to count decay points. |
| `local_fit_chi2`         | `2.5`          | Reduced-χ² threshold for the flare model on the event window. |
| `flare_tau_rise_bounds`  | `[0.01, 1.5]`  | Bounds (days) on the Pitkin rise timescale. |
| `flare_tau_decay_bounds` | `[0.01, 3.0]`  | Bounds (days) on the Pitkin decay timescale. |
| `flare_fwhm_bounds`      | `[0.01, 3.0]`  | Bounds (days) on the Davenport FWHM. |

### Asymmetry, repeats and flare score

| Key                         | Default | Meaning |
|-----------------------------|---------|---------|
| `asym_window_tE`            | `2.0`   | Half-width of the asymmetry window, in units of the timescale of the selected PSPL/FSPL fit. Also the half-width (× timescale) of the event mask for the repeat search. |
| `asym_flare_snr`            | `3.0`   | \|`asym_snr`\| above which the `asymmetry` flare sign can fire. |
| `flare_score_asym_min`      | `0.2`   | \|`asym`\| at or above which the `asymmetry` flare sign can fire. |
| `flare_score_max_timescale` | `0.5`   | Timescale (days) of the selected PSPL/FSPL fit below which the `short` flare sign fires. |
| `repeat_max_duration`       | `0.5`   | Longest window (days) searched for repeat bumps. |
| `repeat_min_bumps`          | `3`     | Total bumps in the season (the event plus repeats) at which an FFP candidate is labelled `flare`. |

### Output

| Key         | Default    | Meaning |
|-------------|------------|---------|
| `alert_dir` | `"alerts"` | Directory the JSON alerts are written to during the run. |
| `log_dir`   | `"log"`    | Directory the run log is written to. |
| `progress`  | `True`     | Show a progress bar with live label counts. |

## Output columns

One row per object.

| Column | Type | Description |
|---|---|---|
| `name` | str | Object identifier |
| `RA` | float | Right ascension (from `ra_col`) |
| `Dec` | float | Declination (from `dec_col`) |
| `label` | str | Classification: `microlensing`, `ffp`, `flare`, `variable star`, or `flat` |
| `periodic` | bool | Rejected by periodicity veto |
| `recurrent` | bool | Rejected by recurrent bump veto |
| `chromatic` | bool | Rejected by chromatic veto |
| `current_season` | int | The `current_season` the run used (`None` = all seasons) |
| `is_flat` | bool | Best season is consistent with a flat baseline |
| `chi2_flat` | float | χ² of the flat-model fit |
| `dof_flat` | int | Degrees of freedom of the flat model |
| `chi2_red_flat` | float | Reduced χ² of the flat model |
| `bump_flag` | bool | Trials-corrected bump detected |
| `bump_snr` | float | Peak bump significance |
| `n_above_noise` | int | Longest run of consecutive points above the noise in the best season |
| `t0_fit` | float | PSPL peak time (BJD − 2450000) |
| `u0_fit` | float | PSPL impact parameter |
| `tE_fit` | float | PSPL Einstein crossing time (days) |
| `chi2_pspl` | float | χ² of the PSPL fit |
| `chi2_red_pspl` | float | Reduced χ² of the PSPL fit |
| `t0_fit_fspl` | float | FSPL peak time (BJD − 2450000) |
| `u0_fit_fspl` | float | FSPL impact parameter |
| `tE_fit_fspl` | float | FSPL Einstein crossing time (days) |
| `rho_fit_fspl` | float | FSPL source radius ρ (Einstein radii) |
| `t_star_fspl` | float | Source crossing time t★ = ρ tE (days) |
| `chi2_red_fspl` | float | Reduced χ² of the FSPL fit |
| `chi2_fspl` | float | χ² of the FSPL fit |
| `n_points` | int | Number of points the fits used |
| `finite_source` | bool | Finite-source effects selected (see below) |
| `finite_source_delta_chi2` | float | χ²(PSPL) − χ²(FSPL) |
| `fit_model` | str | Selected fit: `PSPL`, or `FSPL` when finite source is selected (or PSPL failed) |
| `baseline_flux` | float | Median flux of the best season |
| `peak_flux` | float | Maximum flux of the best season |
| `baseline_mag` | float | Baseline flux as a magnitude |
| `source_mag_pspl` | float | PSPL source flux as a magnitude |
| `blend_mag_pspl` | float | PSPL blend flux as a magnitude (`NaN` for negative blending) |
| `source_mag_fspl` | float | FSPL source flux as a magnitude |
| `blend_mag_fspl` | float | FSPL blend flux as a magnitude (`NaN` for negative blending) |
| `peak_mag` | float | Peak flux as a magnitude |
| `period` | float | Strongest Lomb–Scargle period (days), reported whether or not the periodic veto fired |
| `period_amplitude` | float | Peak-to-peak amplitude of that period (mag) |
| `scan_candidate` | bool | Season bump detected, season non-flat and enough points above the noise; or whole-curve bump detected |
| `asym` | float | Asymmetry of the event about t₀ of the selected PSPL/FSPL fit, in [−1, 1] (see [Asymmetry](#asymmetry)) |
| `asym_snr` | float | Significance of `asym` |
| `is_flare` | bool | Flare model selected over PSPL/FSPL |
| `flare_model` | str | Flare model with the lower BIC: `pitkin` or `davenport` |
| `flare_delta_bic` | float | BIC(PSPL/FSPL) − BIC(flare); positive favours the flare |
| `flare_delta_chi2` | float | χ²(PSPL/FSPL) − χ²(flare) |
| `flare_asymmetry` | float | Rise/decay asymmetry of the fitted flare shape (0.407 for Davenport, which has a fixed shape) |
| `bic_lens` | float | BIC of the better of PSPL and FSPL |
| `chi2_red_local_flare` | float | Reduced χ² of the flare model on the event window |
| `chi2_red_local_lens` | float | Reduced χ² of the better of PSPL and FSPL on the event window |
| `n_local_points` | int | Number of points in the event window |
| `t_peak_pitkin` | float | Pitkin peak time |
| `tau_rise_pitkin` | float | Pitkin Gaussian rise timescale (days) |
| `tau_decay_pitkin` | float | Pitkin exponential decay timescale (days) |
| `amplitude_pitkin` | float | Pitkin flare amplitude (flux) |
| `baseline_pitkin` | float | Pitkin baseline (flux) |
| `chi2_red_pitkin` | float | Reduced χ² of the Pitkin fit |
| `bic_pitkin` | float | BIC of the Pitkin fit |
| `n_decay_points_pitkin` | int | Significant points after the Pitkin peak |
| `t_peak_davenport` | float | Davenport peak time |
| `fwhm_davenport` | float | Davenport FWHM (days) |
| `amplitude_davenport` | float | Davenport flare amplitude (flux) |
| `baseline_davenport` | float | Davenport baseline (flux) |
| `chi2_red_davenport` | float | Reduced χ² of the Davenport fit |
| `bic_davenport` | float | BIC of the Davenport fit |
| `n_decay_points_davenport` | int | Significant points after the Davenport peak |
| `n_repeat_bumps` | int | Further short, isolated bumps in the event season (see [Flare score](#flare-score)) |
| `repeat_flare` | bool | FFP candidate relabelled `flare` because of repeat bumps |
| `flare_score` | int | Number of flare signs that fired |
| `flare_signs_tested` | int | Number of flare signs that could be tested |
| `flare_signs` | str | Comma-separated list of the signs that fired, e.g. `fit,short` |
| `cpu_seconds` | float | CPU time spent on the object |

## How the label is decided

```
scan_candidate = (bump_flag AND is_non_flat AND n_above_noise >= min_points_above_noise
                  in the best season) OR whole-curve bump
any_veto       = periodic OR recurrent OR chromatic

not scan_candidate                       -> "flat"
scan_candidate AND any_veto              -> "variable star"
is_flare OR repeat_flare                 -> "flare"
good fit AND timescale < ffp_tE_max      -> "ffp"
otherwise                                -> "microlensing"
```

"Good fit" means the reduced χ² of the selected model is below `good_fit_chi2`.
The timescale is tE of the selected model, or t★ when finite source is selected
with ρ > 1. A poor fit leaves the object as `microlensing`.

The asymmetry and the flare score never change the label.

`flat` means *no candidate event was found*, not that the light curve is
constant. A variable star that never shows an event-like bump is labelled
`flat`: the variable-star checks run only on candidates.

## Finite source

PSPL and FSPL are fitted to every candidate and both are reported. The FSPL
model is *selected* only when all three hold:

- Δχ² = χ²(PSPL) − χ²(FSPL) exceeds `fs_delta_chi2_min` (default ln N);
- the lens passes over or near the source: u₀ < `fs_u0_rho_max` × ρ;
- the source crossing is sampled: at least `fs_min_crossing_points` points
  within \|t − t₀\| < t★.

## Flare modelling

Short stellar flares can pass the detection scan and the variable-star checks
and then be fitted by a short PSPL/FSPL event. To separate them, two flare
models are fitted in flux space to every candidate that would otherwise be
`microlensing` or `ffp`, on the same data as the PSPL/FSPL fits so the BICs
are directly comparable. Candidates already labelled `variable star` are not
fitted.

- **Pitkin** (Pitkin et al. 2014): Gaussian rise before the peak, exponential
  decay after it. Free shape, with independent rise and decay timescales
  (τ_rise ≤ τ_decay). Five parameters.
- **Davenport** (Davenport et al. 2014): the empirical flare template, a
  quartic rise over one FWHM and a double-exponential decay. Fixed shape, with
  the FWHM as its only timescale. Four parameters.

The amplitude and baseline are solved analytically at every step, as Fs and Fb
are in the PSPL/FSPL fits. Both flare models are always reported; the one with
the lower BIC is compared with the better of PSPL and FSPL. The object is
labelled `flare` only when all of the following hold for that model:

- ΔBIC = BIC(PSPL/FSPL) − BIC(flare) > `flare_delta_bic_min`;
- Δχ² = χ²(PSPL/FSPL) − χ²(flare) > `flare_delta_chi2_min`. Davenport has one
  parameter fewer than PSPL, so it gains ln N in BIC without fitting any
  better; this stops a tie from passing;
- the flare model's reduced χ² is below `good_fit_chi2`;
- at least `flare_min_decay_points` points after the peak are above
  `flare_decay_sigma` × the flux error, so the decay is actually sampled;
- the flare model's reduced χ² on the **event window** is below
  `local_fit_chi2`. The window is the points where either model is more than
  one median flux error above its own baseline. Over a whole season a day of
  large residuals barely moves the reduced χ², so without this a flare could
  win while describing the event badly (e.g. a caustic crossing).

Ties, and objects without a usable fit, keep the PSPL/FSPL label. When neither
the flare model nor PSPL/FSPL fits the event window, a warning is added to
`alert_notes` (possible binary or caustic anomaly).

## Asymmetry

A model-free measure of how asymmetric the event is about t₀ of the selected
PSPL/FSPL fit. PSPL and FSPL events are symmetric; a flare rises fast and
decays slowly.

The light curve is mirrored about t₀, and the distance from t₀ is split into
bins out to `asym_window_tE` × the timescale of the selected fit (t★ when
finite source is selected with ρ > 1). In each bin the mean residual from the
PSPL/FSPL fit after t₀ is compared with the mean residual before t₀, so only
asymmetry the fit cannot explain counts. Only bins with data on both sides are
used, so seasonal or daily gaps do not bias it.

```
asym     = Σ(after − before) / Σ(after + before)      in [−1, 1]
asym_snr = Σ(after − before) / its uncertainty
```

Positive `asym` means more light after the peak than the fit predicts.
`asym_snr` says whether the difference is real: for faint or sparsely sampled
events it goes to ~0 rather than guessing. If the scatter outside the window
is larger than the quoted errors imply, the uncertainty is inflated by
√χ²_red there (never deflated).

The asymmetry is a **score, not a veto**: parallax, binaries and wide-orbit
planets also make real lensing events asymmetric. It feeds the
[flare score](#flare-score), where it counts only when both its significance
and its size pass their bounds. An FFP candidate with `asym_snr` <
−`asym_flare_snr` (slower rise than decline, neither a PSPL/FSPL nor a flare
shape) gets a warning in `alert_notes`.

## Flare score

Some flares come out as `microlensing` or `ffp`, and some lensing events come
out as `flare`. The flare score gives a graded view instead: it counts how many
independent signs of a flare an event shows. It never changes the label —
make your own cuts on it.

The score is computed for objects labelled `microlensing`, `ffp` or `flare`.
Each sign either fires, does not fire, or cannot be tested (e.g. when the
flare fit is switched off with `flare_fit: false`).
`flare_score` is the number that fired, out of `flare_signs_tested`, and
`flare_signs` lists the ones that fired.

| Sign | Fires when | Why |
|---|---|---|
| `fit` | The flare model fits better than the selected PSPL/FSPL fit: ΔBIC > `flare_delta_bic_min` and Δχ² > `flare_delta_chi2_min`. The quality checks of `is_flare` are not applied, so a flare model that fits better but not well still counts. | Direct model comparison. |
| `asymmetry` | \|`asym_snr`\| > `asym_flare_snr` (3) **and** \|`asym`\| ≥ `flare_score_asym_min` (0.2) | PSPL/FSPL events are symmetric. Both bounds are needed: bright lensing events reach a high `asym_snr` from tiny residual mismatches (RMDC26: median \|`asym`\| 0.01; flare sets 0.15–0.20), and a large `asym` on a faint event can be noise. The sign is not used, as it is measured on residuals from the fit. |
| `short` | Timescale of the selected PSPL/FSPL fit < `flare_score_max_timescale` (0.5 d) | Flares last at most ~12 h. |
| `repeats` | At least one further short, isolated bump in the event season (`n_repeat_bumps` ≥ 1) | A lensing event happens once; a flare star flares again. |

For `repeats`, the event itself is masked over \|t − t₀\| <
max(`asym_window_tE` × timescale, `repeat_max_duration`), so caustic spikes
belonging to the event are never counted. The rest of the season is searched
at windows up to `repeat_max_duration` with the same trials-corrected
threshold as the detection scan (errors rescaled by the robust scatter of the
data). A bump counts only if the flux on both flanks is consistent with
baseline, so a long excursion (e.g. the host-star event around a wide-orbit
planet) is not counted.

The score is written to the alerts; which signs fired, including those that
did not and those that could not be tested, is written to the run log.

## Alerts

`write_alerts` writes one JSON file per non-flat object (`<objname>.json`) for
RogueDB:

```python
from pyAethra import write_alerts
paths = write_alerts(results, "alerts")
```

Fields, in order (`ALERT_FIELDS`):

| Field | Description |
|---|---|
| `alert_datetime` | UTC time the alert was written |
| `objname` | Object identifier |
| `lightcurve_file` | Light-curve location (`null` until available) |
| `RA`, `Dec` | Coordinates |
| `classification` | `Microlensing` (also for FFPs), `Flare` or `Variable` |
| `FFP_candidate` | `true` for FFP candidates |
| `alert_notes` | Free-text notes |
| `alert_origin` | `pyAethra` |
| `fit_model` | Selected fit, `PSPL` or `FSPL`; the fit fields below come from this model (`null` if both fits failed) |
| `t0` | Peak time (full BJD) |
| `tE`, `u0` | Timescale (days) and impact parameter |
| `rho` | FSPL ρ, or `null` unless finite source is selected |
| `chi2_red` | Reduced χ² of the selected fit |
| `delta_chi2_flat` | χ²(flat) − χ²(selected fit): evidence for the event over a constant light curve |
| `n_points` | Number of points the fit used |
| `peak_mag`, `baseline_mag` | Peak and baseline magnitude from the data |
| `source_mag`, `blend_mag` | Source and blend magnitude of the selected fit (`blend_mag` is `null` for negative blending) |
| `period`, `period_amplitude` | Strongest period (days) and its peak-to-peak amplitude (mag) |
| `flare_model` | Flare model with the lower BIC (`pitkin` or `davenport`), or `null` if not fitted |
| `flare_delta_bic` | BIC(PSPL/FSPL) − BIC(flare); positive favours the flare |
| `flare_score` | Number of flare signs that fired (see [Flare score](#flare-score)) |

Missing or non-finite values are written as `null`.

## Run log

Every run writes a log to `log_dir`, named
`pyAethra_YYYY-MM-DD_HHMMSS.log` from the start time. It holds:

- a header: run information, the config, and the settings used;
- one block per object: the vetoes and why each fired or was skipped, the
  PSPL/FSPL and flare fits, and which flare signs fired, did not fire, or
  could not be tested;
- a footer: runtime, label counts, objects with warnings, skipped objects,
  and the alerts written.

The log is written as each object finishes, so it is complete up to the last
finished object even if the run is interrupted. An object that fails is
logged and skipped, and the run moves on to the next object. Failed objects
are left out of the results table and produce no alert.

## Package layout

```
src/pyAethra/
├── __init__.py          # public API
├── schema.py            # OUTPUT_COLUMNS
├── config.py            # load_config (YAML → config dict)
├── photometry.py        # mag ↔ flux conversion + input-column resolution
├── detection.py         # outlier / flatness / bump detection + recurrent veto
├── global_detection.py  # whole-light-curve bump detection for long events
├── variability.py       # non-flatness + Lomb–Scargle periodicity vetoes
├── achromatic.py        # multi-band achromaticity test
├── pspl.py              # PSPL and FSPL models + fitting (Fs/Fb solved analytically)
├── flare.py             # Pitkin and Davenport flare models + flare vs PSPL/FSPL comparison
├── asymmetry.py         # asymmetry of the event about t0 of the PSPL/FSPL fit
├── repeats.py           # repeated short bumps in the event season
├── flare_score.py       # flare score from the flare signs
├── seasons.py           # survey-wide season numbering and per-season scan
├── pipeline.py          # run_pipeline_from_dataframe (main driver) + run_and_report
├── alerts.py            # JSON alerts
├── logs.py              # run log
├── io.py                # file loaders + load_and_run dispatcher
└── cli.py               # `pyAethra` console script
```

## References

- Davenport, J. R. A., et al. 2014, ApJ, 797, 122
- Pitkin, M., Williams, D., Fletcher, L., & Grant, S. D. T. 2014, MNRAS, 445, 2268
- Witt, H. J., & Mao, S. 1994, ApJ, 430, 505

## License

MIT — see [LICENSE](https://github.com/rges-pit/pyAethra/blob/main/LICENSE).
