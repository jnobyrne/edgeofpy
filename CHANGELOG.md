# Changelog

All notable changes to edgeofpy are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/) (before 1.0, minor versions may
change behaviour).

## [Unreleased]

## [1.0.2] - 2026-12-18

Metadata release. The code and results are the same as in 1.0.0.

### Changed

- README: the development status is now 5 - Production/Stable, as in the
  package classifiers.

### Note

- 1.0.1 was tagged on GitHub (and archived on Zenodo) without updating the
  package version, so it was not published on PyPI. It is otherwise the
  same as 1.0.2.

## [1.0.0] - 2026-12-17

First stable release, the version described in the accompanying paper.
From this release on, changes that break the public interface or change
results come only with a new major version. Results of earlier functions
do not change.

### Changed

- `d_beta` and `fit_ar` raise a `ValueError` for data with NaN or infinite
  values and for constant data, for which no autoregressive model can be
  fitted.

### Documentation

- `gaussian_threshold`: the `tol` criterion is edgeofpy's automation of
  the choice of Shriki et al. (2013), who placed their threshold by eye
  where the amplitude distribution departs from a Gaussian.
- `d_beta`: why the closed-form nearest critical model is always
  admissible.

## [0.4.0] - 2026-12-01

This release adds the distance to criticality of a time series, d2
(Sooter et al., 2026), to the `stability` module. Results of earlier
functions do not change.

### Added

- `d_beta`: the distance to criticality d2 (and d4, d6, ...) of a time
  series, from the best-fit autoregressive model, following Sooter et al.
  (2026); with `fit_ar` (Yule-Walker or maximum likelihood, for one series
  or several segments) and `ar_kl_rate`. Implemented independently from
  the paper and its supplementary material. Error bars from the
  maximum-likelihood fit.
- Worked example: distance to criticality of a time series.

## [0.3.0] - 2026-11-30

This release adds support for spiking data (`bin_spikes`, population
thresholds in `detect_avalanches`), a data-driven event threshold
(`gaussian_threshold`, now the default), phase-randomized surrogates
(`phase_randomize`), and warnings when fitted exponents reach the limits
of the power-law fit. `dcc_collapse` now compares the shape-collapse
exponent with the size and duration exponents, and `lambda_max` moves to a
new module, `edgeofpy.stability`. The documentation distinguishes sensor
arrays from models and spiking data when choosing fitting ranges. **Some
results change**; the items under "Changes that affect results" say which.

### Changes that affect results

- `detect_avalanches` and `binarized_events`: the default `threshold` is
  `'gaussian'` (previously 2 standard deviations): the amplitude at which
  the signal departs from a Gaussian, found by `gaussian_threshold`. Pass
  `threshold=2` for the previous behaviour. Signals with no departure from
  a Gaussian now raise an error unless a numeric threshold is given.
- `dcc_collapse` now compares gamma with the size and duration exponents,
  `|(alpha - 1) / (tau - 1) - (gamma + 1)|` (formerly `dcc_collapse_2`,
  which is removed). The previous `dcc_collapse(gamma, third)` compared
  gamma with the third exponent; fitted on the same avalanches, these
  agree for any process whose profiles keep their shape, so it was not a
  test of criticality. Calls with the old two arguments now raise an error.
- `fit_shape_collapse` returns `dcc_collapse` (and `dcc_collapse_ci`) in
  the new sense when given `tau` and `alpha`, and None otherwise. It still
  returns the third exponent over the collapse durations, as a check.

### Added

- Warnings when a fitted power-law exponent is at 1 or 3, the limits of the
  range searched by powerlaw (`fit_powerlaw`, `estimate_dcc`); when tau is
  below 1.1, where the DCC is unstable (`estimate_dcc`); and when gamma is
  at an edge of `gamma_range` (`fit_shape_collapse`).
- `phase_randomize`: phase-randomized surrogates of multichannel data,
  with phases shared across channels (keeps the cross-spectra) or drawn
  per channel (keeps only the spectra); epochs are randomized separately.
- `gaussian_threshold`: the event threshold at which the amplitude
  distribution departs from a fitted Gaussian (Shriki et al., 2013), for
  one recording or pooled over several; `plot_gaussian_threshold` shows
  the fit.
- `bin_spikes`: counts spikes in time bins, pooled or per unit, with the
  option of the mean inter-spike interval as the bin.
- `detect_avalanches`: a `pop_threshold` argument, so that only the events
  above a threshold on the summed count form avalanches. This is needed
  for large spiking populations, where bins without any spike are rare.
- `fit_shape_collapse`: `tau` and `alpha` arguments.

### Changed

- `lambda_max` moved from `edgeofpy.chaos` to a new module,
  `edgeofpy.stability`: it measures the distance to the edge of stability,
  a different transition from the edge of chaos. `edgeofpy.lambda_max` is
  unchanged; importing it from `edgeofpy.chaos` still works, with a
  DeprecationWarning, until version 1.0.

### Documentation

- The user guide, the DCC reliability example, the quickstart and the
  docstrings of `fit_powerlaw` and `estimate_dcc` distinguish models and
  spiking data, where the smallest avalanches can deviate from the power
  law, from sensor arrays (M/EEG), where sizes should be fitted from 1 to
  about 1.5 times the number of channels (Shriki et al., 2013) rather than
  from an automatically chosen lower bound, which tends to fall on the
  finite-size cutoff.
- Avalanche guide: what a shape collapse does and does not show.

## [0.2.1] - 2026-11-17

This release fixes the remaining known issues: the phase convention of
`complex_phase_relationship` (now as in Kitzbichler et al., 2009),
avalanche patterns on single-channel data, and the documentation of the
default radius of `schreiber_denoise`. **Some results change**; the items
under "Changes that affect results" say which.

### Changes that affect results

- `complex_phase_relationship` takes the complex conjugate of signal i, as
  in Kitzbichler et al. (2009), so that its argument is the phase
  difference phi_j - phi_i. It was phi_i - phi_j: the output is the complex
  conjugate of the previous one. `phase_locking`, `phase_lock_interval`
  and `global_lability` are unaffected.
- `detect_avalanches` (and `detect_phase_avls`) on single-channel data:
  each avalanche has `pattern` `[1]` and `n_chan` 1, instead of the string
  'N/A', so that the avalanche properties are always numbers.

### Changed

- `avl_repertoire` raises a clear error for avalanches without valid
  patterns (e.g. 'N/A' from earlier versions), for patterns of different
  lengths and for an empty list. It works on single-channel data
  (repertoire `[[1]]`).
- `schreiber_denoise` documents that its default radius, the standard
  deviation of the signal, is that of Toker et al. (2020), suited to the
  0-1 test, but over-smooths when the noise is weak; a radius of about
  twice the noise level is better for recovering the signal itself.
- `phase_locking` warns when all phase relationships have modulus 1, as
  without time averaging (`win_dur=None`), since its significance
  criterion then has no effect.
- `complex_phase_relationship` is vectorized, rounds `win_dur` to the
  nearest number of samples (it was truncated) and documents the averaging
  window recommended by Kitzbichler et al. (2009).
- The synchrony worked example averages the phase relationships over 8
  cycles, as in Kitzbichler et al. (2009), and computes the GLS over 1 s.

### Fixed

- `complex_phase_relationship`: removed a note claiming that time
  averaging creates spurious phase locking when the phase difference wraps
  around 0 or 2 pi; averaging complex values is not affected by wrapping.

## [0.2.0] - 2026-11-11

This release adds simulations of systems with known critical points,
helpers for estimating the DCC and the shape collapse reliably, and a
documentation website with worked examples and a user guide. It also fixes
`pcf` and corrects a bias in `lambda_max`. **Some results change**; the items
under "Changes that affect results" say which.

### Changes that affect results

- `pcf` is computed in the frame rotating with the oscillators' group
  angular velocity, as defined by Yoon et al. (2015). It was computed in the
  fixed frame, where the collective rotation of synchronized oscillators
  made it increase monotonically with synchrony instead of peaking at the
  transition.
- `lambda_max` corrects the dispersion of the covariances for the sampling
  variance due to the finite number of trials (`bias_correction=True`).
  Without it, the estimate was biased upward, e.g. 0.57 instead of 0.3 on a
  simulated network with 100 trials. Use `bias_correction=False` for the
  previous values.
- `detect_avalanches` and `binarized_events` detect events beyond 2
  standard deviations by default (previously 3). Pass `threshold=3` for the
  previous values.
- Requires powerlaw >= 2.0. On simulated critical avalanches, powerlaw 1.5
  underestimated the size exponent of discrete data (e.g. 1.43-1.46 instead
  of the true 1.5 at the same `xmin`), which changed the DCC by up to 0.2.

### Added

- `edgeofpy.models`: simulations of systems with known critical points, for
  validating analyses: `branching_process`, `branching_network`, `kuramoto`,
  `logistic_map`, `linear_network` and `ising_samples`.
- `estimate_dcc`: the DCC with consistent fitting ranges (the third exponent
  is fitted over the duration range of the duration power law), the signed
  deviation `dcc_signed`, diagnostics (avalanches and decades within the
  fitted ranges, with warnings when they are too few), sensitivity to xmin,
  matched avalanche counts (`n_avalanches`) and bootstrap confidence
  intervals.
- `fit_shape_collapse`: the shape collapse exponent gamma, with the third
  exponent fitted over the same durations, `dcc_collapse`, the stability of
  gamma across `min_dur` and bootstrap confidence intervals;
  `plot_shape_collapse` plots the profiles, rescaled or not.
- Documentation website, https://edgeofpy.readthedocs.io: installation,
  quick start, user guide, worked examples and API reference.
- Worked examples (sphinx-gallery): an end-to-end avalanche analysis of a
  simulated critical network; estimating the DCC reliably (choice of xmin,
  number of avalanches, comparing conditions); how the avalanche measures
  change when tuning a network through its critical point; the
  edge-of-chaos measures (0-1 test, lambda max) on systems with known
  dynamics; fitting Ising models and locating them on the specific heat
  curve and the SK phase diagram; and the synchrony measures (PCF, PLI,
  PLE, GLS) across the Kuramoto transition.
- A user guide: choosing a measure, avalanche analysis (time bin, fitting
  ranges, DCC, shape collapse), and comparing conditions and subjects.
- `CITATION.cff` and a "Citing edgeofpy" section in the README.

### Changed

- `susceptibility` accepts counts of active units over time (1d) with the
  new `n_units` argument, e.g. the summed activity of all channels.
- `lattice_search` moved to `edgeofpy.utils` (still available as
  `eop.lattice_search`).
- `fit_powerlaw` reads the standard error of the exponent from
  `standard_err`, as `sigma` will be removed in powerlaw 2.1.

### Fixed

- `branching_ratio` no longer emits divide-by-zero warnings for time bins
  without events (the result is unchanged).

## [0.1.0] - 2026-11-08

This release fixes about 40 bugs, many of which gave wrong results or crashed
on normal input, and adds a test suite. **Results computed with 0.0.1 can
change**; the items under "Changes that affect results" say which.

### Changes that affect results

- `fit_powerlaw`: `xmin` now defaults to None, which selects `xmin`
  automatically (Clauset et al. 2009). The old default, `'min'`, fitted from
  the smallest value and biases avalanche exponents (on a critical branching
  process it inflated the DCC from about 0.03 to 0.65). Pass `xmin='min'` to
  get the old behaviour.
- `fit_third_exponent`:
  - The default method `'mean'` regresses the log mean size on log duration.
    The old default `'pl'` fitted a power-law *distribution* to the mean
    sizes, which is not the size–duration scaling exponent.
  - Method `'all'` regresses log size on log duration over all avalanches.
    The old `'lsf'` regressed the other way and returned the inverse exponent.
  - `'pl'` and `'lsf'` still work as deprecated aliases of `'mean'` and
    `'all'` and emit a `DeprecationWarning`.
  - An invalid method raises `ValueError` instead of returning NaN.
- `shape_collapse_error`: the formula is corrected (profiles are interpolated
  over their whole duration and scaled by dividing by T^γ, as in Marshall et
  al. 2016). Error values are on a different scale from 0.0.1. New
  arguments `min_dur=3` and `min_avl=10` skip durations that are too short or
  too rare; with few long avalanches the function can now raise `ValueError`
  (lower `min_dur` or `min_avl`).
- `detect_avalanches`:
  - The last avalanche is no longer dropped. Only avalanches that may have
    been cut off by the start or end of the recording are discarded.
  - Event arrays of any integer or boolean type (e.g. `bool`, `int32`,
    `uint8`) are recognised as already binarized; they were binarized a
    second time unless their type was exactly `int`.
  - Durations in seconds (e.g. `max_iei`) are rounded to the nearest sample
    instead of truncated, and must amount to at least one sample.
- `avl_branching_ratio`: spurious prefactors removed (a process with
  branching ratio 1 gave 0.033); computed in log space to avoid underflow.
- `susceptibility`: always uses the variance (`np.var`); the `test` argument
  is removed.
- `pli`: the phase difference is wrapped, so lags crossing ±π no longer flip
  sign (a constant lag gave 0.92 instead of 1).
- `ple`: rewritten as the entropy of binary phase-difference patterns of
  length `m` and lag `tau` (Lee et al. 2017). `m` and `tau` were ignored
  before, and the binarization had no effect.
- `global_lability`: no longer offset by the number of channels (constant
  locking gave 4 instead of 0).
- `detect_phase_avls`: counts one event per entry into the phase bin; leaving
  the bin was also counted, doubling the number of avalanches.
- `lambda_max`: rewritten following Dahmen et al. (2019): the covariance of
  summed activity across trials, and the spread of the off-diagonal
  covariances only. It no longer modifies the input array and accepts integer
  data.
- `schreiber_denoise`: fixed (it raised `ValueError`); replaces the middle
  coordinate with the neighbourhood mean as in Schreiber (1993), pads with the
  end values instead of zeros, and is much faster. New arguments `r` and
  `chunk_size`; `chaos_pipeline` gains `denoise_r`.
- Ising models:
  - `affine_trans` (used by `sk_diagram` and `ht_diagram`) keeps the diagonal
    of J at zero; it was set to `mu`, which biased every Metropolis step.
  - `heat_capacity(mode='specific')` returns the specific heat; it returned
    the heat capacity.
  - `fit_pmem` initialises J with the outer product of the means.
- `plot_cdf` puts the data on the x-axis and probabilities on the y-axis
  (they were swapped).

### Added

- `fit_third_exponent(dur_range=(min, max))` restricts the fit to a duration
  range, typically the one used for the duration power law.
- `plot_pdf(ax=...)`, `plot_cdf(complementary=..., xlabel=..., ax=...)`,
  `plot_sk(ax=...)`: plotting functions accept an existing axes and return the
  figure instead of calling `plt.show()`.
- `metropolis` can resume from a checkpoint (`checkpoint_file`) with the
  random stream continuing where it stopped; each cell of `sk_diagram` and
  `ht_diagram` writes its own checkpoint file.
- `edgeofpy.__version__` and `__all__`; the phase-locking avalanche functions
  (`detect_phase_avls`, `detect_phase_avls_full`) are exported.
- A test suite (`pytest`) and continuous integration on Linux and macOS for
  the minimum and latest supported dependency versions.

### Fixed

- Avalanches: `lattice_search` no longer modifies its `func_args` and runs
  the requested number of levels; `plot_pdf` bins discrete data correctly and
  plots against bin centres; `branching_ratio` rounds bin lengths and raises a
  clear error when `s_freq` is missing; `fit_powerlaw` docstring keys match
  the returned dictionary.
- Synchrony: `phase_lock_interval` returns correct durations and handles a
  single or no locking event; `detect_phase_avls_full` runs (it raised
  `TypeError`) and builds the requested number of phase bins;
  `complex_phase_relationship` works with NumPy 2.
- Chaos: `z1_chaos_test` is much faster (FFT-based mean square displacement).
- Ising: `fit_pmem(method='donders')` converges, has an iteration cap and
  returns `h` with the same shape as `'ezaki'`; `sk_diagram(multiproc=True)`
  fills every cell and passes its arguments correctly; `fit_beta` no longer
  modifies `J`; `ht_diagram` validates its range arguments; `metropolis` no
  longer uses complex eigenvalues.
- `z1_chaos_test` and `metropolis` use a local random generator and no longer
  reset NumPy's global random state (their results are unchanged).
- Debug `print` statements replaced by warnings or a `verbose` option;
  docstring, citation and typo fixes throughout.

### Removed

- The `neurokit2` dependency.
- `f_exponential_offset` (unused) and the private `_detect_start_end` from
  the top-level namespace.

### Packaging

- Dependencies are now declared, so `pip install edgeofpy` installs them
  (0.0.1 installed none): numpy >= 1.22, scipy >= 1.7, matplotlib >= 3.5,
  powerlaw >= 1.5. Works with NumPy 2.
- Requires Python 3.10 or later.
- Metadata moved to a standard `[project]` table (PEP 621).

## [0.0.1] - 2023-09-18

First release on PyPI.

[Unreleased]: https://github.com/jnobyrne/edgeofpy/compare/v1.0.2...HEAD
[1.0.2]: https://github.com/jnobyrne/edgeofpy/releases/tag/v1.0.2
[1.0.0]: https://github.com/jnobyrne/edgeofpy/releases/tag/v1.0.0
[0.4.0]: https://github.com/jnobyrne/edgeofpy/releases/tag/v0.4.0
[0.3.0]: https://github.com/jnobyrne/edgeofpy/releases/tag/v0.3.0
[0.2.1]: https://github.com/jnobyrne/edgeofpy/releases/tag/v0.2.1
[0.2.0]: https://github.com/jnobyrne/edgeofpy/releases/tag/v0.2.0
[0.1.0]: https://github.com/jnobyrne/edgeofpy/releases/tag/v0.1.0
[0.0.1]: https://pypi.org/project/edgeofpy/0.0.1/
