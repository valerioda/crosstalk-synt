# Synthetic cross-talk performance

Updated from the two scripts supplied on 1 December 2026. The generator's
500-event presets, 4 ns sampling, 8% logarithmic width spread and random seeds
are preserved. This package evaluates the correction on independent events.

## Reproduce the results

Python 3.10+ and NumPy, SciPy, Matplotlib are required. The delivered run used
Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8; exact versions,
configuration dictionaries, code/input hashes and test indices are recorded
in `figures/metrics.json`.

```bash
python synthetic_crosstalk.py --case all --out examples --n-show 7
python make_paper_figures.py --input examples --out figures
python verify_performance.py
```

If the machine uses excessive BLAS threads, prefix the analysis command with
`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2`. Raw input NPZ files are reproducible
from the generator and are omitted from this delivery to keep it compact.

Useful alternatives:

```bash
# Benchmark all seven coupling responses and the null control.
python make_paper_figures.py --input examples --out figures_all --cases all
# Evaluate a fixed 50-tap filter with a fixed dimensionless ridge penalty.
python make_paper_figures.py --input examples --out figures_50 --lengths 50 --ridges 0.0001
```

The zero-correction candidate remains available in either command. New runs
write their own metrics, figures and numerical LaTeX text; do not combine the
delivered numerical text with a different simulation or filter configuration.

## Fitting and selection

- The saved 60/20/20 split gives 300 training, 100 validation and 100 test
  events per case. Splits are checked for overlap, duplication and missing rows.
- The original illustration fitted on all events. The updated illustration
  uses the first two saved test indices, with no selection on residual quality.
- The causal design is `X[n,k] = u[n-k]`. All coefficients and candidate
  lengths use exactly the same valid target rows. This corrects the unequal
  correlation-edge windows in the original implementation.
- Coefficients minimize `||X h-y||^2 + lambda*trace(X.T X)/L*||h||^2`.
  The grid is L = 50, 101, 201 and lambda = 0, 1e-6, 1e-4, 1e-2, plus zero
  correction. Selection minimizes measured validation MSE, with no truth
  waveform or injected coefficient entering either fitting or selection.
- Coefficients remain fitted on training only. Validation is not merged into
  training afterwards. The default common window is 0.800–3.068 microseconds
  (568 samples), retaining complete history for all candidates.
- The original `xt_filter` import remains available as a fixed-setting fitting
  wrapper, but independent evaluation uses `select_filter`.

## Quantities and interpretation

`NRMSE = sqrt(sum((c-c_hat)^2)/sum(c^2))` sums energies over test events and
the evaluation window. It is not the mean of per-event normalized errors.
Suppression is `-20*log10(NRMSE)`. No correction gives NRMSE = 1. For a null
sample it is undefined, represented by JSON null/empty CSV fields; use absolute
correction/residual RMS instead.

The tables also retain residual RMS, raw/corrected/ideal target RMS, propagated
source-noise RMS and a noise-only RMS ratio. The latter applies the fitted
filter to saved source noise and subtracts it from the saved target noise.
Small ratios below one are possible from finite-sample fluctuations, not
evidence of removal of independent target noise. An injected-kernel prediction
is retained as a diagnostic only: a learned predictor can outperform the
physical kernel on noisy source inputs by suppressing uninformative frequencies.

95% percentile bootstrap intervals use 2,000 resamples of paired test events,
not waveform samples. They are conditional on the fitted filter. This run uses
one source-generation seed per configuration, not an ensemble of training
realizations. The LaTeX text reports this scope.

## Target-pulse test

The filter is fitted/selected without target pulses. Additional target pulses
are then injected into test events using `make_target_test_sample`.
Source waveforms and noise realizations remain unchanged. Target amplitudes
are uniform in 20–60 a.u.; the exponential rise/decay constants are 12/100 ns.
Target **peak minus source peak** is scanned from -0.4 to +0.6 microseconds
in 0.1 microsecond steps. This is not an onset-time convention. The same
events, amplitudes and noise are reused across delays, so delay points are
correlated and confidence intervals are pointwise.

Amplitude is fitted linearly with a constant baseline over [-0.1,+0.5]
microseconds relative to the target peak. Shape and timing are fixed to their
injected values. The reported difference is
`delta_A = (A(corrected)-A(ideal_same_noise))/A_true`.
Both its mean and event spread are retained. The CSV also contains amplitude
resolution and bias relative to the true amplitude for raw, corrected and
ideal waveforms. This is a controlled amplitude test, not a pulse-finding or
timing-performance test. Replace `template_amplitude` to evaluate an actual
analysis estimator, keeping exactly the same estimator for all three inputs.

## Outputs

- `figures/performance_summary.pdf`: NRMSE and target-waveform RMS comparisons.
- `figures/signal_preservation.pdf`: amplitude differences versus pulse delay,
  with pointwise confidence intervals and event-spread bands.
- `figures/reconstruction_residuals.pdf`: mean reconstruction and residuals.
- `figures/target_pulse_examples.pdf`: overlapping genuine-pulse examples.
- `figures/filter_applications.pdf`: updated test-only version of the supplied
  illustration. The two original input-ensemble figure types are also retained.
- Matching PNG files, `metrics.csv`, `metrics.json`, `signal_preservation.csv`,
  per-case validation scores and per-case evaluation NPZ arrays.
- `verify_performance.py`: five numerical checks covering causal lag indexing,
  exact noiseless recovery, separation of test data from model selection,
  same-noise references, known-amplitude recovery, and null/overlap handling.

For manuscript inclusion from this directory, load `graphicx` and use
`\input{figures/results_subsection}`. Select the needed figure blocks from
`figures/figure_captions.tex`; do not add a second figure with an existing label.

`preview.tex` is an optional standalone manuscript wrapper. The numerical
checks passed, saved metrics were independently recomputed from the output
arrays, and all new plots were visually checked. The local pdfLaTeX binary
lacks its format files, so the wrapper was not compiled here; the delivered
PDF figures were generated directly by Matplotlib.
