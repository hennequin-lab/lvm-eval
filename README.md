# lvm-eval

Evaluation metrics for latent variable models (LVMs) of neural population
activity, computed from model outputs and ground-truth targets.

`lvm-eval` is a pure OCaml library. It receives tensors and returns metric
values: scalars for the NLB metrics, and per-condition tables plus scalar
population summaries for the spike-statistics diagnostics. Tensors use
`[trial; time; neuron]` throughout; rates are expected spike counts per bin
(Poisson means), not Hz. The public API takes host tensors
(`Nx.host Nx.float64_t` and `Nx.host Nx.bool_t`); callers move values to the
host before calling. The first release targets the NLB'21 metric set:
co-smoothing bits/spike, forward-prediction bits/spike, PSTH R², the DMFC_RSG
speed–`tp` correlation (the `nlb_tools` per-condition variant and a documented
global variant), and velocity-decoding R². All NLB headline outputs are
scalars; the spike-statistics module is a separate diagnostic family.

## What it never contains

- models, weights, checkpoints, optimisers, or training code;
- data loading, trial splitting, trial alignment, binning, storage, or dataset
  configs;
- a dependency on any caller;
- file I/O or a CLI in the first release.

Callers own the data and the model. They pass held-in-derived model outputs,
held-out model outputs, and held-out targets as separate, clearly named
arguments. The library checks shape compatibility only; it does not validate
trial or neuron alignment.

## How to depend on it

Use Dune package management. The Dune package and public library are
`lvm-eval`; the OCaml module is `Lvm_eval`; the internal Dune library name is
`lvm_eval`; the license is ISC. A caller pins the public repository at a
release tag or full commit; `lvm-eval` pins
`https://github.com/hennequin-lab/murder` from its public Git URL and inherits
Raven at murder's pin. The current lock resolves Raven at
`38f65aa94cd513570fe64195d28f2ae0ae67017e`; the murder commit used to generate
that lock was `1d8a39c1a45944bad5055ed5a36a2592a5c7d147`. No sibling checkout is
required. The exact pin, lock and Raven dev-package workaround are in
[`docs/implementation-notes.md`](docs/implementation-notes.md) §6.

```text
(pin
 (url
  "git+https://github.com/hennequin-lab/lvm-eval.git#<lvm-eval-commit>")
 (package (name lvm-eval)))
; caller's dune file
(libraries lvm-eval)
```

Replace `<lvm-eval-commit>` with a full commit SHA or release tag that includes
the Nx API port.

After the caller's own `dune pkg lock`, apply the Raven dev-package workaround
from [`docs/implementation-notes.md`](docs/implementation-notes.md) §6.2 to the
caller's lock. Raven is a monorepo whose
package-private tests otherwise fail the pinned-dev build; the workaround is
required for a clean consumer build.

`lvm-eval` never depends on its callers.

## Status

First release implemented. The Dune project, library, tests, and synthetic
golden fixtures are in place. There is no CLI and no file I/O in the
first release. [`docs/implementation-notes.md`](docs/implementation-notes.md) is the
0.1.0 implementation record, including the public API, metric specifications,
verification strategy, milestone acceptance checks, edge-case behaviour, and
known deviations.
[`docs/nlb-protocol.md`](docs/nlb-protocol.md) records the dataset-level NLB
values for callers; those values are documentation, not code presets.

The library builds against the Nx API at Raven
`38f65aa94cd513570fe64195d28f2ae0ae67017e`, the commit pinned by murder. The
first release reproduces the `nlb_tools` NLB metrics for valid inputs.
The DMFC_RSG global variant is a documented paper reading, not an
`nlb_tools` reproduction. Deliberate deviations are limited to degenerate
inputs and are listed in `docs/implementation-notes.md` §9. The Procrustes
module has no reference implementation; it is a documented reading of the
Lorenz long-rollout comparison, and its choices are recorded in
`docs/implementation-notes.md` §17 and in `lib/procrustes.mli`.

`Lvm_eval.Spike_stats` provides windowed per-condition/per-neuron Fano tables,
the population variance-vs-mean regression, baseline/response quenching summaries,
a population Fano distance and a mean-matched raw Fano curve. The rate/emission
decomposition is application-side because it needs model readouts; short-lag
autocorrelation and population rate spread are not part of this release.

`Lvm_eval.Procrustes` is a separate latent-geometry diagnostic, added after the
0.1.0 release. It takes two `[row;dim]` host float64 point clouds, fits a
similarity transform (rotation/reflection, isotropic scale, translation) with a
known correspondence or by nearest-neighbour Procrustes (ICP), and reports
forward, backward and symmetric nearest-neighbour residuals with normalized RMS
and R². It is not an NLB metric; the module header records the definitions and
choices.

`Lvm_eval.Autocorrelation` is a separate latent-trajectory diagnostic, added
after the 0.1.0 release. It takes `[trial;time;dim]` host float64 trajectories,
computes the mean-centred per-trial lagged autocorrelation of each coordinate,
and compares two curves by the mean absolute difference over positive lags. It
is not an NLB metric, and it is not the spike short-lag statistic proposed in
`docs/neural-like-metrics.md`; the module header records the definition and the
deviation from the legacy `acf.awk`.

`Lvm_eval.Pearson` is a public sample-correlation helper. It takes two
same-shaped host float64 tensors, flattens them in row-major order, and returns
the sample Pearson r. It is deliberately generic: rates, Fano factors, times and
other paired summaries use the same function. It imposes no value-domain
restriction beyond finite values and nonzero variance. Fewer than two entries,
non-finite values or a constant input raise rather than returning NaN.

`Lvm_eval.Kstep` is the k-step coefficient of determination, added after the
0.1.0 release. It follows Hernandez et al. (2018), Eq. 25, and Schimel et al.
(2022), Appendix H, Eqs. S41-S42, with the reference implementation
`https://github.com/marineschimel/ilqr_vae` (commit `d2e5704`,
`examples/lorenz_analysis.ml`). It takes aligned `[trial;time;dim]` prediction
and target trajectories, computes one R² per trial over its starting times and
observation dimensions, and reports the mean over trials. It also returns the
per-trial scores and a pooled diagnostic. It is not an NLB metric; inference,
alignment and the choice of target are caller data preparation.

## License

ISC.

## References

- Pei et al., *Neural Latents Benchmark '21: Evaluating latent variable models
  of neural population activity*, NeurIPS 2021 Datasets and Benchmarks. Paper:
  `https://arxiv.org/html/2109.04463v4`.
- Reference implementation: `https://github.com/neurallatents/nlb_tools`, commit
  `42f8410b88e12db136910fa2f888b025ea0aa2ae`.
- Hernandez et al., *Nonlinear Evolution via Spatially-Dependent Linear
  Dynamics for Electrophysiology and Calcium Data*, Eq. 25:
  `https://arxiv.org/abs/1811.02459`.
- Schimel et al., *iLQR-VAE: control-based learning of input-driven dynamics
  with applications to neural data*, Appendix H, Eqs. S41-S42; reference
  implementation `https://github.com/marineschimel/ilqr_vae`, commit
  `d2e5704285bdbbb26be266cec6ec6dce854a1f7e`.
