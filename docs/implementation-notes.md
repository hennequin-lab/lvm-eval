# lvm-eval implementation notes (0.1.0)

Status: **historical record.** These notes specify and review the 0.1.0
release, which is implemented and ported to the new Nx API pinned by murder.
They are kept as the audit trail for the metric definitions, the verification
strategy, and the deviations from `nlb_tools`. They are not a roadmap and not
a statement of current behaviour: `README.md` is the user-facing summary,
`lib/lvm_eval.mli` is the API, and `docs/nlb-protocol.md` is the dataset-value
reference. Where these notes and the code disagree, the code and its tests
win.

Real paths in this repository's environment:

- paper: `https://arxiv.org/html/2109.04463v4`
- reference implementation: `https://github.com/neurallatents/nlb_tools`
- murder: `https://github.com/hennequin-lab/murder`
- distil: `https://github.com/hennequin-lab/distil`

Tensor layout for every public metric is **`[trial; time; neuron]`**. This is
the `nlb_tools` layout. It is not the `[time; trial; neuron]` layout used by
the distil model internally. Rates are expected spike counts per bin (Poisson
means), not Hz. The library computes in float64 on the host CPU and the public
API takes host tensors, `Nx.host Nx.float64_t` and `Nx.host Nx.bool_t` (see §11
and §8).

## 1. Scope and non-goals

### Scope

- A pure OCaml library of evaluation metrics for latent variable models of
  neural population activity.
- The first release implements the NLB'21 metrics:
  - co-smoothing bits/spike (primary);
  - forward-prediction bits/spike;
  - PSTH R²;
  - DMFC_RSG speed–`tp` Pearson r, both the `nlb_tools` per-condition variant
    and a documented global variant;
  - velocity-decoding R².
- Metrics receive model outputs and ground-truth targets as tensors. They
  return scalar headline values only in the first release.
- For valid inputs, the metrics reproduce `nlb_tools` at commit
  `42f8410b88e12db136910fa2f888b025ea0aa2ae`. Deliberate deviations are
  limited to degenerate inputs and are listed in §9.
- Numerics use OCaml Raven only, at the versions pinned by murder. The
  library computes in float64 on the host CPU.

### Non-goals

- No models, weights, checkpoints, training code, optimisers, or inference.
- No data loading, trial splitting, trial alignment, binning, resampling,
  trial selection, or dataset configs.
- No dataset presets in code. Dataset values live in
  `docs/nlb-protocol.md` as documentation for callers.
- No file I/O, CLI, serialisation, or manifests in the first release. I/O and
  a CLI are later roadmap items only; they would live outside the core metric
  modules.
- No per-neuron or per-trial breakdowns in the first release.
- No latent metrics, probe metrics, leaderboard, or official NLB evaluator.
- No dependency on distil or any other caller.
- No Python in the build or runtime. Python is only used outside dune to
  generate test fixtures under `reference/`.

## 2. Architecture

### 2.1 Dependency rule

`lvm-eval` depends only on Raven (`nx`) and the OCaml standard library/Base
as needed. It never depends on `distil`, or any other project.
Callers depend on `lvm-eval`; the direction is one-way.

`lvm-eval` contains no data loading, splitting, alignment, binning, storage,
or dataset configuration. It has no file I/O, no global state, and no model
types. Callers own all data preparation.

### 2.2 Library layout

```text
lib/
  lvm_eval.ml/.mli       public entry point; re-exports metric modules
  check.ml/.mli          rank/shape and precondition checks; clear errors
  mask.ml/.mli           valid-entry counts and masked sums/means
  numeric.ml/.mli        float64 helpers; zero-rate floor on a copy
  r2.ml/.mli             per-output R² with the reference's force-finite rule
  pearson.ml/.mli        sample Pearson r, with explicit undefined handling
  ridge.ml/.mli          centered ridge solve, alpha grid, contiguous K-fold
  bits.ml/.mli           co-smoothing and forward-prediction bps
  psth.ml/.mli           PSTH R² from a precomputed PSTH
  dmfc.ml/.mli           DMFC_RSG speed–tp, code and global variants
  decode.ml/.mli         velocity decoding R²
test/
  test_bits.ml
  test_psth.ml
  test_dmfc.ml
  test_decode.ml
  fixtures/              generated plain arrays and expected values
reference/
  generate_fixtures.py   outside dune; Python reference generator only
```

`check`, `mask`, `numeric`, `r2`, `pearson`, and `ridge` are shared helpers,
not hypothetical future abstractions. No other abstraction is added unless
these notes are amended.

### 2.3 Public/private modules

Only `Lvm_eval.Bits`, `Lvm_eval.Psth`, `Lvm_eval.Dmfc`, and
`Lvm_eval.Decode` are public metric entry points. The shared helpers are
internal implementation modules (`lib/*.ml` without public re-export) unless a
later plan explicitly exposes them. `Lvm_eval` may re-export the metric
modules only.

### 2.4 Shape and dtype contract

- Every tensor argument is float64 or bool as named in §3 and lies on
  `Nx.Host.on`. Callers with float32 cast once at the boundary and move the
  result to the host; the metric core never computes in float32.
- Rank and shape compatibility are checked. The library does not validate
  that trial indices, time axes, or neurons are aligned between arguments;
  the caller owns alignment.
- A mismatch raises `Invalid_argument` naming the function, the argument, the
  expected shape, and the shape received.
- Helper-level `Invalid_argument` messages from `Ridge` and `R2` are accepted as
  clear errors; public metric boundaries do not wrap them.
- No function mutates an input tensor.

## 3. Public API sketch

The signatures below are the public interface implemented in `lib/` and kept in
sync with these notes.

```ocaml
module Bits : sig
  val co_smoothing :
    rates_heldout:Nx.host Nx.float64_t ->
    spikes_heldout:Nx.host Nx.float64_t ->
    ?mask_heldout:Nx.host Nx.bool_t ->
    unit -> float

  val forward_prediction :
    rates_forward:Nx.host Nx.float64_t ->
    spikes_forward:Nx.host Nx.float64_t ->
    ?mask_forward:Nx.host Nx.bool_t ->
    unit -> float
end

module Psth : sig
  val r2 :
    rates_eval:Nx.host Nx.float64_t ->
    psth:Nx.host Nx.float64_t ->
    eval_cond_idx:int array array ->
    ?jitter:int array ->
    unit -> float
end

module Dmfc : sig
  val speed_tp_code :
    rates_eval:Nx.host Nx.float64_t ->
    mask:Nx.host Nx.bool_t ->
    conditions:int array ->
    tp:float array ->
    unit -> float

  val speed_tp_global :
    rates_eval:Nx.host Nx.float64_t ->
    mask:Nx.host Nx.bool_t ->
    tp:float array ->
    unit -> float
end

module Decode : sig
  val velocity_decoding :
    rates_train:Nx.host Nx.float64_t ->
    behaviour_train:Nx.host Nx.float64_t ->
    rates_eval:Nx.host Nx.float64_t ->
    behaviour_eval:Nx.host Nx.float64_t ->
    ?train_decode_mask:Nx.host Nx.bool_t ->
    ?eval_decode_mask:Nx.host Nx.bool_t ->
    ?alphas:float array ->
    ?folds:int ->
    unit -> float
end
```

### 3.1 Argument meanings and shapes

All shapes are `[trial; time; neuron]` unless stated otherwise.

| Function | Argument | Role | Shape / meaning |
|---|---|---|---|
| `Bits.co_smoothing` | `rates_heldout` | held-in-derived model output | `[B,T,N_ho]`; predicted Poisson means for held-out neurons |
| | `spikes_heldout` | held-out target | `[B,T,N_ho]`; observed counts; NaN may mark excluded entries when no mask is supplied |
| | `mask_heldout` | optional metadata | `[B,T,N_ho]` bool; if absent, valid = non-NaN spikes |
| `Bits.forward_prediction` | `rates_forward` | held-out model output for future bins, all neurons | `[B,F,N_all]`; predicted Poisson means |
| | `spikes_forward` | held-out target | `[B,F,N_all]`; future counts |
| | `mask_forward` | optional metadata | `[B,F,N_all]` bool |
| `Psth.r2` | `rates_eval` | held-out model output | `[B,T,N_all]`; eval-trial rates |
| | `psth` | held-out target | `[C,T_psth,N_all]`; precomputed PSTH, NaN-padded |
| | `eval_cond_idx` | metadata | `int array array` length `C`; trial indices per condition |
| | `jitter` | metadata | `int array` length `B`; shifts in bins; default all zeros |
| `Dmfc.speed_tp_code` | `rates_eval` | held-out model output | `[B,T,N_all]`; eval-trial rates, all neurons |
| | `mask` | metadata | `[B,T]` bool; set-go time points |
| | `conditions` | metadata | `int array` length `B`; condition label per trial |
| | `tp` | held-out target | `float array` length `B`; produced interval in seconds |
| `Dmfc.speed_tp_global` | `rates_eval` | held-out model output | `[B,T,N_all]` |
| | `mask` | metadata | `[B,T]` bool |
| | `tp` | held-out target | `float array` length `B` |
| `Decode.velocity_decoding` | `rates_train` | model output on training trials | `[B_tr,T,N_all]` |
| | `behaviour_train` | training target | `[B_tr,T,D]`; D=2 velocity |
| | `rates_eval` | held-out model output | `[B_ev,T,N_all]` |
| | `behaviour_eval` | held-out target | `[B_ev,T,D]` |
| | `train_decode_mask` | metadata | `[B_tr,K]` bool; default one all-True column |
| | `eval_decode_mask` | metadata | `[B_ev,K]` bool; default one all-True column |
| | `alphas` | metric parameter | default `10. ** (-4. +. 0.5 *. k)` for `k=0..8` |
| | `folds` | metric parameter | default 5; contiguous folds over flattened samples |

`B` = trials, `T` = time bins, `N_ho` = held-out neurons, `N_all` = all
neurons (held-in + held-out), `F` = future bins, `C` = conditions,
`D` = behaviour dimensions, `K` = decode masks.

### 3.2 Examples: how distil would call each metric

Distil’s current arrays are `[time; trial; neuron]` and its rates are Hz.
The caller transposes and converts to counts/bin before calling.

```ocaml
(* After distil has a held-out-neuron model. dt = 0.005 s. *)
let rates_t_t_n =
  let x = Nx.cast Nx.float64 rates_hz |> Nx.transpose ~axes:[1;0;2] in
  Nx.Infix.(x *$ 0.005)
in
let bps =
  Lvm_eval.Bits.co_smoothing
    ~rates_heldout:(heldout_neurons rates_t_t_n)
    ~spikes_heldout:(heldout_neurons (Nx.cast Nx.float64 spikes_t_t_n))
    ~mask_heldout:(heldout_neurons valid_mask_t_t_n)
    ()
```

The other examples below assume the caller has already cast float tensors to
float64 and transposed them to `[trial; time; neuron]`.

```ocaml
(* Forward is blocked in distil until the extra future window exists. *)
let fp_bps =
  Lvm_eval.Bits.forward_prediction
    ~rates_forward:forward_rates_t_f_n
    ~spikes_forward:forward_spikes_t_f_n
    ()
```

```ocaml
(* PSTH is precomputed by the caller, at 1 ms then resampled. *)
let psth_r2 =
  Lvm_eval.Psth.r2
    ~rates_eval:rates_t_t_n
    ~psth:psth_c_t_n
    ~eval_cond_idx:condition_trial_indices
    ~jitter:jitter_bins
    ()
```

```ocaml
let code_r =
  Lvm_eval.Dmfc.speed_tp_code
    ~rates_eval:rates_t_t_n
    ~mask:set_go_t_t
    ~conditions:condition_labels
    ~tp:produced_intervals_s
    ()

let global_r =
  Lvm_eval.Dmfc.speed_tp_global
    ~rates_eval:rates_t_t_n
    ~mask:set_go_t_t
    ~tp:produced_intervals_s
    ()
```

```ocaml
let decode_r2 =
  Lvm_eval.Decode.velocity_decoding
    ~rates_train:rates_train_t_t_n
    ~behaviour_train:velocity_train_t_t_d
    ~rates_eval:rates_eval_t_t_n
    ~behaviour_eval:velocity_eval_t_t_d
    ~train_decode_mask:train_masks
    ~eval_decode_mask:eval_masks
    ()
```

## 3b. METRIC/CALLER boundary

### Co-smoothing

- **Inside lvm-eval (METRIC):** shape checks; valid-entry calculation from an
  explicit mask or non-NaN spikes; finite/nonnegative rate checks; zero-rate
  floor `1e-9` on a copy; per-neuron null mean over valid entries; Poisson NLL
  for model and null; `(NLL_null - NLL_model)/(sum spikes · log 2)`.
- **Caller (CALLER):** loading; held-in/held-out neuron split; trial/time
  alignment; 5 ms binning; model inference; converting Hz to counts/bin;
  padding; explicit masks; choosing held-out neurons and test trials.

### Forward prediction

- **Inside lvm-eval (METRIC):** the same bps computation, with the null mean
  over the valid future entries.
- **Caller (CALLER):** choosing the future window (reference: 200 ms starting
  after the main evaluation window); extracting future spikes; building
  all-neuron forward rates/spikes; alignment and padding; per-bin rates.

### PSTH R²

- **Inside lvm-eval (METRIC):** jitter application; per-condition averaging of
  eval rates; first-neuron-NaN row selection; finite-prediction check; pooling
  condition-time rows; per-neuron R²; average across neurons.
- **Caller (CALLER):** PSTH construction from spikes at 1 ms then resampling
  to the metric bin; condition definitions; trial exclusions; short-trial
  handling; padding; kernel σ; jitter values. `lvm-eval` receives the finished
  `psth`, `eval_cond_idx`, and `jitter`.

### DMFC_RSG speed–tp

- **Inside lvm-eval (METRIC):** apply mask; per-trial speed = mean over time
  of the L2 norm of the time difference across neurons; per-condition Pearson
  r for `speed_tp_code`; one global Pearson r for `speed_tp_global`;
  aggregation.
- **Caller (CALLER):** set-go mask; condition labels; `tp`; all-neuron eval
  rates; alignment; deciding code vs global variant. The global variant is a
  documented minimal reading of the paper, not an `nlb_tools` reproduction.

### Velocity decoding

- **Inside lvm-eval (METRIC):** select the trials chosen by the mask; flatten
  trial-major; drop flattened samples with NaN in the first behaviour column;
  require finite retained rates/behaviour; fit one centered ridge per mask
  column; select alpha by contiguous K-fold CV; predict; per-output R²;
  average across masks.
- **Caller (CALLER):** train/eval split; behaviour lag and alignment; decode
  masks (Area2_Bump active/passive); behaviour extraction and units; padding;
  per-bin rates; official split; any feature standardization (the NLB path
  does none).

## 4. Per-metric specification

### 4.1 Co-smoothing bits/spike

**Paper.** `https://arxiv.org/html/2109.04463v4` §3.2:

```text
bps = 1/(n_sp log 2) [ L(λ; ŷ) - L(λ̄; ŷ) ]
L(λ; y) = Σ [ y log λ - λ ]        (up to the constant log y!)
```

`λ` is the predicted Poisson mean per bin, `λ̄` is the per-neuron mean spike
count per bin over the scored entries, and `n_sp` is the total number of
scored spikes. The equation is unnumbered in the paper; it is the displayed
equation in §3.2.

**Reference.** `evaluation.py:209 neg_log_likelihood`, `:252 bits_per_spike`.
The reference uses `NLL = Σ[λ - y log λ + lgamma(y+1)]`, a null rate from
`np.nanmean` over all axes except the neuron axis, and denominator
`np.nansum(spikes) * log 2`. Zero rates are replaced by `1e-9` in place.

**Numerical approach.** Inputs are float64 at the API boundary; build a valid mask (explicit mask or
`not isnan spikes`); per neuron compute `sum(valid * spikes)` and
`count(valid)`; null rate = sum/count; floor exact zero null rates to `1e-9`
on a copy; compute `Nx.lgamma(spikes + 1)` on valid entries; sum in float64;
`bps = (NLL_null - NLL_model) / (sum_spikes * Float.log 2.)`.

**Pitfalls.**
- Use the global spike total for `n_sp`; the paper’s “its total number of
  spikes” is per-neuron wording but the code normalizes globally.
- The null mean is per neuron, not per time or per trial, and uses that
  neuron’s own valid count.
- Do not mutate the rate input when flooring zeros.
- NaN rates on valid entries are an error; NaNs outside the mask are ignored.
- Shape must be rank 3; last axis is neurons.
- `Nx.sum` order is unspecified; compare with relative tolerance.

### 4.2 Forward-prediction bits/spike

**Paper.** `https://arxiv.org/html/2109.04463v4` §3.3: same bps as
co-smoothing, with held-out entries at future time points across all neurons.

**Reference.** `evaluation.py:14 evaluate` (forward branch) and
`:252 bits_per_spike`. The reference reads held-in and held-out forward spikes
and rates, concatenates them along the neuron axis with `np.dstack`, and calls
`bits_per_spike`. The future window is built by `make_tensors.py:1087
_prep_fp`; `fp_len=200` ms for every dataset in `PARAMS`.

**Numerical approach.** Reuse the `Bits` bps core unchanged. The only
difference is the input tensors and their shape `[B,F,N_all]`.

**Pitfalls.**
- All neurons, not just held-out neurons.
- The null mean is over the forward window only.
- The window start and length are caller data prep; the metric has no window
  parameter.
- Do not claim a distil forward result: current distil data has no extra
  future window.

### 4.3 PSTH R²

**Paper.** `https://arxiv.org/html/2109.04463v4` §3.3 and A.5.3, A.6:
trial-averaged model rates per condition compared to an empirical PSTH built
from smoothed spikes; R² per neuron across conditions, then averaged across
neurons. The reference evaluator consumes a precomputed `psth`; PSTH
construction is in `make_tensors.py:1158 _make_psth` and
`nwb_interface.py:623 smooth_spk`, `:548 resample`.

**Reference.** `evaluation.py:332 eval_psth`. It jitters each eval rate trial
by an integer number of bins, averages within condition, selects rows where
the first PSTH neuron is not NaN, stacks condition-time rows, and calls
`r2_score` (uniform average over neurons).

**Numerical approach.** Inputs are float64 at the API boundary. For each condition with at least one
eval trial: apply `jitter_trial` exactly (positive prepends NaN and drops the
last bins; negative appends NaN and drops the first bins); average the
jittered rates; select rows where `psth[c,:,0]` is not NaN; require the
selected predictions finite; append to row lists. Stack rows; compute R² per
neuron over the pooled condition-time rows; average neurons.

**Pitfalls.**
- `lvm-eval` does **not** construct the PSTH. The caller must smooth at 1 ms
  and resample; smoothing already-binned 5 ms spikes is not equivalent.
- Condition-time rows are pooled; conditions with more valid bins weigh more.
- The first-neuron-NaN padding assumption is reproduced; rows where another
  neuron is NaN are not silently masked.
- `jitter` is in integer bins and is caller-supplied; its length must equal
  the eval trial count.
- `eval_cond_idx` length must equal the PSTH condition count; empty conditions
  are skipped.
- The PSTH time length and the eval-rate time length must match after jitter;
  a mismatch is a clear shape error.
- PSTH values are mean smoothed counts per bin, not Hz.
- The PSTH time length and the eval-rate time length must match; otherwise
  raise a clear shape error.

### 4.4 DMFC_RSG speed–tp, code variant

**Paper.** `https://arxiv.org/html/2109.04463v4` §3.3 and A.6: average
neural speed per trial from test rate predictions, then Pearson r with `tp`.
A.6 specifies the set-go window and jitter.

**Reference.** `evaluation.py:386 speed_tp_correlation`. It derives the set-go
mask from `eval_spikes_heldout[...,0]` NaNs, computes
`mean(norm(diff(rates, axis=0), axis=1))` per trial, groups by condition
columns `[is_eye, theta, is_short]`, computes Pearson r per condition, and
averages the r values.

**Numerical approach.** Require `rates_eval[B,T,N_all]`, `mask[B,T]`,
`conditions[B]`, `tp[B]`. For each trial, select `mask` time points; differ
along time; L2 norm across neurons; mean over time. For each unique condition
label, require at least two trials and nonzero variance in both speed and
`tp`; compute Pearson r; average r across conditions.

**Pitfalls.**
- All neurons, not only held-out neurons.
- The caller supplies the mask; reference derives it from held-out spike NaNs.
- The caller supplies one integer label per trial. For the reference variant,
  encode the tuple `(is_eye, theta, is_short)` from the DMFC behaviour matrix
  as that label; the reference groups by those three columns.
- `tp` is in seconds in the reference (`timedelta.total_seconds()`).
- Singleton or constant conditions are undefined; see §9.

### 4.5 DMFC_RSG speed–tp, global variant

**Paper.** `https://arxiv.org/html/2109.04463v4` §3.3 says “calculate
Pearson’s r between neural speeds and the measured `tp`.” It does not specify
the mask, neuron set, or speed definition.

**Reference.** There is no `nlb_tools` implementation. This variant is a
minimal reading of the paper: same per-trial speed and same set-go mask as
`speed_tp_code`, but one Pearson r across all eval trials, ignoring condition
labels.

**Numerical approach.** Same speed computation as §4.4; one Pearson r over
all trials with finite speed and `tp`. Golden values come from a separate
Python script using the same speed formula and `scipy.stats.pearsonr`; the
script is not a reference implementation of NLB.

**Pitfalls.**
- Do not describe this as a reproduction of `nlb_tools`; it is a documented
  paper-reading variant.
- Condition labels are not used.
- Singleton/constant inputs are undefined; see §9.

### 4.6 Velocity-decoding R²

**Paper.** `https://arxiv.org/html/2109.04463v4` §3.3: ridge
regression from training rates to hand velocity, R² on test rates. A.5.2 gives
decoding lags; the lag is applied by data preparation in the reference.

**Reference.** `evaluation.py:279 fit_and_eval_decoder` and `:437
velocity_decoding`. `velocity_decoding` fits one ridge per decode-mask column,
flattens selected trials/time to samples, and averages R² across columns.
`fit_and_eval_decoder` drops rows by the first behaviour column NaN, asserts
finite rates, fits `GridSearchCV(Ridge(), {"alpha": np.logspace(-4,0,9)})`,
and returns `decoder.score` (R²).

**Numerical approach.** Inputs are float64 at the API boundary. For each mask
column: select the mask trials; flatten `[trial;time;feature]` trial-major;
drop flattened samples with NaN in the first behaviour column; require all
retained rates/behaviour finite. Center `X` and `y`; for each alpha in the
default grid solve `(XᵀX + αI)w = Xᵀy` with `Nx.cholesky` +
`solve_triangular`, falling back to `Nx.svd` if the factorization is not
positive-definite. Contiguous 5-fold over the flattened training samples;
choose the alpha with the highest mean validation R²; refit on all training
samples; predict eval; compute R² per output dimension with sklearn’s
`force_finite` rule; average dimensions and then decode-mask columns.

**Pitfalls.**
- One ridge per mask column, averaged; this contradicts the old README’s “one
  linear map” wording, which is removed.
- No feature standardization and no decoding lag inside the metric.
- The CV folds are over flattened samples, not trials.
- Empty masks, training samples fewer than two per fold (`2 * folds`; default
  10), or non-finite retained values are errors. `folds` must be at least 2.
- Constant behaviour dimensions use the force-finite rule: R² 1 if perfect,
  otherwise 0.
- `alphas`/`folds` are metric parameters with NLB defaults; callers may
  override.
- `train_decode_mask` and `eval_decode_mask` must both be present or both be
  absent; if both are absent, use one all-True column. If present, their `K`
  must match.

## 5. Verification strategy

### 5.1 Golden values

Generate goldens outside dune with `reference/generate_fixtures.py` (Python is
fixture-only, never build/runtime). The generator imports
`https://github.com/neurallatents/nlb_tools/blob/42f8410b88e12db136910fa2f888b025ea0aa2ae/nlb_tools/evaluation.py` at commit
`42f8410b88e12db136910fa2f888b025ea0aa2ae` and writes plain fixture arrays plus
expected values.

- Co-smoothing: `evaluation.py:252 bits_per_spike`.
- Forward: the same function on forward-shaped tensors; `evaluate`’s `dstack`
  concatenation is reproduced by the fixture layout.
- PSTH: `evaluation.py:332 eval_psth` with explicit `psth`, `eval_rates`,
  `eval_cond_idx`, `jitter`.
- DMFC code: `evaluation.py:386 speed_tp_correlation`.
- DMFC global: no `nlb_tools` function; use a separate Python script that
  computes the same per-trial speed and a single `scipy.stats.pearsonr`.
- Velocity: `evaluation.py:437 velocity_decoding`, including the default
  `GridSearchCV` path.

The fixture environment is fixed for these notes at:

- Python 3.13.5
- numpy 2.5.4
- scipy 1.18.1
- scikit-learn 1.9.1

`nlb_tools` does not pin scikit-learn; this is lvm-eval’s chosen reference
environment. If a different version is used, update §12 and regenerate every
affected golden; do not mix versions.

### 5.2 Fixture layout

```text
test/fixtures/
  bits/        inputs/*.npy, expected.txt, meta.txt
  forward/     inputs/*.npy, expected.txt, meta.txt
  psth/        inputs/*.npy, expected.txt, meta.txt
  dmfc_code/   inputs/*.npy, expected.txt, meta.txt
  dmfc_global/ inputs/*.npy, expected.txt, meta.txt
  decode/      inputs/*.npy, expected.txt, meta.txt
```

Fixtures are plain `.npy` arrays of exactly what a caller passes plus a
plain-text expected scalar and metadata. Tests may use the `nx.io` sublibrary
to read fixtures; that is test-only and never part of the metric core.
`meta.txt` records shapes, dtypes, seed (if any), and generator versions.

Ragged trials are rectangularized before the call: pad the time axis with
NaN, and supply an explicit boolean mask where the metric takes one. Fixtures
contain no jagged/object arrays. Padded entries are never scored. Decoder
fixtures follow the reference order: select mask trials, flatten trial-major,
then drop flattened samples with NaN in the first behaviour column. PSTH
fixtures use NaN padding and the first-neuron NaN row selector.

Synthetic fixtures come first. Real-data fixtures are blocked (see §13).

### 5.3 Tolerance and precision

- **Tolerance decision:** relative tolerance `1e-6` in float64, with an
  absolute floor of `1e-12` for expected zero. Do not loosen without approval.
- Compare finite scalars only; a NaN/Inf expected value is a fixture error
  unless the case is explicitly testing an error path.
- Callers cast float32 inputs to float64 before the call; the metric core
  never accumulates bps/R²/Pearson sums in float32.
- `Nx.sum` order is unspecified; do not require bitwise equality.
- `Nx.lgamma` is documented within 16 ulps; use float64.
- If a Raven operation only gives float32, stop and ask before loosening the
  tolerance.

### 5.4 Tests

- Golden comparisons for every metric and variant.
- Shape/rank mismatch errors naming the function and argument.
- Mask equivalence: explicit mask versus equivalent NaN-spike input for bps.
- No mutation: inputs are byte-identical after every call, including zero-rate
  and mask cases.
- Edge cases in §9, including error paths.
- PSTH jitter sign and padding cases.
- Decode mask averaging: one column, multiple columns, empty mask.
- No file I/O/global state in metric modules.

Sanity checks that are valid by construction may be included: per-neuron mean
rates give exactly 0 bps when the null is computed the same way; a PSTH
compared with itself at zero jitter gives R² 1. Do not use “true behaviour as
a prediction gives decode R² 1” as a control; it is not a general identity.
Do not use distil’s `example/nlb_baseline.ml` as a golden reference; it is a
diagnostic with a different decoder protocol.

## 6. Pinning mechanism and user documentation

### 6.1 Pin

`lvm-eval` uses Dune package management, not opam, mirroring the approach
used by `distil`. The pin is:

```text
(pin
 (url "git+https://github.com/hennequin-lab/murder.git")
 (package
  (name cmdargs)))
```

`cmdargs` is pinned only as the Dune recursive-pin anchor. `lvm-eval` does
not link or depend on `cmdargs`; it depends on Raven `nx`. The public Git pin
means a caller does not need a sibling murder checkout: Dune resolves murder's
current `main` and inherits its Raven pin. A throwaway project in `/tmp` confirmed the
same resolution with a local pin. The Dune package and public library are `lvm-eval`; the OCaml module is `Lvm_eval`; the internal Dune library name is `lvm_eval`; the license is ISC (matching murder and distil).
The package depends on:

```text
(ocaml (>= 5.5.0))
dune
nx
```

`nx.io` is test-only. No other numerics library is added.

The lock records the Raven commit that murder's own `dune-project` pins. At
the time of the Nx port this is:

- murder: `git+https://github.com/hennequin-lab/murder.git` (unpinned; the
  lock was generated from `1d8a39c1a45944bad5055ed5a36a2592a5c7d147`)
- Raven: `38f65aa94cd513570fe64195d28f2ae0ae67017e`

Every Raven package entry that the lock does contain (at least
`dune.lock/nx.dev.pkg`, plus the Raven packages needed by `nx` and any test
dependency) must carry the Raven source URL above. The lock contains only the
packages `lvm-eval` needs and their transitive dependencies; it need not
contain every package murder pins. Pins are inherited; only needed packages
appear. Do not add a separate Raven pin.

### 6.2 Raven dev-package workaround

Dune 3.24 writes `(build (all_platforms ((dune))))` for pinned dev packages,
which runs a bare `dune build` in Raven’s monorepo; Raven’s hugin test stanzas
then fail outside a package context. After `dune pkg lock`, rewrite every
pinned dev `.pkg` file to the rule distil documents:

```text
(build
 (all_platforms
  ((action
    (run dune build -p %{pkg-self:name} -j %{jobs} %{pkg-self:name}.install)))))
```

This is the only permitted lock edit. Review the generated lock diff; do not
hand-edit it otherwise. A caller that pins `lvm-eval` and generates its own
`dune.lock` must apply the same workaround to its lock. The workaround is
documented in the public `distil` repository's `dune-project` and `README.md`.

### 6.3 User-facing documentation

`README.md` states that callers use Dune package management, that the Dune
package/public library is `lvm-eval`, the OCaml module is `Lvm_eval`, the
internal library name is `lvm_eval`, and that the license is ISC. It records
that `lvm-eval` pins murder from its public Git URL and inherits Raven at
murder's pin, and it documents the host-tensor API.
`docs/nlb-protocol.md` records dataset values as documentation only. No
dataset configs or presets are compiled into the library.

## 7. Milestones (0.1.0, complete)

All six milestones are complete. This section is retained as the acceptance
record — each done-check is what the phase-5 review verified — not as
outstanding work. The order was deliberate: shared helpers and bps first;
forward is the same core; PSTH; DMFC code; DMFC global; velocity decoding
last. Each milestone was one coherent task with a done-check.

### Milestone 1 — shared helpers + co-smoothing bps

Shared helpers first needed here:

- `Check`: rank/shape checks and clear `Invalid_argument` errors.
- `Mask`: valid-entry counts and masked sums/means.
- `Numeric`: float64 helpers and zero-rate floor on a copy.

Implement `Bits.co_smoothing` on top of these. Do not implement R², Pearson,
or ridge yet.

Done-check: a synthetic golden from `bits_per_spike` matches within 1e-6;
explicit-mask and NaN-spike fixtures agree; zero total spikes raises; zero-rate
input is not mutated; shape errors name the argument; `dune build @ci` and
`dune runtest` pass.

### Milestone 2 — forward-prediction wrapper

Reuse the `Bits` bps core. No new helper is needed.

Done-check: a synthetic forward fixture matches `bits_per_spike` within 1e-6;
all-neuron shape is required; masks work; no distil forward claim is made.

### Milestone 3 — PSTH R²

Shared helper first needed here: `R2` (per-output R² with the force-finite
rule). Implement `Psth.r2`; no PSTH construction.

Done-check: a fixture from `eval_psth` matches within 1e-6; positive/negative
jitter and NaN padding cases pass; empty conditions are skipped; all-empty
conditions raise; first-neuron-NaN assumption is tested; no mutation.

### Milestone 4 — DMFC_RSG code variant

Shared helper first needed here: `Pearson` (with explicit undefined handling).
Implement `Dmfc.speed_tp_code`.

Done-check: a fixture from `speed_tp_correlation` matches within 1e-6; the
mask and speed formula are tested on hand-built trials; per-condition
averaging matches; singleton/constant conditions raise; all-neuron rates are
required.

### Milestone 5 — DMFC_RSG global variant

Reuse `Pearson`. Implement `Dmfc.speed_tp_global`; no condition labels.

Done-check: a separate Python golden (same speeds, `scipy.stats.pearsonr`)
matches within 1e-6; same speed/mask as code variant; documented as a paper
reading, not an `nlb_tools` reproduction; undefined cases raise.

### Milestone 6 — velocity decoding

Shared helper first needed here: `Ridge` (centered solve, alpha grid,
contiguous K-fold, predict). Reuse `R2`. Implement
`Decode.velocity_decoding`.

Done-check: a fixture from `velocity_decoding` matches within 1e-6, including
the default 9-alpha/5-fold path; one and multiple decode-mask columns are
tested; no standardization; empty mask raises; training samples below two per
fold raises; NaN in a non-first behaviour column raises; constant behaviour uses
force-finite R²; no mutation.

## 8. Open questions

None; the public dtype is decided below. The scikit-learn/fixture environment
is fixed in §5.1 and §12. GPU placement is decided in §11. Real-data fixtures
are blocked; see §13.

### Public dtype

The public API is host float64 and bool tensors only:
`Nx.host Nx.float64_t` and `Nx.host Nx.bool_t`. Callers with float32 cast at
the boundary; the phase-1 float32-with-internal-cast option was not adopted.
This keeps one metric path and satisfies the float64 requirement.

## 9. Edge-case behaviour

The default for an undefined case is a clear `Invalid_argument` naming the
metric, the argument, the shape, and the failed precondition. Deliberate
deviations affect only degenerate inputs; for valid inputs the numeric result
is the reference result. A metric is never described as an exact reproduction
without the deviations in this table.

| Case | What `nlb_tools` does (cite) | What `lvm-eval` does | Classification |
|---|---|---|---|
| bps: zero total spikes | Divides by `np.nansum(spikes)` with no guard; result Inf/NaN (`evaluation.py:276`) | Raises “no scored spikes” | DELIBERATE DEVIATION FROM REFERENCE |
| bps: zero rate prediction | Replaces zeros with `1e-9` in place (`evaluation.py:241-246`) | Replaces zeros with `1e-9` on a copy; input unchanged | DELIBERATE DEVIATION FROM REFERENCE (mutation only; numeric result same for valid inputs) |
| bps: negative rate | Asserts `rates >= 0` (`evaluation.py:240`) | Clear `Invalid_argument` | REPRODUCES REFERENCE (rejects; clearer error) |
| bps: NaN spikes | Drops entries with NaN spikes; asserts no NaN rates remain (`evaluation.py:233-238`) | Same: explicit mask wins; otherwise valid = non-NaN spikes; NaN spike or rate on a valid entry raises | REPRODUCES REFERENCE |
| bps: zero-spike neuron | Null rate 0 is floored to `1e-9` (`evaluation.py:271-275`, `:241-246`) | Same | REPRODUCES REFERENCE |
| bps: negative spikes | No explicit check; `gammaln(spikes+1)` on negative values (`evaluation.py:248`) | Clear error: counts must be nonnegative | DELIBERATE DEVIATION FROM REFERENCE |
| bps: non-integer spikes | No check; `gammaln` accepts (`evaluation.py:248`) | Clear error: counts must be integer-valued | DELIBERATE DEVIATION FROM REFERENCE |
| bps: all-false mask | No mask argument; all-NaN spikes give NaN mean and zero denominator (`evaluation.py:271-276`) | Clear error | DELIBERATE DEVIATION FROM REFERENCE |
| forward: zero total spikes | Same division as bps (`evaluation.py:276`) | Clear error | DELIBERATE DEVIATION FROM REFERENCE |
| PSTH: condition with no eval trials | Skips it (`evaluation.py:367-368`) | Skips it | REPRODUCES REFERENCE |
| PSTH: all conditions empty | No explicit guard; `np.vstack([])` at `evaluation.py:381` | Clear error | DELIBERATE DEVIATION FROM REFERENCE |
| PSTH: no valid rows across all conditions | Empty stacked arrays reach `r2_score`, which raises `ValueError` (`evaluation.py:381-383`) | Clear error | DELIBERATE DEVIATION FROM REFERENCE |
| PSTH: fewer than two valid rows | `r2_score` returns NaN for fewer than two samples (`evaluation.py:383`) | Clear error: R² needs at least two rows | DELIBERATE DEVIATION FROM REFERENCE |
| PSTH: NaN prediction in a required row | Asserts (`evaluation.py:375-377`) | Clear error naming condition/time | REPRODUCES REFERENCE (rejects; clearer error) |
| PSTH: inconsistent first-neuron padding | Uses `psth[c,:,0]` only (`evaluation.py:373-374`); other-neuron NaNs are not masked | Same assumption; a non-finite result raises rather than returning NaN | REPRODUCES REFERENCE (documented first-neuron assumption) |
| PSTH: jitter length mismatch | `jitter[idx]` raises `IndexError` (`evaluation.py:370`) | Clear shape error | DELIBERATE DEVIATION FROM REFERENCE |
| PSTH: jitter magnitude at least the time length | `jitter_trial` builds an all-NaN body, then the prediction assertion raises (`evaluation.py:355-377`) | Clear error: jitter must lie in (-time,time) | DELIBERATE DEVIATION FROM REFERENCE |
| PSTH: negative `eval_cond_idx` | Python negative indexing selects from the end (`evaluation.py:370`) | Clear error: trial indices must be in [0,B) | DELIBERATE DEVIATION FROM REFERENCE |
| DMFC code: singleton condition | scipy 1.18.1 `pearsonr` raises `ValueError` (“must have length at least 2”); `evaluation.py:430` | Clear error: condition needs at least two trials | DELIBERATE DEVIATION FROM REFERENCE (clear error instead of scipy exception) |
| DMFC code: constant speed or `tp` with at least two trials | scipy 1.18.1 `pearsonr` returns NaN; mean becomes NaN (`evaluation.py:430-432`) | Clear error: correlation undefined | DELIBERATE DEVIATION FROM REFERENCE |
| DMFC code: mask selects no time points for a trial | `compute_speed` returns NaN for the empty masked trial (`evaluation.py:412-415`); `pearsonr` then raises `ValueError` for a singleton condition and returns NaN for a condition with at least two trials (`evaluation.py:430-432`) | Clear error: mask must select at least one time point per scored trial | DELIBERATE DEVIATION FROM REFERENCE (clear error instead of NaN/scipy exception) |
| DMFC code: one selected time point for a trial | `compute_speed` has an empty diff and returns NaN (`evaluation.py:412-415`); `pearsonr` then raises for a singleton condition or returns NaN for larger conditions (`evaluation.py:430-432`) | Clear error: speed must be finite | DELIBERATE DEVIATION FROM REFERENCE (clear error instead of NaN/scipy exception) |
| DMFC global: one selected time point for a trial | No `nlb_tools` implementation; the Python golden uses the same speed and `scipy.stats.pearsonr`, which returns NaN for an empty speed diff (`evaluation.py:412-415` is the analogous code) | Clear error: speed must be finite | DELIBERATE DEVIATION FROM REFERENCE (no reference; Python golden) |
| DMFC code: non-finite rates or `tp` | No finite check; NaN/Inf propagates into speed or `pearsonr` (`evaluation.py:412-430`) | Clear error: rates and `tp` must be finite | DELIBERATE DEVIATION FROM REFERENCE |
| DMFC global: non-finite rates or `tp` | No `nlb_tools` implementation; the Python golden propagates NaN/Inf through the same speed and `scipy.stats.pearsonr` | Clear error: rates and `tp` must be finite | DELIBERATE DEVIATION FROM REFERENCE (no reference; Python golden) |
| DMFC global: empty/singleton/constant | No `nlb_tools` implementation; the Python golden uses scipy 1.18.1 (`ValueError` for empty/singleton, NaN for constant) | Clear error | DELIBERATE DEVIATION FROM REFERENCE (no reference; Python golden) |
| velocity: empty decode mask | `Ridge.fit` on zero samples raises (`evaluation.py:481-488`) | Clear error | DELIBERATE DEVIATION FROM REFERENCE |
| velocity: NaN in non-first behaviour column | After mask selection and trial-major flatten, drops samples only by column 0 (`evaluation.py:314-319`); Ridge then fails on NaN target | Selects mask trials, flattens trial-major, drops first-column NaN samples, then raises if any retained value is non-finite | DELIBERATE DEVIATION FROM REFERENCE (clear error instead of estimator failure) |
| velocity: all-NaN train behaviour rows | Drops all train rows; Ridge fails (`evaluation.py:314-319`) | Clear error | DELIBERATE DEVIATION FROM REFERENCE |
| velocity: all-NaN eval behaviour rows | Drops all eval rows; `r2_score` raises on zero samples (`evaluation.py:329`) | Clear error | DELIBERATE DEVIATION FROM REFERENCE |
| velocity: fewer than two retained eval samples | `r2_score` returns NaN for one eval sample (`evaluation.py:329`) | Clear error: R² needs at least two rows | DELIBERATE DEVIATION FROM REFERENCE |
| velocity: constant behaviour dimension | sklearn R² force-finite: 1 if perfect, otherwise 0 (`evaluation.py:329`) | Same force-finite rule | REPRODUCES REFERENCE |
| velocity: no decode mask | `evaluate` creates one all-True mask (`evaluation.py:125-133`) | Default one all-True column | REPRODUCES REFERENCE |
| velocity: training samples fewer than two per fold (`2 * folds`) | `KFold` allows `n = folds`, but one-row validation R² is NaN (`evaluation.py:324-329`; sklearn default 5-fold) | Clear error | DELIBERATE DEVIATION FROM REFERENCE |
| bps: infinite rate | No explicit check; `rates - spikes*log(rates)` returns NaN (`evaluation.py:248`) | Clear `Invalid_argument`: rates must be finite | DELIBERATE DEVIATION FROM REFERENCE |

## 10. Decode masks and PSTH pooling

- **Velocity decoding fits one ridge per decode-mask column and averages the
  R² values.** This is the `nlb_tools` behaviour
  (`evaluation.py:479-491`), including the two Area2_Bump masks
  (`make_tensors.py:66`). It contradicts the old README’s “one linear map”
  wording; the README no longer says that. The default with no mask is one
  all-True column, matching `evaluate` (`evaluation.py:125-133`).
- **PSTH R² pools condition-time rows.** `eval_psth` stacks all valid rows
  from all conditions and computes one R² per neuron (`evaluation.py:381-383`),
  then sklearn averages over neurons. It is not an equal-weight average of
  per-condition R² values. Conditions with more valid time bins weigh more.
- **PSTH padding assumption.** Valid rows are selected by
  `~np.isnan(psth[c,:,0])` (`evaluation.py:373-374`): the first neuron defines
  the padding mask. `lvm-eval` reproduces that assumption; it does not invent a
  different all-neuron mask.

## 11. Execution model

- All metrics compute in float64 on the host CPU. The public API takes
  `Nx.host Nx.float64_t` and `Nx.host Nx.bool_t`; callers with float32 cast
  once at the boundary. No metric accumulates sums in float32.
- The entry-point types require `Nx.Host.on`, so a non-host tensor is a
  compile-time type error rather than a runtime transfer. There is no internal
  placement change.
- `cholesky`, `svd`, and `solve_triangular` therefore run only on host values.
- `Nx.sum` accumulation order is unspecified; use the tolerance in §5.3.
- `Nx.lgamma` is used for `lgamma(spikes+1)`; spike counts are nonnegative
  integers and the model/null `lgamma` terms cancel in bps but are retained to
  follow the reference arithmetic.
- No file I/O, global state, or model types in metric modules.

## 12. Versions

| Component | Version / commit |
|---|---|
| murder | `git+https://github.com/hennequin-lab/murder.git` (unpinned; current lock: `1d8a39c1a45944bad5055ed5a36a2592a5c7d147`) |
| Raven | `38f65aa94cd513570fe64195d28f2ae0ae67017e` |
| nlb_tools | `42f8410b88e12db136910fa2f888b025ea0aa2ae` |
| lvm-eval release | `0.1.0` |
| Dune package / Dune library / public name / OCaml module / license | `lvm-eval` / `lvm_eval` / `lvm-eval` / `Lvm_eval` / ISC |
| scikit-learn (fixture generator) | 1.9.1 (fixed; `nlb_tools` does not pin one) |
| numpy (fixture generator) | 2.5.4 |
| scipy (fixture generator) | 1.18.1 |
| Python (fixture generator) | 3.13.5 |

If a golden is regenerated with another scikit-learn/numpy/scipy version,
update this table and regenerate every affected fixture. Do not mix fixture
environments.

## 13. Real-data fixtures

`https://github.com/neurallatents/nlb_tools/blob/42f8410b88e12db136910fa2f888b025ea0aa2ae/data/eval_data_test.h5` is a 134-byte
Git LFS pointer, not the HDF5 target data. It was not fetched. Fixtures that
need real test targets are therefore blocked. Synthetic fixtures come first.

If real data is later authorized:

- fetch it through an approved process, outside the dune build;
- verify the license before committing any slice (NLB datasets are CC BY 4.0
  per paper §A.3.2; `nlb_tools` code is MIT);
- keep fixtures small and plain; commit only the exact arrays a caller would
  pass plus expected values;
- never add a dataset config or preset to the library.

## 14. Caller-side prerequisites (not lvm-eval work)

These are distil changes; `lvm-eval` never depends on distil.

| Metric | What distil must change |
|---|---|
| Co-smoothing | Create a held-in/held-out neuron split and retrain with held-in neurons only; convert rates from Hz to counts/bin (`rates * dt`); do not treat Bernoulli rates as NLB Poisson means without deciding the observation-model deviation; use the official split for NLB-comparable numbers. |
| Forward prediction | Provide an extra future window (reference: 200 ms) and all-neuron future spikes/rates. Current distil trials end at 700 ms, so forward evaluation is blocked until the data format changes. |
| PSTH R² | Build per-condition PSTHs from spikes at 1 ms, smooth with the symmetric Gaussian, then resample to 5 ms; map conditions; supply jitter; replace the current grand-mean PSTH. |
| DMFC_RSG speed–tp | No distil DMFC data today. If added, provide set-go mask, condition labels, `tp`, and all-neuron rates. |
| Velocity decoding | Align behaviour at the NLB lag (MC_Maze 100 ms; scaling 120 ms) or document a different alignment; pass per-bin rates; use the NLB decoder protocol (no standardization, sample-wise 5-fold) for NLB-comparable numbers; keep `Distil.Decode` only for distil diagnostics. |
| Dependency | Distil pins `lvm-eval`; `lvm-eval` never imports or depends on distil. The user plans to modify distil’s data format to the MC_Maze NLB format. |

## 15. Phase-5 review (0.1.0 release record)

The first release is complete.

- All six milestones are implemented and covered by synthetic fixtures.
- `dune build`, `dune runtest`, `dune fmt`, and `dune build @ci` pass in a
  fresh clone of the reviewed commit.
- The public API is the four metric modules in `lib/lvm_eval.mli`; `Check`,
  `Mask`, `Numeric`, `R2`, `Pearson`, and `Ridge` remain internal.
- The library links only `nx`; tests add `nx.io` for `.npy` fixtures. There is
  no file I/O, CLI, model code, data loading, splitting, alignment, or dataset
  config in the library.
- At the first release, the committed `dune.lock` resolved Raven at
  `3984341140aef7bfc6f27eb14474f4a261a7b7bc` and carried the documented
  dev-package build workaround.
- All fixtures are synthetic and committed under `test/fixtures/`; the
  generator is `reference/generate_fixtures.py`. Real-data fixtures remain
  blocked by the unfetched LFS target file.
- Known deviations from the reference are listed in §9. The DMFC global
  variant is explicitly a paper reading, not an `nlb_tools` reproduction.

Remaining accepted items: the two DMFC speed loops remain duplicated by choice,
and the `.npy` fixture format is accepted. The public dtype is decided as host
float64 only (§8).

## 16. New Nx API port

`lvm-eval` now builds against the Nx API at the Raven commit pinned by murder
(`38f65aa94cd513570fe64195d28f2ae0ae67017e`, murder `main`
`1d8a39c1a45944bad5055ed5a36a2592a5c7d147`).

- `Nx.t` has a placement parameter and `Nx.float64_t` / `Nx.bool_t` take a
  device argument. Public entry points take `Nx.host Nx.float64_t` and
  `Nx.host Nx.bool_t`.
- `Nx.Placement.host` was replaced by `Nx.Host.on`.
- `Nx.svd` takes an explicit dtype: `Nx.svd Nx.float64 x`.
- `Nx.solve_triangular` selects its triangle with `~triangle:Lower` or
  `~triangle:Upper` instead of `~upper`.
- Metric formulas, fixtures, and expected values are unchanged. `dune build
  @ci` passes, and the synthetic goldens still match within the tolerance in
  §5.3.

## 17. Procrustes (post-0.1.0)

### 17.1 Source and scope

The DistIL abstract (Results, Fig. B top) compares long
autonomous Lorenz trajectories with the ground truth "through a Procrustes
analysis". It gives no equation, algorithm or scalar. The iLQR-VAE paper's
Lorenz metric is the normalized k-step MSE / R²_k (Appendix H, Eqs. S41-S42),
not Procrustes; that metric is not implemented here.

`Lvm_eval.Procrustes` is therefore a documented paper reading, like the DMFC
global variant. The standard math is Schonemann (1966) and Umeyama (1991) for
the paired similarity solution, and Besl and McKay (1992) for the
nearest-neighbour iteration. There is no `nlb_tools` reference implementation.

### 17.2 Definition

Inputs are `[row;dim]` host float64 point clouds. The transform is
`T(x) = scale * (x @ rotation) + offset`, with `rotation` orthogonal, reflections
allowed, and `scale >= 0`.

- `paired` requires row `i` of `source` and row `i` of `target` to correspond.
  It uses the closed-form similarity Procrustes solution: with centered
  `Xc, Yc`, `M = Xc^T Yc = U S V^T`, `R = U V^T`, and
  `scale = sum (S) / ||Xc||_F^2`; `scale = false` fixes the scale at 1.
- `unpaired` has no correspondence. It alternates a nearest-neighbour
  assignment with a Procrustes fit (ICP). The initial rotations are the identity
  and the principal axes of the two clouds with every sign combination (at most
  eight); translations map the source mean to the target mean. The candidate
  with the smallest symmetric Chamfer mean squared distance is returned.

Residuals are per-row mean squared Euclidean distances, not per-coordinate and
not Frobenius totals. For `unpaired`, `forward` matches every source row to its
nearest target row and `backward` matches every target row to its nearest
aligned source row; `symmetric = 0.5 * (forward + backward)`. `rms = sqrt mse`,
`target_rms = sqrt (variance of target)`, `normalized_rms = rms / target_rms`,
and `r2 = 1 - mse / target_variance`.

### 17.3 Scale conventions

`unpaired` exposes three conventions so that the Lorenz experiment can compare
them:

- `\`Moment` (default): `scale = sqrt (var target / var source)` fixed once,
  then a rigid ICP. This is the old distil experiment's convention. It avoids
  the nearest-neighbour shrinkage bias of a free scale.
- `\`Fixed`: scale 1, rigid ICP.
- `\`Free`: the scale is re-estimated at every ICP step from the current
  correspondence. This is the classical similarity-ICP choice, but it can stop
  in a local minimum or shrink the source when the target is dense; the tests
  cover a well-conditioned recovery and a local-minimum case, and the caller
  should report the fitted scale.

### 17.4 Deviations from the old distil implementation

The old experiment (`ad3ff45`, later `analysis.ml`, removed in `eea7c84`) used
moment-matched scale and rigid ICP. Its paired Procrustes formula was correct
but its `~scale:true` branch was unused by the cloud fit. Its residual used
`Nx.mean` over all `n * dim` elements, so `long_procrustes_rms` was a
per-coordinate MSE, not a per-point RMS; for `dim = 3` the per-point MSE is
three times that value and the RMS is its square root. The new module reports
per-point MSE/RMS, normalized RMS and R2 explicitly, and also exposes
`symmetric.mse / dim` only if the caller wants the old per-coordinate number.
The old nearest-neighbour search materialised an `n x m` matrix; the new search
is blocked. The old fit used a fixed iteration count and no convergence check;
`unpaired` reports `iterations` and `converged`. The old experiment fitted and
scored on the same subsample; callers can now fit on one cloud pair and call
`residual` on another.

### 17.5 Verification

`test/test_procrustes.ml` uses analytic synthetic clouds, not fixtures:
paired exact recovery (including reflection and the zero-cross-covariance
scale-0 case), unpaired recovery from permuted clouds, all three scale modes,
partial coverage (backward > forward), determinism, 1D/2D/3D, a multi-block
cloud, out-of-sample `residual`, hand-calculated residuals and transforms,
validation errors, and no mutation. The tolerance is relative 1e-6 in float64.

The lvm-eval suite is `dune build @ci` (fmt + runtest). The distil Lorenz
caller is separate: `analysis.ml` writes the clouds and `eval.ml` calls this
module; see the distil repository's AGENTS/README for the application side.

## 18. Pearson correlation (post-0.1.0)

### 18.1 Scope

`Lvm_eval.Pearson` exposes the sample Pearson r that was previously an
internal helper. It is a generic paired-scalar statistic, not a metric family:
the caller supplies two same-shaped tensors and owns their meaning. Rates, Fano
factors, times and other paired summaries use the same function; no rate,
neuron or trial semantics are imposed. This post-0.1.0 change promotes the
helper to the public API; §2.3 and §15 record the earlier release.

### 18.2 Definition

Inputs are host float64 tensors with the same shape and at least two pooled
entries. `score` flattens both tensors in row-major order and returns the sample
Pearson r of the paired entries. Any rank is accepted; negative values are
allowed; the only value-domain checks are finite values and nonzero variance.
A constant input has no defined correlation, so `score` raises
`Invalid_argument` rather than returning NaN. The optional `fn`, `x_arg` and
`y_arg` arguments name the operation and arguments in error messages and
default to `Lvm_eval.Pearson.score`, `x` and `y`. The caller owns the pairing
and the meaning of the entries.

### 18.3 Verification

`test/test_pearson.ml` uses analytic synthetic tensors, not fixtures. It checks
identical and reversed fields (`r = 1` and `r = -1`), a hand-computed
non-trivial r, negative values, row-major flattening across two tensor layouts,
input non-mutation, custom error names, and clear errors for shape,
entry-count, non-finite and constant inputs. The tolerance is relative 1e-6 in
float64, and `dune build @ci` runs the suite.

## 19. Lagged autocorrelation (post-0.1.0)

### 19.1 Source and scope

The associated paper's Lorenz evaluation (Results, Fig. B) compares long
autonomous trajectories with the ground truth through a Procrustes analysis and
reports a Wasserstein distance during training; it gives no autocorrelation
equation. The iLQR-VAE paper's Lorenz metric is the normalized k-step MSE / R²_k (Appendix H,
Eqs. S41-S42), not an autocorrelation.

The archived Lorenz analysis did compute one:
`_figs_ARCHIVE/inference/lorenz/acf.awk` and `rollout_autocorr.gp`, fed by the
`long_plot_gt` and `long_plot_inf_gt` dumps from the old `run_long_rollout`.
`Lvm_eval.Autocorrelation` is a documented reading of that experiment, not an
`nlb_tools` or paper reproduction. It is a latent-trajectory diagnostic,
separate from the spike short-lag statistic proposed in
`docs/neural-like-metrics.md`.

### 19.2 Definition

Inputs are `[trial;time;dim]` host float64 trajectories. For trial `i`,
coordinate `j` and lag `k`, with `mu` the trial/coordinate time mean,

```text
c_k = 1/(T-k) * sum_(t=0)^(T-k-1) (x_t - mu) (x_(t+k) - mu)
rho_k = c_k / c_0
```

The reported curve is the mean of `rho_k` over trials, per coordinate. Lag 0 is
one for every trial and coordinate with positive variance. `lagged` requires a
strictly increasing, nonnegative lag sequence smaller than the time axis, and
raises on a constant trial/coordinate because its autocorrelation is undefined.

`distance` is

```text
mean over k > 0 and j of |model.acf_(k,j) - data.acf_(k,j)|
```

Lag 0 is excluded because both curves are one there. An autocorrelation can be
negative or zero, so the comparison is not a log ratio. The caller owns any
Procrustes alignment and the time units; the metric averages per-trial curves and
never concatenates trials.

### 19.3 Deviations from the archived script

`acf.awk` used the same `1/(T-k)` covariance and normalized by lag 0, but did not
subtract the mean. This module mean-centres each rollout and coordinate. On the
long z-scored Lorenz rollouts the difference is small, but the values are not
bit-identical to the archived figure. The old figure plotted coordinate 1 of one
condition; the module returns a curve per coordinate and averages over all
trials, so a caller can still plot the old single-coordinate view by slicing the
input. The old script capped `maxk` at `T-1`; callers pass the lag sequence
explicitly, and `lagged` rejects a lag at or beyond the time axis instead of
silently truncating.

### 19.4 Verification

`test/test_autocorrelation.ml` uses analytic synthetic trajectories, not
fixtures. It checks a hand-computed centred sequence (including the `1/(T-k)`
denominator), a lag subset without lag 0, averaging over trials, a periodic
signal at half its period and its period, multiple coordinates, the distance
definition and its exclusion of lag 0, validation errors, and non-mutation. The
tolerance is relative 1e-6 in float64. `dune build @ci` runs the suite.

## 20. K-step coefficient of determination (post-0.1.0)

### 20.1 Source and scope

`Lvm_eval.Kstep` implements the normalized k-step mean squared error of
Hernandez et al. (2018), Eq. 25, and Schimel et al. (2022), Appendix H,
Eqs. S41-S42. The reference implementation is
`https://github.com/marineschimel/ilqr_vae`, commit
`d2e5704285bdbbb26be266cec6ec6dce854a1f7e`, `examples/lorenz_analysis.ml`:
it computes one R² per trial over that trial's starting times and observation
dimensions, then averages over trials. This is a paper metric with a reference
implementation; it is not an NLB metric.

The module is target-agnostic. It receives aligned prediction and target
trajectories `[trial;time;dim]`; inference, latent alignment, the choice of
rate-vs-latent target and any train/test split are caller data preparation.

### 20.2 Definition

`target` is `[trial;time;dim]`. `prediction` is `[trial;time-k;dim]`;
`prediction[b,t,d]` is the prediction of `target[b,t+k,d]`. For each trial `b`,
with `mu_b` the mean of `target[b,*,*]` over the full target time axis and
`N = (time-k) * dim`,

```text
sse_b      = sum_(t=0)^(time-k-1) sum_d (prediction_(b,t,d) - target_(b,t+k,d))^2
sst_b      = sum_(t=0)^(time-k-1) sum_d (target_(b,t+k,d) - mu_(b,d))^2
mse_b      = sse_b / N
variance_b = sst_b / N
r2_b       = 1 - sse_b / sst_b
```

The headline `r2` is the arithmetic mean of `r2_b` over trials. This is the
reference implementation's aggregation. `pooled_r2` is
`1 - sum_b sse_b / sum_b sst_b`, a diagnostic that weights trials by their
target variance. `per_trial` carries the per-trial `mse`, `variance` and `r2`;
`n_terms` is `trial * (time-k) * dim`.

`k = 0` is the ordinary pooled within-trial R² over all time steps. When a
trial's target variance is zero, its `r2` is 1 if its `mse` is zero and 0
otherwise, following `R2.score`'s force-finite rule. The reference
implementation would divide by zero.

### 20.3 API

The public surface is

```ocaml
type trial = { mse : float; variance : float; r2 : float }

type t =
  { k : int
  ; r2 : float
  ; pooled_r2 : float
  ; per_trial : trial array
  ; n_terms : int
  }

val r2
  :  prediction:Nx.host Nx.float64_t
  -> target:Nx.host Nx.float64_t
  -> k:int
  -> unit
  -> t
```

The function validates host placement, rank 3, finite values, matching trial
and dimension counts, `0 <= k < time`, and exactly `time-k` prediction time
steps. It never mutates an input.

### 20.4 Deviations from the reference implementation

- The reference code scores `t = 0 .. time-k-3` because its truncated-input
  arrays are built for `t = 0 .. time-3`; this module scores every valid start,
  `t = 0 .. time-k-1`.
- The reference code has no constant-target rule and would return NaN; this
  module returns 1 or 0 as described above.
- The reference code returns only the trial mean. This module also exposes the
  per-trial scores, and a pooled diagnostic, so the aggregation choice is
  explicit and the caller can compute a SEM.
- The reference code fixes `k = 0 .. 49`; the caller chooses `k` here.

### 20.5 Verification

`test/test_kstep.ml` uses analytic tensors, not fixtures. It checks the k=0
standard R², exact k=1 recovery, the difference between the reference mean and
the pooled diagnostic on two trials with unequal variance, the constant-target
rule, a multi-dimensional k=2 case, validation errors, and non-mutation. The
tolerance is relative 1e-12 on these exact values, tighter than the 1e-6 suite
requirement. `dune build @ci` runs the suite.

## References

- Paper: `https://arxiv.org/html/2109.04463v4` §3.2, §3.3, §A.5.1,
  §A.5.2, §A.5.3, §A.6.
- Reference: `https://github.com/neurallatents/nlb_tools`, commit
  `42f8410b88e12db136910fa2f888b025ea0aa2ae`; `nlb_tools/evaluation.py`,
  `nlb_tools/make_tensors.py`, `nlb_tools/nwb_interface.py`.
- Dataset values: `docs/nlb-protocol.md`.
- Hernandez et al., *Nonlinear Evolution via Spatially-Dependent Linear
  Dynamics for Electrophysiology and Calcium Data*, Eq. 25:
  `https://arxiv.org/abs/1811.02459`.
- Schimel et al., *iLQR-VAE: control-based learning of input-driven dynamics
  with applications to neural data*, Appendix H, Eqs. S41-S42; reference
  implementation `https://github.com/marineschimel/ilqr_vae`, commit
  `d2e5704285bdbbb26be266cec6ec6dce854a1f7e`.
