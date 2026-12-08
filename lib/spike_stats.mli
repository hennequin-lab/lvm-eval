(** Trial-resolved Fano factors and quenching statistics.

    The Fano factor of a spike count is its across-trial variance divided by its
    mean. Churchland et al. (2010, [Nat. Neurosci.] 13:369, Methods “Fano
    factor”) computed it in a sliding window over the trial and interpreted a
    decline after stimulus onset as a decline in across-trial firing-rate
    variability:

    - spike counts in a 50 ms window, stepped by 10 ms;
    - for every neuron and condition, the mean and variance of the count across
      trials;
    - the population “raw” Fano factor as the slope of a weighted regression of
      variance against mean across neuron/condition points;
    - a “mean-matched” variant that equalises the mean-count distribution across
      time before the regression.

    The paper-specific choices are the per-neuron/per-condition windowed mean and
    variance, the raw Fano factor as a weighted regression slope across those
    points, and the mean-matched variant, implemented by {!mean_matched_fano}
    and {!mean_matched_fano_pair}. The paper used a 50 ms window stepped by
    10 ms; [window_bins] and [stride_bins] are caller arguments, so that choice
    is not baked in. The weight formula, [ddof], [eps], intercept handling,
    table layout and scalar summaries are implementation choices, not
    prescriptions from the paper.

    This module implements the windowed table, the raw and mean-matched
    population regressions, and the quenching summaries. It does not implement
    the rate/emission decomposition (which needs model readouts), short-lag
    autocorrelation, population rate spread, or noise correlations; those are
    not part of this estimator.

    {b What the estimator sees.} The input is a spike raster, not a model. The
    caller supplies model-sampled and observed spikes as two separate arguments
    to the comparison functions, and is responsible for condition grouping and for
    using the same window and trial count on both sides.

    {b The emission caveat.} The paper assumes roughly Poisson spiking noise,
    whose Fano factor is close to one, and reads [FF > 1] as across-trial rate
    variance. A Bernoulli observation model, such as Distil's per-bin spike
    sampler, has an emission Fano below one. The absolute Fano is therefore not
    directly comparable to the paper's unless the emission Fano is measured or
    controlled for; the relative quenching timecourse is more robust.

    {b Axes.} [spikes] is [trial;time;neuron], as everywhere in this library.
    [condition_idx.(c)] is the list of trial indices belonging to condition [c].
    The table is [condition;window;neuron], and [window_starts.(w)] is the first
    time bin of window [w]. *)

open Nx

(** A per-condition, per-window, per-neuron Fano table.

    [fano], [mean] and [var] all have shape [condition;window;neuron]:
    [mean.(c,w,j)] is the across-trial mean spike count in window [w],
    [var.(c,w,j)] its across-trial variance, and [fano.(c,w,j)] their ratio
    [var / (mean + eps)].

    [n_trials.(c)] is the number of trials of condition [c] (at least two), and
    [window_starts.(w)] the first time bin of window [w]. [ddof] records the
    divisor used for [var]: [0] is the population variance, [1] the unbiased
    sample variance. *)
type fano_table =
  { fano : Nx.host Nx.float64_t
  ; mean : Nx.host Nx.float64_t
  ; var : Nx.host Nx.float64_t
  ; n_trials : int array
  ; window_starts : int array
  ; ddof : int
  }

(** [fano_timecourse ~spikes ~condition_idx ~window_bins ~stride_bins ?ddof ?eps ()]
    is the windowed Fano table of [spikes].

    [spikes] is [trial;time;neuron] on [Nx.Host.on], nonnegative, finite and
    integer-valued. [condition_idx] partitions the trials into conditions; each
    condition needs at least two trials, its indices must lie in
    [0 .. n_trials-1], and an index may appear only once within a condition.
    Conditions may overlap, but each is reduced independently.

    A window [window_bins] bins wide starts at [w * stride_bins]. Trailing bins
    that do not fill a window are dropped, so the number of windows is
    [1 + (time - window_bins) / stride_bins].

    [ddof] defaults to [1], the unbiased sample variance, and is the recommended
    evaluation setting. Pass [ddof = 0] to match Distil's [Trials.fano], which
    uses [Nx.var]'s population variance; pass [eps = 1e-6] as well to reproduce
    the training diagnostic's denominator exactly. The two [ddof] values differ by
    the factor [K/(K-1)]: for [K = 5] the population variance is 20% below the
    unbiased one. [ddof] must be nonnegative and smaller than every condition's
    trial count.

    [eps] defaults to [1e-9] and keeps a silent window's [0/0] at zero. It is
    added to the mean before the division; it is not a model of the emission
    floor.

    Raises [Invalid_argument] on shape, rank, placement, non-finite or
    non-integer spikes, negative counts, bad condition indices, a condition with
    fewer than two trials, or a window/stride/ddof/eps outside its valid range. *)
val fano_timecourse
  :  spikes:Nx.host Nx.float64_t
  -> condition_idx:int array array
  -> window_bins:int
  -> stride_bins:int
  -> ?ddof:int
  -> ?eps:float
  -> unit
  -> fano_table

(** The population Fano summaries of a table, one value per window.

    [raw_ff.(w)] is the slope of the weighted regression of [var] against [mean]
    across every active [(condition, neuron)] point at window [w].
    [intercept.(w)] is the regression's intercept, or zero when
    [population_fano ~through_origin:true] was used. [mean_ff.(w)] is the
    unweighted mean of [fano] over active points with finite [fano].
    [mean_count.(w)] is the mean count over all finite points, including silent
    ones. [n_points.(w)] is the number of active points used by the regression.

    A window is [nan] where it has fewer than two active points, where the
    weighted design is singular, or where no point has a positive finite mean.
    A negative [raw_ff] is possible from regression noise and should be inspected
    rather than used as a Fano estimate. *)
type population =
  { raw_ff : float array
  ; intercept : float array
  ; mean_ff : float array
  ; mean_count : float array
  ; n_points : int array
  }

(** [population_fano ?through_origin ?min_mean table] is the population summary
    of [table].

    Every point with a finite [mean] and [var], [mean > min_mean] and
    [var >= 0] enters the regression. [min_mean] defaults to [0.], which excludes
    exactly silent windows; raise it to drop low-rate points whose variance
    estimate is dominated by sampling noise.

    The weight is the inverse sampling variance of the count variance under a
    Poisson assumption, using the table's [ddof]:

    {[
      Var(v) ~ ((K - 1) / (K - ddof))^2 * (m / K + 2 m^2 / (K - 1))
    ]}

    where [m] is the point's mean and [K] its trial count. This is the weighting
    Churchland et al. use for the raw Fano factor. For [ddof = 1] the leading
    factor is one.

    With [through_origin = false] (the default) the regression fits
    [v = intercept + slope * m] by weighted least squares and reports both
    coefficients. With [through_origin = true] it fits [v = slope * m] and reports
    [intercept = 0]. A regression needs at least two active points in both modes;
    a one-point window is [nan].

    Raises [Invalid_argument] if the table's tensors do not have the same
    [condition;window;neuron] shape, if [n_trials] or [window_starts] has the
    wrong length, if any condition has fewer than two trials, if [ddof] is
    outside its range, or if [min_mean] is negative or non-finite. *)
val population_fano : ?through_origin:bool -> ?min_mean:float -> fano_table -> population

(** A mean-matched raw Fano curve.

    [ff.(w)] is the weighted regression slope of variance against mean after the
    points at window [w] have been subsampled to a common mean-count
    distribution. [retained.(w)] is the fraction of the window's active points
    that survived the match, [matched.(w)] the common matched point count, and
    [active.(w)] the number of active points before matching.

    [ff.(w)] is [nan] where no matched points remain or the matched regression is
    singular. A low [retained] means the matched curve is based on a small,
    possibly unrepresentative subset; report it and compare with the unmatched
    [population.raw_ff]. *)
type mean_matched =
  { ff : float array
  ; retained : float array
  ; matched : int array
  ; active : int array
  }

(** [mean_matched_fano ?repeats ?seed ?bins ?min_mean table] is the
    mean-matched raw Fano curve of one table.

    The matching follows Churchland et al.'s control for changing mean rates:
    active points are binned by their mean count, the greatest common histogram
    across the windows is found (the minimum count in each bin), and each window
    is subsampled to that common histogram. The weighted regression of
    {!population_fano} is then refit on the matched points. The random
    subsampling is repeated [repeats] times (default [50]) and the slopes are
    averaged. [seed] defaults to [0] and makes the result reproducible.

    The bins are equal-width over the observed active mean range, from
    [min_mean] to the largest active mean; values above that range clamp to the
    last bin. [bins] defaults to [20]. The paper does not state its bin width, so
    this is an implementation choice; report [retained] and check that the result
    is stable under a different [bins].

    [min_mean] defaults to [0.] and has the meaning it has in
    {!population_fano}. Raises [Invalid_argument] on a bad table, [repeats <= 0],
    [bins <= 0], or a negative/non-finite [min_mean]. *)
val mean_matched_fano
  :  ?repeats:int
  -> ?seed:int
  -> ?bins:int
  -> ?min_mean:float
  -> fano_table
  -> mean_matched

(** [mean_matched_fano_pair ?repeats ?seed ?bins ?min_mean ~model ~data ()] is
    the shared mean-matched comparison of two tables.

    Unlike {!mean_matched_fano}, the common histogram is computed across both
    tables and all windows, so the model and data matched raw FF curves are
    compared at the same mean-count distribution. This is the model-vs-data
    adaptation; the paper's procedure matches within one dataset across time.

    The two tables must have the same number of windows and the same
    [window_starts]. The result is [(model_matched, data_matched)], in that
    order. Within each repeat, each table's points are subsampled independently
    to the shared common histogram. [retained] is reported per table and window.

    Raises [Invalid_argument] as {!mean_matched_fano}, and additionally if the
    tables' window counts or window starts disagree. *)
val mean_matched_fano_pair
  :  ?repeats:int
  -> ?seed:int
  -> ?bins:int
  -> ?min_mean:float
  -> model:fano_table
  -> data:fano_table
  -> unit
  -> mean_matched * mean_matched

(** The baseline/response comparison of a Fano table.

    [pre.(c,j)] is the mean Fano over the baseline windows, [post.(c,j)] the mean
    over the response windows, [delta] is [pre - post], and [relative_drop] is
    [delta / (pre + eps)]. A positive [relative_drop] is a decline from baseline
    to response. If [pre] is near zero the relative drop is unstable; use [delta]
    or filter those points.

    The inputs are [condition;window;neuron] tensors, so the outputs are
    [condition;neuron]. *)
type quenching =
  { pre : Nx.host Nx.float64_t
  ; post : Nx.host Nx.float64_t
  ; delta : Nx.host Nx.float64_t
  ; relative_drop : Nx.host Nx.float64_t
  }

(** [quenching ~fano ~baseline ~response ?eps ()] compares the baseline and
    response windows of [fano], a [condition;window;neuron] tensor.

    [baseline] and [response] are half-open ranges of window indices,
    [(start, stop)] with [0 <= start < stop <= n_windows]. They may overlap; each
    is averaged independently. [eps] defaults to [1e-9] and stabilises the
    relative drop when [pre] is zero.

    Raises [Invalid_argument] on a non-rank-3 or non-host [fano], an empty
    condition/window/neuron axis, a bad range, or a non-positive [eps]. *)
val quenching
  :  fano:Nx.host Nx.float64_t
  -> baseline:int * int
  -> response:int * int
  -> ?eps:float
  -> unit
  -> quenching

(** [fano_distance ?eps ~model ~data ()] is the mean absolute log ratio of the
    population raw Fano curves:

    {[
      mean_w |log ((model.raw_ff.(w) + eps) / (data.raw_ff.(w) + eps))|
    ]}

    over windows where both [raw_ff] values are finite and strictly positive.
    Windows where either curve is non-positive or non-finite are skipped; a
    negative regression slope is not a valid Fano estimate and should be
    inspected separately. [eps] defaults to [1e-9].

    This compares population curves, not per-condition tables. Use the tables
    directly for a paired per-condition comparison. Raises [Invalid_argument] if
    the curves have different lengths, if either is empty, if no window remains
    after the filter, or if [eps] is not positive and finite. *)
val fano_distance : ?eps:float -> model:population -> data:population -> unit -> float
