(** Lagged autocorrelation of a batch of trajectories.

    For each trial and coordinate, the module computes the sample
    autocorrelation at the requested time lags, normalizes by the lag-zero
    covariance, and averages the per-trial curves across trials. {!distance}
    compares two curves by the mean absolute difference over positive lags.

    {b Definition.} For trial [i], coordinate [j] and lag [k], let
    [mu = mean over time of x.(i,*,j)] and

    {v
      c(k) = 1/(T-k) * sum_(t=0)^(T-k-1) (x(t)-mu) * (x(t+k)-mu)
      rho(k) = c(k) / c(0)
    v}

    The reported curve is the mean of [rho(k)] over trials, per coordinate.
    Lag 0 is one for every trial and coordinate with positive variance. The
    estimator is mean-centred.

    {b Comparison.} {!distance} is the mean absolute difference between two
    curves over positive lags and coordinates. Lag 0 is excluded because both
    curves are one there. A lagged autocorrelation can be negative or zero, so
    the comparison is not a log ratio.

    {b Axes.} [trajectories] is [trial;time;dim] on [Nx.Host.on], with one
    trajectory per trial. The metric averages per-trial curves and never
    concatenates trials, which would create artificial discontinuities. It
    checks rank, placement, finite values, the lag sequence and positive
    per-trial/per-coordinate variance. It does not align trials, coordinates or
    time; the caller owns alignment and the time units. It never mutates an
    input.

    {b Source.} There is no paper equation or `nlb_tools` reference for this
    diagnostic. The [1/(T-k)] covariance and lag-zero normalization follow the
    legacy `acf.awk` script recorded in `docs/implementation-notes.md` §19; that
    script did not subtract the mean, so the values here are not bit-identical
    to it.

    {b Cost.} A direct sum for every requested lag costs
    [O(length lags * trial * time * dim)]. *)

(** The lagged autocorrelation of a batch.

    [lags] are the requested lags in bins and must be strictly increasing.
    [acf] has shape [lag;dim]: row [r] is the mean over trials of the
    autocorrelation at [lags.(r)], and column [j] is coordinate [j].
    [n_trials] and [n_time] are the axes of the input the curve was computed
    from. *)
type curve =
  { lags : int array
  ; acf : Nx.host Nx.float64_t
  ; n_trials : int
  ; n_time : int
  }

(** [lagged ~lags trajectories] is the mean lagged autocorrelation of
    [trajectories].

    [trajectories] is [trial;time;dim], host float64, finite, with at least one
    trial, two time bins and one dimension. [lags] must be non-empty, strictly
    increasing, nonnegative, and smaller than the time axis. Every trial and
    coordinate must have positive finite variance; a constant trajectory has no
    autocorrelation to normalize.

    The estimator subtracts the per-trial/per-coordinate time mean and uses
    [1/(T-k)] for the lag-[k] covariance, then divides by the lag-zero
    covariance. This matches the legacy [acf.awk] except that [acf.awk] did not
    subtract the mean, so the values are not bit-identical.

    Raises [Invalid_argument] on a rank, placement, shape, finite-value, lag or
    zero-variance violation. *)
val lagged : lags:int array -> Nx.host Nx.float64_t -> curve

(** [distance ~model ~data ()] is the mean absolute difference between two
    autocorrelation curves over positive lags and coordinates:

    {v   mean over k > 0 and j of |model.acf.(k,j) - data.acf.(k,j)| v}

    Both curves must have the same lags and the same [lag;dim] shape, and at
    least one positive lag is required. The curves may come from different
    numbers of trials; the caller is responsible for using the same protocol on
    both sides. Lag 0 is excluded because both curves are one there by
    construction.

    Raises [Invalid_argument] on a bad curve, mismatched lags or shapes, no
    positive lag, or a non-finite curve. *)
val distance : model:curve -> data:curve -> unit -> float
