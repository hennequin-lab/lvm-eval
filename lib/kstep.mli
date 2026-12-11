(** K-step coefficient of determination.

    The metric follows Eq. 25 of Hernandez et al. (2018), "Nonlinear Evolution
    via Spatially-Dependent Linear Dynamics for Electrophysiology and Calcium
    Data" (arXiv:1811.02459), and Appendix H, Eqs. S41-S42 of Schimel et al.
    (2022), "iLQR-VAE: control-based learning of input-driven dynamics with
    applications to neural data". The reference implementation is
    [https://github.com/marineschimel/ilqr_vae], commit
    [d2e5704285bdbbb26be266cec6ec6dce854a1f7e],
    [examples/lorenz_analysis.ml]: it computes one [R2] per trial and averages
    over trials.

    The metric is observation-agnostic. The caller supplies already aligned
    predictions and targets; a target may be a latent trajectory, an
    observation mean, or any other quantity the caller wants to score. *)

(** Per-trial scores. [mse] and [variance] are means over the
    [(time-k) * dim] scored terms of that trial. [r2] is
    [1 - mse / variance], with the constant-target rule described at {!r2}. *)
type trial =
  { mse : float
  ; variance : float
  ; r2 : float
  }

(** The result of {!r2}.

    [r2] is the arithmetic mean of [per_trial.(b).r2] over trials, which is the
    reference implementation's aggregation. [pooled_r2] is
    [1 - sum_b sse_b / sum_b sst_b], a diagnostic that weights trials by their
    target variance; it is not the reference headline. [n_terms] is the total
    number of scalar terms, [trial * (time - k) * dim]. *)
type t =
  { k : int
  ; r2 : float
  ; pooled_r2 : float
  ; per_trial : trial array
  ; n_terms : int
  }

(** [r2 ~prediction ~target ~k ()] computes the k-step coefficient of
    determination.

    [target] is [trial;time;dim]. [prediction] is [trial;time-k;dim];
    [prediction.(b,t,d)] is the prediction of [target.(b,t+k,d)]. The target's
    mean for trial [b] is taken over its full time axis. With
    [N = (time-k) * dim],

    {v
      mse_b      = 1/N * sum_(t,d) (prediction.(b,t,d) - target.(b,t+k,d))^2
      variance_b = 1/N * sum_(t,d) (target.(b,t+k,d) - target_mean.(b,d))^2
      r2_b       = 1 - mse_b / variance_b
    v}

    and the returned [r2] is the mean of [r2_b] over trials. [k = 0] is the
    ordinary pooled within-trial R² over all time steps.

    When [variance_b] is zero, [r2_b] is 1 if [mse_b] is zero and 0 otherwise,
    following {!R2.score}'s force-finite rule. This is a deliberate deviation
    from the reference implementation, which would divide by zero.

    Raises [Invalid_argument] unless both tensors are host float64, rank 3,
    finite, have at least one trial and one dimension, share trial and
    dimension counts, [0 <= k < time], and [prediction] has exactly
    [time-k] time steps. The function never mutates an input. *)
val r2
  :  prediction:Nx.host Nx.float64_t
  -> target:Nx.host Nx.float64_t
  -> k:int
  -> unit
  -> t
