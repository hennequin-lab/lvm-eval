(** Velocity decoding R².

    The metric is defined in the NLB'21 paper, section 3.3, with decoding lags
    in A.5.2. The reference is
    [nlb_tools/evaluation.py:279 fit_and_eval_decoder] and
    [nlb_tools/evaluation.py:437 velocity_decoding]. The lag is caller data
    preparation; this module assumes rates and behaviour are already aligned. *)

(** {1 Prediction path}

    [velocity_decoding] is the metric.  A caller that needs the decoded values
    themselves — for example to integrate hand trajectories from model rates —
    fits the same centered-ridge map with {!fit}, applies it with {!predict},
    and scores paired predictions with {!r2}.  These functions cover the
    no-mask MC_Maze path; the mask protocol remains in {!velocity_decoding}. *)

(** A velocity decoder fitted by the same centered-ridge protocol as
    {!velocity_decoding}: reference alpha grid, contiguous K-fold selection over
    flattened samples, no feature standardization, unpenalized intercept. *)
type t

(** [fit ~rates_train ~behaviour_train ?alphas ?folds ()] fits a decoder on
    [trial;time;neuron] rates and [trial;time;dim] behaviour.  Time and trial
    axes are flattened trial-major.  Rows whose first behaviour column is NaN
    are dropped; the remaining rates and behaviour must be finite.  Each side
    is a separate argument because no eval behaviour is involved. *)
val fit
  :  rates_train:Nx.host Nx.float64_t
  -> behaviour_train:Nx.host Nx.float64_t
  -> ?alphas:float array
  -> ?folds:int
  -> unit
  -> t

(** [alpha t] is the ridge penalty selected during {!fit}. *)
val alpha : t -> float

(** [predict t ~rates] applies the fitted decoder to [trial;time;neuron] rates
    and returns predictions of shape [trial;time;dim].  The neuron count must
    match the fit and every rate must be finite. *)
val predict : t -> rates:Nx.host Nx.float64_t -> Nx.host Nx.float64_t

(** [r2 ~y_true ~y_pred] scores paired [trial;time;dim] predictions with the
    same R² rule as {!velocity_decoding}: rows whose first true column is NaN
    are dropped, then R² is averaged over behaviour dimensions. *)
val r2 : y_true:Nx.host Nx.float64_t -> y_pred:Nx.host Nx.float64_t -> float

(** [velocity_decoding ~rates_train ~behaviour_train ~rates_eval ~behaviour_eval ?train_decode_mask ?eval_decode_mask ?alphas ?folds ()]
    computes velocity-decoding R².

    Rates are [trial;time;neuron]; behaviour is [trial;time;dim]. Decode masks
    are [trial;mask] bool and must both be present or both absent. Each mask
    column selects trials, then the selected trial-time samples are flattened
    trial-major. Samples with NaN in the first behaviour column are dropped,
    and all retained rates/behaviour must be finite.

    One centered ridge is fitted per mask column, with an unpenalized
    intercept, using the reference alpha grid and contiguous K-fold selection
    over flattened samples. The default grid is [Ridge.default_alphas] and the
    default is 5 folds. R² is computed per behaviour dimension and averaged,
    then averaged across mask columns.

    After dropping, each mask column must retain at least two training samples
    per fold and at least two eval samples; a zero or one-row side raises
    [Invalid_argument]. There is no feature standardization and no decoding lag
    inside this function. *)
val velocity_decoding
  :  rates_train:Nx.host Nx.float64_t
  -> behaviour_train:Nx.host Nx.float64_t
  -> rates_eval:Nx.host Nx.float64_t
  -> behaviour_eval:Nx.host Nx.float64_t
  -> ?train_decode_mask:Nx.host Nx.bool_t
  -> ?eval_decode_mask:Nx.host Nx.bool_t
  -> ?alphas:float array
  -> ?folds:int
  -> unit
  -> float
