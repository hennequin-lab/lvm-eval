(** Procrustes alignment of two point clouds.

    A typical use compares long autonomous Lorenz trajectories with the ground
    truth through a Procrustes analysis: the trajectories are point clouds in
    different latent coordinate systems, and the comparison is up to a
    similarity transform. This module implements the standard similarity
    Procrustes fit and, for clouds without a known correspondence, the
    nearest-neighbour Procrustes (ICP).

    {b Paired vs unpaired.} {!paired} requires row [i] of [source] and row [i]
    of [target] to be the same point in the two coordinate systems. {!unpaired}
    does not: it alternates a nearest-neighbour assignment with a Procrustes fit
    (Iterative Closest Point). Long rollouts without a known correspondence use
    {!unpaired}, because two chaotic trajectories have no pointwise
    correspondence past a Lyapunov time.

    {b Transform.} [T(x) = scale * (x @ rotation) + offset], with [rotation]
    orthogonal ([rotation^T @ rotation = I]) and [scale >= 0]. Reflections are
    allowed: a latent coordinate system can be mirrored.

    {b Residuals.} Every [mse] is a mean squared Euclidean distance per row, not
    per coordinate and not a Frobenius total. [rms = sqrt mse].
    [target_rms = sqrt (variance of target)], where variance is the mean squared
    distance of a target row from the target mean. [normalized_rms = rms / target_rms] and [r2 = 1 - mse / target_variance]. For {!unpaired}, the
    reported forward, backward and symmetric residuals are nearest-neighbour
    (Chamfer) residuals after alignment; the symmetric one averages the forward
    and backward mean squared distances.

    {b Scale.} {!paired ~scale:true} uses the closed-form similarity scale
    [sum (singular values) / ||source_centered||_F^2]. {!unpaired} defaults to
    [`Moment]: the scale is fixed once as [sqrt (var target / var source)] and
    the alignment is rigid. [`Free] re-estimates the scale at every ICP step
    from the current correspondence; nearest-neighbour matching can bias that
    scale downward when the target cloud is dense. [`Fixed] keeps scale 1.

    {b Source.} The Procrustes solution is described in Schonemann (1966,
    [Psychometrika] 31:1) and Umeyama (1991, [IEEE TPAMI] 13:376). The
    nearest-neighbour iteration is Besl and McKay (1992, [IEEE TPAMI] 14:239).
    There is no reference implementation for this metric.

    {b Axes.} [source] and [target] are [row;dim] host float64 tensors, with
    [dim] the latent dimension. The caller flattens [time;batch;dim] to
    [time*batch;dim] and owns the meaning of the rows. The metric checks shape
    compatibility, not trial or time alignment. It never mutates an input.

    {b Cost.} A nearest-neighbour pass is O(n_source * n_target * dim) time; the
    search is blocked so that the distance matrix stays bounded in memory. The
    default iteration count and point-count choices belong to the caller; for a
    long rollout, subsample the clouds before fitting. *)

(** A fitted similarity transform [x -> scale * (x @ rotation) + offset].

    [rotation] is orthogonal and [matrix = scale * rotation]. [offset] has shape
    [dim]; [scale] is nonnegative. *)
type transform =
  { matrix : Nx.host Nx.float64_t
  ; offset : Nx.host Nx.float64_t
  ; scale : float
  ; rotation : Nx.host Nx.float64_t
  }

(** One residual summary. [mse] is the mean squared Euclidean distance per row;
    [rms] its square root; [normalized_rms] the rms divided by the target cloud's
    rms radius; [r2] is [1 - mse / target_variance]. *)
type residual =
  { mse : float
  ; rms : float
  ; normalized_rms : float
  ; r2 : float
  }

(** The forward, backward and symmetric nearest-neighbour residuals of an
    unpaired alignment, plus the target cloud's scale. [n_source] and
    [n_target] are the row counts of the clouds the residuals were computed on. *)
type scores =
  { forward : residual
  ; backward : residual
  ; symmetric : residual
  ; target_rms : float
  ; target_variance : float
  ; n_source : int
  ; n_target : int
  }

(** The result of {!paired}. The residual uses the known row correspondence. *)
type paired_fit =
  { transform : transform
  ; residual : residual
  ; target_rms : float
  ; target_variance : float
  }

(** The scale convention of {!unpaired}. *)
type scale =
  [ `Fixed (** scale fixed at 1 *)
  | `Moment (** scale fixed from the clouds' total variances *)
  | `Free (** scale re-estimated from the current nearest-neighbour correspondence *)
  ]

(** The result of {!unpaired}. [iterations] and [converged] describe the
    initialisation whose symmetric residual was smallest among the candidates. *)
type unpaired_fit =
  { transform : transform
  ; scores : scores
  ; iterations : int
  ; converged : bool
  }

(** [apply transform source] is [scale * (source @ rotation) + offset].

    [source] is [row;dim], [transform] has the matching dimension. Raises
    [Invalid_argument] on a shape or finite-value error. *)
val apply : transform -> Nx.host Nx.float64_t -> Nx.host Nx.float64_t

(** [paired ?scale ~source ~target ()] fits the similarity transform with a
    known row correspondence and returns it with the paired residual.

    [source] and [target] are [row;dim] with the same shape, at least two rows,
    finite values and nonzero variance. [scale] defaults to [true]: the
    closed-form similarity scale is fitted. [scale = false] fits a rigid motion
    (scale 1). Reflections are allowed.

    The residual is [(1/n) sum_i ||T(source_i) - target_i||^2] per row; the
    normalized and R2 summaries use the target cloud's variance. Raises
    [Invalid_argument] on a shape, placement, finite-value or zero-variance
    violation. *)
val paired
  :  ?scale:bool
  -> source:Nx.host Nx.float64_t
  -> target:Nx.host Nx.float64_t
  -> unit
  -> paired_fit

(** [unpaired ?scale ?max_iterations ?tolerance ~source ~target ()] fits the
    similarity transform without a known correspondence by alternating a
    nearest-neighbour assignment with a Procrustes fit (ICP).

    [source] and [target] are [row;dim], may have different row counts, need at
    least two rows each, and must be finite with nonzero variance. [scale]
    defaults to [`Moment]; see {!scale}. The initial rotations are the identity
    and the two clouds' principal axes with every sign combination (at most
    eight); translations map the source mean to the target mean. Each candidate
    is iterated to convergence and the one with the smallest symmetric Chamfer
    mean squared distance is returned.

    [max_iterations] defaults to [50] and must be positive. [tolerance] defaults
    to [1e-6]: an iteration stops when the Frobenius change of the linear map
    plus the Euclidean change of the offset is at most [tolerance]. A zero
    tolerance runs to [max_iterations]. [converged] reports whether the selected
    candidate stopped by the tolerance rather than the iteration cap.

    The returned [scores] are computed on the input clouds: the forward pass
    matches every source row to its nearest target row; the backward pass
    matches every target row to its nearest aligned source row; the symmetric
    residual is the average of the two mean squared distances. To avoid an
    in-sample score, fit on one subsample and call {!residual} on another.

    Raises [Invalid_argument] on a shape, placement, finite-value,
    zero-variance, iteration or tolerance violation. *)
val unpaired
  :  ?scale:scale
  -> ?max_iterations:int
  -> ?tolerance:float
  -> source:Nx.host Nx.float64_t
  -> target:Nx.host Nx.float64_t
  -> unit
  -> unpaired_fit

(** [residual ~transform ~source ~target ()] is the forward, backward and
    symmetric nearest-neighbour residual of [apply transform source] against
    [target].

    [source] and [target] are [row;dim], may have different row counts, need at
    least two rows each, and [target] must have nonzero variance. This is the
    out-of-sample companion of {!unpaired}: fit on one cloud pair and evaluate
    the transform on another. Raises [Invalid_argument] on a shape, placement,
    finite-value or zero-variance violation. *)
val residual
  :  transform:transform
  -> source:Nx.host Nx.float64_t
  -> target:Nx.host Nx.float64_t
  -> unit
  -> scores
