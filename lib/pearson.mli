(** Sample Pearson correlation.

    [score] is a generic paired-scalar statistic: it makes no assumption about
    what the entries mean. Callers use it for rates, Fano factors, times or any
    other paired summary. The only value-domain checks are finite values and a
    nonzero variance; negative values are allowed.

    The two tensors must have the same shape. They are flattened in row-major
    order before the correlation, so any rank is accepted and the caller owns
    the pairing. Fewer than two pooled entries, non-finite values or a constant
    input raise [Invalid_argument] rather than returning NaN. The inputs are
    never mutated. *)

(** [score ?fn ?x_arg ?y_arg ~x ~y ()] is the sample Pearson r of the paired
    entries of [x] and [y], after flattening both in row-major order.

    [x] and [y] are host float64 tensors with the same shape. The optional
    [fn], [x_arg] and [y_arg] name the operation and the two arguments in error
    messages; they default to ["Lvm_eval.Pearson.score"], ["x"] and ["y"].

    Raises [Invalid_argument] for a placement or shape violation, fewer than
    two pooled entries, a non-finite value, or a constant input. *)
val score
  :  ?fn:string
  -> ?x_arg:string
  -> ?y_arg:string
  -> x:Nx.host Nx.float64_t
  -> y:Nx.host Nx.float64_t
  -> unit
  -> float
