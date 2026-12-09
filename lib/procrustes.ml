(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Distil authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx

type transform =
  { matrix : Nx.host Nx.float64_t
  ; offset : Nx.host Nx.float64_t
  ; scale : float
  ; rotation : Nx.host Nx.float64_t
  }

type residual =
  { mse : float
  ; rms : float
  ; normalized_rms : float
  ; r2 : float
  }

type scores =
  { forward : residual
  ; backward : residual
  ; symmetric : residual
  ; target_rms : float
  ; target_variance : float
  ; n_source : int
  ; n_target : int
  }

type paired_fit =
  { transform : transform
  ; residual : residual
  ; target_rms : float
  ; target_variance : float
  }

type scale =
  [ `Fixed
  | `Moment
  | `Free
  ]

type unpaired_fit =
  { transform : transform
  ; scores : scores
  ; iterations : int
  ; converged : bool
  }

let invalid fn message = invalid_arg (fn ^ ": " ^ message)

let require_finite fn arg x =
  if not (Nx.item [] (Nx.all (Nx.isfinite x)))
  then invalid fn (Printf.sprintf "%s contains NaN or infinity" arg)

let require_rank2 fn arg x = Check.require_rank2 ~axes:"[row;dim]" fn arg x
let center x = Nx.Infix.(x - Nx.mean ~axes:[ 0 ] ~keepdims:true x)
let mean_row_sq_norm x = Nx.item [] (Nx.mean (Nx.sum ~axes:[ 1 ] (Nx.square x)))
let variance_of x = mean_row_sq_norm (center x)
let frobenius_norm x = Float.sqrt (Nx.item [] (Nx.sum (Nx.square x)))

let require_variance fn arg x =
  let variance = variance_of x in
  if (not (Float.is_finite variance)) || variance <= 0.
  then
    invalid
      fn
      (Printf.sprintf "%s must have positive finite variance, got %.17g" arg variance);
  variance

let validate_pair fn ~source ~target =
  Check.require_host fn "source" source;
  Check.require_host fn "target" target;
  require_rank2 fn "source" source;
  require_rank2 fn "target" target;
  let n_source = Nx.dim 0 source
  and n_target = Nx.dim 0 target in
  let d_source = Nx.dim 1 source
  and d_target = Nx.dim 1 target in
  if n_source < 2 then invalid fn "source must have at least two rows";
  if n_target < 2 then invalid fn "target must have at least two rows";
  if d_source < 1 then invalid fn "source must have at least one column";
  if d_source <> d_target
  then
    invalid
      fn
      (Printf.sprintf
         "source and target must have the same number of columns, got %d and %d"
         d_source
         d_target);
  require_finite fn "source" source;
  require_finite fn "target" target;
  n_source, n_target, d_source

let validate_same_rows fn ~source ~target =
  let n_source, n_target, d = validate_pair fn ~source ~target in
  if n_source <> n_target
  then
    invalid
      fn
      (Printf.sprintf
         "source and target must have the same number of rows, got %d and %d"
         n_source
         n_target);
  d

let validate_transform fn t =
  Check.require_host fn "transform.matrix" t.matrix;
  Check.require_host fn "transform.offset" t.offset;
  Check.require_host fn "transform.rotation" t.rotation;
  require_rank2 fn "transform.matrix" t.matrix;
  Check.require_rank1 fn "transform.offset" t.offset;
  require_rank2 fn "transform.rotation" t.rotation;
  let d = Nx.dim 0 t.matrix in
  if Nx.dim 1 t.matrix <> d then invalid fn "transform.matrix must be square";
  if Nx.dim 0 t.rotation <> d || Nx.dim 1 t.rotation <> d
  then invalid fn (Printf.sprintf "transform.rotation must have shape [%d; %d]" d d);
  if Nx.dim 0 t.offset <> d
  then invalid fn (Printf.sprintf "transform.offset must have length %d" d);
  if (not (Float.is_finite t.scale)) || t.scale < 0.
  then
    invalid
      fn
      (Printf.sprintf "transform.scale must be nonnegative and finite, got %.17g" t.scale);
  require_finite fn "transform.matrix" t.matrix;
  require_finite fn "transform.offset" t.offset;
  require_finite fn "transform.rotation" t.rotation;
  d

let apply t source =
  let fn = "Lvm_eval.Procrustes.apply" in
  let d = validate_transform fn t in
  require_rank2 fn "source" source;
  if Nx.dim 1 source <> d
  then
    invalid fn (Printf.sprintf "source must have %d columns, got %d" d (Nx.dim 1 source));
  require_finite fn "source" source;
  Nx.Infix.((source *@ t.matrix) + t.offset)

let orthogonal_fit ~scale x y =
  let fn = "Lvm_eval.Procrustes.orthogonal_fit" in
  let mx = Nx.mean ~axes:[ 0 ] ~keepdims:true x in
  let my = Nx.mean ~axes:[ 0 ] ~keepdims:true y in
  let xc = Nx.Infix.(x - mx) in
  let yc = Nx.Infix.(y - my) in
  let m = Nx.Infix.(Nx.transpose xc *@ yc) in
  let u, _, vt = Nx.svd Nx.float64 m in
  if not (Nx.item [] (Nx.all (Nx.isfinite u)) && Nx.item [] (Nx.all (Nx.isfinite vt)))
  then invalid fn "the singular value decomposition did not converge";
  let rotation = Nx.Infix.(u *@ vt) in
  let scale_value =
    if not scale
    then 1.
    else (
      let numerator = Nx.item [] (Nx.sum Nx.Infix.(rotation * m)) in
      let denominator = Nx.item [] (Nx.sum (Nx.square xc)) in
      if denominator <= 0. then invalid fn "source must have nonzero variance";
      Float.max 0. (numerator /. denominator))
  in
  let matrix = Nx.Infix.(rotation *$ scale_value) in
  let offset = Nx.reshape [| Nx.dim 1 y |] Nx.Infix.(my - (mx *@ matrix)) in
  rotation, scale_value, matrix, offset

let covariance x =
  let n = Nx.dim 0 x in
  let xc = center x in
  Nx.Infix.(Nx.transpose xc *@ xc /$ Float.of_int n)

let pca_basis x =
  let fn = "Lvm_eval.Procrustes.pca_basis" in
  let _, v = Nx.eigh Nx.float64 (covariance x) in
  if not (Nx.item [] (Nx.all (Nx.isfinite v)))
  then invalid fn "the eigendecomposition did not converge";
  v

let sign_candidates d =
  let count = if d >= 3 then 8 else 1 lsl d in
  List.init count (fun bits ->
    Nx.create
      Nx.float64
      [| 1; d |]
      (Array.init d (fun j -> if bits land (1 lsl j) = 0 then 1. else -1.)))

let nearest_indices ~source ~target =
  let n = Nx.dim 0 source
  and m = Nx.dim 0 target in
  let block = Int.max 1 (Int.min 128 (2_000_000 / Int.max 1 m)) in
  let yy = Nx.transpose (Nx.sum ~axes:[ 1 ] ~keepdims:true (Nx.square target)) in
  let out = Array.make n 0 in
  let rec loop start =
    if start >= n
    then ()
    else (
      let stop = Int.min n (start + block) in
      let xb = Nx.slice [ Nx.R (start, stop) ] source in
      let xx = Nx.sum ~axes:[ 1 ] ~keepdims:true (Nx.square xb) in
      let d = Nx.Infix.(xx + yy - (xb *@ Nx.transpose target *$ 2.)) in
      let idx = Nx.argmin ~axis:1 d in
      let ba = Nx.to_bigarray Bigarray.int64 idx in
      for i = 0 to stop - start - 1 do
        out.(start + i) <- Int64.to_int (Bigarray.Genarray.get ba [| i |])
      done;
      loop stop)
  in
  loop 0;
  out

let take_rows x idx =
  let n = Array.length idx in
  let indices = Nx.create Nx.int64 [| n |] (Array.map Int64.of_int idx) in
  Nx.take ~axis:0 indices x

let residual_of_mse ~target_variance ~target_rms mse =
  if not (Float.is_finite mse)
  then invalid_arg "Lvm_eval.Procrustes: the residual is not finite; rescale the clouds";
  let mse = Float.max 0. mse in
  let rms = Float.sqrt mse in
  { mse; rms; normalized_rms = rms /. target_rms; r2 = 1. -. (mse /. target_variance) }

let scores_of ~forward_mse ~backward_mse ~target_variance ~target_rms ~n_source ~n_target =
  let forward = residual_of_mse ~target_variance ~target_rms forward_mse in
  let backward = residual_of_mse ~target_variance ~target_rms backward_mse in
  let symmetric =
    residual_of_mse ~target_variance ~target_rms (0.5 *. (forward_mse +. backward_mse))
  in
  { forward; backward; symmetric; target_rms; target_variance; n_source; n_target }

let residual ~transform ~source ~target () =
  let fn = "Lvm_eval.Procrustes.residual" in
  let n_source, n_target, _ = validate_pair fn ~source ~target in
  let target_variance = require_variance fn "target" target in
  let target_rms = Float.sqrt target_variance in
  let aligned = apply transform source in
  let forward_idx = nearest_indices ~source:aligned ~target in
  let forward_mse = mean_row_sq_norm Nx.Infix.(aligned - take_rows target forward_idx) in
  let backward_idx = nearest_indices ~source:target ~target:aligned in
  let backward_mse =
    mean_row_sq_norm Nx.Infix.(take_rows aligned backward_idx - target)
  in
  scores_of ~forward_mse ~backward_mse ~target_variance ~target_rms ~n_source ~n_target

let paired ?(scale = true) ~source ~target () =
  let fn = "Lvm_eval.Procrustes.paired" in
  let _ = validate_same_rows fn ~source ~target in
  let _ = require_variance fn "source" source in
  let target_variance = require_variance fn "target" target in
  let target_rms = Float.sqrt target_variance in
  let rotation, transform_scale, matrix, offset = orthogonal_fit ~scale source target in
  let transform = { matrix; offset; scale = transform_scale; rotation } in
  let mse = mean_row_sq_norm Nx.Infix.((source *@ matrix) + offset - target) in
  let paired_residual = residual_of_mse ~target_variance ~target_rms mse in
  { transform; residual = paired_residual; target_rms; target_variance }

let unpaired
      ?(scale = `Moment)
      ?(max_iterations = 50)
      ?(tolerance = 1e-6)
      ~source
      ~target
      ()
  =
  let fn = "Lvm_eval.Procrustes.unpaired" in
  let _, _, d = validate_pair fn ~source ~target in
  let source_variance = require_variance fn "source" source in
  let target_variance = require_variance fn "target" target in
  if max_iterations <= 0
  then
    invalid fn (Printf.sprintf "max_iterations must be positive, got %d" max_iterations);
  if (not (Float.is_finite tolerance)) || tolerance < 0.
  then
    invalid
      fn
      (Printf.sprintf "tolerance must be nonnegative and finite, got %.17g" tolerance);
  let base_scale =
    match scale with
    | `Fixed -> 1.
    | `Moment -> Float.sqrt (target_variance /. source_variance)
    | `Free -> 1.
  in
  if (not (Float.is_finite base_scale)) || base_scale < 0.
  then invalid fn "the moment scale is not finite";
  let xs = Nx.Infix.(source *$ base_scale) in
  let vx = pca_basis xs in
  let vy = pca_basis target in
  let my = Nx.mean ~axes:[ 0 ] ~keepdims:true target in
  let mxs = Nx.mean ~axes:[ 0 ] ~keepdims:true xs in
  let free_scale =
    match scale with
    | `Fixed | `Moment -> false
    | `Free -> true
  in
  let rotate signs = Nx.Infix.(vx *@ Nx.transpose (vy * signs)) in
  let initial_rotations = Nx.eye Nx.float64 d :: List.map rotate (sign_candidates d) in
  let iterate rotation0 =
    let offset0 = Nx.reshape [| d |] Nx.Infix.(my - (mxs *@ rotation0)) in
    let rec loop i matrix rotation scale_value offset =
      if i >= max_iterations
      then matrix, rotation, scale_value, offset, i, false
      else (
        let aligned = Nx.Infix.((xs *@ matrix) + offset) in
        let idx = nearest_indices ~source:aligned ~target in
        let ynn = take_rows target idx in
        let rotation', scale', matrix', offset' =
          orthogonal_fit ~scale:free_scale xs ynn
        in
        let change =
          frobenius_norm Nx.Infix.(matrix' - matrix)
          +. frobenius_norm Nx.Infix.(offset' - offset)
        in
        let converged = change <= tolerance in
        if converged
        then matrix', rotation', scale', offset', i + 1, true
        else loop (i + 1) matrix' rotation' scale' offset')
    in
    loop 0 rotation0 rotation0 1. offset0
  in
  let best =
    List.fold_left
      (fun best rotation0 ->
         let matrix, rotation, scale_value, offset, iterations, converged =
           iterate rotation0
         in
         let transform =
           { matrix = Nx.Infix.(matrix *$ base_scale)
           ; offset
           ; scale = base_scale *. scale_value
           ; rotation
           }
         in
         let scores = residual ~transform ~source ~target () in
         match best with
         | None -> Some (scores.symmetric.mse, transform, scores, iterations, converged)
         | Some (best_mse, _, _, _, _) when scores.symmetric.mse < best_mse ->
           Some (scores.symmetric.mse, transform, scores, iterations, converged)
         | Some _ -> best)
      None
      initial_rotations
  in
  match best with
  | None -> invalid fn "no initialisation was produced"
  | Some (_, transform, scores, iterations, converged) ->
    { transform; scores; iterations; converged }
