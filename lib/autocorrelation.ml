(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Distil authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx

type curve =
  { lags : int array
  ; acf : Nx.host Nx.float64_t
  ; n_trials : int
  ; n_time : int
  }

let invalid fn message = invalid_arg (fn ^ ": " ^ message)

let require_finite fn arg x =
  if not (Nx.item [] (Nx.all (Nx.isfinite x)))
  then invalid fn (Printf.sprintf "%s contains NaN or infinity" arg)

let validate_lag_sequence ~fn lags =
  if Array.length lags = 0 then invalid fn "lags must contain at least one lag";
  let previous = ref (-1) in
  Array.iter
    (fun lag ->
       if lag < 0 then invalid fn (Printf.sprintf "lag %d must be nonnegative" lag);
       if lag <= !previous
       then
         invalid
           fn
           (Printf.sprintf
              "lags must be strictly increasing, got %d after %d"
              lag
              !previous);
       previous := lag)
    lags

let validate_lags ~fn ~n_time lags =
  validate_lag_sequence ~fn lags;
  Array.iter
    (fun lag ->
       if lag >= n_time
       then
         invalid
           fn
           (Printf.sprintf "lag %d must be smaller than the time axis (%d)" lag n_time))
    lags

let lagged ~lags trajectories =
  let fn = "Lvm_eval.Autocorrelation.lagged" in
  Check.require_host fn "trajectories" trajectories;
  Check.require_rank3 ~axes:"[trial;time;dim]" fn "trajectories" trajectories;
  let n_trials = Nx.dim 0 trajectories
  and n_time = Nx.dim 1 trajectories
  and n_dim = Nx.dim 2 trajectories in
  if n_trials < 1 then invalid fn "trajectories must have at least one trial";
  if n_time < 2 then invalid fn "trajectories must have at least two time bins";
  if n_dim < 1 then invalid fn "trajectories must have at least one dimension";
  validate_lags ~fn ~n_time lags;
  require_finite fn "trajectories" trajectories;
  let centered =
    Nx.Infix.(trajectories - Nx.mean ~axes:[ 1 ] ~keepdims:true trajectories)
  in
  let lag_zero =
    Nx.Infix.(Nx.sum ~axes:[ 1 ] (Nx.square centered) /$ Float.of_int n_time)
  in
  if not (Nx.item [] (Nx.all (Nx.isfinite lag_zero)))
  then invalid fn "trajectories produce a non-finite lag-zero autocovariance";
  if not (Nx.item [] (Nx.all (Nx.greater_s lag_zero 0.)))
  then invalid fn "every trial and dimension must have positive variance";
  let covariance lag =
    if lag = 0
    then lag_zero
    else (
      let head = Nx.slice [ A; R (0, n_time - lag); A ] centered
      and tail = Nx.slice [ A; R (lag, n_time); A ] centered
      and denominator = Float.of_int (n_time - lag) in
      Nx.Infix.(Nx.sum ~axes:[ 1 ] (head * tail) /$ denominator))
  in
  let rows =
    Array.to_list lags
    |> List.map (fun lag -> Nx.Infix.(covariance lag / lag_zero) |> Nx.mean ~axes:[ 0 ])
  in
  { lags; acf = Nx.stack ~axis:0 rows; n_trials; n_time }

let validate_curve ~fn ~name curve =
  Check.require_host fn (name ^ ".acf") curve.acf;
  Check.require_rank2 ~axes:"[lag;dim]" fn (name ^ ".acf") curve.acf;
  require_finite fn (name ^ ".acf") curve.acf;
  let n_lags = Nx.dim 0 curve.acf
  and n_dim = Nx.dim 1 curve.acf in
  if n_lags < 1 then invalid fn (Printf.sprintf "%s.acf must have at least one lag" name);
  if n_dim < 1
  then invalid fn (Printf.sprintf "%s.acf must have at least one dimension" name);
  if Array.length curve.lags <> n_lags
  then
    invalid
      fn
      (Printf.sprintf
         "%s.lags must have %d entries, got %d"
         name
         n_lags
         (Array.length curve.lags));
  validate_lag_sequence ~fn curve.lags;
  if curve.n_trials < 1
  then invalid fn (Printf.sprintf "%s.n_trials must be positive" name);
  if curve.n_time < 2
  then invalid fn (Printf.sprintf "%s.n_time must be at least two" name);
  Array.iter
    (fun lag ->
       if lag >= curve.n_time
       then
         invalid
           fn
           (Printf.sprintf
              "%s.lags contains lag %d at or beyond %s.n_time (%d)"
              name
              lag
              name
              curve.n_time))
    curve.lags

let distance ~model ~data () =
  let fn = "Lvm_eval.Autocorrelation.distance" in
  validate_curve ~fn ~name:"model" model;
  validate_curve ~fn ~name:"data" data;
  if not (Array.equal Int.equal model.lags data.lags)
  then invalid fn "model and data curves must use the same lags";
  Check.require_same_shape fn "model.acf" "data.acf" model.acf data.acf;
  let positive = Array.to_list model.lags |> List.filter (fun lag -> lag > 0) in
  if List.is_empty positive
  then invalid fn "at least one positive lag is required for a distance";
  let indices =
    positive
    |> List.map Int64.of_int
    |> Array.of_list
    |> Nx.create Nx.int64 [| List.length positive |]
  in
  let model_rows = Nx.take ~axis:0 indices model.acf
  and data_rows = Nx.take ~axis:0 indices data.acf in
  let difference = Nx.abs Nx.Infix.(model_rows - data_rows) in
  Nx.item [] (Nx.mean difference)
