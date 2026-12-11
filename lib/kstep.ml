(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Distil authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx

type trial =
  { mse : float
  ; variance : float
  ; r2 : float
  }

type t =
  { k : int
  ; r2 : float
  ; pooled_r2 : float
  ; per_trial : trial array
  ; n_terms : int
  }

let invalid fn message = invalid_arg (fn ^ ": " ^ message)

let require_finite fn arg x =
  if not (Nx.item [] (Nx.all (Nx.isfinite x)))
  then invalid fn (Printf.sprintf "%s contains NaN or infinity" arg)

let shape3 fn arg x =
  match Nx.shape x with
  | [| a; b; c |] -> a, b, c
  | _ -> assert false

let r2 ~prediction ~target ~k () =
  let fn = "Lvm_eval.Kstep.r2" in
  Check.require_host fn "prediction" prediction;
  Check.require_host fn "target" target;
  Check.require_rank3 ~axes:"[trial;time;dim]" fn "prediction" prediction;
  Check.require_rank3 ~axes:"[trial;time;dim]" fn "target" target;
  let target_trials, target_time, target_dim = shape3 fn "target" target in
  let prediction_trials, prediction_time, prediction_dim =
    shape3 fn "prediction" prediction
  in
  if k < 0 then invalid fn (Printf.sprintf "k must be nonnegative, got %d" k);
  if k >= target_time
  then
    invalid
      fn
      (Printf.sprintf
         "k must be smaller than the target time axis (%d), got %d"
         target_time
         k);
  if target_trials < 1 then invalid fn "target must have at least one trial";
  if target_dim < 1 then invalid fn "target must have at least one dimension";
  let expected_time = target_time - k in
  if prediction_trials <> target_trials
  then
    invalid
      fn
      (Printf.sprintf
         "prediction and target must have the same trial count, got %d and %d"
         prediction_trials
         target_trials);
  if prediction_dim <> target_dim
  then
    invalid
      fn
      (Printf.sprintf
         "prediction and target must have the same dim, got %d and %d"
         prediction_dim
         target_dim);
  if prediction_time <> expected_time
  then
    invalid
      fn
      (Printf.sprintf
         "prediction must have %d time steps for k=%d and target time %d, got %d"
         expected_time
         k
         target_time
         prediction_time);
  require_finite fn "prediction" prediction;
  require_finite fn "target" target;
  let target_mean = Nx.mean ~axes:[ 1 ] ~keepdims:true target in
  let target_shifted = Nx.slice [ A; R (k, target_time); A ] target in
  let squared_error =
    Nx.Infix.(prediction - target_shifted)
    |> Nx.square
    |> Nx.sum ~axes:[ 1; 2 ]
    |> Nx.to_array
  in
  let squared_deviation =
    Nx.Infix.(target_shifted - target_mean)
    |> Nx.square
    |> Nx.sum ~axes:[ 1; 2 ]
    |> Nx.to_array
  in
  let terms_per_trial = expected_time * target_dim in
  let terms = Float.of_int terms_per_trial in
  let per_trial =
    Array.init target_trials (fun trial ->
      let sse = squared_error.(trial) in
      let sst = squared_deviation.(trial) in
      let mse = sse /. terms in
      let variance = sst /. terms in
      let r2 =
        if Float.equal variance 0.
        then if Float.equal mse 0. then 1. else 0.
        else 1. -. (sse /. sst)
      in
      { mse; variance; r2 })
  in
  let sum_r2 =
    Array.fold_left (fun acc (scores : trial) -> acc +. scores.r2) 0. per_trial
  in
  let total_sse = Array.fold_left (fun acc x -> acc +. x) 0. squared_error in
  let total_sst = Array.fold_left (fun acc x -> acc +. x) 0. squared_deviation in
  let pooled_r2 =
    if Float.equal total_sst 0.
    then if Float.equal total_sse 0. then 1. else 0.
    else 1. -. (total_sse /. total_sst)
  in
  { k
  ; r2 = sum_r2 /. Float.of_int target_trials
  ; pooled_r2
  ; per_trial
  ; n_terms = target_trials * terms_per_trial
  }
