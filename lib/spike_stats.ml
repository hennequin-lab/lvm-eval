(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Distil authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx

let invalid fn message = invalid_arg (fn ^ ": " ^ message)
let shape_string shape = Format.asprintf "%a" Nx.pp_shape shape

let check_positive fn arg value =
  if value <= 0 then invalid fn (Printf.sprintf "%s must be positive, got %d" arg value)

let check_probability fn arg value =
  if (not (Float.is_finite value)) || value <= 0.
  then invalid fn (Printf.sprintf "%s must be positive and finite, got %.17g" arg value)

type fano_table =
  { fano : Nx.host Nx.float64_t
  ; mean : Nx.host Nx.float64_t
  ; var : Nx.host Nx.float64_t
  ; n_trials : int array
  ; window_starts : int array
  ; ddof : int
  }

type population =
  { raw_ff : float array
  ; intercept : float array
  ; mean_ff : float array
  ; mean_count : float array
  ; n_points : int array
  }

type quenching =
  { pre : Nx.host Nx.float64_t
  ; post : Nx.host Nx.float64_t
  ; delta : Nx.host Nx.float64_t
  ; relative_drop : Nx.host Nx.float64_t
  }

let validate_conditions ~fn ~n_trials condition_idx =
  if Array.length condition_idx = 0
  then invalid fn "condition_idx must contain at least one condition";
  Array.iteri
    (fun condition trials ->
       if Array.length trials < 2
       then invalid fn (Printf.sprintf "condition %d has fewer than two trials" condition);
       let seen = Array.make n_trials false in
       Array.iter
         (fun trial ->
            if trial < 0 || trial >= n_trials
            then
              invalid
                fn
                (Printf.sprintf
                   "condition %d contains trial index %d outside [0,%d)"
                   condition
                   trial
                   n_trials);
            if seen.(trial)
            then
              invalid
                fn
                (Printf.sprintf
                   "condition %d contains trial index %d more than once"
                   condition
                   trial);
            seen.(trial) <- true)
         trials)
    condition_idx

let validate_spikes ~fn spikes =
  Check.require_host fn "spikes" spikes;
  Check.require_rank3 ~axes:"[trial;time;neuron]" fn "spikes" spikes;
  let dims = Nx.shape spikes in
  let n_trials = dims.(0) in
  let n_time = dims.(1) in
  let n_neurons = dims.(2) in
  if n_neurons < 1 then invalid fn "spikes must have at least one neuron";
  if n_trials < 1 then invalid fn "spikes must have at least one trial";
  if n_time < 1 then invalid fn "spikes must have at least one time bin";
  if not (Nx.item [] (Nx.all (Nx.isfinite spikes)))
  then invalid fn "spikes contains NaN or infinity";
  if Nx.item [] (Nx.any (Nx.less_s spikes 0.))
  then invalid fn "spikes must be nonnegative";
  if not (Nx.item [] (Nx.all (Nx.equal spikes (Nx.floor spikes))))
  then invalid fn "spikes must be integer-valued";
  n_trials, n_time

let fano_timecourse
      ~spikes
      ~condition_idx
      ~window_bins
      ~stride_bins
      ?(ddof = 1)
      ?(eps = Numeric.zero_rate_floor)
      ()
  =
  let fn = "Lvm_eval.Spike_stats.fano_timecourse" in
  let n_trials, n_time = validate_spikes ~fn spikes in
  check_positive fn "window_bins" window_bins;
  check_positive fn "stride_bins" stride_bins;
  check_probability fn "eps" eps;
  if ddof < 0 then invalid fn (Printf.sprintf "ddof must be nonnegative, got %d" ddof);
  if window_bins > n_time
  then
    invalid
      fn
      (Printf.sprintf "window_bins (%d) exceeds the time axis (%d)" window_bins n_time);
  validate_conditions ~fn ~n_trials condition_idx;
  let min_trials =
    Array.fold_left
      (fun acc trials -> Int.min acc (Array.length trials))
      Int.max_int
      condition_idx
  in
  if ddof >= min_trials
  then
    invalid
      fn
      (Printf.sprintf
         "ddof (%d) must be smaller than the smallest condition trial count (%d)"
         ddof
         min_trials);
  let n_windows = 1 + ((n_time - window_bins) / stride_bins) in
  let window_starts = Array.init n_windows (fun window -> window * stride_bins) in
  let tables =
    Array.to_list condition_idx
    |> List.map (fun trials ->
      let selected = Nx.slice [ Nx.L (Array.to_list trials) ] spikes in
      let windows =
        List.init n_windows (fun window ->
          let start = window * stride_bins in
          Nx.slice [ Nx.A; Nx.R (start, start + window_bins); Nx.A ] selected
          |> Nx.sum ~axes:[ 1 ])
      in
      let counts = Nx.stack ~axis:0 windows in
      let mean = Nx.mean ~axes:[ 1 ] counts in
      let var = Nx.var ~axes:[ 1 ] ~ddof counts in
      let fano = Nx.Infix.(var / (mean +$ eps)) in
      fano, mean, var)
  in
  let fano = Nx.stack ~axis:0 (List.map (fun (fano, _, _) -> fano) tables) in
  let mean = Nx.stack ~axis:0 (List.map (fun (_, mean, _) -> mean) tables) in
  let var = Nx.stack ~axis:0 (List.map (fun (_, _, var) -> var) tables) in
  { fano
  ; mean
  ; var
  ; n_trials = Array.map Array.length condition_idx
  ; window_starts
  ; ddof
  }

let validate_table fn table =
  Check.require_host fn "table.fano" table.fano;
  Check.require_host fn "table.mean" table.mean;
  Check.require_host fn "table.var" table.var;
  Check.require_rank3 ~axes:"[condition;window;neuron]" fn "table.fano" table.fano;
  Check.require_rank3 ~axes:"[condition;window;neuron]" fn "table.mean" table.mean;
  Check.require_rank3 ~axes:"[condition;window;neuron]" fn "table.var" table.var;
  Check.require_same_shape fn "table.mean" "table.fano" table.mean table.fano;
  Check.require_same_shape fn "table.var" "table.fano" table.var table.fano;
  let dims = Nx.shape table.fano in
  let n_conditions = dims.(0) in
  let n_windows = dims.(1) in
  let n_neurons = dims.(2) in
  if n_conditions < 1 then invalid fn "table.fano must have at least one condition";
  if n_windows < 1 then invalid fn "table.fano must have at least one window";
  if n_neurons < 1 then invalid fn "table.fano must have at least one neuron";
  if Array.length table.n_trials <> n_conditions
  then
    invalid
      fn
      (Printf.sprintf
         "table.n_trials must have %d entries, got %d"
         n_conditions
         (Array.length table.n_trials));
  if Array.length table.window_starts <> n_windows
  then
    invalid
      fn
      (Printf.sprintf
         "table.window_starts must have %d entries, got %d"
         n_windows
         (Array.length table.window_starts));
  if table.ddof < 0
  then invalid fn (Printf.sprintf "table.ddof must be nonnegative, got %d" table.ddof);
  Array.iteri
    (fun condition trials ->
       if trials < 2
       then
         invalid
           fn
           (Printf.sprintf
              "table.n_trials.%d must be at least 2, got %d"
              condition
              trials))
    table.n_trials;
  let min_trials = Array.fold_left Int.min Int.max_int table.n_trials in
  if table.ddof >= min_trials
  then
    invalid
      fn
      (Printf.sprintf
         "table.ddof (%d) must be smaller than the smallest condition trial count (%d)"
         table.ddof
         min_trials);
  Array.iteri
    (fun window start ->
       if start < 0
       then
         invalid
           fn
           (Printf.sprintf
              "table.window_starts.%d must be nonnegative, got %d"
              window
              start))
    table.window_starts

(* The sampling variance of the across-trial variance estimator, assuming
   Poisson counts.  For the unbiased estimator [s² = SS/(K-1)],
   [Var(s²) = m/K + 2m²/(K-1)].  A table computed with [ddof] instead scales
   that estimator by [(K-1)/(K-ddof)], so its variance scales by the square. *)
let sampling_variance ~mean ~trials ~ddof =
  let k = Float.of_int trials in
  let base = (mean /. k) +. (2. *. mean *. mean /. (k -. 1.)) in
  let scale = (k -. 1.) /. (k -. Float.of_int ddof) in
  scale *. scale *. base

let population_fano ?(through_origin = false) ?(min_mean = 0.) table =
  let fn = "Lvm_eval.Spike_stats.population_fano" in
  validate_table fn table;
  if (not (Float.is_finite min_mean)) || min_mean < 0.
  then
    invalid
      fn
      (Printf.sprintf "min_mean must be nonnegative and finite, got %.17g" min_mean);
  let dims = Nx.shape table.fano in
  let n_windows = dims.(1) in
  let n_neurons = dims.(2) in
  let raw_ff = Array.make n_windows Float.nan in
  let intercept = Array.make n_windows Float.nan in
  let mean_ff = Array.make n_windows Float.nan in
  let mean_count = Array.make n_windows Float.nan in
  let n_points = Array.make n_windows 0 in
  for window = 0 to n_windows - 1 do
    let means = Nx.slice [ Nx.A; Nx.I window; Nx.A ] table.mean |> Nx.to_array in
    let vars = Nx.slice [ Nx.A; Nx.I window; Nx.A ] table.var |> Nx.to_array in
    let fanos = Nx.slice [ Nx.A; Nx.I window; Nx.A ] table.fano |> Nx.to_array in
    let s0 = ref 0.
    and s1 = ref 0.
    and s2 = ref 0.
    and t0 = ref 0.
    and t1 = ref 0. in
    let active = ref 0 in
    let ff_sum = ref 0. in
    let ff_count = ref 0 in
    let mean_sum = ref 0. in
    let mean_count_finite = ref 0 in
    Array.iteri
      (fun index mean ->
         let var = vars.(index) in
         let fano = fanos.(index) in
         if Float.is_finite mean
         then (
           mean_sum := !mean_sum +. mean;
           incr mean_count_finite);
         if Float.is_finite mean && Float.is_finite var && mean > min_mean && var >= 0.
         then (
           let condition = index / n_neurons in
           let trials = table.n_trials.(condition) in
           let variance = sampling_variance ~mean ~trials ~ddof:table.ddof in
           if Float.is_finite variance && variance > 0.
           then (
             let weight = 1. /. variance in
             s0 := !s0 +. weight;
             s1 := !s1 +. (weight *. mean);
             s2 := !s2 +. (weight *. mean *. mean);
             t0 := !t0 +. (weight *. var);
             t1 := !t1 +. (weight *. mean *. var);
             incr active;
             if Float.is_finite fano
             then (
               ff_sum := !ff_sum +. fano;
               incr ff_count))))
      means;
    n_points.(window) <- !active;
    if !mean_count_finite > 0
    then mean_count.(window) <- !mean_sum /. Float.of_int !mean_count_finite;
    if !ff_count > 0 then mean_ff.(window) <- !ff_sum /. Float.of_int !ff_count;
    if !active >= 2
    then
      if through_origin
      then (
        intercept.(window) <- 0.;
        if !s2 > 0. && Float.is_finite !s2 then raw_ff.(window) <- !t1 /. !s2)
      else (
        let determinant = (!s0 *. !s2) -. (!s1 *. !s1) in
        if Float.is_finite determinant && determinant > 0.
        then (
          let slope = ((!s0 *. !t1) -. (!s1 *. !t0)) /. determinant in
          let offset = (!t0 -. (slope *. !s1)) /. !s0 in
          if Float.is_finite slope && Float.is_finite offset
          then (
            raw_ff.(window) <- slope;
            intercept.(window) <- offset)))
  done;
  { raw_ff; intercept; mean_ff; mean_count; n_points }

let quenching
      ~fano
      ~baseline:(baseline_start, baseline_stop)
      ~response:(response_start, response_stop)
      ?(eps = Numeric.zero_rate_floor)
      ()
  =
  let fn = "Lvm_eval.Spike_stats.quenching" in
  Check.require_host fn "fano" fano;
  Check.require_rank3 ~axes:"[condition;window;neuron]" fn "fano" fano;
  check_probability fn "eps" eps;
  let dims = Nx.shape fano in
  let n_conditions = dims.(0) in
  let n_windows = dims.(1) in
  let n_neurons = dims.(2) in
  if n_conditions < 1 then invalid fn "fano must have at least one condition";
  if n_windows < 1 then invalid fn "fano must have at least one window";
  if n_neurons < 1 then invalid fn "fano must have at least one neuron";
  let check_range name start stop =
    if start < 0 || stop > n_windows || start >= stop
    then
      invalid
        fn
        (Printf.sprintf
           "%s must be a non-empty half-open range within [0,%d), got [%d,%d)"
           name
           n_windows
           start
           stop)
  in
  check_range "baseline" baseline_start baseline_stop;
  check_range "response" response_start response_stop;
  let pre =
    Nx.slice [ Nx.A; Nx.R (baseline_start, baseline_stop); Nx.A ] fano
    |> Nx.mean ~axes:[ 1 ]
  in
  let post =
    Nx.slice [ Nx.A; Nx.R (response_start, response_stop); Nx.A ] fano
    |> Nx.mean ~axes:[ 1 ]
  in
  let delta = Nx.Infix.(pre - post) in
  let relative_drop = Nx.Infix.(delta / (pre +$ eps)) in
  { pre; post; delta; relative_drop }

let fano_distance ?(eps = Numeric.zero_rate_floor) ~model ~data () =
  let fn = "Lvm_eval.Spike_stats.fano_distance" in
  check_probability fn "eps" eps;
  let model_windows = Array.length model.raw_ff in
  let data_windows = Array.length data.raw_ff in
  if model_windows <> data_windows
  then
    invalid
      fn
      (Printf.sprintf
         "model.raw_ff has %d windows, data.raw_ff has %d"
         model_windows
         data_windows);
  if model_windows = 0 then invalid fn "both populations have no windows";
  let total = ref 0. in
  let count = ref 0 in
  Array.iteri
    (fun window model_ff ->
       let data_ff = data.raw_ff.(window) in
       if
         Float.is_finite model_ff
         && Float.is_finite data_ff
         && model_ff > 0.
         && data_ff > 0.
       then (
         total := !total +. Float.abs (Float.log ((model_ff +. eps) /. (data_ff +. eps)));
         incr count))
    model.raw_ff;
  if !count = 0
  then invalid fn "no window has a positive finite raw_ff in both populations";
  !total /. Float.of_int !count
