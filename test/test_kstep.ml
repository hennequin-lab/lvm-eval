open Nx
module K = Lvm_eval.Kstep

(* ------------------------------------------------------------------ *)
(* Helpers                                                             *)
(* ------------------------------------------------------------------ *)

let tensor dims values = Nx.create Nx.float64 dims values

let check_int name expected got =
  if not (Int.equal expected got)
  then failwith (Printf.sprintf "%s: expected %d, got %d" name expected got)

let check_close name expected got =
  let relative_error expected got =
    if Float.equal expected 0.
    then Float.abs got
    else Float.abs (got -. expected) /. Float.abs expected
  in
  if (not (Float.is_finite got)) || relative_error expected got > 1e-12
  then failwith (Printf.sprintf "%s: expected %.17g, got %.17g" name expected got)

let check_trial name (expected : K.trial) (got : K.trial) =
  check_close (name ^ ".mse") expected.K.mse got.K.mse;
  check_close (name ^ ".variance") expected.K.variance got.K.variance;
  check_close (name ^ ".r2") expected.K.r2 got.K.r2

let contains haystack needle =
  let length = String.length needle in
  let rec loop index =
    if index + length > String.length haystack
    then false
    else if String.equal (String.sub haystack index length) needle
    then true
    else loop (index + 1)
  in
  Int.equal length 0 || loop 0

let expect_invalid_contains name fragments f =
  match f () with
  | exception Invalid_argument message ->
    List.iter
      (fun fragment ->
         if not (contains message fragment)
         then
           failwith
             (Printf.sprintf
                "%s: error message %S does not name %S"
                name
                message
                fragment))
      fragments
  | _ -> failwith (name ^ ": expected Invalid_argument")

let copy x = Nx.of_bigarray (Nx.to_bigarray Bigarray.float64 x)

let check_unchanged name before after =
  if not (Array.equal Float.equal (Nx.to_array before) (Nx.to_array after))
  then failwith (name ^ " mutated an input")

(* ------------------------------------------------------------------ *)
(* Metric values                                                       *)
(* ------------------------------------------------------------------ *)

let test_k0_standard () =
  let target = tensor [| 1; 3; 1 |] [| 0.; 1.; 2. |] in
  let prediction = tensor [| 1; 3; 1 |] [| 0.; 2.; 2. |] in
  let scores = K.r2 ~prediction ~target ~k:0 () in
  check_int "k0 n_terms" 3 scores.K.n_terms;
  check_close "k0 r2" 0.5 scores.K.r2;
  check_close "k0 pooled_r2" 0.5 scores.K.pooled_r2;
  if not (Int.equal (Array.length scores.K.per_trial) 1)
  then failwith "k0: expected one per-trial score";
  let expected : K.trial = { mse = 1. /. 3.; variance = 2. /. 3.; r2 = 0.5 } in
  check_trial "k0 trial" expected scores.K.per_trial.(0)

let test_k1_exact () =
  let target = tensor [| 1; 3; 1 |] [| 0.; 1.; 2. |] in
  let prediction = tensor [| 1; 2; 1 |] [| 1.; 2. |] in
  let scores = K.r2 ~prediction ~target ~k:1 () in
  check_int "k1 n_terms" 2 scores.K.n_terms;
  check_close "k1 r2" 1. scores.K.r2;
  check_close "k1 pooled_r2" 1. scores.K.pooled_r2;
  let expected : K.trial = { mse = 0.; variance = 0.5; r2 = 1. } in
  check_trial "k1 trial" expected scores.K.per_trial.(0)

let test_mean_matches_reference_aggregation () =
  let target = tensor [| 2; 3; 1 |] [| 0.; 1.; 2.; 0.; 10.; 20. |] in
  let prediction = tensor [| 2; 3; 1 |] [| 0.; 2.; 2.; 0.; 10.; 20. |] in
  let scores = K.r2 ~prediction ~target ~k:0 () in
  check_int "mean n_terms" 6 scores.K.n_terms;
  check_close "mean r2" 0.75 scores.K.r2;
  check_close "mean pooled_r2" (1. -. (1. /. 202.)) scores.K.pooled_r2;
  let first : K.trial = { mse = 1. /. 3.; variance = 2. /. 3.; r2 = 0.5 } in
  let second : K.trial = { mse = 0.; variance = 200. /. 3.; r2 = 1. } in
  check_trial "mean trial 0" first scores.K.per_trial.(0);
  check_trial "mean trial 1" second scores.K.per_trial.(1)

let test_constant_target () =
  let target = tensor [| 1; 3; 1 |] [| 5.; 5.; 5. |] in
  let exact = tensor [| 1; 3; 1 |] [| 5.; 5.; 5. |] in
  let scores = K.r2 ~prediction:exact ~target ~k:0 () in
  let expected : K.trial = { mse = 0.; variance = 0.; r2 = 1. } in
  check_trial "constant exact" expected scores.K.per_trial.(0);
  check_close "constant exact r2" 1. scores.K.r2;
  check_close "constant exact pooled_r2" 1. scores.K.pooled_r2;
  let wrong = tensor [| 1; 3; 1 |] [| 4.; 4.; 4. |] in
  let scores = K.r2 ~prediction:wrong ~target ~k:0 () in
  let expected : K.trial = { mse = 1.; variance = 0.; r2 = 0. } in
  check_trial "constant wrong" expected scores.K.per_trial.(0);
  check_close "constant wrong r2" 0. scores.K.r2;
  check_close "constant wrong pooled_r2" 0. scores.K.pooled_r2

let test_multi_dim_k2 () =
  let target = tensor [| 1; 4; 2 |] [| 0.; 10.; 1.; 11.; 2.; 12.; 3.; 13. |] in
  let prediction = tensor [| 1; 2; 2 |] [| 2.; 12.; 3.; 13. |] in
  let scores = K.r2 ~prediction ~target ~k:2 () in
  check_int "k2 n_terms" 4 scores.K.n_terms;
  check_close "k2 r2" 1. scores.K.r2;
  check_close "k2 pooled_r2" 1. scores.K.pooled_r2;
  let expected : K.trial = { mse = 0.; variance = 1.25; r2 = 1. } in
  check_trial "k2 trial" expected scores.K.per_trial.(0)

(* ------------------------------------------------------------------ *)
(* Validation                                                          *)
(* ------------------------------------------------------------------ *)

let test_validation () =
  let target = tensor [| 1; 3; 1 |] [| 0.; 1.; 2. |] in
  let prediction = tensor [| 1; 3; 1 |] [| 0.; 2.; 2. |] in
  expect_invalid_contains "negative k" [ "k"; "nonnegative" ] (fun () ->
    K.r2 ~prediction ~target ~k:(-1) ());
  expect_invalid_contains "k at time" [ "k"; "smaller" ] (fun () ->
    K.r2 ~prediction ~target ~k:3 ());
  expect_invalid_contains "prediction time" [ "prediction"; "time" ] (fun () ->
    K.r2 ~prediction:(tensor [| 1; 2; 1 |] [| 0.; 2. |]) ~target ~k:0 ());
  expect_invalid_contains "trial mismatch" [ "trial" ] (fun () ->
    K.r2 ~prediction:(tensor [| 2; 3; 1 |] [| 0.; 2.; 2.; 0.; 2.; 2. |]) ~target ~k:0 ());
  expect_invalid_contains "dim mismatch" [ "dim" ] (fun () ->
    K.r2 ~prediction:(tensor [| 1; 3; 2 |] [| 0.; 0.; 2.; 2.; 2.; 2. |]) ~target ~k:0 ());
  expect_invalid_contains "prediction rank" [ "prediction"; "shape" ] (fun () ->
    K.r2 ~prediction:(tensor [| 3; 1 |] [| 0.; 2.; 2. |]) ~target ~k:0 ());
  expect_invalid_contains "target rank" [ "target"; "shape" ] (fun () ->
    K.r2 ~prediction ~target:(tensor [| 3; 1 |] [| 0.; 1.; 2. |]) ~k:0 ());
  expect_invalid_contains "prediction nan" [ "prediction"; "NaN" ] (fun () ->
    K.r2 ~prediction:(tensor [| 1; 3; 1 |] [| 0.; Float.nan; 2. |]) ~target ~k:0 ());
  expect_invalid_contains "target infinity" [ "target"; "infinity" ] (fun () ->
    K.r2 ~prediction ~target:(tensor [| 1; 3; 1 |] [| 0.; Float.infinity; 2. |]) ~k:0 ())

let test_no_mutation () =
  let target = tensor [| 2; 4; 1 |] [| 0.; 1.; 2.; 3.; 10.; 11.; 12.; 13. |] in
  let prediction = tensor [| 2; 3; 1 |] [| 1.; 2.; 3.; 11.; 12.; 13. |] in
  let target_before = copy target
  and prediction_before = copy prediction in
  ignore (K.r2 ~prediction ~target ~k:1 () : K.t);
  check_unchanged "target" target_before target;
  check_unchanged "prediction" prediction_before prediction

(* ------------------------------------------------------------------ *)
(* Entry point                                                         *)
(* ------------------------------------------------------------------ *)

let () =
  test_k0_standard ();
  test_k1_exact ();
  test_mean_matches_reference_aggregation ();
  test_constant_target ();
  test_multi_dim_k2 ();
  test_validation ();
  test_no_mutation ()
