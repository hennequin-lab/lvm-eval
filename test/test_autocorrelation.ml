open Nx
module A = Lvm_eval.Autocorrelation

let tensor dims values = Nx.create Nx.float64 dims values

let relative_error expected got =
  if Float.equal expected 0.
  then Float.abs got
  else Float.abs (got -. expected) /. Float.abs expected

let check_close name expected got =
  if (not (Float.is_finite got)) || relative_error expected got > 1e-6
  then failwith (Printf.sprintf "%s: expected %.17g, got %.17g" name expected got)

let check_array_close name expected got =
  if Array.length expected <> Array.length got
  then
    failwith
      (Printf.sprintf
         "%s: expected %d values, got %d"
         name
         (Array.length expected)
         (Array.length got));
  Array.iteri
    (fun index expected ->
       check_close (Printf.sprintf "%s[%d]" name index) expected got.(index))
    expected

let check_shape name expected got =
  if not (Array.equal Int.equal expected (Nx.shape got))
  then
    failwith
      (Printf.sprintf
         "%s: expected shape [%s], got [%s]"
         name
         (Array.to_list expected |> List.map Int.to_string |> String.concat "; ")
         (Array.to_list (Nx.shape got) |> List.map Int.to_string |> String.concat "; "))

let check_int name expected got =
  if not (Int.equal expected got)
  then failwith (Printf.sprintf "%s: expected %d, got %d" name expected got)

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
  if Nx.item [] (Nx.any (Nx.not_equal_s Nx.Infix.(before - after) 0.))
  then failwith (name ^ " mutated an input")

let make_curve lags values =
  let open A in
  { lags; acf = tensor [| Array.length lags; 1 |] values; n_trials = 1; n_time = 4 }

(* ------------------------------------------------------------------ *)
(* Estimator                                                           *)
(* ------------------------------------------------------------------ *)

let test_hand_calculation () =
  let x = tensor [| 1; 4; 1 |] [| 1.; 2.; 3.; 4. |] in
  let curve = A.lagged ~lags:[| 0; 1; 2; 3 |] x in
  check_shape "hand acf shape" [| 4; 1 |] curve.acf;
  check_array_close "hand acf" [| 1.; 1. /. 3.; -0.6; -1.8 |] (Nx.to_array curve.acf);
  check_int "hand n_trials" 1 curve.n_trials;
  check_int "hand n_time" 4 curve.n_time

let test_lag_subset () =
  (* The normalizer is lag 0 even when the caller does not ask for it. *)
  let x = tensor [| 1; 4; 1 |] [| 1.; 2.; 3.; 4. |] in
  let curve = A.lagged ~lags:[| 1; 2 |] x in
  check_shape "subset shape" [| 2; 1 |] curve.acf;
  check_array_close "subset acf" [| 1. /. 3.; -0.6 |] (Nx.to_array curve.acf)

let test_average_over_trials () =
  let x = tensor [| 2; 4; 1 |] [| 1.; 2.; 3.; 4.; 1.; -1.; 1.; -1. |] in
  let curve = A.lagged ~lags:[| 0; 1; 2; 3 |] x in
  check_shape "average shape" [| 4; 1 |] curve.acf;
  check_array_close "average acf" [| 1.; -1. /. 3.; 0.2; -1.4 |] (Nx.to_array curve.acf);
  check_int "average n_trials" 2 curve.n_trials

let test_sine_period () =
  let n = 64
  and period = 16 in
  let values =
    Array.init n (fun t ->
      Float.cos (2. *. Float.pi *. Float.of_int t /. Float.of_int period))
  in
  let x = tensor [| 1; n; 1 |] values in
  let curve = A.lagged ~lags:[| 0; period / 2; period |] x in
  let acf = Nx.to_array curve.acf in
  check_close "sine lag 0" 1. acf.(0);
  check_close "sine half period" (-1.) acf.(1);
  check_close "sine period" 1. acf.(2)

let test_two_dimensions () =
  let x = tensor [| 1; 4; 2 |] [| 1.; 10.; 2.; 20.; 3.; 30.; 4.; 40. |] in
  let curve = A.lagged ~lags:[| 0; 1; 2 |] x in
  check_shape "two dimensions shape" [| 3; 2 |] curve.acf;
  check_close
    "dimension 0 lag 1"
    (1. /. 3.)
    (Nx.item [] (Nx.slice [ I 1; I 0 ] curve.acf));
  check_close
    "dimension 1 lag 1"
    (1. /. 3.)
    (Nx.item [] (Nx.slice [ I 1; I 1 ] curve.acf))

(* ------------------------------------------------------------------ *)
(* Comparison                                                          *)
(* ------------------------------------------------------------------ *)

let test_distance_hand () =
  let model = make_curve [| 0; 1; 2 |] [| 1.; 0.5; 0.25 |]
  and data = make_curve [| 0; 1; 2 |] [| 1.; 0.4; 0.1 |] in
  check_close "distance hand" 0.125 (A.distance ~model ~data ());
  check_close "distance identical" 0. (A.distance ~model ~data:model ())

let test_distance_ignores_lag_zero () =
  let model = make_curve [| 0; 1 |] [| 4.; 0.5 |]
  and data = make_curve [| 0; 1 |] [| 9.; 0.5 |] in
  check_close "distance ignores lag zero" 0. (A.distance ~model ~data ())

let test_distance_multiple_dimensions () =
  let open A in
  let model =
    { lags = [| 0; 1 |]
    ; acf = tensor [| 2; 2 |] [| 1.; 1.; 0.; 0. |]
    ; n_trials = 1
    ; n_time = 4
    }
  and data =
    { lags = [| 0; 1 |]
    ; acf = tensor [| 2; 2 |] [| 1.; 1.; 1.; 1. |]
    ; n_trials = 1
    ; n_time = 4
    }
  in
  check_close "distance multiple dimensions" 1. (A.distance ~model ~data ())

let test_distance_validation () =
  let model = make_curve [| 0; 1 |] [| 1.; 0.5 |] in
  let only_zero = make_curve [| 0 |] [| 1. |] in
  let different_lags = make_curve [| 0; 2 |] [| 1.; 0.5 |] in
  let different_dimensions = tensor [| 2; 2 |] [| 1.; 1.; 0.5; 0.5 |] in
  expect_invalid_contains "distance only zero" [ "distance"; "positive lag" ] (fun () ->
    A.distance ~model:only_zero ~data:only_zero ());
  expect_invalid_contains "distance lags" [ "distance"; "same lags" ] (fun () ->
    A.distance ~model ~data:different_lags ());
  expect_invalid_contains "distance shape" [ "distance"; "same shape" ] (fun () ->
    A.distance ~model ~data:{ model with A.acf = different_dimensions } ());
  expect_invalid_contains "distance lag length" [ "data.lags"; "entries" ] (fun () ->
    A.distance ~model ~data:{ model with A.lags = [| 0 |] } ());
  expect_invalid_contains "distance rank" [ "data.acf"; "shape" ] (fun () ->
    A.distance ~model ~data:{ model with A.acf = tensor [| 2 |] [| 1.; 0.5 |] } ());
  expect_invalid_contains "distance n_trials" [ "data.n_trials"; "positive" ] (fun () ->
    A.distance ~model ~data:{ model with A.n_trials = 0 } ());
  expect_invalid_contains "distance n_time" [ "data.n_time"; "two" ] (fun () ->
    A.distance ~model ~data:{ model with A.n_time = 1 } ());
  expect_invalid_contains
    "distance lag beyond time"
    [ "data.lags"; "at or beyond" ]
    (fun () -> A.distance ~model ~data:{ model with A.lags = [| 0; 4 |] } ())

(* ------------------------------------------------------------------ *)
(* Validation and mutation                                             *)
(* ------------------------------------------------------------------ *)

let test_lagged_validation () =
  let x = tensor [| 2; 4; 1 |] [| 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. |] in
  let constant = tensor [| 1; 4; 1 |] [| 2.; 2.; 2.; 2. |] in
  let nan = tensor [| 1; 4; 1 |] [| 1.; 2.; Float.nan; 4. |] in
  let infinite = tensor [| 1; 4; 1 |] [| 1.; 2.; Float.infinity; 4. |] in
  expect_invalid_contains "lagged rank" [ "lagged"; "trajectories" ] (fun () ->
    A.lagged ~lags:[| 0 |] (tensor [| 4; 1 |] [| 1.; 2.; 3.; 4. |]));
  expect_invalid_contains "lagged trials" [ "lagged"; "one trial" ] (fun () ->
    A.lagged ~lags:[| 0 |] (tensor [| 0; 4; 1 |] [||]));
  expect_invalid_contains "lagged time" [ "lagged"; "two time" ] (fun () ->
    A.lagged ~lags:[| 0 |] (tensor [| 1; 1; 1 |] [| 1. |]));
  expect_invalid_contains "lagged dimensions" [ "lagged"; "one dimension" ] (fun () ->
    A.lagged ~lags:[| 0 |] (tensor [| 1; 4; 0 |] [||]));
  expect_invalid_contains "lagged empty lags" [ "lagged"; "lags" ] (fun () ->
    A.lagged ~lags:[||] x);
  expect_invalid_contains "lagged negative lag" [ "lagged"; "nonnegative" ] (fun () ->
    A.lagged ~lags:[| -1 |] x);
  expect_invalid_contains "lagged large lag" [ "lagged"; "time axis" ] (fun () ->
    A.lagged ~lags:[| 4 |] x);
  expect_invalid_contains
    "lagged duplicate lag"
    [ "lagged"; "strictly increasing" ]
    (fun () -> A.lagged ~lags:[| 0; 0 |] x);
  expect_invalid_contains
    "lagged decreasing lag"
    [ "lagged"; "strictly increasing" ]
    (fun () -> A.lagged ~lags:[| 1; 0 |] x);
  expect_invalid_contains "lagged constant" [ "lagged"; "positive variance" ] (fun () ->
    A.lagged ~lags:[| 0 |] constant);
  expect_invalid_contains "lagged nan" [ "lagged"; "NaN" ] (fun () ->
    A.lagged ~lags:[| 0 |] nan);
  expect_invalid_contains "lagged infinity" [ "lagged"; "infinity" ] (fun () ->
    A.lagged ~lags:[| 0 |] infinite)

let test_no_mutation () =
  let x = tensor [| 2; 5; 2 |] (Array.init 20 float_of_int) in
  let before = copy x in
  let curve = A.lagged ~lags:[| 0; 1; 2 |] x in
  check_unchanged "lagged trajectories" before x;
  let model = curve
  and data = curve in
  let model_before = copy model.acf
  and data_before = copy data.acf in
  ignore (A.distance ~model ~data () : float);
  check_unchanged "distance model.acf" model_before model.acf;
  check_unchanged "distance data.acf" data_before data.acf

(* ------------------------------------------------------------------ *)
(* Entry point                                                         *)
(* ------------------------------------------------------------------ *)

let () =
  test_hand_calculation ();
  test_lag_subset ();
  test_average_over_trials ();
  test_sine_period ();
  test_two_dimensions ();
  test_distance_hand ();
  test_distance_ignores_lag_zero ();
  test_distance_multiple_dimensions ();
  test_distance_validation ();
  test_lagged_validation ();
  test_no_mutation ()
