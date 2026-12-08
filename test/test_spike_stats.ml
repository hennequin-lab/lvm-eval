open Nx
module S = Lvm_eval.Spike_stats

let tensor dims values = Nx.create Nx.float64 dims values

let relative_error expected got =
  if Float.equal expected 0.
  then Float.abs got
  else Float.abs (got -. expected) /. Float.abs expected

let check_close name expected got =
  if (not (Float.is_finite got)) || relative_error expected got > 1e-6
  then failwith (Printf.sprintf "%s: expected %.17g, got %.17g" name expected got)

let check_nan name got =
  if not (Float.is_nan got)
  then failwith (Printf.sprintf "%s: expected nan, got %.17g" name got)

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

let check_int_array name expected got =
  if not (Array.equal Int.equal expected got)
  then
    failwith
      (Printf.sprintf
         "%s: expected [%s], got [%s]"
         name
         (Array.to_list expected |> List.map Int.to_string |> String.concat "; ")
         (Array.to_list got |> List.map Int.to_string |> String.concat "; "))

let check_int name expected got =
  if not (Int.equal expected got)
  then failwith (Printf.sprintf "%s: expected %d, got %d" name expected got)

let check_shape name expected got =
  if not (Array.equal Int.equal expected (Nx.shape got))
  then
    failwith
      (Printf.sprintf
         "%s: expected shape [%s], got [%s]"
         name
         (Array.to_list expected |> List.map Int.to_string |> String.concat "; ")
         (Array.to_list (Nx.shape got) |> List.map Int.to_string |> String.concat "; "))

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

let expect_invalid name f =
  match f () with
  | exception Invalid_argument _ -> ()
  | _ -> failwith (name ^ ": expected Invalid_argument")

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

let check_unchanged_floats name before after =
  if not (Array.equal Float.equal before after)
  then failwith (name ^ " mutated a float array")

let check_unchanged_ints name before after =
  if not (Array.equal Int.equal before after)
  then failwith (name ^ " mutated an integer array")

let check_unchanged_conditions name before after =
  if not (Array.equal (Array.equal Int.equal) before after)
  then failwith (name ^ " mutated condition_idx")

let make_population raw_ff =
  let open S in
  { raw_ff
  ; intercept = Array.map (fun _ -> 0.) raw_ff
  ; mean_ff = Array.map (fun _ -> 0.) raw_ff
  ; mean_count = Array.map (fun _ -> 0.) raw_ff
  ; n_points = Array.map (fun _ -> 0) raw_ff
  }

let test_hand_calculation () =
  let spikes = tensor [| 4; 2; 1 |] [| 0.; 1.; 1.; 2.; 2.; 3.; 3.; 4. |] in
  let table =
    S.fano_timecourse
      ~spikes
      ~condition_idx:[| [| 0; 1; 2; 3 |] |]
      ~window_bins:1
      ~stride_bins:1
      ()
  in
  check_shape "hand fano shape" [| 1; 2; 1 |] table.fano;
  check_shape "hand mean shape" [| 1; 2; 1 |] table.mean;
  check_shape "hand var shape" [| 1; 2; 1 |] table.var;
  check_array_close
    "hand fano"
    [| 1.1111111111111112; 0.6666666666666666 |]
    (Nx.to_array table.fano);
  check_array_close "hand mean" [| 1.5; 2.5 |] (Nx.to_array table.mean);
  check_array_close
    "hand var"
    [| 1.6666666666666667; 1.6666666666666667 |]
    (Nx.to_array table.var);
  check_int_array "hand n_trials" [| 4 |] table.n_trials;
  check_int_array "hand window_starts" [| 0; 1 |] table.window_starts;
  check_int "hand ddof" 1 table.ddof;
  let table_wide =
    S.fano_timecourse
      ~spikes
      ~condition_idx:[| [| 0; 1; 2; 3 |] |]
      ~window_bins:2
      ~stride_bins:1
      ()
  in
  check_array_close "wide fano" [| 1.6666666666666667 |] (Nx.to_array table_wide.fano);
  check_array_close "wide mean" [| 4. |] (Nx.to_array table_wide.mean);
  check_array_close "wide var" [| 6.666666666666667 |] (Nx.to_array table_wide.var);
  check_int_array "wide window_starts" [| 0 |] table_wide.window_starts;
  let table_stride =
    S.fano_timecourse
      ~spikes
      ~condition_idx:[| [| 0; 1; 2; 3 |] |]
      ~window_bins:1
      ~stride_bins:2
      ()
  in
  check_int_array "stride window_starts" [| 0 |] table_stride.window_starts;
  check_array_close "stride fano" [| 1.1111111111111112 |] (Nx.to_array table_stride.fano)

let test_window_stride_and_starts () =
  let values = Array.init 20 float_of_int in
  let spikes = tensor [| 4; 5; 1 |] values in
  let table =
    S.fano_timecourse
      ~spikes
      ~condition_idx:[| [| 0; 1; 2; 3 |] |]
      ~window_bins:2
      ~stride_bins:2
      ()
  in
  check_int_array "starts" [| 0; 2 |] table.window_starts;
  check_array_close
    "starts fano"
    [| 10.416666666666666; 8.333333333333333 |]
    (Nx.to_array table.fano);
  check_array_close "starts mean" [| 16.; 20. |] (Nx.to_array table.mean);
  let table_three =
    S.fano_timecourse
      ~spikes
      ~condition_idx:[| [| 0; 1; 2; 3 |] |]
      ~window_bins:2
      ~stride_bins:3
      ()
  in
  check_int_array "starts three" [| 0; 3 |] table_three.window_starts;
  check_array_close
    "starts three fano"
    [| 10.416666666666666; 7.575757575757575 |]
    (Nx.to_array table_three.fano);
  check_array_close "starts three mean" [| 16.; 22. |] (Nx.to_array table_three.mean)

let test_conditions_with_different_trial_counts () =
  let spikes = tensor [| 5; 1; 1 |] [| 0.; 2.; 0.; 1.; 2. |] in
  let table =
    S.fano_timecourse
      ~spikes
      ~condition_idx:[| [| 0; 1 |]; [| 2; 3; 4 |] |]
      ~window_bins:1
      ~stride_bins:1
      ()
  in
  check_shape "conditions fano shape" [| 2; 1; 1 |] table.fano;
  check_int_array "conditions n_trials" [| 2; 3 |] table.n_trials;
  check_array_close "conditions fano" [| 2.; 1. |] (Nx.to_array table.fano);
  check_array_close "conditions mean" [| 1.; 1. |] (Nx.to_array table.mean);
  check_array_close "conditions var" [| 2.; 1. |] (Nx.to_array table.var)

let test_bernoulli_fano () =
  let spikes = tensor [| 8; 1; 1 |] [| 0.; 1.; 0.; 0.; 0.; 1.; 0.; 1. |] in
  let table =
    S.fano_timecourse
      ~spikes
      ~condition_idx:[| [| 0; 1; 2; 3 |]; [| 4; 5; 6; 7 |] |]
      ~window_bins:1
      ~stride_bins:1
      ()
  in
  check_array_close "bernoulli fano" [| 1.; 0.6666666666666666 |] (Nx.to_array table.fano);
  check_array_close "bernoulli mean" [| 0.25; 0.5 |] (Nx.to_array table.mean);
  let table_population =
    S.fano_timecourse
      ~spikes
      ~condition_idx:[| [| 0; 1; 2; 3 |]; [| 4; 5; 6; 7 |] |]
      ~window_bins:1
      ~stride_bins:1
      ~ddof:0
      ()
  in
  check_array_close
    "bernoulli population fano"
    [| 0.75; 0.5 |]
    (Nx.to_array table_population.fano);
  check_array_close
    "bernoulli population var"
    [| 0.1875; 0.25 |]
    (Nx.to_array table_population.var)

let test_population_exact_line () =
  let table =
    let open S in
    { fano = tensor [| 4; 1; 1 |] [| 2.; 2.; 2.; 2. |]
    ; mean = tensor [| 4; 1; 1 |] [| 1.; 2.; 3.; 4. |]
    ; var = tensor [| 4; 1; 1 |] [| 2.; 4.; 6.; 8. |]
    ; n_trials = [| 4; 4; 5; 5 |]
    ; window_starts = [| 0 |]
    ; ddof = 1
    }
  in
  let population = S.population_fano table in
  check_array_close "population raw_ff" [| 2. |] population.raw_ff;
  check_array_close "population intercept" [| 0. |] population.intercept;
  check_array_close "population mean_ff" [| 2. |] population.mean_ff;
  check_array_close "population mean_count" [| 2.5 |] population.mean_count;
  check_int_array "population n_points" [| 4 |] population.n_points;
  let origin = S.population_fano ~through_origin:true table in
  check_array_close "origin raw_ff" [| 2. |] origin.raw_ff;
  check_array_close "origin intercept" [| 0. |] origin.intercept;
  let population_ddof0 = S.population_fano { table with ddof = 0 } in
  check_array_close "ddof0 raw_ff" [| 2. |] population_ddof0.raw_ff;
  check_array_close "ddof0 intercept" [| 0. |] population_ddof0.intercept

let test_population_singular_and_degenerate () =
  let singular =
    let open S in
    { fano = tensor [| 2; 1; 1 |] [| 0.5; 1.5 |]
    ; mean = tensor [| 2; 1; 1 |] [| 2.; 2. |]
    ; var = tensor [| 2; 1; 1 |] [| 1.; 3. |]
    ; n_trials = [| 4; 4 |]
    ; window_starts = [| 0 |]
    ; ddof = 1
    }
  in
  let population = S.population_fano singular in
  check_nan "singular raw_ff" population.raw_ff.(0);
  check_nan "singular intercept" population.intercept.(0);
  check_int_array "singular n_points" [| 2 |] population.n_points;
  check_array_close "singular mean_ff" [| 1. |] population.mean_ff;
  check_array_close "singular mean_count" [| 2. |] population.mean_count;
  let origin = S.population_fano ~through_origin:true singular in
  check_array_close "singular origin raw_ff" [| 1. |] origin.raw_ff;
  check_array_close "singular origin intercept" [| 0. |] origin.intercept;
  let one_point =
    let open S in
    { fano = tensor [| 2; 1; 1 |] [| 2.; 0. |]
    ; mean = tensor [| 2; 1; 1 |] [| 1.; 0. |]
    ; var = tensor [| 2; 1; 1 |] [| 2.; 0. |]
    ; n_trials = [| 4; 4 |]
    ; window_starts = [| 0 |]
    ; ddof = 1
    }
  in
  let one_population = S.population_fano one_point in
  check_nan "one point raw_ff" one_population.raw_ff.(0);
  check_nan "one point intercept" one_population.intercept.(0);
  check_int_array "one point n_points" [| 1 |] one_population.n_points;
  check_array_close "one point mean_ff" [| 2. |] one_population.mean_ff;
  check_array_close "one point mean_count" [| 0.5 |] one_population.mean_count;
  let silent =
    let open S in
    { fano = tensor [| 2; 1; 1 |] [| 0.; 0. |]
    ; mean = tensor [| 2; 1; 1 |] [| 0.; 0. |]
    ; var = tensor [| 2; 1; 1 |] [| 0.; 0. |]
    ; n_trials = [| 4; 4 |]
    ; window_starts = [| 0 |]
    ; ddof = 1
    }
  in
  let silent_population = S.population_fano silent in
  check_nan "silent raw_ff" silent_population.raw_ff.(0);
  check_nan "silent mean_ff" silent_population.mean_ff.(0);
  check_array_close "silent mean_count" [| 0. |] silent_population.mean_count;
  check_int_array "silent n_points" [| 0 |] silent_population.n_points

let test_population_weights () =
  let table =
    let open S in
    { fano = tensor [| 2; 1; 1 |] [| 2.; 1. |]
    ; mean = tensor [| 2; 1; 1 |] [| 1.; 2. |]
    ; var = tensor [| 2; 1; 1 |] [| 2.; 2. |]
    ; n_trials = [| 100; 2 |]
    ; window_starts = [| 0 |]
    ; ddof = 1
    }
  in
  let population = S.population_fano ~through_origin:true table in
  check_close "weighted origin" 1.986754673518207 population.raw_ff.(0);
  let population_ddof0 = S.population_fano ~through_origin:true { table with ddof = 0 } in
  check_close "weighted origin ddof0" 1.9500068400492483 population_ddof0.raw_ff.(0)

let test_noncontiguous_conditions () =
  let spikes = tensor [| 5; 1; 1 |] [| 0.; 2.; 4.; 6.; 8. |] in
  let table =
    S.fano_timecourse
      ~spikes
      ~condition_idx:[| [| 3; 0 |]; [| 4; 2; 1 |] |]
      ~window_bins:1
      ~stride_bins:1
      ()
  in
  check_int_array "noncontiguous n_trials" [| 2; 3 |] table.n_trials;
  check_array_close "noncontiguous fano" [| 6.; 2. |] (Nx.to_array table.fano);
  check_array_close "noncontiguous mean" [| 3.; 14. /. 3. |] (Nx.to_array table.mean);
  check_array_close "noncontiguous var" [| 18.; 28. /. 3. |] (Nx.to_array table.var)

let test_mean_matched () =
  let model =
    let open S in
    { fano = tensor [| 2; 1; 1 |] [| 2.; 2. |]
    ; mean = tensor [| 2; 1; 1 |] [| 1.; 2. |]
    ; var = tensor [| 2; 1; 1 |] [| 2.; 4. |]
    ; n_trials = [| 4; 4 |]
    ; window_starts = [| 0 |]
    ; ddof = 1
    }
  in
  let data =
    let open S in
    { fano = tensor [| 4; 1; 1 |] [| 2.; 2.; 2.; 2. |]
    ; mean = tensor [| 4; 1; 1 |] [| 1.; 2.; 3.; 4. |]
    ; var = tensor [| 4; 1; 1 |] [| 2.; 4.; 6.; 8. |]
    ; n_trials = [| 4; 4; 4; 4 |]
    ; window_starts = [| 0 |]
    ; ddof = 1
    }
  in
  let model_matched = S.mean_matched_fano ~repeats:5 ~seed:7 ~bins:4 model in
  check_array_close "mean matched single ff" [| 2. |] model_matched.ff;
  check_array_close "mean matched single retained" [| 1. |] model_matched.retained;
  check_int_array "mean matched single matched" [| 2 |] model_matched.matched;
  check_int_array "mean matched single active" [| 2 |] model_matched.active;
  let model_matched, data_matched =
    S.mean_matched_fano_pair ~repeats:5 ~seed:7 ~bins:4 ~model ~data ()
  in
  check_array_close "matched pair model ff" [| 2. |] model_matched.ff;
  check_array_close "matched pair data ff" [| 2. |] data_matched.ff;
  check_array_close "matched pair model retained" [| 1. |] model_matched.retained;
  check_array_close "matched pair data retained" [| 0.5 |] data_matched.retained;
  check_int_array "matched pair model matched" [| 2 |] model_matched.matched;
  check_int_array "matched pair data matched" [| 2 |] data_matched.matched;
  check_int_array "matched pair model active" [| 2 |] model_matched.active;
  check_int_array "matched pair data active" [| 4 |] data_matched.active;
  let again = S.mean_matched_fano_pair ~repeats:5 ~seed:7 ~bins:4 ~model ~data () in
  check_array_close "matched seed model" model_matched.ff (fst again).ff;
  check_array_close "matched seed data" data_matched.ff (snd again).ff;
  let silent =
    let open S in
    { fano = tensor [| 2; 1; 1 |] [| 0.; 0. |]
    ; mean = tensor [| 2; 1; 1 |] [| 0.; 0. |]
    ; var = tensor [| 2; 1; 1 |] [| 0.; 0. |]
    ; n_trials = [| 4; 4 |]
    ; window_starts = [| 0 |]
    ; ddof = 1
    }
  in
  let silent_matched = S.mean_matched_fano ~repeats:2 silent in
  check_nan "mean matched silent ff" silent_matched.ff.(0);
  check_array_close "mean matched silent retained" [| 0. |] silent_matched.retained;
  check_int_array "mean matched silent matched" [| 0 |] silent_matched.matched;
  check_int_array "mean matched silent active" [| 0 |] silent_matched.active;
  expect_invalid_contains "mean matched repeats" [ "repeats" ] (fun () ->
    S.mean_matched_fano ~repeats:0 model);
  expect_invalid_contains "mean matched bins" [ "bins" ] (fun () ->
    S.mean_matched_fano ~bins:0 model);
  expect_invalid_contains "mean matched min_mean" [ "min_mean" ] (fun () ->
    S.mean_matched_fano ~min_mean:(-1.) model);
  let two_windows =
    let open S in
    { model with
      fano = tensor [| 2; 2; 1 |] [| 2.; 2.; 2.; 2. |]
    ; mean = tensor [| 2; 2; 1 |] [| 1.; 2.; 1.; 2. |]
    ; var = tensor [| 2; 2; 1 |] [| 2.; 4.; 2.; 4. |]
    ; window_starts = [| 0; 2 |]
    }
  in
  expect_invalid_contains
    "mean matched pair windows"
    [ "same number of windows" ]
    (fun () -> S.mean_matched_fano_pair ~model ~data:two_windows ());
  let shifted =
    let open S in
    { data with window_starts = [| 1 |] }
  in
  expect_invalid_contains "mean matched pair starts" [ "same window starts" ] (fun () ->
    S.mean_matched_fano_pair ~model ~data:shifted ())

let test_quenching () =
  let fano = tensor [| 1; 4; 1 |] [| 2.; 1.5; 1.; 0.5 |] in
  let q = S.quenching ~fano ~baseline:(0, 2) ~response:(2, 4) ~eps:1e-12 () in
  check_shape "quenching pre shape" [| 1; 1 |] q.pre;
  check_shape "quenching post shape" [| 1; 1 |] q.post;
  check_array_close "quenching pre" [| 1.75 |] (Nx.to_array q.pre);
  check_array_close "quenching post" [| 0.75 |] (Nx.to_array q.post);
  check_array_close "quenching delta" [| 1. |] (Nx.to_array q.delta);
  check_array_close
    "quenching relative"
    [| 1. /. (1.75 +. 1e-12) |]
    (Nx.to_array q.relative_drop);
  let zero = tensor [| 1; 2; 1 |] [| 0.; 0. |] in
  let zero_q = S.quenching ~fano:zero ~baseline:(0, 1) ~response:(1, 2) () in
  check_array_close "zero pre" [| 0. |] (Nx.to_array zero_q.pre);
  check_array_close "zero post" [| 0. |] (Nx.to_array zero_q.post);
  check_array_close "zero delta" [| 0. |] (Nx.to_array zero_q.delta);
  check_array_close "zero relative" [| 0. |] (Nx.to_array zero_q.relative_drop)

let test_fano_distance () =
  let model = make_population [| 2.; 4.; 1. |] in
  let data = make_population [| 1.; 2.; 1. |] in
  let expected = 2. *. Float.log 2. /. 3. in
  check_close "fano_distance" expected (S.fano_distance ~model ~data ());
  let sparse_model = make_population [| 2.; 0.; -1. |] in
  let sparse_data = make_population [| 1.; 1.; 1. |] in
  check_close
    "fano_distance sparse"
    (Float.log 2.)
    (S.fano_distance ~model:sparse_model ~data:sparse_data ());
  expect_invalid_contains "fano_distance all invalid" [ "no window" ] (fun () ->
    S.fano_distance
      ~model:(make_population [| 0.; -1. |])
      ~data:(make_population [| 1.; 1. |])
      ());
  expect_invalid_contains "fano_distance length" [ "windows" ] (fun () ->
    S.fano_distance
      ~model:(make_population [| 1.; 2. |])
      ~data:(make_population [| 1. |])
      ());
  expect_invalid_contains "fano_distance empty" [ "no windows" ] (fun () ->
    S.fano_distance ~model:(make_population [||]) ~data:(make_population [||]) ());
  expect_invalid_contains "fano_distance eps" [ "eps" ] (fun () ->
    S.fano_distance ~eps:0. ~model ~data ())

let test_validation () =
  let spikes = tensor [| 4; 2; 1 |] [| 0.; 1.; 1.; 2.; 2.; 3.; 3.; 4. |] in
  let call
        ?(spikes = spikes)
        ?(condition_idx = [| [| 0; 1; 2; 3 |] |])
        ?(window_bins = 1)
        ?(stride_bins = 1)
        ?ddof
        ?eps
        ()
    =
    S.fano_timecourse ~spikes ~condition_idx ~window_bins ~stride_bins ?ddof ?eps ()
  in
  expect_invalid_contains "rank" [ "spikes"; "[trial;time;neuron]" ] (fun () ->
    S.fano_timecourse
      ~spikes:(tensor [| 4; 2 |] [| 0.; 1.; 1.; 2.; 2.; 3.; 3.; 4. |])
      ~condition_idx:[| [| 0; 1 |] |]
      ~window_bins:1
      ~stride_bins:1
      ());
  expect_invalid_contains "negative" [ "nonnegative" ] (fun () ->
    call ~spikes:(tensor [| 4; 1; 1 |] [| 0.; -1.; 0.; 0. |]) ());
  expect_invalid_contains "nan" [ "NaN" ] (fun () ->
    call ~spikes:(tensor [| 4; 1; 1 |] [| 0.; Float.nan; 0.; 0. |]) ());
  expect_invalid_contains "integer" [ "integer" ] (fun () ->
    call ~spikes:(tensor [| 4; 1; 1 |] [| 0.; 0.5; 0.; 0. |]) ());
  expect_invalid_contains "window" [ "window_bins" ] (fun () -> call ~window_bins:0 ());
  expect_invalid_contains "stride" [ "stride_bins" ] (fun () -> call ~stride_bins:0 ());
  expect_invalid_contains "window too wide" [ "window_bins"; "exceeds" ] (fun () ->
    call ~window_bins:3 ());
  expect_invalid_contains "empty conditions" [ "condition_idx" ] (fun () ->
    call ~condition_idx:[||] ());
  expect_invalid_contains "one trial" [ "fewer than two" ] (fun () ->
    call ~condition_idx:[| [| 0 |] |] ());
  expect_invalid_contains "out of range" [ "outside" ] (fun () ->
    call ~condition_idx:[| [| 0; 4 |] |] ());
  expect_invalid_contains "duplicate" [ "more than once" ] (fun () ->
    call ~condition_idx:[| [| 0; 0; 1 |] |] ());
  expect_invalid_contains "ddof negative" [ "ddof" ] (fun () -> call ~ddof:(-1) ());
  expect_invalid_contains "ddof too large" [ "ddof"; "smaller" ] (fun () ->
    call ~condition_idx:[| [| 0; 1 |] |] ~ddof:2 ());
  expect_invalid_contains "eps" [ "eps" ] (fun () -> call ~eps:0. ());
  expect_invalid_contains "eps infinity" [ "eps" ] (fun () -> call ~eps:Float.infinity ());
  expect_invalid_contains "no neurons" [ "at least one neuron" ] (fun () ->
    call ~spikes:(tensor [| 4; 2; 0 |] [||]) ());
  let table = call () in
  expect_invalid_contains
    "table rank"
    [ "table.fano"; "[condition;window;neuron]" ]
    (fun () -> S.population_fano { table with fano = tensor [| 1; 2 |] [| 1.; 2. |] });
  expect_invalid_contains "table n_trials length" [ "n_trials" ] (fun () ->
    S.population_fano { table with n_trials = [||] });
  expect_invalid_contains "table window_starts length" [ "window_starts" ] (fun () ->
    S.population_fano { table with window_starts = [||] });
  expect_invalid_contains "table one trial" [ "at least 2" ] (fun () ->
    S.population_fano { table with n_trials = [| 1 |] });
  expect_invalid_contains "table ddof" [ "ddof"; "smaller" ] (fun () ->
    S.population_fano { table with n_trials = [| 2 |]; ddof = 2 });
  expect_invalid_contains "table window_starts negative" [ "window_starts" ] (fun () ->
    S.population_fano { table with window_starts = [| -1; 0 |] });
  expect_invalid_contains "table mean shape" [ "same shape" ] (fun () ->
    S.population_fano { table with mean = tensor [| 1; 1; 1 |] [| 1. |] });
  expect_invalid_contains "table min_mean negative" [ "min_mean" ] (fun () ->
    S.population_fano ~min_mean:(-1.) table);
  expect_invalid_contains "table min_mean nan" [ "min_mean" ] (fun () ->
    S.population_fano ~min_mean:Float.nan table);
  expect_invalid_contains "quenching baseline" [ "baseline" ] (fun () ->
    S.quenching ~fano:table.fano ~baseline:(-1, 1) ~response:(1, 2) ());
  expect_invalid_contains "quenching response" [ "response" ] (fun () ->
    S.quenching ~fano:table.fano ~baseline:(0, 1) ~response:(1, 5) ());
  expect_invalid_contains "quenching eps" [ "eps" ] (fun () ->
    S.quenching ~fano:table.fano ~baseline:(0, 1) ~response:(1, 2) ~eps:0. ())

let test_no_mutation () =
  let spikes = tensor [| 4; 2; 1 |] [| 0.; 1.; 1.; 2.; 2.; 3.; 3.; 4. |] in
  let spikes_before = Nx.to_array spikes in
  let conditions = [| [| 0; 1; 2; 3 |] |] in
  let conditions_before = Array.map Array.copy conditions in
  let table =
    S.fano_timecourse ~spikes ~condition_idx:conditions ~window_bins:1 ~stride_bins:1 ()
  in
  check_unchanged_floats "fano_timecourse spikes" spikes_before (Nx.to_array spikes);
  check_unchanged_conditions "fano_timecourse conditions" conditions_before conditions;
  let trials_before = Array.copy table.n_trials in
  let starts_before = Array.copy table.window_starts in
  ignore (S.population_fano table);
  check_unchanged_ints "population_fano n_trials" trials_before table.n_trials;
  check_unchanged_ints "population_fano window_starts" starts_before table.window_starts;
  let fano = tensor [| 1; 4; 1 |] [| 2.; 1.5; 1.; 0.5 |] in
  let fano_before = Nx.to_array fano in
  ignore (S.quenching ~fano ~baseline:(0, 2) ~response:(2, 4) ());
  check_unchanged_floats "quenching fano" fano_before (Nx.to_array fano);
  let model = make_population [| 2.; 4.; 1. |] in
  let data = make_population [| 1.; 2.; 1. |] in
  let model_before = Array.copy model.raw_ff in
  let data_before = Array.copy data.raw_ff in
  ignore (S.fano_distance ~model ~data ());
  check_unchanged_floats "fano_distance model" model_before model.raw_ff;
  check_unchanged_floats "fano_distance data" data_before data.raw_ff

let () =
  test_hand_calculation ();
  test_window_stride_and_starts ();
  test_conditions_with_different_trial_counts ();
  test_bernoulli_fano ();
  test_population_exact_line ();
  test_population_weights ();
  test_population_singular_and_degenerate ();
  test_noncontiguous_conditions ();
  test_mean_matched ();
  test_quenching ();
  test_fano_distance ();
  test_validation ();
  test_no_mutation ();
  print_endline "test_spike_stats: ok"
