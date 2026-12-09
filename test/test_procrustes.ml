open Nx
module P = Lvm_eval.Procrustes

(* ------------------------------------------------------------------ *)
(* Helpers                                                             *)
(* ------------------------------------------------------------------ *)

let tensor dims values = Nx.create Nx.float64 dims values

let check_close name expected got =
  let relative_error expected got =
    if Float.equal expected 0.
    then Float.abs got
    else Float.abs (got -. expected) /. Float.abs expected
  in
  if (not (Float.is_finite got)) || relative_error expected got > 1e-6
  then failwith (Printf.sprintf "%s: expected %.17g, got %.17g" name expected got)

let check_bool name expected got =
  if not (Bool.equal expected got)
  then failwith (Printf.sprintf "%s: expected %b, got %b" name expected got)

let check_matrix_close name expected got =
  let se = Nx.shape expected
  and sg = Nx.shape got in
  if not (Array.equal Int.equal se sg)
  then
    failwith
      (Printf.sprintf
         "%s: expected shape [%s], got [%s]"
         name
         (Array.to_list se |> List.map Int.to_string |> String.concat "; ")
         (Array.to_list sg |> List.map Int.to_string |> String.concat "; "));
  let expected = Nx.to_bigarray Bigarray.float64 expected
  and got = Nx.to_bigarray Bigarray.float64 got in
  for i = 0 to se.(0) - 1 do
    for j = 0 to se.(1) - 1 do
      check_close
        (Printf.sprintf "%s[%d,%d]" name i j)
        (Bigarray.Genarray.get expected [| i; j |])
        (Bigarray.Genarray.get got [| i; j |])
    done
  done

let check_vector_close name expected got =
  let se = Nx.shape expected
  and sg = Nx.shape got in
  if not (Array.equal Int.equal se sg)
  then
    failwith
      (Printf.sprintf
         "%s: expected shape [%s], got [%s]"
         name
         (Array.to_list se |> List.map Int.to_string |> String.concat "; ")
         (Array.to_list sg |> List.map Int.to_string |> String.concat "; "));
  let expected = Nx.to_bigarray Bigarray.float64 expected
  and got = Nx.to_bigarray Bigarray.float64 got in
  for i = 0 to se.(0) - 1 do
    check_close
      (Printf.sprintf "%s[%d]" name i)
      (Bigarray.Genarray.get expected [| i |])
      (Bigarray.Genarray.get got [| i |])
  done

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

let variance x =
  let centered = Nx.Infix.(x - Nx.mean ~axes:[ 0 ] ~keepdims:true x) in
  Nx.item [] (Nx.mean (Nx.sum ~axes:[ 1 ] (Nx.square centered)))

let mse_rows a b = Nx.item [] (Nx.mean (Nx.sum ~axes:[ 1 ] (Nx.square Nx.Infix.(a - b))))

type rng = { mutable state : int }

let make_rng seed = { state = seed land 0x7fffffff }

let next rng =
  rng.state <- ((rng.state * 1103515245) + 12345) land 0x7fffffff;
  rng.state

let uniform rng = Float.of_int (next rng) /. Float.of_int 0x7fffffff

let normal rng =
  let u1 = Float.max 1e-12 (uniform rng) in
  let u2 = uniform rng in
  Float.sqrt (-2. *. Float.log u1) *. Float.cos (2. *. Float.pi *. u2)

let random_cloud rng n d = tensor [| n; d |] (Array.init (n * d) (fun _ -> normal rng))

let rotation_z theta =
  let c = Float.cos theta
  and s = Float.sin theta in
  tensor [| 3; 3 |] [| c; -.s; 0.; s; c; 0.; 0.; 0.; 1. |]

let rotation_2d theta =
  let c = Float.cos theta
  and s = Float.sin theta in
  tensor [| 2; 2 |] [| c; -.s; s; c |]

let reflection_3d = tensor [| 3; 3 |] [| 1.; 0.; 0.; 0.; 1.; 0.; 0.; 0.; -1. |]
let vector values = tensor [| Array.length values |] values

let transform_cloud ~scale ~rotation ~offset x =
  Nx.Infix.((x *@ rotation *$ scale) + offset)

let permutation n seed =
  let indices = Array.init n (fun i -> i) in
  let rng = make_rng seed in
  for i = n - 1 downto 1 do
    let j = next rng mod (i + 1) in
    let tmp = indices.(i) in
    indices.(i) <- indices.(j);
    indices.(j) <- tmp
  done;
  indices

let permute x indices =
  let indices =
    Nx.create Nx.int64 [| Array.length indices |] (Array.map Int64.of_int indices)
  in
  Nx.take ~axis:0 indices x

let check_matrix_consistency name (transform : P.transform) =
  check_matrix_close
    (name ^ " matrix = scale * rotation")
    Nx.Infix.(transform.P.rotation *$ transform.P.scale)
    transform.P.matrix;
  let dimension = Nx.dim 0 transform.P.rotation in
  let error =
    Nx.Infix.(
      (Nx.transpose transform.P.rotation *@ transform.P.rotation)
      - Nx.eye Nx.float64 dimension)
  in
  check_close (name ^ " rotation orthogonality") 0. (Nx.item [] (Nx.max (Nx.abs error)))

let check_scores_consistency name (scores : P.scores) =
  let variance = scores.P.target_variance in
  check_close
    (name ^ " normalized rms")
    (Float.sqrt (scores.P.symmetric.P.mse /. variance))
    scores.P.symmetric.P.normalized_rms;
  check_close
    (name ^ " r2")
    (1. -. (scores.P.symmetric.P.mse /. variance))
    scores.P.symmetric.P.r2

(* ------------------------------------------------------------------ *)
(* Paired Procrustes                                                   *)
(* ------------------------------------------------------------------ *)

let test_paired_exact () =
  let rng = make_rng 1 in
  let x = random_cloud rng 100 3 in
  let rotation = rotation_z 0.7
  and scale = 2.5
  and offset = vector [| 1.; -2.; 0.5 |] in
  let y = transform_cloud ~scale ~rotation ~offset x in
  let fit = P.paired ~source:x ~target:y () in
  check_close "paired exact scale" scale fit.P.transform.P.scale;
  check_matrix_close "paired exact rotation" rotation fit.P.transform.P.rotation;
  check_vector_close "paired exact offset" offset fit.P.transform.P.offset;
  check_close "paired exact mse" 0. fit.P.residual.P.mse;
  check_close "paired exact r2" 1. fit.P.residual.P.r2;
  check_matrix_consistency "paired exact" fit.P.transform;
  let rigid = P.paired ~scale:false ~source:x ~target:y () in
  check_close "paired rigid scale" 1. rigid.P.transform.P.scale;
  check_bool "paired rigid residual positive" true (rigid.P.residual.P.mse > 1e-6)

let test_paired_reflection () =
  let rng = make_rng 2 in
  let x = random_cloud rng 100 3 in
  let rotation = reflection_3d
  and scale = 0.5
  and offset = vector [| 0.; 1.; -1. |] in
  let y = transform_cloud ~scale ~rotation ~offset x in
  let fit = P.paired ~source:x ~target:y () in
  check_close "paired reflection scale" scale fit.P.transform.P.scale;
  check_matrix_close "paired reflection rotation" rotation fit.P.transform.P.rotation;
  check_vector_close "paired reflection offset" offset fit.P.transform.P.offset;
  check_close "paired reflection mse" 0. fit.P.residual.P.mse

let test_paired_noise_residual () =
  let rng = make_rng 3 in
  let x = random_cloud rng 120 3 in
  let rotation = rotation_z 0.3
  and scale = 1.7
  and offset = vector [| 0.5; -0.5; 1. |] in
  let noise = random_cloud rng 120 3 in
  let y = Nx.Infix.(transform_cloud ~scale ~rotation ~offset x + (noise *$ 0.05)) in
  let fit = P.paired ~source:x ~target:y () in
  let aligned = Nx.Infix.((x *@ fit.P.transform.P.matrix) + fit.P.transform.P.offset) in
  let expected_mse = mse_rows aligned y in
  check_close "paired noise mse" expected_mse fit.P.residual.P.mse;
  check_close "paired noise r2" (1. -. (expected_mse /. variance y)) fit.P.residual.P.r2;
  check_close "paired noise target variance" (variance y) fit.P.target_variance

let test_paired_zero_cross_covariance () =
  (* The paired cross-covariance is zero while both clouds have variance, so
     the optimal similarity scale collapses the source. *)
  let x = tensor [| 4; 1 |] [| -1.; 1.; -1.; 1. |]
  and y = tensor [| 4; 1 |] [| 1.; -1.; -1.; 1. |] in
  let fit = P.paired ~source:x ~target:y () in
  check_close "paired zero cross scale" 0. fit.P.transform.P.scale;
  check_close "paired zero cross mse" (variance y) fit.P.residual.P.mse;
  check_close "paired zero cross r2" 0. fit.P.residual.P.r2

let test_paired_1d () =
  let x = tensor [| 50; 1 |] (Array.init 50 (fun i -> Float.of_int i)) in
  let y = Nx.Infix.((x *$ -2.) + vector [| 3. |]) in
  let fit = P.paired ~source:x ~target:y () in
  check_close "paired 1d scale" 2. fit.P.transform.P.scale;
  check_matrix_close
    "paired 1d rotation"
    (tensor [| 1; 1 |] [| -1. |])
    fit.P.transform.P.rotation;
  check_vector_close "paired 1d offset" (vector [| 3. |]) fit.P.transform.P.offset;
  check_close "paired 1d mse" 0. fit.P.residual.P.mse

let test_paired_2d () =
  let rng = make_rng 4 in
  let x = random_cloud rng 100 2 in
  let rotation = rotation_2d (Float.pi /. 3.)
  and scale = 1.3
  and offset = vector [| 1.; -2. |] in
  let y = transform_cloud ~scale ~rotation ~offset x in
  let fit = P.paired ~source:x ~target:y () in
  check_close "paired 2d scale" scale fit.P.transform.P.scale;
  check_matrix_close "paired 2d rotation" rotation fit.P.transform.P.rotation;
  check_vector_close "paired 2d offset" offset fit.P.transform.P.offset;
  check_close "paired 2d mse" 0. fit.P.residual.P.mse

(* ------------------------------------------------------------------ *)
(* Unpaired Procrustes                                                 *)
(* ------------------------------------------------------------------ *)

let test_unpaired_exact () =
  let rng = make_rng 5 in
  let x = random_cloud rng 150 3 in
  let rotation = rotation_z 0.4
  and scale = 1.8
  and offset = vector [| 0.5; -1.; 2. |] in
  let y_unpermuted = transform_cloud ~scale ~rotation ~offset x in
  let y = permute y_unpermuted (permutation 150 99) in
  let fit =
    P.unpaired ~scale:`Moment ~max_iterations:100 ~tolerance:1e-12 ~source:x ~target:y ()
  in
  check_close "unpaired exact scale" scale fit.P.transform.P.scale;
  check_close
    "unpaired exact aligned mse"
    0.
    (mse_rows (P.apply fit.P.transform x) y_unpermuted);
  check_bool "unpaired exact symmetric rms" true (fit.P.scores.P.symmetric.P.rms < 1e-6);
  check_bool "unpaired exact r2" true (fit.P.scores.P.symmetric.P.r2 > 1. -. 1e-6);
  check_matrix_consistency "unpaired exact" fit.P.transform;
  check_scores_consistency "unpaired exact" fit.P.scores

let test_unpaired_scale_modes () =
  let x = tensor [| 10; 1 |] (Array.init 10 (fun i -> 10. *. Float.of_int i)) in
  let y =
    permute
      (transform_cloud
         ~scale:2.
         ~rotation:(tensor [| 1; 1 |] [| 1. |])
         ~offset:(vector [| 1. |])
         x)
      (permutation 10 7)
  in
  let fit mode =
    P.unpaired ~scale:mode ~max_iterations:100 ~tolerance:1e-12 ~source:x ~target:y ()
  in
  let moment = fit `Moment
  and fixed = fit `Fixed
  and free = fit `Free in
  check_close "unpaired moment scale" 2. moment.P.transform.P.scale;
  check_close "unpaired fixed scale" 1. fixed.P.transform.P.scale;
  check_bool
    "unpaired free scale positive"
    true
    (Float.is_finite free.P.transform.P.scale && free.P.transform.P.scale > 0.);
  check_bool
    "unpaired fixed residual larger"
    true
    (fixed.P.scores.P.symmetric.P.mse > moment.P.scores.P.symmetric.P.mse);
  (* Free-scale ICP can stop in a local minimum when the initial scale is far
     from the target's; it must still do no worse than the rigid fit. *)
  check_bool
    "unpaired free no worse than fixed"
    true
    (free.P.scores.P.symmetric.P.mse <= fixed.P.scores.P.symmetric.P.mse +. 1e-9)

let test_unpaired_free_scale_small () =
  let x = tensor [| 10; 1 |] (Array.init 10 (fun i -> 10. *. Float.of_int i)) in
  let y =
    permute
      (transform_cloud
         ~scale:1.05
         ~rotation:(tensor [| 1; 1 |] [| 1. |])
         ~offset:(vector [| 1. |])
         x)
      (permutation 10 8)
  in
  let fit =
    P.unpaired ~scale:`Free ~max_iterations:100 ~tolerance:1e-12 ~source:x ~target:y ()
  in
  check_close "unpaired free small scale" 1.05 fit.P.transform.P.scale;
  check_bool "unpaired free small rms" true (fit.P.scores.P.symmetric.P.rms < 1e-5)

let test_unpaired_partial_coverage () =
  let rng = make_rng 6 in
  let cluster center =
    let noise = random_cloud rng 60 3 in
    Nx.Infix.((noise *$ 0.1) + center)
  in
  let source = cluster (vector [| 0.; 0.; 0. |]) in
  let target =
    Nx.concatenate
      ~axis:0
      [ cluster (vector [| 0.; 0.; 0. |]); cluster (vector [| 10.; 0.; 0. |]) ]
  in
  let fit =
    P.unpaired ~scale:`Fixed ~max_iterations:100 ~tolerance:1e-9 ~source ~target ()
  in
  check_bool
    "partial coverage backward exceeds forward"
    true
    (fit.P.scores.P.backward.P.mse > fit.P.scores.P.forward.P.mse);
  check_bool "partial coverage r2 low" true (fit.P.scores.P.symmetric.P.r2 < 0.75)

let test_unpaired_determinism () =
  let rng = make_rng 7 in
  let x = random_cloud rng 100 3 in
  let y =
    permute
      (transform_cloud
         ~scale:1.5
         ~rotation:(rotation_z 0.2)
         ~offset:(vector [| 1.; 2.; 3. |])
         x)
      (permutation 100 11)
  in
  let fit () =
    P.unpaired ~scale:`Moment ~max_iterations:50 ~tolerance:1e-10 ~source:x ~target:y ()
  in
  let first = fit ()
  and second = fit () in
  check_matrix_close
    "unpaired determinism matrix"
    first.P.transform.P.matrix
    second.P.transform.P.matrix;
  check_vector_close
    "unpaired determinism offset"
    first.P.transform.P.offset
    second.P.transform.P.offset;
  check_close
    "unpaired determinism scale"
    first.P.transform.P.scale
    second.P.transform.P.scale;
  check_close
    "unpaired determinism mse"
    first.P.scores.P.symmetric.P.mse
    second.P.scores.P.symmetric.P.mse

let test_unpaired_1d () =
  let x = tensor [| 50; 1 |] (Array.init 50 (fun i -> Float.of_int i)) in
  let y = permute Nx.Infix.((x *$ -2.) + vector [| 3. |]) (permutation 50 3) in
  let fit =
    P.unpaired ~scale:`Moment ~max_iterations:100 ~tolerance:1e-12 ~source:x ~target:y ()
  in
  check_close "unpaired 1d scale" 2. fit.P.transform.P.scale;
  check_bool "unpaired 1d rms" true (fit.P.scores.P.symmetric.P.rms < 1e-6)

let test_unpaired_2d () =
  let rng = make_rng 8 in
  let x = random_cloud rng 100 2 in
  let rotation = rotation_2d (Float.pi /. 3.)
  and scale = 1.3
  and offset = vector [| 1.; -2. |] in
  let y_unpermuted = transform_cloud ~scale ~rotation ~offset x in
  let y = permute y_unpermuted (permutation 100 21) in
  let fit =
    P.unpaired ~scale:`Moment ~max_iterations:100 ~tolerance:1e-12 ~source:x ~target:y ()
  in
  check_close "unpaired 2d scale" scale fit.P.transform.P.scale;
  check_close
    "unpaired 2d aligned mse"
    0.
    (mse_rows (P.apply fit.P.transform x) y_unpermuted);
  check_matrix_consistency "unpaired 2d" fit.P.transform

let test_unpaired_large_cloud_blocks () =
  let rng = make_rng 9 in
  let x = random_cloud rng 300 3 in
  let rotation = rotation_z 0.2
  and scale = 1.5
  and offset = vector [| -1.; 0.5; 2. |] in
  let y_unpermuted = transform_cloud ~scale ~rotation ~offset x in
  let y = permute y_unpermuted (permutation 300 31) in
  let fit =
    P.unpaired ~scale:`Moment ~max_iterations:100 ~tolerance:1e-10 ~source:x ~target:y ()
  in
  check_close "unpaired blocks scale" scale fit.P.transform.P.scale;
  check_bool "unpaired blocks rms" true (fit.P.scores.P.symmetric.P.rms < 1e-4);
  check_matrix_consistency "unpaired blocks" fit.P.transform

let test_unpaired_different_counts () =
  let rng = make_rng 10 in
  let x = random_cloud rng 100 3
  and y = random_cloud rng 150 3 in
  let fit = P.unpaired ~source:x ~target:y () in
  check_bool
    "unpaired different counts finite"
    true
    (Float.is_finite fit.P.scores.P.symmetric.P.rms);
  check_bool
    "unpaired different counts positive"
    true
    (fit.P.scores.P.symmetric.P.rms > 0.)

(* ------------------------------------------------------------------ *)
(* Residual, apply, out-of-sample                                      *)
(* ------------------------------------------------------------------ *)

let test_residual_hand () =
  let source = tensor [| 2; 1 |] [| 0.; 2. |]
  and target = tensor [| 2; 1 |] [| 0.; 3. |] in
  let transform : P.transform =
    { matrix = tensor [| 1; 1 |] [| 1. |]
    ; offset = vector [| 0. |]
    ; scale = 1.
    ; rotation = tensor [| 1; 1 |] [| 1. |]
    }
  in
  let scores = P.residual ~transform ~source ~target () in
  check_close "residual hand forward mse" 0.5 scores.P.forward.P.mse;
  check_close "residual hand backward mse" 0.5 scores.P.backward.P.mse;
  check_close "residual hand symmetric mse" 0.5 scores.P.symmetric.P.mse;
  check_close "residual hand target variance" 2.25 scores.P.target_variance;
  check_close "residual hand target rms" 1.5 scores.P.target_rms;
  check_close
    "residual hand normalized rms"
    (Float.sqrt 0.5 /. 1.5)
    scores.P.symmetric.P.normalized_rms;
  check_close "residual hand r2" (1. -. (0.5 /. 2.25)) scores.P.symmetric.P.r2

let test_apply_hand () =
  let source = tensor [| 3; 2 |] [| 0.; 0.; 1.; 0.; 0.; 1. |] in
  let rotation = tensor [| 2; 2 |] [| 0.; 1.; -1.; 0. |] in
  let matrix = Nx.Infix.(rotation *$ 2.) in
  let transform : P.transform =
    { matrix; offset = vector [| 1.; -1. |]; scale = 2.; rotation }
  in
  let expected = tensor [| 3; 2 |] [| 1.; -1.; 1.; 1.; -1.; -1. |] in
  check_matrix_close "apply hand" expected (P.apply transform source)

let test_residual_out_of_sample () =
  let rng = make_rng 11 in
  let x = random_cloud rng 200 3 in
  let y =
    transform_cloud
      ~scale:1.4
      ~rotation:(rotation_z 0.15)
      ~offset:(vector [| 2.; -1.; 0. |])
      x
  in
  let fit_source = Nx.slice [ Nx.R (0, 100) ] x
  and fit_target = Nx.slice [ Nx.R (0, 100) ] y
  and eval_source = Nx.slice [ Nx.R (100, 200) ] x
  and eval_target = Nx.slice [ Nx.R (100, 200) ] y in
  let fit =
    P.unpaired
      ~scale:`Moment
      ~max_iterations:100
      ~tolerance:1e-12
      ~source:fit_source
      ~target:fit_target
      ()
  in
  let scores =
    P.residual ~transform:fit.P.transform ~source:eval_source ~target:eval_target ()
  in
  check_bool "residual out of sample rms" true (scores.P.symmetric.P.rms < 1e-5);
  check_close
    "residual out of sample target variance"
    (variance eval_target)
    scores.P.target_variance

(* ------------------------------------------------------------------ *)
(* Validation and mutation                                             *)
(* ------------------------------------------------------------------ *)

let test_validation () =
  let x = tensor [| 3; 3 |] [| 0.; 0.; 0.; 1.; 0.; 0.; 0.; 1.; 0. |] in
  let y = tensor [| 3; 3 |] [| 0.; 0.; 0.; 1.; 0.; 0.; 0.; 1.; 0. |] in
  let zero_variance = tensor [| 3; 3 |] (Array.make 9 1.) in
  let nan = tensor [| 3; 3 |] [| 0.; 0.; 0.; 1.; 0.; 0.; 0.; 1.; Float.nan |] in
  let infinite = tensor [| 3; 3 |] [| 0.; 0.; 0.; 1.; 0.; 0.; 0.; 1.; Float.infinity |] in
  expect_invalid_contains
    "paired rank"
    [ "Lvm_eval.Procrustes.paired"; "source" ]
    (fun () -> P.paired ~source:(tensor [| 3 |] [| 1.; 2.; 3. |]) ~target:y ());
  expect_invalid_contains "paired columns" [ "source"; "target"; "columns" ] (fun () ->
    P.paired ~source:x ~target:(tensor [| 3; 2 |] (Array.make 6 0.)) ());
  expect_invalid_contains "paired rows" [ "source"; "target"; "rows" ] (fun () ->
    P.paired ~source:x ~target:(tensor [| 2; 3 |] (Array.make 6 0.)) ());
  expect_invalid_contains "paired zero variance" [ "source"; "variance" ] (fun () ->
    P.paired ~source:zero_variance ~target:y ());
  expect_invalid_contains "paired nan" [ "source"; "NaN" ] (fun () ->
    P.paired ~source:nan ~target:y ());
  expect_invalid_contains "paired infinity" [ "source"; "infinity" ] (fun () ->
    P.paired ~source:infinite ~target:y ());
  expect_invalid_contains
    "unpaired rank"
    [ "Lvm_eval.Procrustes.unpaired"; "target" ]
    (fun () -> P.unpaired ~source:x ~target:(tensor [| 3 |] [| 1.; 2.; 3. |]) ());
  expect_invalid_contains "unpaired rows" [ "source"; "two rows" ] (fun () ->
    P.unpaired ~source:(tensor [| 1; 3 |] [| 0.; 0.; 0. |]) ~target:y ());
  expect_invalid_contains "unpaired zero variance" [ "source"; "variance" ] (fun () ->
    P.unpaired ~source:zero_variance ~target:y ());
  expect_invalid_contains
    "unpaired iterations"
    [ "max_iterations"; "positive" ]
    (fun () -> P.unpaired ~max_iterations:0 ~source:x ~target:y ());
  expect_invalid_contains "unpaired tolerance" [ "tolerance"; "nonnegative" ] (fun () ->
    P.unpaired ~tolerance:(-1.) ~source:x ~target:y ());
  let transform : P.transform =
    { matrix = tensor [| 2; 2 |] [| 1.; 0.; 0.; 1. |]
    ; offset = vector [| 0.; 0. |]
    ; scale = 1.
    ; rotation = tensor [| 2; 2 |] [| 1.; 0.; 0.; 1. |]
    }
  in
  expect_invalid_contains "apply columns" [ "apply"; "source"; "columns" ] (fun () ->
    P.apply transform x);
  expect_invalid_contains
    "residual zero target variance"
    [ "target"; "variance" ]
    (fun () -> P.residual ~transform ~source:x ~target:zero_variance ())

let test_no_mutation () =
  let rng = make_rng 12 in
  let x = random_cloud rng 60 3 in
  let y =
    transform_cloud
      ~scale:1.2
      ~rotation:(rotation_z 0.1)
      ~offset:(vector [| 1.; 0.; -1. |])
      x
  in
  let x_before = copy x
  and y_before = copy y in
  ignore (P.paired ~source:x ~target:y () : P.paired_fit);
  check_unchanged "paired source" x_before x;
  check_unchanged "paired target" y_before y;
  let fit = P.unpaired ~max_iterations:20 ~source:x ~target:y () in
  check_unchanged "unpaired source" x_before x;
  check_unchanged "unpaired target" y_before y;
  ignore (P.residual ~transform:fit.P.transform ~source:x ~target:y () : P.scores);
  check_unchanged "residual source" x_before x;
  check_unchanged "residual target" y_before y;
  ignore (P.apply fit.P.transform x);
  check_unchanged "apply source" x_before x

(* ------------------------------------------------------------------ *)
(* Entry point                                                         *)
(* ------------------------------------------------------------------ *)

let () =
  test_paired_exact ();
  test_paired_reflection ();
  test_paired_noise_residual ();
  test_paired_zero_cross_covariance ();
  test_paired_1d ();
  test_paired_2d ();
  test_unpaired_exact ();
  test_unpaired_scale_modes ();
  test_unpaired_free_scale_small ();
  test_unpaired_partial_coverage ();
  test_unpaired_determinism ();
  test_unpaired_1d ();
  test_unpaired_2d ();
  test_unpaired_large_cloud_blocks ();
  test_unpaired_different_counts ();
  test_residual_hand ();
  test_apply_hand ();
  test_residual_out_of_sample ();
  test_validation ();
  test_no_mutation ()
