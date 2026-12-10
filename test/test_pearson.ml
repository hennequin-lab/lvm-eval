open Nx
module P = Lvm_eval.Pearson

let tensor dims values = Nx.create Nx.float64 dims values

let check_close name expected got =
  let relative_error expected got =
    if Float.equal expected 0.
    then Float.abs got
    else Float.abs (got -. expected) /. Float.abs expected
  in
  if (not (Float.is_finite got)) || relative_error expected got > 1e-6
  then failwith (Printf.sprintf "%s: expected %.17g, got %.17g" name expected got)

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

let perfect = tensor [| 2; 2; 2 |] (Array.init 8 (fun i -> Float.of_int i))
let known_x = tensor [| 2; 2; 1 |] [| 1.; 2.; 3.; 4. |]
let known_y = tensor [| 2; 2; 1 |] [| 1.; 3.; 2.; 5. |]

let () =
  check_close "identical" 1. (P.score ~x:perfect ~y:perfect ());
  let reversed = tensor [| 2; 2; 2 |] (Array.init 8 (fun i -> Float.of_int (7 - i))) in
  check_close "reversed" (-1.) (P.score ~x:reversed ~y:perfect ());
  check_close "known pooled r" 0.8315218406202999 (P.score ~x:known_x ~y:known_y ());
  let negative_x = tensor [| 2; 2 |] [| -2.; -1.; 0.; 1. |]
  and negative_y = tensor [| 2; 2 |] [| -1.; 0.; 1.; 2. |] in
  check_close "negative values are allowed" 1. (P.score ~x:negative_x ~y:negative_y ());
  let flat_x = tensor [| 1; 4; 1 |] [| 1.; 2.; 3.; 4. |]
  and flat_y = tensor [| 1; 4; 1 |] [| 1.; 3.; 2.; 5. |] in
  check_close
    "row-major flattening"
    (P.score ~x:known_x ~y:known_y ())
    (P.score ~x:flat_x ~y:flat_y ());
  let x_before = copy known_x
  and y_before = copy known_y in
  ignore (P.score ~x:known_x ~y:known_y ());
  check_unchanged "score" x_before known_x;
  check_unchanged "score" y_before known_y;
  expect_invalid_contains
    "shape"
    [ "Lvm_eval.Pearson.score"; "x"; "y"; "same shape" ]
    (fun () -> P.score ~x:(tensor [| 1; 2; 1 |] [| 1.; 2. |]) ~y:known_y ());
  expect_invalid_contains
    "fewer than two entries"
    [ "Lvm_eval.Pearson.score"; "at least two samples" ]
    (fun () ->
       P.score ~x:(tensor [| 1; 1; 1 |] [| 1. |]) ~y:(tensor [| 1; 1; 1 |] [| 2. |]) ());
  expect_invalid_contains "nan" [ "Lvm_eval.Pearson.score"; "x"; "NaN" ] (fun () ->
    P.score
      ~x:(tensor [| 1; 2; 1 |] [| 1.; Float.nan |])
      ~y:(tensor [| 1; 2; 1 |] [| 2.; 3. |])
      ());
  expect_invalid_contains
    "infinity"
    [ "Lvm_eval.Pearson.score"; "y"; "infinity" ]
    (fun () ->
       P.score
         ~x:(tensor [| 1; 2; 1 |] [| 1.; 2. |])
         ~y:(tensor [| 1; 2; 1 |] [| 2.; Float.infinity |])
         ());
  expect_invalid_contains "constant" [ "custom"; "correlation"; "constant" ] (fun () ->
    P.score
      ~fn:"custom"
      ~x_arg:"left"
      ~y_arg:"right"
      ~x:(tensor [| 1; 2; 1 |] [| 1.; 1. |])
      ~y:(tensor [| 1; 2; 1 |] [| 2.; 3. |])
      ());
  Printf.printf "pearson: all checks passed\n%!"
