//! The JSON adapter maps requests onto the kernel and back, in process and
//! through the `wfc-simple-tiled` binary.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration tests are not production code; a panic is the intended failure report"
)]

use std::io::Write;
use std::process::{Command, Stdio};

use rust_kernels_wfc_json::{SCHEMA, respond};
use serde_json::{Value, json};

fn checkerboard(fixed: Value) -> Value {
    let mut adjacency = Vec::new();
    for direction in ["xPos", "xNeg", "yPos", "yNeg"] {
        adjacency.push(json!({ "from": 10, "direction": direction, "to": 20 }));
        adjacency.push(json!({ "from": 20, "direction": direction, "to": 10 }));
    }
    json!({
        "schema": SCHEMA,
        "width": 2,
        "height": 2,
        "seed": 7,
        "limits": { "maxAttempts": 4, "maxPropagationSteps": 1000 },
        "tiles": [{ "id": 10, "weight": 1 }, { "id": 20, "weight": 2 }],
        "adjacency": adjacency,
        "fixed": fixed,
    })
}

fn run(request: &Value) -> (Value, i32) {
    let response = respond(&request.to_string());
    (response.body, response.exit_code)
}

#[test]
fn solved_request_returns_the_row_major_grid_and_counters() {
    let (body, code) = run(&checkerboard(json!([{ "x": 0, "y": 0, "tiles": [10] }])));
    assert_eq!(code, 0);
    assert_eq!(body["schema"], SCHEMA);
    assert_eq!(body["status"], "solved");
    assert_eq!(body["width"], 2);
    assert_eq!(body["height"], 2);
    assert_eq!(body["tiles"], json!([10, 20, 20, 10]));
    assert_eq!(
        body["stats"],
        json!({
            "attempts": 1,
            "failedAttempts": 0,
            "observations": 0,
            "propagationSteps": body["stats"]["propagationSteps"],
            "removals": 3,
        })
    );
    assert!(body["stats"]["propagationSteps"].as_u64().unwrap() > 0);
}

#[test]
fn failures_are_reported_by_status() {
    let (body, code) = run(&checkerboard(json!([
        { "x": 0, "y": 0, "tiles": [10] },
        { "x": 1, "y": 0, "tiles": [10] },
    ])));
    assert_eq!(code, 0);
    assert_eq!(body["status"], "contradiction");
    assert!(body["cell"]["x"].is_u64() && body["cell"]["y"].is_u64());
    assert_eq!(body["stats"]["attempts"], 0);

    let mut tight = checkerboard(json!([]));
    tight["limits"]["maxPropagationSteps"] = json!(1);
    let (body, code) = run(&tight);
    assert_eq!(code, 0);
    assert_eq!(body["status"], "exhausted");
    assert_eq!(body["exhaustedBy"], "propagationSteps");
    assert_eq!(body["stats"]["propagationSteps"], 1);

    // Non-commuting horizontal/vertical permutations: arc consistent yet
    // unsatisfiable, so only the attempt budget can stop the search.
    let request = json!({
        "width": 2,
        "height": 2,
        "seed": "18446744073709551615",
        "limits": { "maxAttempts": 3, "maxPropagationSteps": "1000" },
        "tiles": [{ "id": 0, "weight": 1 }, { "id": 1, "weight": 1 }, { "id": 2, "weight": 1 }],
        "adjacency": [
            { "from": 0, "direction": "xPos", "to": 1 },
            { "from": 1, "direction": "xPos", "to": 0 },
            { "from": 2, "direction": "xPos", "to": 2 },
            { "from": 0, "direction": "yPos", "to": 0 },
            { "from": 1, "direction": "yPos", "to": 2 },
            { "from": 1, "direction": "yNeg", "to": 2 },
        ],
    });
    let (body, code) = run(&request);
    assert_eq!(code, 0);
    assert_eq!(body["status"], "exhausted");
    assert_eq!(body["exhaustedBy"], "attempts");
    assert_eq!(body["stats"]["failedAttempts"], 3);
}

#[test]
fn kernel_rejections_carry_a_code_and_message() {
    let cases = [
        (json!({ "width": 0 }), "emptyGrid"),
        (json!({ "width": 70000, "height": 70000 }), "gridTooLarge"),
        (json!({ "tiles": [] }), "noTiles"),
        (
            json!({ "tiles": (0..5000).map(|id| json!({ "id": id, "weight": 1 })).collect::<Vec<_>>() }),
            "tooManyTiles",
        ),
        (json!({ "tiles": [{ "id": 1, "weight": 0 }] }), "zeroWeight"),
        (
            json!({ "tiles": [{ "id": 10, "weight": 1 }, { "id": 10, "weight": 1 }] }),
            "duplicateTile",
        ),
        (
            json!({ "adjacency": [{ "from": 10, "direction": "xPos", "to": 99 }] }),
            "unknownTileInRule",
        ),
        (
            json!({ "fixed": [{ "x": 2, "y": 0, "tiles": [10] }] }),
            "fixedCellOutOfBounds",
        ),
        (
            json!({ "fixed": [{ "x": 0, "y": 0, "tiles": [10] }, { "x": 0, "y": 0, "tiles": [20] }] }),
            "duplicateFixedCell",
        ),
        (
            json!({ "fixed": [{ "x": 0, "y": 0, "tiles": [] }] }),
            "emptyFixedDomain",
        ),
        (
            json!({ "fixed": [{ "x": 0, "y": 0, "tiles": [5] }] }),
            "unknownTileInFixedDomain",
        ),
        (
            json!({ "limits": { "maxAttempts": 0, "maxPropagationSteps": 5 } }),
            "zeroAttempts",
        ),
    ];
    for (patch, code) in cases {
        let mut request = checkerboard(json!([]));
        for (key, value) in patch.as_object().unwrap() {
            request[key] = value.clone();
        }
        let (body, exit) = run(&request);
        assert_eq!(exit, 2, "{body}");
        assert_eq!(body["status"], "invalid");
        assert_eq!(body["error"]["code"], code, "{body}");
        assert!(!body["error"]["message"].as_str().unwrap().is_empty());
    }
}

#[test]
fn malformed_requests_are_rejected_before_solving() {
    let base = checkerboard(json!([]));
    let mut cases: Vec<(String, &str)> = vec![
        ("not json".to_owned(), "request is not JSON"),
        ("[]".to_owned(), "request must be an object"),
    ];
    let mut push = |edit: &dyn Fn(&mut Value), expected: &'static str| {
        let mut request = base.clone();
        edit(&mut request);
        cases.push((request.to_string(), expected));
    };
    push(&|r| r["schema"] = json!("v0"), "schema must be");
    push(
        &|r| r["colour"] = json!(1),
        "request has unknown field \"colour\"",
    );
    push(
        &|r| {
            r.as_object_mut().unwrap().remove("seed");
        },
        "request.seed is required",
    );
    push(
        &|r| r["seed"] = json!(-1),
        "request.seed must be an unsigned 64-bit",
    );
    push(
        &|r| r["seed"] = json!("12x"),
        "request.seed must be an unsigned 64-bit",
    );
    push(
        &|r| r["width"] = json!(1.5),
        "request.width must be an unsigned 32-bit",
    );
    push(
        &|r| r["width"] = json!(4_294_967_296_u64),
        "request.width must be an unsigned 32-bit",
    );
    push(&|r| r["limits"] = json!([]), "limits must be an object");
    push(
        &|r| r["limits"]["maxRestarts"] = json!(1),
        "limits has unknown field",
    );
    push(&|r| r["tiles"] = json!({}), "tiles must be an array");
    push(&|r| r["tiles"][0] = json!(3), "tiles[0] must be an object");
    push(
        &|r| r["tiles"][1]["name"] = json!("grass"),
        "tiles[1] has unknown field \"name\"",
    );
    push(
        &|r| r["adjacency"][2]["direction"] = json!("north"),
        "adjacency[2].direction must be",
    );
    push(
        &|r| r["adjacency"][0]["extra"] = json!(true),
        "adjacency[0] has unknown field",
    );
    push(&|r| r["fixed"] = json!({}), "fixed must be an array");
    push(
        &|r| r["fixed"] = json!([{ "x": 0, "y": 0 }]),
        "fixed[0].tiles is required",
    );
    push(
        &|r| r["fixed"] = json!([{ "x": 0, "y": 0, "tiles": ["a"] }]),
        "fixed[0].tiles[0] must be an unsigned 32-bit",
    );
    push(
        &|r| r["fixed"] = json!([{ "x": 0, "y": 0, "tiles": [10], "z": 1 }]),
        "fixed[0] has unknown field",
    );
    for (input, expected) in cases {
        let response = respond(&input);
        assert_eq!(response.exit_code, 2, "{input}");
        assert_eq!(response.body["status"], "invalid");
        assert_eq!(response.body["error"]["code"], "malformedRequest");
        let message = response.body["error"]["message"].as_str().unwrap();
        assert!(message.starts_with(expected), "{message} / {expected}");
    }
    // `schema` and `fixed` are optional.
    let mut minimal = base;
    minimal.as_object_mut().unwrap().remove("schema");
    minimal.as_object_mut().unwrap().remove("fixed");
    assert_eq!(respond(&minimal.to_string()).exit_code, 0);
}

#[test]
fn identical_requests_give_identical_responses() {
    let request = checkerboard(json!([])).to_string();
    let first = respond(&request);
    for _ in 0..4 {
        assert_eq!(respond(&request), first);
    }
}

#[test]
fn binary_reads_stdin_and_writes_one_json_line() {
    let exe = env!("CARGO_BIN_EXE_wfc-simple-tiled");
    for (request, expected_code, status) in [
        (
            checkerboard(json!([{ "x": 1, "y": 1, "tiles": [20] }])).to_string(),
            0,
            "solved",
        ),
        ("{".to_owned(), 2, "invalid"),
    ] {
        let mut child = Command::new(exe)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(request.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert_eq!(output.status.code(), Some(expected_code));
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.ends_with('\n') && text.lines().count() == 1);
        let body: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(body["status"], status);
        if status == "solved" {
            assert_eq!(body["tiles"], json!([20, 10, 10, 20]));
        }
    }
}

fn invoke(stdin: &str) -> (Value, i32) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_wfc-simple-tiled"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.stderr.is_empty(), "stderr must stay empty");
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.ends_with('\n') && text.lines().count() == 1, "{text}");
    let body: Value = serde_json::from_str(&text).unwrap();
    // The process output is exactly the in-process response.
    let in_process = respond(stdin);
    assert_eq!(body, in_process.body);
    let code = output.status.code().unwrap();
    assert_eq!(code, in_process.exit_code);
    (body, code)
}

fn keys(value: &Value) -> Vec<&str> {
    value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect()
}

const STATS_KEYS: [&str; 5] = [
    "attempts",
    "failedAttempts",
    "observations",
    "propagationSteps",
    "removals",
];

#[test]
fn process_round_trips_every_status_with_the_documented_schema() {
    // solved
    let (body, code) =
        invoke(&checkerboard(json!([{ "x": 0, "y": 0, "tiles": [10] }])).to_string());
    assert_eq!(code, 0);
    assert_eq!(
        keys(&body),
        ["height", "schema", "stats", "status", "tiles", "width"]
    );
    assert_eq!(keys(&body["stats"]), STATS_KEYS);
    assert_eq!(body["tiles"], json!([10, 20, 20, 10]));
    // The grid is a full row-major width x height assignment.
    assert_eq!(
        body["tiles"].as_array().unwrap().len() as u64,
        body["width"].as_u64().unwrap() * body["height"].as_u64().unwrap()
    );

    // contradiction
    let (body, code) = invoke(
        &checkerboard(json!([
            { "x": 0, "y": 0, "tiles": [10] },
            { "x": 0, "y": 1, "tiles": [10] },
        ]))
        .to_string(),
    );
    assert_eq!(code, 0);
    assert_eq!(keys(&body), ["cell", "schema", "stats", "status"]);
    assert_eq!(body["status"], "contradiction");
    assert_eq!(keys(&body["cell"]), ["x", "y"]);
    assert_eq!(keys(&body["stats"]), STATS_KEYS);

    // exhausted
    let mut tight = checkerboard(json!([]));
    tight["limits"]["maxPropagationSteps"] = json!("2");
    let (body, code) = invoke(&tight.to_string());
    assert_eq!(code, 0);
    assert_eq!(keys(&body), ["exhaustedBy", "schema", "stats", "status"]);
    assert_eq!(body["status"], "exhausted");
    assert_eq!(body["exhaustedBy"], "propagationSteps");
    assert_eq!(body["stats"]["propagationSteps"], 2);

    // invalid (malformed JSON, empty stdin)
    for input in ["{\"width\": ", "", "null"] {
        let (body, code) = invoke(input);
        assert_eq!(code, 2);
        assert_eq!(keys(&body), ["error", "schema", "status"]);
        assert_eq!(keys(&body["error"]), ["code", "message"]);
        assert_eq!(body["error"]["code"], "malformedRequest");
        assert_eq!(body["schema"], SCHEMA);
    }
}

#[test]
fn process_reports_every_kernel_error_code() {
    let cases = [
        (json!({ "height": 0 }), "emptyGrid"),
        (json!({ "width": 2000, "height": 2000 }), "gridTooLarge"),
        (json!({ "tiles": [] }), "noTiles"),
        (
            json!({ "tiles": (0..4097).map(|id| json!({ "id": id, "weight": 1 })).collect::<Vec<_>>() }),
            "tooManyTiles",
        ),
        (
            json!({ "tiles": [{ "id": 10, "weight": 0 }, { "id": 20, "weight": 1 }] }),
            "zeroWeight",
        ),
        (
            json!({ "tiles": [{ "id": 20, "weight": 1 }, { "id": 20, "weight": 1 }] }),
            "duplicateTile",
        ),
        (
            json!({ "adjacency": [{ "from": 3, "direction": "yNeg", "to": 10 }] }),
            "unknownTileInRule",
        ),
        (
            json!({ "fixed": [{ "x": 0, "y": 9, "tiles": [10] }] }),
            "fixedCellOutOfBounds",
        ),
        (
            json!({ "fixed": [{ "x": 1, "y": 1, "tiles": [10] }, { "x": 1, "y": 1, "tiles": [10] }] }),
            "duplicateFixedCell",
        ),
        (
            json!({ "fixed": [{ "x": 1, "y": 1, "tiles": [] }] }),
            "emptyFixedDomain",
        ),
        (
            json!({ "fixed": [{ "x": 1, "y": 1, "tiles": [11] }] }),
            "unknownTileInFixedDomain",
        ),
        (
            json!({ "limits": { "maxAttempts": 0, "maxPropagationSteps": 1 } }),
            "zeroAttempts",
        ),
    ];
    for (patch, expected) in cases {
        let mut request = checkerboard(json!([]));
        for (key, value) in patch.as_object().unwrap() {
            request[key] = value.clone();
        }
        let (body, code) = invoke(&request.to_string());
        assert_eq!(code, 2, "{body}");
        assert_eq!(body["status"], "invalid");
        assert_eq!(body["error"]["code"], expected, "{body}");
    }
}

#[test]
fn process_replays_identically_across_invocations() {
    let mut request = checkerboard(json!([]));
    request["width"] = json!(6);
    request["height"] = json!(5);
    let mut grids = std::collections::BTreeSet::new();
    for seed in 0..8 {
        request["seed"] = json!(seed);
        let (first, code) = invoke(&request.to_string());
        assert_eq!(code, 0);
        let (second, _) = invoke(&request.to_string());
        assert_eq!(first, second);
        grids.insert(first["tiles"].to_string());
    }
    // A free 6x5 checkerboard has exactly two phases; seeds reach both.
    assert_eq!(grids.len(), 2);
}
