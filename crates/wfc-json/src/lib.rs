//! JSON request/response adapter for [`wfc_kernels::solve`].
//!
//! The `wfc-simple-tiled` binary reads one request object from stdin and
//! writes one response object (and a newline) to stdout. It owns no solver
//! semantics: it only maps JSON onto [`wfc_kernels::TiledProblem`] and the
//! [`wfc_kernels::WfcReport`] back onto JSON.
//!
//! # Request (`rust-kernels.wfc.simple-tiled.v1`)
//!
//! ```json
//! {
//!   "schema": "rust-kernels.wfc.simple-tiled.v1",
//!   "width": 6,
//!   "height": 5,
//!   "seed": 42,
//!   "limits": { "maxAttempts": 16, "maxPropagationSteps": 1000000 },
//!   "tiles": [{ "id": 0, "weight": 3 }, { "id": 1, "weight": 1 }],
//!   "adjacency": [{ "from": 0, "direction": "xPos", "to": 1 }],
//!   "fixed": [{ "x": 0, "y": 0, "tiles": [0] }]
//! }
//! ```
//!
//! `schema` and `fixed` are optional; every other field is required and
//! unknown fields are rejected. `direction` is one of `xPos`, `xNeg`, `yPos`,
//! `yNeg` (`yPos` points to larger `y`). `seed` and `maxPropagationSteps` are
//! unsigned 64-bit integers given either as JSON numbers or as decimal
//! strings (JavaScript numbers are exact only below 2^53). Ids, weights,
//! sizes, coordinates and `maxAttempts` are unsigned 32-bit integers.
//!
//! # Response
//!
//! Every response carries `schema` and `status`; valid requests also carry
//! `stats` (`attempts`, `failedAttempts`, `observations`, `propagationSteps`,
//! `removals`).
//!
//! - `{"status": "solved", "width", "height", "tiles": [...]}`: `tiles` is the
//!   complete row-major grid of tile ids, `tiles[y * width + x]`.
//! - `{"status": "contradiction", "cell": {"x", "y"}}`: propagation of the
//!   rules and fixed domains alone proved that no grid exists.
//! - `{"status": "exhausted", "exhaustedBy": "attempts" | "propagationSteps"}`:
//!   the budget ran out; this is not a proof of unsatisfiability.
//! - `{"status": "invalid", "error": {"code", "message"}}`: the request was
//!   malformed (`code` `malformedRequest`) or rejected by the kernel (`code`
//!   names the [`wfc_kernels::WfcInputError`] variant in camelCase).
//!
//! The process exits with 0 for `solved`, `contradiction` and `exhausted`
//! and with 2 for `invalid`.

use serde_json::{Map, Value, json};
use wfc_kernels::{
    Adjacency, Direction, ExhaustedBy, FixedDomain, Limits, Tile, TiledProblem, WfcInputError,
    WfcOutcome, WfcStats, solve,
};

/// The request and response schema identifier.
pub const SCHEMA: &str = "rust-kernels.wfc.simple-tiled.v1";

/// A response document and the process exit code that goes with it.
#[derive(Clone, Debug, PartialEq)]
pub struct Response {
    pub body: Value,
    pub exit_code: i32,
}

/// Parses `input` as a request, solves it and renders the response.
#[must_use]
pub fn respond(input: &str) -> Response {
    let request = match parse_request(input) {
        Ok(request) => request,
        Err(message) => return malformed(&message),
    };
    match solve(&request.problem, request.seed, request.limits) {
        Ok(report) => {
            let mut body = match report.outcome {
                WfcOutcome::Solved(grid) => json!({
                    "status": "solved",
                    "width": grid.width,
                    "height": grid.height,
                    "tiles": grid.tiles,
                }),
                WfcOutcome::Contradiction { x, y } => json!({
                    "status": "contradiction",
                    "cell": { "x": x, "y": y },
                }),
                WfcOutcome::Exhausted(by) => json!({
                    "status": "exhausted",
                    "exhaustedBy": match by {
                        ExhaustedBy::Attempts => "attempts",
                        ExhaustedBy::PropagationSteps => "propagationSteps",
                    },
                }),
            };
            body["schema"] = json!(SCHEMA);
            body["stats"] = stats(report.stats);
            Response { body, exit_code: 0 }
        }
        Err(error) => invalid(error_code(&error), &error.to_string()),
    }
}

/// The `invalid` response for a request that could not be read or parsed.
#[must_use]
pub fn malformed(message: &str) -> Response {
    invalid("malformedRequest", message)
}

fn invalid(code: &str, message: &str) -> Response {
    Response {
        body: json!({
            "schema": SCHEMA,
            "status": "invalid",
            "error": { "code": code, "message": message },
        }),
        exit_code: 2,
    }
}

fn stats(stats: WfcStats) -> Value {
    json!({
        "attempts": stats.attempts,
        "failedAttempts": stats.failed_attempts,
        "observations": stats.observations,
        "propagationSteps": stats.propagation_steps,
        "removals": stats.removals,
    })
}

fn error_code(error: &WfcInputError) -> &'static str {
    match error {
        WfcInputError::EmptyGrid { .. } => "emptyGrid",
        WfcInputError::GridTooLarge { .. } => "gridTooLarge",
        WfcInputError::NoTiles => "noTiles",
        WfcInputError::TooManyTiles { .. } => "tooManyTiles",
        WfcInputError::ZeroWeight { .. } => "zeroWeight",
        WfcInputError::DuplicateTile { .. } => "duplicateTile",
        WfcInputError::UnknownTileInRule { .. } => "unknownTileInRule",
        WfcInputError::FixedCellOutOfBounds { .. } => "fixedCellOutOfBounds",
        WfcInputError::DuplicateFixedCell { .. } => "duplicateFixedCell",
        WfcInputError::EmptyFixedDomain { .. } => "emptyFixedDomain",
        WfcInputError::UnknownTileInFixedDomain { .. } => "unknownTileInFixedDomain",
        WfcInputError::ZeroAttempts => "zeroAttempts",
    }
}

struct Request {
    problem: TiledProblem,
    seed: u64,
    limits: Limits,
}

type Fields<'a> = &'a Map<String, Value>;

fn parse_request(input: &str) -> Result<Request, String> {
    let value: Value =
        serde_json::from_str(input).map_err(|error| format!("request is not JSON: {error}"))?;
    let root = object(&value, "request")?;
    only_keys(
        root,
        "request",
        &[
            "schema",
            "width",
            "height",
            "seed",
            "limits",
            "tiles",
            "adjacency",
            "fixed",
        ],
    )?;
    if let Some(schema) = root.get("schema")
        && schema.as_str() != Some(SCHEMA)
    {
        return Err(format!("schema must be \"{SCHEMA}\""));
    }

    let limits_value = required(root, "limits", "request")?;
    let limits_fields = object(limits_value, "limits")?;
    only_keys(
        limits_fields,
        "limits",
        &["maxAttempts", "maxPropagationSteps"],
    )?;
    let limits = Limits {
        max_attempts: u32_field(limits_fields, "maxAttempts", "limits")?,
        max_propagation_steps: u64_field(limits_fields, "maxPropagationSteps", "limits")?,
    };

    let tiles = array(required(root, "tiles", "request")?, "tiles")?
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let path = format!("tiles[{index}]");
            let fields = object(value, &path)?;
            only_keys(fields, &path, &["id", "weight"])?;
            Ok(Tile {
                id: u32_field(fields, "id", &path)?,
                weight: u32_field(fields, "weight", &path)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    let adjacency = array(required(root, "adjacency", "request")?, "adjacency")?
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let path = format!("adjacency[{index}]");
            let fields = object(value, &path)?;
            only_keys(fields, &path, &["from", "direction", "to"])?;
            Ok(Adjacency {
                from: u32_field(fields, "from", &path)?,
                direction: direction(required(fields, "direction", &path)?, &path)?,
                to: u32_field(fields, "to", &path)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    let fixed = match root.get("fixed") {
        None => Vec::new(),
        Some(value) => array(value, "fixed")?
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let path = format!("fixed[{index}]");
                let fields = object(value, &path)?;
                only_keys(fields, &path, &["x", "y", "tiles"])?;
                let tiles_path = format!("{path}.tiles");
                Ok(FixedDomain {
                    x: u32_field(fields, "x", &path)?,
                    y: u32_field(fields, "y", &path)?,
                    tiles: array(required(fields, "tiles", &path)?, &tiles_path)?
                        .iter()
                        .enumerate()
                        .map(|(i, id)| to_u32(id, &format!("{tiles_path}[{i}]")))
                        .collect::<Result<Vec<_>, String>>()?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?,
    };

    Ok(Request {
        problem: TiledProblem {
            width: u32_field(root, "width", "request")?,
            height: u32_field(root, "height", "request")?,
            tiles,
            adjacency,
            fixed,
        },
        seed: u64_field(root, "seed", "request")?,
        limits,
    })
}

fn object<'a>(value: &'a Value, path: &str) -> Result<Fields<'a>, String> {
    value
        .as_object()
        .ok_or_else(|| format!("{path} must be an object"))
}

fn array<'a>(value: &'a Value, path: &str) -> Result<&'a Vec<Value>, String> {
    value
        .as_array()
        .ok_or_else(|| format!("{path} must be an array"))
}

fn only_keys(fields: Fields<'_>, path: &str, allowed: &[&str]) -> Result<(), String> {
    match fields.keys().find(|key| !allowed.contains(&key.as_str())) {
        Some(key) => Err(format!("{path} has unknown field \"{key}\"")),
        None => Ok(()),
    }
}

fn required<'a>(fields: Fields<'a>, key: &str, path: &str) -> Result<&'a Value, String> {
    fields
        .get(key)
        .ok_or_else(|| format!("{path}.{key} is required"))
}

fn to_u32(value: &Value, path: &str) -> Result<u32, String> {
    value
        .as_u64()
        .and_then(|number| u32::try_from(number).ok())
        .ok_or_else(|| format!("{path} must be an unsigned 32-bit integer"))
}

fn u32_field(fields: Fields<'_>, key: &str, path: &str) -> Result<u32, String> {
    to_u32(required(fields, key, path)?, &format!("{path}.{key}"))
}

fn u64_field(fields: Fields<'_>, key: &str, path: &str) -> Result<u64, String> {
    let value = required(fields, key, path)?;
    value
        .as_u64()
        .or_else(|| value.as_str().and_then(|text| text.parse().ok()))
        .ok_or_else(|| {
            format!("{path}.{key} must be an unsigned 64-bit integer or a decimal string")
        })
}

fn direction(value: &Value, path: &str) -> Result<Direction, String> {
    match value.as_str() {
        Some("xPos") => Ok(Direction::XPos),
        Some("xNeg") => Ok(Direction::XNeg),
        Some("yPos") => Ok(Direction::YPos),
        Some("yNeg") => Ok(Direction::YNeg),
        _ => Err(format!(
            "{path}.direction must be \"xPos\", \"xNeg\", \"yPos\" or \"yNeg\""
        )),
    }
}
