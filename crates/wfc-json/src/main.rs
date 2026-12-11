//! `wfc-simple-tiled`: one JSON request on stdin, one JSON response on
//! stdout. See the `rust_kernels_wfc_json` crate documentation for the schema.

use std::io::{Read, Write};

fn main() {
    let mut input = String::new();
    let response = match std::io::stdin().read_to_string(&mut input) {
        Ok(_) => rust_kernels_wfc_json::respond(&input),
        Err(error) => rust_kernels_wfc_json::malformed(&format!("cannot read stdin: {error}")),
    };
    let mut stdout = std::io::stdout().lock();
    if writeln!(stdout, "{}", response.body).is_err() {
        std::process::exit(1);
    }
    std::process::exit(response.exit_code);
}
