//! Cross-language conformance vectors.
//!
//! `conformance/hash-v1.json` is generated from this crate, the Rust
//! reference, and checked here: a change to any hashed output fails until the
//! file is regenerated with `HASH_KERNELS_UPDATE=1 cargo test -p hash-kernels
//! --test conformance` and reviewed. The WGSL (render-engine), TypeScript
//! (asset-tooling) and Python twins test against the same file bit for bit.

use std::fmt::Write as _;
use std::path::PathBuf;

use hash_kernels::{
    GOLDEN_GAMMA, KEY_DERIVATION_TAG, cell_hash2, cell_hash3, derive_key, fmix64, lowbias32, pcg3d,
    pcg4d, splitmix64, stream_key, unit_f32, unit_f64,
};

const CASES: usize = 12;

/// The input stream for the vectors: edge cases first, then SplitMix64 output.
struct Inputs {
    state: u64,
}

impl Inputs {
    fn new(salt: u64) -> Self {
        Self { state: salt }
    }

    fn u64(&mut self) -> u64 {
        let value = splitmix64(self.state);
        self.state = self.state.wrapping_add(GOLDEN_GAMMA);
        value
    }

    fn u32(&mut self) -> u32 {
        (self.u64() >> 32) as u32
    }

    fn i32(&mut self) -> i32 {
        self.u32() as i32
    }
}

const EDGE_U32: [u32; 5] = [0, 1, 0x7fff_ffff, 0x8000_0000, u32::MAX];
const EDGE_U64: [u64; 5] = [0, 1, 0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000, u64::MAX];
const EDGE_I32: [i32; 5] = [0, -1, 1, i32::MIN, i32::MAX];

fn u32s(salt: u64) -> Vec<u32> {
    let mut inputs = Inputs::new(salt);
    let mut values = EDGE_U32.to_vec();
    while values.len() < CASES {
        values.push(inputs.u32());
    }
    values
}

fn u64s(salt: u64) -> Vec<u64> {
    let mut inputs = Inputs::new(salt);
    let mut values = EDGE_U64.to_vec();
    while values.len() < CASES {
        values.push(inputs.u64());
    }
    values
}

fn hex64(value: u64) -> String {
    format!("\"0x{value:016x}\"")
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::from("\"");
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out.push('"');
    out
}

fn list<T: std::fmt::Display>(values: &[T]) -> String {
    let items: Vec<String> = values.iter().map(ToString::to_string).collect();
    format!("[{}]", items.join(", "))
}

fn section(out: &mut String, name: &str, cases: &[(String, String)], last: bool) {
    let _ = writeln!(out, "    \"{name}\": [");
    for (index, (input, output)) in cases.iter().enumerate() {
        let comma = if index + 1 == cases.len() { "" } else { "," };
        let _ = writeln!(out, "      {{ \"in\": {input}, \"out\": {output} }}{comma}");
    }
    let _ = writeln!(out, "    ]{}", if last { "" } else { "," });
}

fn generate() -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"schema\": \"rust-kernels.hash-conformance.v1\",\n");
    out.push_str(
        "  \"generator\": \"HASH_KERNELS_UPDATE=1 cargo test -p hash-kernels --test conformance\",\n",
    );
    let _ = writeln!(
        out,
        "  \"keyDerivationTag\": {},",
        hex_bytes(KEY_DERIVATION_TAG)
    );
    out.push_str("  \"conventions\": [\n");
    for (index, line) in [
        "u32 values are JSON numbers; u64 values are 0x-prefixed, 16-digit lowercase hex strings",
        "byte strings (derive_key domain and label, keyDerivationTag) are lowercase hex",
        "i32 cell coordinates are JSON numbers and enter the hash as their two's-complement u32 bits",
        "unit_f32 and unit_f64 outputs are exact; unit_f32 values are representable as f32",
    ]
    .iter()
    .enumerate()
    {
        let comma = if index == 3 { "" } else { "," };
        let _ = writeln!(out, "    \"{line}\"{comma}");
    }
    out.push_str("  ],\n");
    out.push_str("  \"functions\": {\n");

    let a = u32s(1);
    let b = u32s(2);
    let c = u32s(3);
    let d = u32s(4);
    let pcg3: Vec<_> = (0..CASES)
        .map(|i| {
            let input = [a[i], b[(i + 1) % CASES], c[(i + 2) % CASES]];
            (list(&input), list(&pcg3d(input)))
        })
        .collect();
    section(&mut out, "pcg3d", &pcg3, false);
    let pcg4: Vec<_> = (0..CASES)
        .map(|i| {
            let input = [
                a[i],
                b[(i + 1) % CASES],
                c[(i + 2) % CASES],
                d[(i + 3) % CASES],
            ];
            (list(&input), list(&pcg4d(input)))
        })
        .collect();
    section(&mut out, "pcg4d", &pcg4, false);
    let low: Vec<_> = u32s(5)
        .into_iter()
        .map(|x| (x.to_string(), lowbias32(x).to_string()))
        .collect();
    section(&mut out, "lowbias32", &low, false);
    let split: Vec<_> = u64s(6)
        .into_iter()
        .map(|x| (hex64(x), hex64(splitmix64(x))))
        .collect();
    section(&mut out, "splitmix64", &split, false);
    let fmix: Vec<_> = u64s(7)
        .into_iter()
        .map(|x| (hex64(x), hex64(fmix64(x))))
        .collect();
    section(&mut out, "fmix64", &fmix, false);

    let labels: [(&[u8], &[u8]); CASES] = [
        (b"", b""),
        (b"world", b"greyhaven"),
        (b"ab", b"c"),
        (b"a", b"bc"),
        (b"terrain", b""),
        (b"", b"terrain"),
        (b"scatter", b"tree.oak"),
        (b"ecology", b"\x00\xff"),
        (b"layer", b"0"),
        (b"layer", b"1"),
        ("r\u{e9}gion".as_bytes(), b"nord"),
        (b"placement", b"rocks/talus"),
    ];
    let parents = u64s(8);
    let derive: Vec<_> = labels
        .iter()
        .zip(&parents)
        .map(|((domain, label), &parent)| {
            (
                format!(
                    "{{ \"parent\": {}, \"domain\": {}, \"label\": {} }}",
                    hex64(parent),
                    hex_bytes(domain),
                    hex_bytes(label)
                ),
                hex64(derive_key(parent, domain, label)),
            )
        })
        .collect();
    section(&mut out, "derive_key", &derive, false);

    let keys = u64s(9);
    let streams = u32s(10);
    let streamed: Vec<_> = keys
        .iter()
        .zip(&streams)
        .map(|(&key, &stream)| {
            (
                format!("{{ \"key\": {}, \"stream\": {stream} }}", hex64(key)),
                hex64(stream_key(key, stream)),
            )
        })
        .collect();
    section(&mut out, "stream_key", &streamed, false);

    let mut coords = Inputs::new(11);
    let cells: Vec<(i32, i32, i32)> = (0..CASES)
        .map(|i| {
            if i < EDGE_I32.len() {
                (
                    EDGE_I32[i],
                    EDGE_I32[(i + 1) % EDGE_I32.len()],
                    EDGE_I32[(i + 2) % EDGE_I32.len()],
                )
            } else {
                (coords.i32(), coords.i32() >> 12, coords.i32() >> 20)
            }
        })
        .collect();
    let hash2: Vec<_> = (0..CASES)
        .map(|i| {
            let (ix, iy, _) = cells[i];
            let stream = streams[(i + 1) % CASES] % 16;
            (
                format!(
                    "{{ \"key\": {}, \"ix\": {ix}, \"iy\": {iy}, \"stream\": {stream} }}",
                    hex64(keys[i])
                ),
                list(&cell_hash2(keys[i], ix, iy, stream)),
            )
        })
        .collect();
    section(&mut out, "cell_hash2", &hash2, false);
    let hash3: Vec<_> = (0..CASES)
        .map(|i| {
            let (ix, iy, iz) = cells[i];
            let stream = streams[(i + 2) % CASES] % 16;
            (
                format!(
                    "{{ \"key\": {}, \"ix\": {ix}, \"iy\": {iy}, \"iz\": {iz}, \"stream\": {stream} }}",
                    hex64(keys[i])
                ),
                list(&cell_hash3(keys[i], ix, iy, iz, stream)),
            )
        })
        .collect();
    section(&mut out, "cell_hash3", &hash3, false);

    let unit32: Vec<_> = u32s(12)
        .into_iter()
        .map(|x| (x.to_string(), format!("{:?}", f64::from(unit_f32(x)))))
        .collect();
    section(&mut out, "unit_f32", &unit32, false);
    let unit64: Vec<_> = u64s(13)
        .into_iter()
        .map(|x| (hex64(x), format!("{:?}", unit_f64(x))))
        .collect();
    section(&mut out, "unit_f64", &unit64, true);
    out.push_str("  }\n}\n");
    out
}

#[test]
fn conformance_vectors_match_the_reference() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("conformance/hash-v1.json");
    let generated = generate();
    if std::env::var_os("HASH_KERNELS_UPDATE").is_some() {
        std::fs::write(&path, &generated).unwrap();
        return;
    }
    let checked_in = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        checked_in == generated,
        "{} is stale; regenerate it with HASH_KERNELS_UPDATE=1 cargo test -p hash-kernels --test conformance and review the diff",
        path.display()
    );
}
