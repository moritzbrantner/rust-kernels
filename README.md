# rust-kernels

Reusable, independently testable and benchmarkable Rust algorithms and data structures.

The repository starts with spatial/collision kernels and expands into small general-purpose kernels that can be reused across projects. Algorithms stay composable and dependency-light; applications and visualization belong in consumers such as `collision-lab`.

## Current kernels

### Spatial

`spatial-kernels` contains:

- `Aabb` and stable `ColliderId`/`Pair` primitives
- `SpatialHash3D` and `CellCoord3` for deterministic world-to-cell mapping and stable compact cell hashes
- 2D and 3D Morton/Z-order encode/decode kernels for compact integer spatial keys
- `NaiveBroadPhase`, an intentionally O(n²) correctness oracle
- `UniformGridBroadPhase`, a sparse 3D grid built on the same public spatial-hash cell mapping
- deterministic sorted pair output and instrumentation for AABB-test counts
- differential tests proving the grid produces the same overlapping pairs as the naive oracle across several cell sizes

`bvh-kernels` adds:

- `StaticBvh`, an immutable median-split bounding-volume hierarchy
- deterministic AABB queries
- `StaticBvhBroadPhase`, differential-tested against `NaiveBroadPhase`
- `WideBvh`, a four-wide copy of a `DynamicAabbTree` (O(n)) for leaves that rarely change: one node visit is a four-lane slab or overlap test, so segment and box queries visit about `log4 n` nodes

`geometry-kernels` supplies analytical relations, OBB/SAT, GJK, planar/3D EPA, distance-normalized ray queries, bounded sphere time-of-impact, and reusable f64 sphere/box/capsule/wedge contact + fixed-orientation sweep kernels. `octree-kernels` provides conservative hierarchical broad-phase detection; `spatial-kernels` also supplies sweep-and-prune and `bvh-kernels` has dynamic trees. Triangle/mesh rays and general convex continuous collision remain separate future work. See [the ray and CCD guide](docs/ray-and-ccd.md) [uniform primitive volume products](docs/primitive-volume.md), [submerged volume below a plane](docs/submerged-volume.md), [capsule intersection normals](docs/capsule-contact-normals.md), the [experimental ellipsoid primitive](docs/ellipsoid-primitive.md), and the [experimental tetrahedron/octahedron swept SAT](docs/platonic-swept-sat.md). The [capsule row acceptance](docs/capsule-row-acceptance.md) records independent reference and bounded-work coverage. [Retained f64 heightfields](docs/heightfield-surface.md) provide bounded vertical surface queries with stable triangle identity and prepared normals. [2D polygon triangulation and convex decomposition](docs/polygon2.md) preprocess simple collision polygons with explicit winding, duplicate and collinearity contracts.

### Collections

`collection-kernels` contains:

- `UnionFind`, using path compression and union by size with deterministic tie-breaking and connectivity checks against a traversal oracle
- `RingBuffer`, a fixed-capacity FIFO buffer that does not reallocate after construction
- `SparseSet`, the sparse/dense integer-key set primitive commonly used for fast membership and ECS-style storage
- `SparseMap<T>`, the value-bearing sparse/dense map primitive for ECS-style typed component storage and other integer-key workloads
- `BitSet`, a packed fixed-universe set with efficient set-bit iteration
- `GenerationalArena`, O(1) slot storage with stale-handle rejection and deterministic live-entry iteration
- `FenwickTree`, compact O(log n) additive point updates with half-open prefix/range-sum queries
- `LruCache`, a fixed-capacity O(1)-expected least-recently-used cache with deterministic recency order
- `AddressablePriorityQueue`, a stable deterministic indexed min-heap with opaque stale-handle rejection and O(log n) priority updates/removals

The collection kernels deliberately stop before lock-free queues or a full ECS framework.

### Graph algorithms

`graph-kernels` keeps graph storage caller-owned through neighbor callbacks or explicit edge lists and currently contains:

- Dijkstra and A* minimum-cost path search, with A* checked against Dijkstra
- breadth-first and depth-first traversal with deterministic neighbor-order semantics
- topological sort with cycle detection
- Tarjan strongly connected components with deterministic normalized output
- deterministic PageRank with bounded convergence, explicit damping/tolerance policy, and dangling-node redistribution
- Kruskal minimum spanning forests, reusing `UnionFind` for connectivity
- `dinic_max_flow`, exact directed flow with per-edge flows and a minimum-cut certificate
- `hopcroft_karp`, bipartite matching with a minimum vertex cover
- `hungarian_assignment`, rectangular signed-integer assignment with primal/dual certificates

Flow and matching augmentation are iterative, including for long paths. Network optimization uses caller-owned dense indices and edge lists; products still own mapping, eligibility, costs and allocation rules. See [the search and network guide](docs/search-and-network-kernels.md) for API contracts and runnable examples.

### Search, selection, and sorting

`search-kernels` contains:

- `quickselect`, an in-place deterministic three-way selection algorithm
- `top_k_smallest`, which combines selection with sorting only the requested result set
- `top_k_by`, stable ranked stream selection without materializing the entire input
- `BloomFilter`, deterministic probabilistic membership over byte-oriented keys using the shared `BitSet` primitive
- stable LSD radix-sort kernels for `u32` and `u64`, checked against Rust's stable sort

Selection and sorting results are checked against simple standard-library oracles. Bloom-filter tests enforce the no-false-negative contract while keeping false-positive behavior explicit.

### Similarity and bounded search

`similarity-kernels` provides exact Levenshtein, sorted-set operations/Jaccard,
k-way merging, shingles/rolling hashes, MinHash/SimHash, Hamming distance,
BK-tree search and single-word byte-oriented Myers distance.
`levenshtein_bounded` returns the exact distance up to a caller-selected limit;
`LevenshteinWorkspace` reuses narrow scratch rows for repeated bounded queries.
Tokenization, normalization, approximate-index policy and ranking remain outside
these kernels.

### Hashing and key derivation

`hash-kernels` is a `no_std`, dependency-free, integer-only module for
counter-based generation: every random decision is a pure function of a key,
integer coordinates or a stable id, and a stream.

- `pcg3d` / `pcg4d` (Jarzynski & Olano 2020), `lowbias32`, `splitmix64` and
  `fmix64`, exactly as published; signed cells enter as two's-complement `u32`
- `derive_key(parent, domain, label)`: a versioned (`rust-kernels.derive_key.v1`),
  length-prefixed 64-bit seed tree, worldgen's `derive_seed` widened to 64 bits
- `stream_key`, `cell_hash2` / `cell_hash3` (128 bits per cell, no period below
  2^32 cells) and `cell_key2` / `cell_key3`; `unit_f32` / `unit_f64` from the top
  24 / 53 bits, never 1.0

`crates/hash-kernels/conformance/hash-v1.json` holds conformance vectors generated
from the Rust reference (`HASH_KERNELS_UPDATE=1 cargo test -p hash-kernels --test
conformance` regenerates them; the test fails while they are stale). WGSL,
TypeScript and Python twins reproduce them bit for bit instead of depending on
Rust at run time. The pcg hashes avalanche fully only over neighbouring inputs,
so consumers take values from the top bits; see the crate documentation.

### Point processes

`point-process-kernels` places 2D points as pure functions of `(key, window)`
over `hash-kernels` cell hashes, so half-open windows that tile a region return
exactly the whole region's set, in any order and at any chunk size:

- `jittered_grid`, `matern_ii` (hard-core thinning), `priority_dart_throwing`
  (bounded-rounds greedy maximal independent set by hashed priority: about 93 %
  of sequential Bridson density with no seam violations; each call evaluates the
  exact `2 * rounds * radius` halo) and the `thomas` / `matern_cluster`
  processes with optional hard-core thinning
- stable `PointId`s (`cell`, `k`), hashed ranks for nested `lod_subset`s, and a
  position density callback for slope, masks and ecological rules
- statistics: nearest-neighbour summaries, close pairs, pair correlation g(r)
  and Ripley's L with translation edge correction, and the periodogram lattice
  peak

Discrete decisions use integer hashes and correctly rounded arithmetic only, so
point sets are bitwise identical on every platform.
`cargo run --release -p point-process-kernels --example placement_report`
reproduces the placement experiment of shader-lab#42.

### Noise

`noise-kernels` provides allocation-free 2D/3D Perlin, 2D/3D/4D Simplex and 2D/3D
Worley (cellular) sampling over a `NoiseLattice`: either the hash-keyed `Lattice`
(`hash-kernels` cell hashes; no period below 2^32 cells, or an explicit integer
period for tileable bakes; `Lattice::octave` keys) or the legacy seeded 256-entry
`Permutation`, whose outputs are unchanged. `value2`/`value3` and
`gradient2`/`gradient3` (fixed gradient sets, quintic fade, no transcendental
functions) take a `Lattice` and have `f32` twins with the operation order of their
WGSL twins (within 2e-6 of `f64`). Worley derives one jittered feature point per
lattice cell (no global RNG) and returns exact `f1`/`f2` Euclidean distances, the
offset to the nearest feature and a stable feature id; the search widens past the
`3^N` neighbourhood only when a farther cell can still matter.

Combinators take a caller-supplied `Sampler2`/`Sampler3` (any `Fn` closure) through
generics, so base fields are monomorphised into the hot loops. `Fractal` validates
an explicit octave/lacunarity/gain schedule once (zero octaves, more than 32,
non-positive or non-finite lacunarity, negative or non-finite gain and overflowing
schedules return `CombinatorError`) and provides normalised fBm, billow and
feedback-free ridged sums in 2D/3D. `PerOctave(|octave, x, y| ...)` gives each
octave its own field (for example its own `Lattice::octave` key) and
`Fractal::with_rotation` rotates each octave further, so octaves stop correlating
along the lattice axes. `DomainWarp` displaces coordinates by
per-axis offset samplers with a validated amplitude, and `Curl` builds 2D
(scalar-potential) and 3D (vector-potential) curl fields with an explicit central
difference epsilon. Terrain composition and world-generation policy remain
consumer-owned.

### Statistics

`statistics-kernels` contains `RunningStats`, a Welford-style streaming accumulator for count, mean, population/sample variance, and standard deviation. Accumulators can be merged without replaying observations, with tests against batch calculations and large-offset fixtures.

`texture-statistics-kernels` measures texture repetition and material identity on
`f32` luminance images (FFTs through `rustfft`): the autocorrelation peak outside
three correlation lengths and the spectral spike share (repetition), the best
normalised cross-correlation of caller-placed probe patches with optional lattice
exclusion (feature recurrence), Welch radial spectra with their log distance and
high-frequency energy ratio, histogram W1 and contrast ratio (identity), and the
seam ratio. It reproduces shader-lab#42's `pcg_lab.py` within 1e-3 and sets no
thresholds: consumers calibrate two-sided bands per material class against
reference realisations.

### Wave Function Collapse

`wfc-kernels` provides `solve`, a deterministic 2D simple-tiled Wave Function
Collapse solver (Gumin's `SimpleTiledModel`) over a finite rectangular grid:

- stable `u32` tile ids with positive integer weights, directional (possibly
  asymmetric) four-direction adjacency rules and optional per-cell fixed domains
  that are applied before observation and never overridden
- minimum-remaining-values observation (ties to the lowest row-major cell),
  integer-weighted sampling from `hash-kernels` SplitMix64 draws keyed by
  `stream_key(seed, attempt)`, and AC-3 propagation to a fixpoint over the shared
  `collection-kernels` `BitSet`
- explicit `Limits` (attempts and propagation steps) with deterministic restarts
  and no backtracking; the outcome is `Solved` (a complete, checked-compatible
  grid), `Contradiction` (proved by propagation before any random choice) or
  `Exhausted` (budget, not a proof), and invalid input is a `WfcInputError`
- `WfcStats` work counters: attempts, failed attempts, observations,
  propagation steps and removals

Results do not depend on input ordering of tiles, rules or fixed domains. Tile
meaning, connectivity and rendering stay with consumers. Tests compare the solver
with an independent brute-force enumerator; `cargo bench -p wfc-kernels` measures
representative grid sizes.

Processes outside Rust (for example Bun/Node) can call the solver through the
`wfc-simple-tiled` JSON adapter in `crates/wfc-json`: one request object on
stdin, one response line on stdout, exit code 0 for `solved`, `contradiction`
and `exhausted`, 2 for `invalid`. The schema is documented in the
`rust-kernels-wfc-json` crate.

```bash
cargo build --release -p rust-kernels-wfc-json
echo '{"width":2,"height":2,"seed":7,
  "limits":{"maxAttempts":16,"maxPropagationSteps":100000},
  "tiles":[{"id":10,"weight":1},{"id":20,"weight":1}],
  "adjacency":[{"from":10,"direction":"xPos","to":20},{"from":20,"direction":"xPos","to":10},
               {"from":10,"direction":"yPos","to":20},{"from":20,"direction":"yPos","to":10}],
  "fixed":[{"x":0,"y":0,"tiles":[10]}]}' | target/release/wfc-simple-tiled
# {"height":2,"schema":"rust-kernels.wfc.simple-tiled.v1","stats":{"attempts":1,"failedAttempts":0,
#  "observations":0,"propagationSteps":14,"removals":3},"status":"solved","tiles":[10,20,20,10],"width":2}
```

## Consuming

Consumers depend on the workspace crates through Cargo git dependencies pinned to an exact `rev`.

## Development

```bash
python3 scripts/validate_verification_matrix.py
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
```

Box contact manifolds against retained convex hulls: [API and geometry contract](docs/box-hull-contact.md).
