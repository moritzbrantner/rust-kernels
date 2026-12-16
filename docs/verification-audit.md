# Kernel verification audit, 2026-12-16

[Issue 267](https://github.com/moritzbrantner/rust-kernels/issues/267) started from `6caa455`. The review covered the 71 rows in the root matrix and 21 fragments, including source ownership, unit and integration tests, Cargo benches, performance contracts and profiler scenarios. PageRank shared a source with SCC and topological sort but had no row. The [matrix](../verification-matrix.json) and [fragments](../verification-matrix.d) now cover 72 families. The validator checks source inventory and schema. Evidence judgments below come from the individual tests and workloads.

## Correctness first

| Priority and families | Evidence and decision |
| --- | --- |
| High — Morton, spatial hash, AABB and pairs | A coordinated axis swap can pass round trips. Check both directions against a digit stream, signed cell boundaries against integer division, and closed boxes against lattice sets. The existing pair test checks canonical order. Compact hash mixing and box area/expansion still rely on examples. Add external vectors if a consumer requires persisted bucket identity. |
| High — naive, grid, sweep, static, dynamic and wide BVHs, static trace, octree | Keep naive detection as the pair oracle. Existing axis, cell size, order, update, enclosure and trace fixtures cover different subsets. Added retained static parity, dynamic lifecycle, wide input reversal, full removal, and parallel padded faces with one-ULP misses. A shared generated motion sequence across all applicable adapters would extend the partial rows. Compare hit sets where traversal order is unspecified. |
| High — collections | The arena already models live and stale keys through all 4096 six-operation sequences. Queue, LRU, ring, bit set, sparse set/map, Fenwick and union-find have scan, standard collection or connectivity models. Tightened queue slot reuse and out-of-universe bit rejection. No storage change warranted. |
| High — shortest paths, topology, PageRank | Dijkstra delegates to A*. Added simple-route enumeration over 729 weighted digraphs including free edges and unreachable goals. Extended the SCC closure oracle to validate cycle detection and every returned ordering over 4096 digraphs. PageRank now checks a solved two-node distribution with parallel links, a dangling node and reversed seeds. Traversal, spanning forest, flow, matching and assignment retain exhaustive or independent graph references. |
| High — halfspace, vector math, planar GJK, GJK trace | Added discrete first touch, translation, endpoint exchange, sphere collapse and a triple-product identity. Existing scaled planar cases, OBB/SAT trace parity and prefix replay close stale property gaps. Arbitrary oblique planes and independent vector normalization across extreme magnitudes remain useful extensions. |
| High follow-up — analytical overlap, OBB SAT, support maps, separated segment/hull, fixed primitives and experimental ellipsoid | Axis-aligned reductions, support extrema, cube witnesses, capsule minimization and sampled surfaces cover restricted shapes. Keep partial. Prioritize an independent convex-distance reference for skew hulls and near-tangent transformed pairs. Compare witnesses and documented inconclusive outcomes before changing tolerances. |
| Retain — other geometry | GJK intersection and distance, both EPA families, primitive distances, polygon decomposition, QuickHull, mesh and heightfield have analytic, SAT, exhaustive or unpruned references plus scale, symmetry or ordering tests. Ray, triangle and sphere time-of-impact tests cover face, plane-area and quadratic references. A new mesh test checks both windings at the exact box margin and one representable step beyond it. No new algorithm defect established. |
| Retain — search, statistics, hashing, noise, placement, similarity, texture and WFC | Sorted outputs and standard sets, batch statistics, golden hash/key vectors, reference noise samplers, brute-force spatial neighborhoods, edit matrices, analytic textures and exhaustive tile assignments remain appropriate. Bloom membership uses no false negatives. Fingerprint estimates and stochastic fixtures need seeded statistical checks. Avoid requiring exact agreement with a different estimator. |

Integer and dyadic fixtures make boundary expectations independent of decimal rounding. PageRank uses a residual tolerance. The local run covers Linux x86-64 only. Repeat extreme-scale geometry and seeded noise cases on another architecture before claiming cross-platform equivalence.

## Efficiency and scope

| Priority and families | Evidence and disposition |
| --- | --- |
| Medium — broad phases and wide BVH | Divan `dynamic_pairs` now times grid, sweep and static snapshots on the same clustered inputs after naive parity checks. Retained dynamic queries exclude construction. Wide node budgets apply to separated grids with a single hit. A full-range query must visit every node. Dense scenes can legitimately require quadratic output. Trace construction is diagnostic and has no dedicated timing workload. |
| Medium — collections | Existing queue comparison, LRU hash and Fenwick addition counts remain useful. New allocation checks cover ring wraparound, arena reuse, bit updates, warmed sparse keys, cache hits and union/find. Divan `collection_updates` adds four batch workloads. Follow up with heap repair comparisons, sparse growth by maximum key and parent hops before and after compression. Allocation counts alone cannot prove these bounds. |
| Medium — graphs | Criterion `shortest_path` now includes A* on the same wide chain. Reconstruction has a clone budget and Tarjan has edge counts. Add branching graphs with stale frontier entries, BFS/DFS neighbor calls, topological edge visits, PageRank edge visits per iteration and Kruskal comparisons if profiling identifies these costs. Flow, matching and assignment already check work. |
| Medium — geometry | Triangle rays already check zero allocations. Mesh, terrain, polygon, hull, GJK and planar EPA have bounded work or storage checks. Segment/hull counters need a scaling series. Distance GJK and 3D EPA need representative convergence fixtures before adopting iteration ceilings. Planar extrusion and trace replay share the GJK solver. Defer separate timings until adapter overhead matters. |
| Medium — similarity, point processes, texture and WFC | Keep bounded-edit comparisons, warmed storage, BK-tree pruning and solver budget checks. Follow up with rolling-window work, posting-list comparisons, signature length, spatial candidate counts, FFT scratch reuse and WFC propagation scaling. Fingerprints and k-way merge also lack dedicated benches. Vary density and output size separately. |
| Low — fixed-size helpers and remaining workloads | Morton, cell mapping, AABB, math, analytical overlap, halfspace, support and primitive helpers have small fixed inputs or run inside larger workloads. Prefer batch profiles before standalone instruction gates. Lattice and Perlin have Divan cases but lack dedicated allocation checks. Running statistics has merge and boundary benches but no cost budget. Search, noise combinators, simplex and Worley already have work or allocation evidence. |

Only LRU, traversal and search have dedicated runtime profiles. Keep other profiler gaps visible until representative consumer workloads exist. Keep the nine bounded Gungraun sentinels and the existing relative threshold. No new global score or hardware timing gate is justified.

## Reproducing the focused checks

The audit used the workspace lockfile and convention revision `d3f519264c4de4f086d19a1c704de47fba37c5a4`. Run the following alongside the [workspace checks](../AGENTS.md).

```sh
cargo test --locked -p spatial-kernels --test spatial_oracles
cargo test --locked -p graph-kernels --test boundary_regressions
cargo test --locked -p collection-kernels --test allocation_regressions
cargo test --locked -p bvh-kernels --test work_complexity
cargo bench --locked -p bvh-kernels --bench dynamic_pairs
cargo bench --locked -p collection-kernels --bench collection_updates
cargo bench --locked -p graph-kernels --bench shortest_path
PERF_BASE_SHA=6caa455 bash scripts/benchmark-smoke.sh
```

All nine instruction counts matched the base. These sentinels cover search and geometry. The new collection and broad-phase timings are developer measurements.

## Mutation evidence

The [December 13 scheduled run](https://github.com/moritzbrantner/rust-kernels/actions/runs/49140772171) stopped on runner shutdown. Its log reported 230 missed BVH mutations, 27 trace mutations and six collection mutations. There was no complete artifact. The December 6 failed-job log was unavailable. No conclusion about later crates follows from this partial run.

- Dynamic statistics, static pair output, padded slab boundaries, wide visit counts, trace accounting, queue reuse and bit padding have observable consequences. Added focused assertions.
- A temporary copy with five injected faults failed the intended tests for an exclusive padded face, a multiplied trace counter, disabled queue reuse, unchecked padding and coordinated Morton axis reversal. The original Morton round trip still passed.
- Queue tie comparison with `<=` behaves like `<` for distinct insertion numbers before saturation. Equality on zero predicted motion can leave bounds unchanged. Avoid tests that freeze arbitrary split choices or private tree layouts. Assess split-cost survivors with traversal budgets. Diagnostic labels and error formatting have lower priority.
- Timed-out traversal mutations are inconclusive. Unviable mutations fail to build and cannot establish a test gap. Preserve separate outcomes and shard the slow baseline by crate if runner interruptions continue. A complete mutation rerun remains outstanding.
