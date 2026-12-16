//! Execute potentially aborting stack regressions in an isolated subprocess.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration tests are not production code; a panic is the intended failure report"
)]

use graph_kernels::{CycleDetected, strongly_connected_components, topological_sort};

#[test]
fn boundary_scc_deep_graph_fits_small_thread_stack() {
    const MARKER: &str = "RUST_KERNELS_DEEP_SCC_CHILD";
    if std::env::var_os(MARKER).is_some() {
        std::thread::Builder::new()
            .stack_size(64 * 1024)
            .spawn(|| {
                const N: usize = 20_000;
                let chain =
                    strongly_connected_components([0_usize], |&v| (v + 1 < N).then_some(v + 1));
                assert_eq!(chain.len(), N);
                for (v, component) in chain.iter().enumerate() {
                    assert_eq!(component, &[v]);
                }
                let cycle = strongly_connected_components([0_usize], |&v| [(v + 1) % N]);
                assert_eq!(cycle, vec![(0..N).collect::<Vec<_>>()]);
            })
            .unwrap()
            .join()
            .unwrap();
        println!("DEEP_SCC_OK nodes=20000 chain_and_cycle");
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "boundary_scc_deep_graph_fits_small_thread_stack",
            "--nocapture",
        ])
        .env(MARKER, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "deep SCC child failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("DEEP_SCC_OK nodes=20000 chain_and_cycle")
    );
}

#[test]
fn boundary_scc_ordinary_control() {
    let actual = strongly_connected_components([0_usize], |&v| match v {
        0 => vec![1],
        1 => vec![0, 2],
        _ => vec![],
    });
    assert_eq!(actual, vec![vec![0, 1], vec![2]]);
}

#[test]
fn scc_and_topological_sort_match_reachability_oracle_for_all_four_vertex_graphs() {
    const N: usize = 4;
    // All 4096 directed graphs without self-edges; a separate case covers
    // self-loops and parallel edges. Floyd closure is independent of Tarjan.
    for mask in 0_u32..(1 << 12) {
        let mut graph = vec![Vec::new(); N];
        let mut bit = 0;
        for (a, edges) in graph.iter_mut().enumerate() {
            for b in 0..N {
                if a != b {
                    if mask & (1 << bit) != 0 {
                        edges.push(b);
                    }
                    bit += 1;
                }
            }
        }
        let mut reach = [[false; N]; N];
        for (a, edges) in graph.iter().enumerate() {
            reach[a][a] = true;
            for &b in edges {
                reach[a][b] = true;
            }
        }
        for via in 0..N {
            for a in 0..N {
                for b in 0..N {
                    reach[a][b] |= reach[a][via] && reach[via][b];
                }
            }
        }
        // A directed edge closes a cycle exactly when its target reaches its source.
        let cyclic = graph
            .iter()
            .enumerate()
            .any(|(a, edges)| edges.iter().any(|&b| reach[b][a]));
        let sorted = topological_sort(0..N, |&v| graph[v].iter().copied());
        if cyclic {
            assert_eq!(sorted, Err(CycleDetected), "graph={graph:?}");
        } else {
            let order = sorted.unwrap();
            let mut permutation = order.clone();
            permutation.sort_unstable();
            assert_eq!(permutation, [0, 1, 2, 3]);
            for (i, &v) in order.iter().enumerate() {
                assert!(order[..i].iter().all(|&u| !reach[v][u]), "graph={graph:?}");
            }
        }
        let mut assigned = [false; N];
        let mut expected = Vec::new();
        for a in 0..N {
            if assigned[a] {
                continue;
            }
            let component = (0..N)
                .filter(|&b| reach[a][b] && reach[b][a])
                .collect::<Vec<_>>();
            for &b in &component {
                assigned[b] = true;
            }
            expected.push(component);
        }
        assert_eq!(
            strongly_connected_components(0..N, |&v| graph[v].iter().copied()),
            expected,
            "graph={graph:?}"
        );
    }
}

#[test]
fn scc_keeps_seed_order_parallel_edges_and_finished_component_boundaries() {
    let graph = [vec![0, 1, 1], vec![0, 2], vec![2], vec![0, 4], vec![3]];
    // Visiting a previously completed SCC must not merge it with a later SCC.
    let actual = strongly_connected_components([2, 3, 0, 3], |&v| graph[v].iter().copied());
    assert_eq!(actual, vec![vec![2], vec![3, 4], vec![0, 1]]);
    let empty = strongly_connected_components(std::iter::empty::<usize>(), |_| std::iter::empty());
    assert!(empty.is_empty());
}

#[test]
fn shortest_paths_match_all_simple_routes_on_three_vertices() {
    // Each directed edge is absent, free, or costs two. A cheapest simple
    // path is either direct or visits the only other vertex.
    for mut encoding in 0..3_usize.pow(6) {
        let mut edges = [[None; 3]; 3];
        for (i, row) in edges.iter_mut().enumerate() {
            for (j, edge) in row.iter_mut().enumerate() {
                if i != j {
                    *edge = [None, Some(0_u64), Some(2)][encoding % 3];
                    encoding /= 3;
                }
            }
        }
        let neighbors = |&v: &usize| {
            edges[v]
                .into_iter()
                .enumerate()
                .filter_map(|(i, w)| w.map(|cost| (i, cost)))
        };
        let cost = |start: usize| {
            let via = 1 - start;
            let indirect = edges[start][via].zip(edges[via][2]).map(|(a, b)| a + b);
            edges[start][2].into_iter().chain(indirect).min()
        };
        let heuristic = |&v: &usize| if v == 2 { 0 } else { cost(v).unwrap_or(0) };
        for path in [
            graph_kernels::dijkstra(0, |&v| v == 2, neighbors),
            graph_kernels::astar(0, |&v| v == 2, neighbors, heuristic),
        ] {
            assert_eq!(path.as_ref().map(|p| p.cost), cost(0), "{edges:?}");
            if let Some(path) = path {
                assert_eq!(path.nodes.first(), Some(&0));
                assert_eq!(path.nodes.last(), Some(&2));
                assert_eq!(
                    path.nodes
                        .windows(2)
                        .map(|p| edges[p[0]][p[1]])
                        .sum::<Option<u64>>(),
                    Some(path.cost)
                );
            }
        }
    }
}

#[test]
fn page_rank_matches_stationary_distribution_with_parallel_and_dangling_links() {
    // At damping 1/2, node 0 sends two of three links to itself and node 1
    // dangles. Its fixed point satisfies x = 1/4 + x/3 + (1-x)/4.
    for seeds in [[0, 1], [1, 0]] {
        let rank = graph_kernels::page_rank(
            seeds,
            |&v| if v == 0 { vec![0, 0, 1] } else { vec![] },
            graph_kernels::PageRankConfig {
                damping: 0.5,
                tolerance: 1e-13,
                max_iterations: 32,
            },
        )
        .unwrap();
        assert!(rank.converged);
        assert_eq!(rank.scores.len(), 2);
        for ((node, value), expected_node) in rank.scores.into_iter().zip(seeds) {
            assert_eq!(node, expected_node);
            let numerator = if node == 0 { 6.0 } else { 5.0 };
            assert!((value - numerator / 11.0).abs() < 1e-12);
        }
    }
}
