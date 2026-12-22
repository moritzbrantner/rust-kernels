#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "benchmarks are not production code; a panic is the intended failure report"
)]

use std::hash::{Hash, Hasher};

use criterion::{Criterion, criterion_group, criterion_main};
use graph_kernels::{astar, dijkstra};
use std::hint::black_box;

const NODES: u32 = 4_096;

#[derive(Clone, Eq, PartialEq)]
struct WideNode {
    id: u32,
    payload: [u8; 128],
}

impl WideNode {
    fn new(id: u32) -> Self {
        Self {
            id,
            payload: [id as u8; 128],
        }
    }
}

impl Hash for WideNode {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

fn neighbors(node: &WideNode) -> Option<(WideNode, u64)> {
    (node.id + 1 < NODES).then(|| (WideNode::new(node.id + 1), 1))
}

fn dijkstra_wide_chain(c: &mut Criterion) {
    c.bench_function("shortest_path/dijkstra_wide_chain_4096", |b| {
        b.iter(|| {
            let path = dijkstra(WideNode::new(0), |node| node.id == NODES - 1, neighbors)
                .expect("chain endpoint is reachable");
            black_box((path.cost, path.nodes.len()));
        });
    });
}

fn astar_wide_chain(c: &mut Criterion) {
    c.bench_function("shortest_path/astar_wide_chain_4096", |b| {
        b.iter(|| {
            let path = astar(
                WideNode::new(0),
                |node| node.id == NODES - 1,
                neighbors,
                |node| u64::from(NODES - 1 - node.id),
            )
            .expect("chain endpoint is reachable");
            black_box((path.cost, path.nodes.len()));
        });
    });
}

/// Octile A* over a 128 x 128 grid with walls, as game navigation runs it.
fn astar_grid(c: &mut Criterion) {
    const SIZE: i32 = 128;
    let free = |(x, z): (i32, i32)| {
        (0..SIZE).contains(&x)
            && (0..SIZE).contains(&z)
            && (x % 16 != 8 || z % 32 == if x % 32 == 8 { 2 } else { 29 })
    };
    let goal = (SIZE - 1, SIZE - 1);
    c.bench_function("shortest_path/astar_grid_128", |b| {
        b.iter(|| {
            let path = astar(
                (0, 0),
                |&cell| cell == goal,
                |&(x, z)| {
                    [
                        (1, 0, 10),
                        (-1, 0, 10),
                        (0, 1, 10),
                        (0, -1, 10),
                        (1, 1, 14),
                        (1, -1, 14),
                        (-1, 1, 14),
                        (-1, -1, 14),
                    ]
                    .into_iter()
                    .map(move |(dx, dz, cost)| ((x + dx, z + dz), cost))
                    .filter(|&(cell, _)| free(cell))
                    .collect::<Vec<_>>()
                },
                |&(x, z)| {
                    let (dx, dz) = ((goal.0 - x).unsigned_abs(), (goal.1 - z).unsigned_abs());
                    u64::from(10 * dx.max(dz) + 4 * dx.min(dz))
                },
            )
            .expect("the walls have gaps");
            black_box((path.cost, path.nodes.len()));
        });
    });
}

criterion_group!(benches, dijkstra_wide_chain, astar_wide_chain, astar_grid);
criterion_main!(benches);
