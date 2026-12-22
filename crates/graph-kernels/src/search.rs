use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::{BinaryHeap, HashMap};
use std::hash::Hash;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Path<N> {
    pub cost: u64,
    pub nodes: Vec<N>,
}

struct QueueEntry {
    estimated_total: u64,
    cost: u64,
    sequence: u64,
    /// The node's index in `reached`.
    index: usize,
}

impl PartialEq for QueueEntry {
    fn eq(&self, other: &Self) -> bool {
        self.estimated_total == other.estimated_total
            && self.cost == other.cost
            && self.sequence == other.sequence
    }
}

impl Eq for QueueEntry {}

impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .estimated_total
            .cmp(&self.estimated_total)
            .then_with(|| other.cost.cmp(&self.cost))
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A node reached by the search, with the cheapest known way to it.
struct Reached<N> {
    node: N,
    cost: u64,
    /// Index of the node before it; `None` for the start.
    previous: Option<usize>,
}

/// Finds a minimum-cost path over non-negative integer edge costs.
///
/// The graph stays external to this kernel: `neighbors` yields outgoing
/// `(node, cost)` edges for the requested node. Paths whose accumulated cost
/// cannot be represented by `u64` are ignored.
pub fn dijkstra<N, I, Goal, Neighbors>(
    start: N,
    is_goal: Goal,
    neighbors: Neighbors,
) -> Option<Path<N>>
where
    N: Clone + Eq + Hash,
    I: IntoIterator<Item = (N, u64)>,
    Goal: FnMut(&N) -> bool,
    Neighbors: FnMut(&N) -> I,
{
    astar(start, is_goal, neighbors, |_: &N| 0)
}

/// Finds a minimum-cost path using an admissible heuristic.
///
/// `heuristic` must not overestimate the remaining cost and should return zero
/// for goal nodes. Neighbor iteration order is used as a deterministic
/// tie-breaker when multiple frontier entries have equal priority.
pub fn astar<N, I, Goal, Neighbors, Heuristic>(
    start: N,
    mut is_goal: Goal,
    mut neighbors: Neighbors,
    mut heuristic: Heuristic,
) -> Option<Path<N>>
where
    N: Clone + Eq + Hash,
    I: IntoIterator<Item = (N, u64)>,
    Goal: FnMut(&N) -> bool,
    Neighbors: FnMut(&N) -> I,
    Heuristic: FnMut(&N) -> u64,
{
    let mut frontier = BinaryHeap::new();
    // Every node reached so far, and each one's index in `reached`. The frontier holds indices,
    // so only a relaxed edge hashes a node, once.
    let mut reached = Vec::new();
    let mut indices = HashMap::new();
    let mut sequence = 0_u64;

    let start_estimate = heuristic(&start);
    indices.insert(start.clone(), 0_usize);
    reached.push(Reached {
        node: start,
        cost: 0,
        previous: None,
    });
    frontier.push(QueueEntry {
        estimated_total: start_estimate,
        cost: 0,
        sequence,
        index: 0,
    });

    while let Some(entry) = frontier.pop() {
        let current = &reached[entry.index];
        if current.cost != entry.cost {
            continue;
        }

        if is_goal(&current.node) {
            return Some(reconstruct_path(&reached, entry.index));
        }

        for (next, edge_cost) in neighbors(&current.node) {
            let Some(cost) = entry.cost.checked_add(edge_cost) else {
                continue;
            };

            let previous = Some(entry.index);
            let index = match indices.entry(next) {
                Entry::Occupied(known) => {
                    let index = *known.get();
                    let known = &mut reached[index];
                    if known.cost <= cost {
                        continue;
                    }
                    known.cost = cost;
                    known.previous = previous;
                    index
                }
                Entry::Vacant(unknown) => {
                    let index = reached.len();
                    reached.push(Reached {
                        node: unknown.key().clone(),
                        cost,
                        previous,
                    });
                    unknown.insert(index);
                    index
                }
            };
            sequence = sequence.wrapping_add(1);
            frontier.push(QueueEntry {
                estimated_total: cost.saturating_add(heuristic(&reached[index].node)),
                cost,
                sequence,
                index,
            });
        }
    }

    None
}

/// The path to `reached[goal]`, following each node's predecessor back to the start.
fn reconstruct_path<N: Clone>(reached: &[Reached<N>], goal: usize) -> Path<N> {
    let mut nodes = Vec::new();
    let mut current = Some(goal);
    while let Some(index) = current {
        nodes.push(reached[index].node.clone());
        current = reached[index].previous;
    }
    nodes.reverse();
    Path {
        cost: reached[goal].cost,
        nodes,
    }
}

#[cfg(test)]
mod tests {
    use std::hash::{Hash, Hasher};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{Path, astar, dijkstra};

    static CLONE_COUNT: AtomicUsize = AtomicUsize::new(0);

    #[derive(Debug)]
    struct CountedNode {
        id: usize,
    }

    impl CountedNode {
        const fn new(id: usize) -> Self {
            Self { id }
        }
    }

    impl Clone for CountedNode {
        fn clone(&self) -> Self {
            CLONE_COUNT.fetch_add(1, Ordering::Relaxed);
            Self::new(self.id)
        }
    }

    impl PartialEq for CountedNode {
        fn eq(&self, other: &Self) -> bool {
            self.id == other.id
        }
    }

    impl Eq for CountedNode {}

    impl Hash for CountedNode {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.id.hash(state);
        }
    }

    fn neighbors(node: &char) -> Vec<(char, u64)> {
        match node {
            'A' => vec![('B', 4), ('C', 2)],
            'B' => vec![('D', 5)],
            'C' => vec![('B', 1), ('D', 8)],
            _ => Vec::new(),
        }
    }

    #[test]
    fn dijkstra_finds_the_minimum_cost_path() {
        assert_eq!(
            dijkstra('A', |node| *node == 'D', neighbors),
            Some(Path {
                cost: 8,
                nodes: vec!['A', 'C', 'B', 'D'],
            })
        );
    }

    #[test]
    fn astar_matches_dijkstra_with_an_admissible_heuristic() {
        let expected = dijkstra('A', |node| *node == 'D', neighbors);
        let actual = astar(
            'A',
            |node| *node == 'D',
            neighbors,
            |node| match node {
                'A' => 6,
                'B' => 5,
                'C' => 6,
                'D' => 0,
                _ => 0,
            },
        );

        assert_eq!(actual, expected);
    }

    #[test]
    fn a_search_clones_each_reached_node_once_and_each_path_node_once() {
        const NODE_COUNT: usize = 64;

        CLONE_COUNT.store(0, Ordering::Relaxed);
        let path = dijkstra(
            CountedNode::new(0),
            |node| node.id == NODE_COUNT - 1,
            |node| [(CountedNode::new(node.id + 1), 1)],
        )
        .expect("chain endpoint is reachable");

        assert_eq!(CLONE_COUNT.load(Ordering::Relaxed), 2 * NODE_COUNT);
        assert_eq!(path.cost, NODE_COUNT as u64 - 1);
        assert_eq!(
            path.nodes.iter().map(|node| node.id).collect::<Vec<_>>(),
            (0..NODE_COUNT).collect::<Vec<_>>()
        );
    }

    #[test]
    fn returns_none_when_the_goal_is_unreachable() {
        assert_eq!(dijkstra('A', |node| *node == 'Z', neighbors), None);
    }

    #[test]
    fn ignores_paths_that_overflow_the_cost_type() {
        let neighbors = |node: &char| match node {
            'A' => vec![('B', u64::MAX), ('C', 5)],
            'B' => vec![('C', 1)],
            _ => Vec::new(),
        };

        assert_eq!(
            dijkstra('A', |node| *node == 'C', neighbors),
            Some(Path {
                cost: 5,
                nodes: vec!['A', 'C'],
            })
        );
    }
}
