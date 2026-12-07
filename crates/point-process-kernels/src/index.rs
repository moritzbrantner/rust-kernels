//! A sorted uniform-grid index over arbitrary points.

/// Points bucketed into square cells of side `cell`, sorted by `(cy, cx)`,
/// with binary-search lookup of a cell's run.
pub(crate) struct GridIndex<'a> {
    points: &'a [[f64; 2]],
    cell: f64,
    /// `(cy, cx, point index)`, sorted.
    entries: Vec<(i64, i64, usize)>,
}

impl<'a> GridIndex<'a> {
    pub(crate) fn new(points: &'a [[f64; 2]], cell: f64) -> Self {
        let mut entries: Vec<(i64, i64, usize)> = points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                (
                    (p[1] / cell).floor() as i64,
                    (p[0] / cell).floor() as i64,
                    i,
                )
            })
            .collect();
        entries.sort_unstable();
        Self {
            points,
            cell,
            entries,
        }
    }

    pub(crate) fn cell_of(&self, p: [f64; 2]) -> (i64, i64) {
        (
            (p[0] / self.cell).floor() as i64,
            (p[1] / self.cell).floor() as i64,
        )
    }

    /// Indices of the points in cell `(cx, cy)`.
    pub(crate) fn cell_points(&self, cx: i64, cy: i64) -> impl Iterator<Item = usize> + '_ {
        let start = self.entries.partition_point(|e| (e.0, e.1) < (cy, cx));
        self.entries[start..]
            .iter()
            .take_while(move |e| e.0 == cy && e.1 == cx)
            .map(|e| e.2)
    }

    /// Calls `f(j, d2)` for every point `j` with squared distance `d2 < r * r`
    /// from `p` (including `p` itself when it is indexed).
    pub(crate) fn for_each_within(&self, p: [f64; 2], r: f64, mut f: impl FnMut(usize, f64)) {
        let reach = (r / self.cell).ceil() as i64;
        let (cx, cy) = self.cell_of(p);
        let r2 = r * r;
        for y in cy - reach..=cy + reach {
            for x in cx - reach..=cx + reach {
                for j in self.cell_points(x, y) {
                    let q = self.points[j];
                    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
                    let d2 = dx * dx + dy * dy;
                    if d2 < r2 {
                        f(j, d2);
                    }
                }
            }
        }
    }

    /// Squared distance from point `i` to its nearest other indexed point,
    /// searching rings of cells outward; `None` with fewer than two points.
    pub(crate) fn nearest_other(&self, i: usize, max_ring: i64) -> Option<f64> {
        let p = self.points[i];
        let (cx, cy) = self.cell_of(p);
        let mut best = f64::INFINITY;
        for ring in 0..=max_ring {
            for y in cy - ring..=cy + ring {
                for x in cx - ring..=cx + ring {
                    if (y - cy).abs() != ring && (x - cx).abs() != ring {
                        continue;
                    }
                    for j in self.cell_points(x, y) {
                        if j == i {
                            continue;
                        }
                        let q = self.points[j];
                        let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
                        best = best.min(dx * dx + dy * dy);
                    }
                }
            }
            // Points in ring + 1 and beyond are at least `ring * cell` away.
            let bound = ring as f64 * self.cell;
            if best <= bound * bound {
                break;
            }
        }
        best.is_finite().then_some(best)
    }
}
