use spatial_kernels::{
    Aabb, SpatialHash3D, morton2_decode, morton2_encode, morton3_decode, morton3_encode,
};

// Read successive coordinate digits as one base-4 or base-8 digit, most significant first.
fn interleave(axes: &[u32], bits: u32) -> u64 {
    let mut key = 0;
    for bit in (0..bits).rev() {
        for &axis in axes.iter().rev() {
            key = key * 2 + u64::from((axis >> bit) & 1);
        }
    }
    key
}

#[test]
fn morton_layout_matches_most_significant_digit_oracle() {
    for x in [0, 1, 2, 0xabcd_1234, u32::MAX] {
        for y in [0, 1, 2, 0x1234_abcd, u32::MAX] {
            let code = interleave(&[x, y], 32);
            assert_eq!(morton2_encode(x, y), code);
            assert_eq!(morton2_decode(code), (x, y));
            let (x, y) = (x & 0x1f_ffff, y & 0x1f_ffff);
            for z in [0, 1, 2, 0x15_5555, 0x1f_ffff] {
                let code = interleave(&[x, y, z], 21);
                assert_eq!(morton3_encode(x, y, z), Some(code));
                assert_eq!(morton3_decode(code), (x, y, z));
            }
        }
    }
}

#[test]
fn signed_cells_match_euclidean_division_in_quarter_units() {
    for width in 1..=9 {
        let grid = SpatialHash3D::new(width as f32 / 4.0);
        for i in -64_i32..=64 {
            let units = [i, -i, i + 1];
            let point = units.map(|v| v as f32 / 4.0);
            let cell = grid.cell_for_point(point);
            assert_eq!(cell.as_array(), units.map(|v| v.div_euclid(width)));
            assert_eq!(grid.hash_point(point), SpatialHash3D::hash_cell(cell));
            let next = point.map(|v| v + grid.cell_size());
            let (min, max) = grid.cell_bounds(Aabb::new(point, next));
            assert_eq!(min, cell);
            assert_eq!(max.as_array(), cell.as_array().map(|v| v + 1));
        }
    }
}

#[test]
fn closed_integer_boxes_match_lattice_point_sets() {
    let boxes: Vec<_> = (0..27)
        .flat_map(|i| {
            let min = [i % 3, i / 3 % 3, i / 9];
            [0, 1, 2].map(move |size| {
                let max = min.map(|v| v + size);
                let mut points = 0_u128;
                for x in min[0]..=max[0] {
                    for y in min[1]..=max[1] {
                        for z in min[2]..=max[2] {
                            points |= 1_u128 << (x + 5 * y + 25 * z);
                        }
                    }
                }
                (
                    Aabb::new(min.map(|v| v as f32), max.map(|v| v as f32)),
                    points,
                )
            })
        })
        .collect();
    for &(a, left) in &boxes {
        for &(b, right) in &boxes {
            assert_eq!(a.overlaps(b), left & right != 0);
            assert_eq!(a.contains(b), left & right == right);
            assert_eq!(a.union(b), b.union(a));
            assert!(a.union(b).contains(a) && a.union(b).contains(b));
        }
    }
}
