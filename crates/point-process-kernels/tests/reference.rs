//! Reference values from shader-lab#42's placement experiment (64 m square,
//! 1 m spacing, key 11).
//!
//! The statistics of these exact point sets were also computed with the
//! prototype's own `exp_scatter.nn_stats` and `lattice_spectrum_peak`; the
//! asserted values are those, to 1e-9. Density is compared against the
//! report's sequential Bridson reference (0.633 points/m²).

use point_process_kernels::{
    ClusterProcess, DartThrowing, Window, close_pairs, jittered_grid, lattice_peak, matern_cluster,
    matern_ii, nearest_neighbour_summary, pair_correlation, priority_dart_throwing, ripley_l,
    thomas,
};

const BRIDSON_DENSITY: f64 = 0.633;
const WINDOW: Window = Window::new([0.0, 0.0], [64.0, 64.0]);

fn positions(points: &[point_process_kernels::Point]) -> Vec<[f64; 2]> {
    points.iter().map(|p| p.position).collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

#[test]
fn priority_dart_throwing_matches_the_reference() {
    let out = priority_dart_throwing(11, WINDOW, &DartThrowing::new(1.0), |_| 1.0).unwrap();
    assert_eq!(out.undecided, 0);
    let p = positions(&out.points);
    assert_eq!(p.len(), 2398);
    let density = p.len() as f64 / WINDOW.area();
    let share = density / BRIDSON_DENSITY;
    assert!((0.9..0.96).contains(&share), "{share} of Bridson");

    let nn = nearest_neighbour_summary(&p).unwrap();
    assert!(close(nn.min, 1.000_054_241_466_818_5), "{}", nn.min);
    assert!(close(nn.mean, 1.104_351_735_015_071_1), "{}", nn.mean);
    assert!(close(nn.cv, 0.082_757_529_700_907_86), "{}", nn.cv);
    assert_eq!(close_pairs(&p, 1.0), 0);
    let peak = lattice_peak(&p, &WINDOW, 256).unwrap();
    assert!(close(peak, 12.605_509_071_829_946), "{peak}");

    // g(r): empty below the hard core, a first-neighbour peak, then ~1.
    let g = pair_correlation(&p, &WINDOW, 4.0, 40).unwrap();
    assert!(g[..10].iter().all(|b| b[1] == 0.0));
    assert!(g[10][1] > 1.8, "{:?}", g[10]);
    assert!(g[25..].iter().all(|b| (b[1] - 1.0).abs() < 0.12), "{g:?}");
}

#[test]
fn matern_ii_and_jittered_grid_match_the_reference() {
    let matern = positions(&matern_ii(11, WINDOW, 1.0, 1, |_| 1.0).unwrap());
    assert_eq!(matern.len(), 1469);
    let share = matern.len() as f64 / WINDOW.area() / BRIDSON_DENSITY;
    assert!((0.53..0.6).contains(&share), "{share} of Bridson");
    let nn = nearest_neighbour_summary(&matern).unwrap();
    assert!(close(nn.min, 1.000_407_602_506_853), "{}", nn.min);
    assert!(close(nn.mean, 1.254_208_476_508_931), "{}", nn.mean);
    assert!(close(nn.cv, 0.166_657_369_431_536_36), "{}", nn.cv);
    let peak = lattice_peak(&matern, &WINDOW, 256).unwrap();
    assert!(close(peak, 12.312_156_051_921_79), "{peak}");

    let grid = positions(&jittered_grid(11, WINDOW, 1.25, 0.45, |_| 1.0).unwrap());
    assert_eq!(grid.len(), 2611);
    let nn = nearest_neighbour_summary(&grid).unwrap();
    assert!(close(nn.min, 0.141_470_695_027_047_07), "{}", nn.min);
    assert!(close(nn.mean, 0.826_222_308_288_459), "{}", nn.mean);
    assert!(close(nn.cv, 0.298_958_540_311_928_14), "{}", nn.cv);
    assert!(close_pairs(&grid, 1.0) > 1000);
    // The cell lattice shows as a periodogram spike well above blue noise.
    let peak = lattice_peak(&grid, &WINDOW, 256).unwrap();
    assert!(close(peak, 21.666_357_496_043_492), "{peak}");
}

#[test]
fn thomas_clusters_match_the_reference() {
    let params = ClusterProcess {
        parent_spacing: 8.0,
        parent_probability: 0.6,
        max_children: 15,
        mean_children: 9.0,
        spread: 1.6,
        min_spacing: Some(0.6),
    };
    let p = positions(&thomas(11, WINDOW, &params, |_| 1.0).unwrap());
    assert_eq!(p.len(), 318);
    let nn = nearest_neighbour_summary(&p).unwrap();
    assert!(close(nn.min, 0.605_005_785_693_654_2), "{}", nn.min);
    assert!(close(nn.mean, 1.313_046_650_090_616_2), "{}", nn.mean);
    assert!(close(nn.cv, 0.474_226_567_637_433_4), "{}", nn.cv);
    assert_eq!(close_pairs(&p, 0.6), 0);
    let peak = lattice_peak(&p, &WINDOW, 256).unwrap();
    assert!(close(peak, 14.573_149_807_800_368), "{peak}");
    // Clustered: g well above 1 at short range, L above r.
    let g = pair_correlation(&p, &WINDOW, 4.0, 8).unwrap();
    assert!(g[2][1] > 2.0, "{g:?}");
    let l = ripley_l(&p, &WINDOW, &[2.0, 4.0]).unwrap();
    assert!(l[0] > 3.0 && l[1] > 5.0, "{l:?}");
}

#[test]
fn matern_clusters_stay_within_their_disc() {
    let params = ClusterProcess {
        parent_spacing: 16.0,
        parent_probability: 1.0,
        max_children: 64,
        mean_children: 32.0,
        spread: 2.0,
        min_spacing: None,
    };
    let points = matern_cluster(3, WINDOW, &params, |_| 1.0).unwrap();
    // Parents are uniform in their 16 m cells and children within 2 m.
    for point in &points {
        let cell = point.id.cell.map(|c| f64::from(c) * 16.0);
        for axis in 0..2 {
            let offset = point.position[axis] - cell[axis];
            assert!((-2.0..18.0).contains(&offset), "{point:?}");
        }
    }
    let p = positions(&points);
    let l = ripley_l(&p, &WINDOW, &[1.0, 3.0]).unwrap();
    assert!(l[0] > 2.0 && l[1] > 4.0, "{l:?}");
}
