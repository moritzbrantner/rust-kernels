//! Reproduces shader-lab#42's placement experiment (64 m square, 1 m
//! spacing) with these kernels and prints the point-pattern statistics.
//!
//! `cargo run --release -p point-process-kernels --example placement_report [CSV_DIR]`
//! also writes each point set as `x,y` lines into `CSV_DIR`.

use std::fmt::Write as _;

use point_process_kernels::{
    ClusterProcess, DartThrowing, Window, close_pairs, jittered_grid, lattice_peak, matern_ii,
    nearest_neighbour_summary, pair_correlation, priority_dart_throwing, thomas,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = 11;
    let window = Window::new([0.0, 0.0], [64.0, 64.0]);
    let all = |_: [f64; 2]| 1.0;
    let dart = priority_dart_throwing(key, window, &DartThrowing::new(1.0), all)?;
    let sets = [
        (
            "jittered grid 1.25 m, +-0.45",
            jittered_grid(key, window, 1.25, 0.45, all)?,
            1.0,
        ),
        (
            "Matern II, 1 candidate per cell",
            matern_ii(key, window, 1.0, 1, all)?,
            1.0,
        ),
        (
            "priority dart throwing, 4 per cell, 8 rounds",
            dart.points,
            1.0,
        ),
        (
            "Thomas, 8 m parents, sigma 1.6 m, 0.6 m hard core",
            thomas(
                key,
                window,
                &ClusterProcess {
                    parent_spacing: 8.0,
                    parent_probability: 0.6,
                    max_children: 15,
                    mean_children: 9.0,
                    spread: 1.6,
                    min_spacing: Some(0.6),
                },
                all,
            )?,
            0.6,
        ),
    ];
    let csv_dir = std::env::args().nth(1);
    println!("undecided after rounds (dart throwing): {}", dart.undecided);
    println!(
        "| process | points/m2 | NN min | NN mean | NN CV | pairs < r | lattice peak | g(0.95) | g(1.05) | g(3.05) |"
    );
    println!("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |");
    for (name, points, r) in &sets {
        let positions: Vec<[f64; 2]> = points.iter().map(|p| p.position).collect();
        let nn = nearest_neighbour_summary(&positions).ok_or("too few points")?;
        let g = pair_correlation(&positions, &window, 4.0, 40)?;
        println!(
            "| {name} | {:.3} | {:.3} | {:.3} | {:.3} | {} | {:.1} | {:.2} | {:.2} | {:.2} |",
            positions.len() as f64 / window.area(),
            nn.min,
            nn.mean,
            nn.cv,
            close_pairs(&positions, *r),
            lattice_peak(&positions, &window, 256)?,
            g[9][1],
            g[10][1],
            g[30][1],
        );
        if let Some(dir) = &csv_dir {
            let mut csv = String::new();
            for p in &positions {
                writeln!(csv, "{:?},{:?}", p[0], p[1])?;
            }
            let file: String = name
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == ' ')
                .collect();
            std::fs::write(format!("{dir}/{}.csv", file.trim().replace(' ', "-")), csv)?;
        }
    }
    Ok(())
}
