//! T07 validation harness: run a checkpoint through the level-30 benchmark
//! against a fresh-seed baseline. Usage:
//!   cargo run --release -p ai-agent --bin validate -- [--checkpoint PATH] [--level N] [--cap N] [--seeds N]
//!
//! Prints average, median, worst-case and per-seed results, plus the
//! model/checkpoint identity for the T07 documentation requirement.

use std::path::PathBuf;

use ai_agent::{drought_seeds, Benchmark, CheckpointManager, EvaluationMLP, DROUGHT_WINDOW};

fn parse_args() -> (Option<PathBuf>, u8, u32, usize, bool, bool) {
    let args: Vec<String> = std::env::args().collect();
    let mut checkpoint = None;
    let mut level = 30u8;
    let mut cap = 3000u32;
    let mut seed_count = 10usize;
    let mut drought = false;
    let mut fast_walk = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--checkpoint" | "-c" => {
                if i + 1 < args.len() {
                    checkpoint = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--level" | "-l" => {
                if i + 1 < args.len() {
                    level = args[i + 1].parse().unwrap_or(30);
                    i += 1;
                }
            }
            "--cap" => {
                if i + 1 < args.len() {
                    cap = args[i + 1].parse().unwrap_or(3000);
                    i += 1;
                }
            }
            "--seeds" | "-s" => {
                if i + 1 < args.len() {
                    seed_count = args[i + 1].parse().unwrap_or(10);
                    i += 1;
                }
            }
            "--drought" => {
                drought = true;
            }
            "--fast-walk" => {
                fast_walk = true;
            }
            _ => {}
        }
        i += 1;
    }
    (checkpoint, level, cap, seed_count, drought, fast_walk)
}

fn main() {
    let (checkpoint, level, cap, seed_count, drought, fast_walk) = parse_args();

    let (model, identity) = match &checkpoint {
        Some(path) => {
            let payload = CheckpointManager::load_checkpoint(path)
                .unwrap_or_else(|e| panic!("cannot load {}: {e}", path.display()));
            (
                payload.best_model,
                format!(
                    "{} (gen {}, fitness {:.1}, score {}, lines {})",
                    path.display(),
                    payload.generation,
                    payload.best_fitness,
                    payload.best_score,
                    payload.best_lines
                ),
            )
        }
        None => (
            EvaluationMLP::new_seeded(42),
            "random baseline (seed 42)".to_string(),
        ),
    };

    let seeds: Vec<u16> = if drought {
        drought_seeds(seed_count, DROUGHT_WINDOW)
    } else {
        (0..seed_count)
            .map(|k| 0x9C40u16.wrapping_add((k as u16).wrapping_mul(0x2B99)))
            .collect()
    };

    let mode = if drought { "drought-heavy" } else { "held-out" };
    println!("Candidate: {identity}");
    println!(
        "Mode: {mode} | Level: {level} | piece cap: {cap} | walk: {} | seeds: {seeds:?}\n",
        if fast_walk { "fast" } else { "full-bfs" }
    );

    let bench = Benchmark::new(cap).with_fast_walk(fast_walk);
    let report = bench.run(&model, level, &seeds);

    println!(
        "{:>10} {:>8} {:>6} {:>8} {:>6} {:>10} {:>12} {:>14}",
        "seed", "pieces", "lines", "tetrises", "TRate", "score", "mismatches", "top-out"
    );
    for r in &report.per_seed {
        println!(
            "{:>10} {:>8} {:>6} {:>8} {:>6.2} {:>10} {:>12} {:>14?}",
            format!("{:#06x}", r.seed),
            r.pieces_survived,
            r.lines,
            r.tetrises,
            r.tetris_rate * 100.0,
            r.score,
            r.placement_mismatches,
            r.top_out
        );
    }
    println!(
        "\nMedian pieces: {} | worst: {}",
        report.median_pieces, report.worst_pieces
    );
    println!(
        "Median lines: {} | worst: {} | median Tetrises: {} | median TRate: {:.1}%",
        report.median_lines,
        report.worst_lines,
        report.median_tetrises,
        report.median_tetris_rate * 100.0
    );
    println!(
        "Median score: {} | worst score: {} | planned!=actual: {} | fast-walk fallbacks: {}",
        report.median_score, report.worst_score, report.total_mismatches, report.total_fallbacks
    );
    println!(
        "Avg placement latency: {:.0} us | median: {:.0} us",
        report.avg_placement_latency_us, report.median_placement_latency_us
    );
    let ph = &report.avg_phases;
    println!(
        "Avg phases (us): enum {} | prior {} | feat {} | mlp {} | look {}",
        ph.enumerate_us, ph.prior_us, ph.extract_us, ph.forward_us, ph.lookahead_us
    );

    let out_path = format!(
        "traces/level{}_{}_validate.json",
        level,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|t| t.as_secs())
            .unwrap_or(0)
    );
    if let Ok(json) = serde_json::to_string_pretty(&report) {
        let _ = std::fs::write(&out_path, json);
        println!("\nFull report written to {out_path}");
    }
}
