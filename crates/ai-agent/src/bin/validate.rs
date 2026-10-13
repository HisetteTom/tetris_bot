use std::path::PathBuf;

use ai_agent::{
    drought_seeds, held_out_seeds, Benchmark, CheckpointManager, EvaluationMLP, DROUGHT_WINDOW,
};

fn parse_seed(raw: &str) -> Option<u16> {
    let trimmed = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
    u16::from_str_radix(trimmed, 16)
        .ok()
        .or_else(|| raw.trim().parse::<u16>().ok())
}

struct ValidateArgs {
    checkpoint: Option<PathBuf>,
    level: u8,
    stop_level: Option<u8>,
    cap: Option<u32>,
    seed_count: usize,
    single_seed: Option<u16>,
    drought: bool,
    fast_walk: bool,
    best_seed_only: bool,
}

fn parse_args() -> ValidateArgs {
    let args: Vec<String> = std::env::args().collect();
    let mut checkpoint = None;
    let mut level = 29u8;
    let mut stop_level = None;
    let mut cap = None;
    let mut seed_count = 10usize;
    let mut single_seed = None;
    let mut drought = false;
    let mut fast_walk = false;
    let mut best_seed_only = false;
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
                    level = args[i + 1].parse().unwrap_or(29);
                    i += 1;
                }
            }
            "--stop-level" => {
                if i + 1 < args.len() {
                    stop_level = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "--competition" | "--comp" => {
                level = 18;
                stop_level = Some(39);
            }
            "--cap" | "--max-pieces" => {
                if i + 1 < args.len() {
                    cap = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "--seeds" | "-s" => {
                if i + 1 < args.len() {
                    seed_count = args[i + 1].parse().unwrap_or(10);
                    i += 1;
                }
            }
            "--seed" | "-S" => {
                if i + 1 < args.len() {
                    single_seed = parse_seed(&args[i + 1]);
                    i += 1;
                }
            }
            "--drought" => {
                drought = true;
            }
            "--fast-walk" => {
                fast_walk = true;
            }
            "--best-seed-only" => {
                best_seed_only = true;
            }
            _ => {}
        }
        i += 1;
    }
    ValidateArgs {
        checkpoint,
        level,
        stop_level,
        cap,
        seed_count,
        single_seed,
        drought,
        fast_walk,
        best_seed_only,
    }
}

fn main() {
    let ValidateArgs {
        checkpoint,
        level,
        stop_level,
        cap,
        seed_count,
        single_seed,
        drought,
        fast_walk,
        best_seed_only,
    } = parse_args();

    let cap = cap.unwrap_or(if stop_level.is_some() { u32::MAX } else { 2500 });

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
        None => {
            let default_path = std::path::Path::new("checkpoints/best.bin");
            if default_path.exists() {
                if let Ok(payload) = CheckpointManager::load_checkpoint(default_path) {
                    (
                        payload.best_model,
                        format!(
                            "{} (gen {}, fitness {:.1}, score {}, lines {})",
                            default_path.display(),
                            payload.generation,
                            payload.best_fitness,
                            payload.best_score,
                            payload.best_lines
                        ),
                    )
                } else {
                    (
                        EvaluationMLP::new_baseline(),
                        "EvaluationMLP::new_baseline()".to_string(),
                    )
                }
            } else {
                (
                    EvaluationMLP::new_baseline(),
                    "EvaluationMLP::new_baseline()".to_string(),
                )
            }
        }
    };

    let seeds: Vec<u16> = if let Some(seed) = single_seed {
        vec![seed]
    } else if drought {
        drought_seeds(seed_count, DROUGHT_WINDOW)
    } else {
        held_out_seeds().into_iter().take(seed_count).collect()
    };

    let bench = Benchmark::new(cap)
        .with_stop_level(stop_level)
        .with_fast_walk(fast_walk);
    let report = bench.run(&model, level, &seeds);

    let mut sorted_seeds = report.per_seed.clone();
    sorted_seeds.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| b.lines.cmp(&a.lines)));

    if best_seed_only {
        if let Some(best) = sorted_seeds.first() {
            println!("{:#06x}", best.seed);
        }
        return;
    }

    let mode = if single_seed.is_some() {
        "single-seed"
    } else if drought {
        "drought-heavy"
    } else {
        "held-out"
    };
    let level_desc = match stop_level {
        Some(stop_lvl) => format!("{level} -> {stop_lvl} (competition cap)"),
        None => format!("{level}"),
    };
    let cap_desc = if cap == u32::MAX {
        "unlimited".to_string()
    } else {
        cap.to_string()
    };
    println!("Candidate: {identity}");
    println!(
        "Mode: {mode} | Level: {level_desc} | piece cap: {cap_desc} | walk: {} | seeds: {seeds:#06x?}\n",
        if fast_walk { "fast" } else { "full-bfs" }
    );

    println!(
        "{:>4} {:>8} {:>8} {:>6} {:>8} {:>7} {:>10} {:>6} {:>14}",
        "rank", "seed", "pieces", "lines", "tetrises", "TRate", "score", "endLv", "top-out"
    );
    for (idx, r) in sorted_seeds.iter().enumerate() {
        println!(
            "{:>4} {:>8} {:>8} {:>6} {:>8} {:>6.1}% {:>10} {:>6} {:>14?}",
            format!("#{}", idx + 1),
            format!("{:#06x}", r.seed),
            r.pieces_survived,
            r.lines,
            r.tetrises,
            r.tetris_rate * 100.0,
            r.score,
            r.final_level,
            r.top_out
        );
    }
    if let Some(best) = sorted_seeds.first() {
        println!(
            "\n🏆 Best Seed: {:#06x} -> Score: {} | Lines: {} | Tetrises: {} ({:.1}% TRate) | End Level: {}",
            best.seed,
            best.score,
            best.lines,
            best.tetrises,
            best.tetris_rate * 100.0,
            best.final_level
        );
    }
    println!(
        "Median pieces: {} | worst: {}",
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
