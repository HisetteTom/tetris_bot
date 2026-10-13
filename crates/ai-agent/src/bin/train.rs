use std::io::{stdout, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ai_agent::{CheckpointManager, FitnessConfig, Population, TrainerConfig};

const PEACH: &str = "\x1b[38;2;245;169;127m";
const TEAL: &str = "\x1b[38;2;139;213;202m";
const GREEN: &str = "\x1b[38;2;166;218;149m";
const YELLOW: &str = "\x1b[38;2;238;212;159m";
const BLUE: &str = "\x1b[38;2;138;173;244m";
const TEXT: &str = "\x1b[38;2;202;211;245m";
const SUBTEXT: &str = "\x1b[38;2;165;173;203m";
const OVERLAY: &str = "\x1b[38;2;110;115;141m";
const RESET: &str = "\x1b[0m";

fn print_banner() {
    println!("{PEACH}╔═══════════════════════════════════════════════════════════════════════════════╗{RESET}");
    println!("{PEACH}║                   NES Tetris Neuroevolution Trainer                           ║{RESET}");
    println!("{PEACH}║        Multicore Parallel Evolution across all CPU Threads via Rayon          ║{RESET}");
    println!("{PEACH}╚═══════════════════════════════════════════════════════════════════════════════╝{RESET}");
}

struct TrainArgs {
    generations: Option<usize>,
    minutes: Option<u64>,
    pop_size: usize,
    seed_count: usize,
    level: u8,
    stop_level: Option<u8>,
    max_pieces_cap: Option<u32>,
    resume: bool,
    resume_from: Option<PathBuf>,
    out_dir: PathBuf,
}

fn parse_args() -> TrainArgs {
    let args: Vec<String> = std::env::args().collect();
    let mut generations: Option<usize> = None;
    let mut minutes: Option<u64> = None;
    let mut pop_size = 64;
    let mut seed_count = 8;
    let mut level = 29;
    let mut stop_level: Option<u8> = None;
    let mut max_pieces_cap: Option<u32> = None;
    let mut resume = false;
    let mut resume_from: Option<PathBuf> = None;
    let mut out_dir = PathBuf::from(".");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--generations" | "-g" => {
                if i + 1 < args.len() {
                    generations = Some(args[i + 1].parse().unwrap_or(50));
                    i += 1;
                }
            }
            "--minutes" | "-m" | "--duration-mins" => {
                if i + 1 < args.len() {
                    minutes = Some(args[i + 1].parse().unwrap_or(30));
                    i += 1;
                }
            }
            "--pop-size" | "-p" => {
                if i + 1 < args.len() {
                    pop_size = args[i + 1].parse().unwrap_or(64);
                    i += 1;
                }
            }
            "--seeds" | "-s" => {
                if i + 1 < args.len() {
                    seed_count = args[i + 1].parse().unwrap_or(8);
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
                    max_pieces_cap = args[i + 1].parse().ok();
                    i += 1;
                }
            }
            "--resume" | "-r" => {
                resume = true;
            }
            "--resume-from" => {
                if i + 1 < args.len() {
                    resume_from = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--out-dir" | "-o" => {
                if i + 1 < args.len() {
                    out_dir = PathBuf::from(&args[i + 1]);
                    i += 1;
                }
            }
            "--help" | "-h" => {
                println!("Usage: cargo run --release -p ai-agent --bin train -- [OPTIONS]");
                println!("Options:");
                println!("  -m, --minutes <MINS>    Duration to train in minutes (e.g. 30)");
                println!("  -g, --generations <N>   Number of generations to train (default: 50 if no -m)");
                println!("  -p, --pop-size <N>      Population size (default: 64)");
                println!("  -s, --seeds <N>         Seeds per individual evaluation (default: 8)");
                println!("  -l, --level <N>         Starting level (default: 29)");
                println!("      --stop-level <N>    Stop game upon reaching level N (exclusive)");
                println!("      --competition       Shorthand for --level 18 --stop-level 39");
                println!("      --cap <N>           Max pieces cap per game (default: 3500)");
                println!(
                    "  -r, --resume            Resume from checkpoints/best.bin or latest.bin"
                );
                println!("      --resume-from <PATH> Resume from specific checkpoint");
                println!("  -o, --out-dir <DIR>     Output directory for checkpoints and logs (default: .)");
                std::process::exit(0);
            }
            _ => {}
        }
        i += 1;
    }

    TrainArgs {
        generations,
        minutes,
        pop_size,
        seed_count,
        level,
        stop_level,
        max_pieces_cap,
        resume,
        resume_from,
        out_dir,
    }
}

fn render_progress_bar(fraction: f32, width: usize) -> String {
    let fraction = fraction.clamp(0.0, 1.0);
    let filled = (fraction * width as f32).round() as usize;
    let empty = width.saturating_sub(filled);
    format!(
        "{PEACH}{}{OVERLAY}{}{RESET}",
        "█".repeat(filled),
        "░".repeat(empty)
    )
}

fn main() {
    print_banner();

    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    ctrlc::set_handler(move || {
        r.store(false, Ordering::SeqCst);
    })
    .expect("Error installing Ctrl-C handler");

    let TrainArgs {
        generations: target_generations,
        minutes,
        pop_size,
        seed_count,
        level,
        stop_level,
        max_pieces_cap,
        resume,
        resume_from,
        out_dir,
    } = parse_args();

    let cap = max_pieces_cap.unwrap_or(if stop_level.is_some() { u32::MAX } else { 3500 });

    let mut config = TrainerConfig {
        pop_size,
        start_level: level,
        seed_count,
        rotate_seeds: true,
        dynamic_curriculum: false,
        benchmark_interval: 5,
        checkpoint_interval: 1,
        fitness: FitnessConfig {
            max_pieces_cap: cap,
            stop_level,
            ..FitnessConfig::default()
        },
        ..Default::default()
    };
    config.elite_count = (pop_size / 10).max(2);

    let loaded_payload = if let Some(ref p) = resume_from {
        println!("{TEAL}[RESUME]{RESET} Loading checkpoint: {}", p.display());
        CheckpointManager::load_checkpoint(p).ok()
    } else if resume {
        let best_path = out_dir.join("checkpoints/best.bin");
        let latest_path = out_dir.join("checkpoints/latest.bin");
        let best_payload = CheckpointManager::load_checkpoint(&best_path).ok();
        let latest_payload = CheckpointManager::load_checkpoint(&latest_path).ok();
        match (best_payload, latest_payload) {
            (Some(best), Some(mut latest)) => {
                if latest.generation >= best.generation {
                    println!(
                        "{TEAL}[RESUME]{RESET} Stacking from latest Gen {} (with best.bin champion from Gen {})",
                        latest.generation, best.generation
                    );
                    latest.best_model = best.best_model;
                    latest.best_score = best.best_score;
                    latest.best_lines = best.best_lines;
                    latest.best_fitness = best.best_fitness;
                    Some(latest)
                } else {
                    println!(
                        "{TEAL}[RESUME]{RESET} Loading best.bin (Gen {})",
                        best.generation
                    );
                    Some(best)
                }
            }
            (Some(best), None) => {
                println!(
                    "{TEAL}[RESUME]{RESET} Loading best.bin (Gen {})",
                    best.generation
                );
                Some(best)
            }
            (None, Some(latest)) => {
                println!(
                    "{TEAL}[RESUME]{RESET} Loading latest.bin (Gen {})",
                    latest.generation
                );
                Some(latest)
            }
            (None, None) => None,
        }
    } else {
        None
    };

    let mut population = if let Some(payload) = loaded_payload {
        println!(
            "Resuming from Gen {} | Saved High Score: {} | Re-evaluating on current rules...",
            payload.generation, payload.best_score
        );
        let pop = Population::from_checkpoint(payload, config);
        println!(
            "Baseline on active rules -> Score: {} | Lines: {} | Fitness: {:.1}",
            pop.best_score, pop.best_lines, pop.best_fitness
        );
        pop
    } else {
        println!(
            "Initializing fresh population of {} candidate networks.",
            pop_size
        );
        Population::new(config)
    };

    let start_gen = population.generation;
    let initial_fitness = population.best_fitness;
    let initial_score = population.best_score;
    let initial_lines = population.best_lines;

    let duration_limit = minutes.map(|m| std::time::Duration::from_secs(m * 60));
    let target_gens =
        target_generations.unwrap_or_else(|| if minutes.is_some() { usize::MAX } else { 50 });

    let target_mode_str = if let Some(m) = minutes {
        format!("{m} Minutes")
    } else {
        format!("{target_gens} Generations")
    };

    let level_mode_str = match stop_level {
        Some(stop_lvl) => format!("{level} -> {stop_lvl} (cap)"),
        None => format!("{level}"),
    };

    println!("\nTarget: {PEACH}{target_mode_str}{RESET} | Level: {YELLOW}{level_mode_str}{RESET} | Population: {TEAL}{pop_size}{RESET} | Seeds: {BLUE}{seed_count}{RESET}");
    println!("{SUBTEXT}Press Ctrl+C anytime to finish the active generation and view the summary.{RESET}\n");

    let train_start = Instant::now();
    let mut step_count = 0;
    let mut first_render = true;
    let bar_width = 32;

    while running.load(Ordering::SeqCst)
        && match duration_limit {
            Some(limit) => train_start.elapsed() < limit,
            None => step_count < target_gens,
        }
    {
        step_count += 1;
        let m = population.step_generation(&out_dir);

        let elapsed_secs = train_start.elapsed().as_secs_f32();
        let elapsed_mins = elapsed_secs / 60.0;

        let fraction = if let Some(m_limit) = minutes {
            (elapsed_mins / m_limit as f32).min(1.0)
        } else {
            (step_count as f32 / target_gens as f32).min(1.0)
        };

        let progress_bar = render_progress_bar(fraction, bar_width);
        let tr_pct = m.tetris_rate * 100.0;

        let time_info = if let Some(m_limit) = minutes {
            format!(
                "{:4.1}m / {:4.1}m ({:5.1}%)",
                elapsed_mins,
                m_limit as f32,
                fraction * 100.0
            )
        } else {
            format!(
                "Gen {} / {} ({:5.1}%)",
                step_count,
                target_gens,
                fraction * 100.0
            )
        };

        let games_per_sec = if m.elapsed_ms > 0 {
            (pop_size * seed_count) as f32 / (m.elapsed_ms as f32 / 1000.0)
        } else {
            0.0
        };

        if !first_render {
            print!("\x1b[6A");
        }
        first_render = false;

        print!(
            "\r\x1b[2K{PEACH}Progress:{RESET} [{}] {YELLOW}{time_info}{RESET}\n",
            progress_bar
        );

        print!(
            "\r\x1b[2K{PEACH}Current: {RESET} Gen: {YELLOW}{:04}{RESET} | Eval: {TEAL}{:4}ms{RESET} | Speed: {BLUE}{:5.0} games/s{RESET} | Elapsed: {TEXT}{:4.1}m{RESET}\n",
            m.gen, m.elapsed_ms, games_per_sec, elapsed_mins
        );

        print!(
            "\r\x1b[2K{PEACH}Gen Fit: {RESET} Best: {GREEN}{:8.1}{RESET} | Mean: {TEXT}{:8.1}{RESET} | Gen Tetrises: {YELLOW}{}{RESET}\n",
            m.best_fitness, m.mean_fitness, m.tetrises
        );

        print!(
            "\r\x1b[2K{PEACH}Record:  {RESET} High Score: {YELLOW}{:>7}{RESET} | Lines: {GREEN}{:>4}{RESET} | Level: {PEACH}{:>2}{RESET} | TRate: {TEAL}{:5.1}%{RESET}\n",
            population.best_score, population.best_lines, m.best_level, tr_pct
        );

        print!(
            "\r\x1b[2K{PEACH}Storage: {RESET} {SUBTEXT}checkpoints/best.bin  •  checkpoints/best_score.bin  •  traces/best_score.json{RESET}\n"
        );

        print!("\r\x1b[2K{OVERLAY}─────────────────────────────────────────────────────────────────────────────────{RESET}\n");

        stdout().flush().unwrap();
    }

    let total_elapsed = train_start.elapsed();
    let total_mins = total_elapsed.as_secs_f32() / 60.0;
    let final_gen = population.generation;
    let gens_trained = final_gen.saturating_sub(start_gen);
    let total_games = gens_trained * pop_size * seed_count;

    println!("\n{PEACH}╔═══════════════════════════════════════════════════════════════════════════════╗{RESET}");
    println!("{PEACH}║                         TRAINING SESSION SUMMARY                              ║{RESET}");
    println!("{PEACH}╠═══════════════════════╦══════════════════╦══════════════════╦═════════════════╣{RESET}");
    println!("{PEACH}║ Metric                ║ Beginning        ║ Final            ║ Improvement     ║{RESET}");
    println!("{PEACH}╠═══════════════════════╬══════════════════╬══════════════════╬═════════════════╣{RESET}");

    println!(
        "║ {TEXT}{:<21}{RESET} ║ {SUBTEXT}Gen {:<12}{RESET} ║ {YELLOW}Gen {:<12}{RESET} ║ {GREEN}+{:<12} gens{RESET} ║",
        "Generation", start_gen, final_gen, gens_trained
    );

    let fit_delta = population.best_fitness - initial_fitness;
    let fit_pct = if initial_fitness > 0.0 {
        format!("+{:.1}%", (fit_delta / initial_fitness) * 100.0)
    } else {
        "N/A".to_string()
    };
    println!(
        "║ {TEXT}{:<21}{RESET} ║ {SUBTEXT}{:<16.1}{RESET} ║ {YELLOW}{:<16.1}{RESET} ║ {GREEN}+{:>7.1} ({:>7}){RESET} ║",
        "Best Fitness", initial_fitness, population.best_fitness, fit_delta, fit_pct
    );

    let score_delta = population.best_score.saturating_sub(initial_score);
    let score_pct = if initial_score > 0 {
        format!(
            "+{:.1}%",
            (score_delta as f32 / initial_score as f32) * 100.0
        )
    } else {
        "N/A".to_string()
    };
    println!(
        "║ {TEXT}{:<21}{RESET} ║ {SUBTEXT}{:<16}{RESET} ║ {YELLOW}{:<16}{RESET} ║ {GREEN}+{:>7} ({:>7}){RESET} ║",
        "Top In-Game Score", initial_score, population.best_score, score_delta, score_pct
    );

    let lines_delta = population.best_lines.saturating_sub(initial_lines);
    println!(
        "║ {TEXT}{:<21}{RESET} ║ {SUBTEXT}{:<16}{RESET} ║ {YELLOW}{:<16}{RESET} ║ {GREEN}+{:<12} lines{RESET} ║",
        "Lines Cleared", initial_lines, population.best_lines, lines_delta
    );

    println!("{PEACH}╠═══════════════════════╩══════════════════╩══════════════════╩═════════════════╣{RESET}");
    println!(
        "║ {TEXT}Total Games Run:{RESET}       {TEAL}{:<53}{RESET} ║",
        format!(
            "{} games (across all {} CPU threads)",
            total_games,
            rayon::current_num_threads()
        )
    );
    println!(
        "║ {TEXT}Wall-Clock Time:{RESET}       {BLUE}{:<53}{RESET} ║",
        format!(
            "{:.2} minutes ({:.1} seconds)",
            total_mins,
            total_elapsed.as_secs_f32()
        )
    );
    let avg_gps = if total_elapsed.as_secs_f32() > 0.0 {
        total_games as f32 / total_elapsed.as_secs_f32()
    } else {
        0.0
    };
    println!(
        "║ {TEXT}Average Throughput:{RESET}    {GREEN}{:<53}{RESET} ║",
        format!("{:.1} games/sec ({:.0} games/min)", avg_gps, avg_gps * 60.0)
    );
    println!(
        "║ {TEXT}Held-Out Champion:{RESET}     {YELLOW}{:<53}{RESET} ║",
        out_dir.join("checkpoints/best.bin").display()
    );
    println!(
        "║ {TEXT}Record Score Model:{RESET}    {GREEN}{:<53}{RESET} ║",
        out_dir.join("checkpoints/best_score.bin").display()
    );
    println!("{PEACH}╚═══════════════════════════════════════════════════════════════════════════════╝{RESET}");
}
