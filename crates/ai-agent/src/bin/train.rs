//! Standalone CLI binary for headless multicore evolutionary training with in-place live dashboard.

use std::io::{stdout, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ai_agent::{CheckpointManager, FitnessConfig, Population, TrainerConfig};

// Catppuccin Macchiato ANSI Palette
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

fn parse_args() -> (Option<usize>, Option<u64>, usize, usize, u8, bool, Option<PathBuf>, PathBuf) {
    let args: Vec<String> = std::env::args().collect();
    let mut generations: Option<usize> = None;
    let mut minutes: Option<u64> = None;
    let mut pop_size = 64;
    let mut seed_count = 8;
    let mut level = 30;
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
                    level = args[i + 1].parse().unwrap_or(30);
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
                println!("  -l, --level <N>         Starting level (default: 30)");
                println!("  -r, --resume            Resume from checkpoints/latest.bin or best.bin");
                println!("      --resume-from <PATH> Resume from specific checkpoint");
                println!("  -o, --out-dir <DIR>     Output directory for checkpoints and logs (default: .)");
                std::process::exit(0);
            }
            _ => {}
        }
        i += 1;
    }

    (generations, minutes, pop_size, seed_count, level, resume, resume_from, out_dir)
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

    // Set up graceful Ctrl+C handler
    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    ctrlc::set_handler(move || {
        r.store(false, Ordering::SeqCst);
    })
    .expect("Error installing Ctrl-C handler");

    let (target_generations, minutes, pop_size, seed_count, level, resume, resume_from, out_dir) =
        parse_args();

    let seeds: Vec<u16> = (0..seed_count)
        .map(|k| (0x8988u16).wrapping_add(k as u16 * 0x1337))
        .collect();

    let mut config = TrainerConfig {
        pop_size,
        start_level: level,
        seeds,
        // Rollouts evaluate all legal landings directly with EvaluationMLP. A 500-piece cap
        // trains survival and Tetris rate reliably (validate uses --cap 3000).
        fitness: FitnessConfig {
            max_pieces_cap: 500,
            ..FitnessConfig::default()
        },
        ..Default::default()
    };
    config.elite_count = (pop_size / 10).max(2);

    let checkpoint_to_load = if let Some(p) = resume_from {
        Some(p)
    } else if resume {
        let latest = out_dir.join("checkpoints/latest.bin");
        let best = out_dir.join("checkpoints/best.bin");
        if latest.exists() {
            Some(latest)
        } else if best.exists() {
            Some(best)
        } else {
            None
        }
    } else {
        None
    };

    let mut population = if let Some(ref path) = checkpoint_to_load {
        println!("{TEAL}[RESUME]{RESET} Loading checkpoint: {}", path.display());
        match CheckpointManager::load_checkpoint(path) {
            Ok(payload) => {
                println!(
                    "Resuming from Gen {} | Previous High Score: {} | Best Fitness: {:.1}",
                    payload.generation, payload.best_score, payload.best_fitness
                );
                Population::from_checkpoint(payload, config)
            }
            Err(e) => {
                eprintln!("Warning: Failed to load checkpoint ({e}), initializing fresh population.");
                Population::new(config)
            }
        }
    } else {
        println!("Initializing fresh population of {} candidate networks.", pop_size);
        Population::new(config)
    };

    // Snapshot beginning statistics for final comparison
    let start_gen = population.generation;
    let initial_fitness = population.best_fitness;
    let initial_score = population.best_score;
    let initial_lines = population.best_lines;

    let duration_limit = minutes.map(|m| std::time::Duration::from_secs(m * 60));
    let target_gens = target_generations.unwrap_or_else(|| {
        if minutes.is_some() {
            usize::MAX
        } else {
            50
        }
    });

    let target_mode_str = if let Some(m) = minutes {
        format!("{m} Minutes")
    } else {
        format!("{target_gens} Generations")
    };

    println!("\nTarget: {PEACH}{target_mode_str}{RESET} | Starting Level: {YELLOW}{level}{RESET} | Population: {TEAL}{pop_size}{RESET} | Seeds: {BLUE}{seed_count}{RESET}");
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

        // Compute completion fraction
        let fraction = if let Some(m_limit) = minutes {
            (elapsed_mins / m_limit as f32).min(1.0)
        } else {
            (step_count as f32 / target_gens as f32).min(1.0)
        };

        let progress_bar = render_progress_bar(fraction, bar_width);
        let tr_pct = m.tetris_rate * 100.0;

        let time_info = if let Some(m_limit) = minutes {
            format!("{:4.1}m / {:4.1}m ({:5.1}%)", elapsed_mins, m_limit as f32, fraction * 100.0)
        } else {
            format!("Gen {} / {} ({:5.1}%)", step_count, target_gens, fraction * 100.0)
        };

        let games_per_sec = if m.elapsed_ms > 0 {
            (pop_size * seed_count) as f32 / (m.elapsed_ms as f32 / 1000.0)
        } else {
            0.0
        };

        // In-place terminal refresh (6 lines)
        if !first_render {
            print!("\x1b[6A"); // Move cursor up 6 lines
        }
        first_render = false;

        // Line 1: Progress Bar
        print!("\r\x1b[2K{PEACH}Progress:{RESET} [{}] {YELLOW}{time_info}{RESET}\n", progress_bar);

        // Line 2: Generation & Speed
        print!(
            "\r\x1b[2K{PEACH}Current: {RESET} Gen: {YELLOW}{:04}{RESET} | Eval: {TEAL}{:4}ms{RESET} | Speed: {BLUE}{:5.0} games/s{RESET} | Elapsed: {TEXT}{:4.1}m{RESET}\n",
            m.gen, m.elapsed_ms, games_per_sec, elapsed_mins
        );

        // Line 3: Current Generation Fitness
        print!(
            "\r\x1b[2K{PEACH}Gen Fit: {RESET} Best: {GREEN}{:8.1}{RESET} | Mean: {TEXT}{:8.1}{RESET} | Gen Tetrises: {YELLOW}{}{RESET}\n",
            m.best_fitness, m.mean_fitness, m.tetrises
        );

        // Line 4: All-Time Record High
        print!(
            "\r\x1b[2K{PEACH}Record:  {RESET} High Score: {YELLOW}{:>7}{RESET} | Lines: {GREEN}{:>4}{RESET} | Level: {PEACH}{:>2}{RESET} | TRate: {TEAL}{:5.1}%{RESET}\n",
            population.best_score, population.best_lines, m.best_level, tr_pct
        );

        // Line 5: Checkpoints & Traces
        print!(
            "\r\x1b[2K{PEACH}Storage: {RESET} {SUBTEXT}checkpoints/best.bin  •  training_log.jsonl  •  traces/{RESET}\n"
        );

        // Line 6: Divider
        print!("\r\x1b[2K{OVERLAY}─────────────────────────────────────────────────────────────────────────────────{RESET}\n");

        stdout().flush().unwrap();
    }

    let total_elapsed = train_start.elapsed();
    let total_mins = total_elapsed.as_secs_f32() / 60.0;
    let final_gen = population.generation;
    let gens_trained = final_gen.saturating_sub(start_gen);
    let total_games = gens_trained * pop_size * seed_count;

    // Print Final Comparison Summary Table
    println!("\n{PEACH}╔═══════════════════════════════════════════════════════════════════════════════╗{RESET}");
    println!("{PEACH}║                         TRAINING SESSION SUMMARY                              ║{RESET}");
    println!("{PEACH}╠═══════════════════════╦══════════════════╦══════════════════╦═════════════════╣{RESET}");
    println!("{PEACH}║ Metric                ║ Beginning        ║ Final            ║ Improvement     ║{RESET}");
    println!("{PEACH}╠═══════════════════════╬══════════════════╬══════════════════╬═════════════════╣{RESET}");

    // Generation row
    println!(
        "║ {TEXT}{:<21}{RESET} ║ {SUBTEXT}Gen {:<12}{RESET} ║ {YELLOW}Gen {:<12}{RESET} ║ {GREEN}+{:<12} gens{RESET} ║",
        "Generation", start_gen, final_gen, gens_trained
    );

    // Best Fitness row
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

    // Best Score row
    let score_delta = population.best_score.saturating_sub(initial_score);
    let score_pct = if initial_score > 0 {
        format!("+{:.1}%", (score_delta as f32 / initial_score as f32) * 100.0)
    } else {
        "N/A".to_string()
    };
    println!(
        "║ {TEXT}{:<21}{RESET} ║ {SUBTEXT}{:<16}{RESET} ║ {YELLOW}{:<16}{RESET} ║ {GREEN}+{:>7} ({:>7}){RESET} ║",
        "Top In-Game Score", initial_score, population.best_score, score_delta, score_pct
    );

    // Lines row
    let lines_delta = population.best_lines.saturating_sub(initial_lines);
    println!(
        "║ {TEXT}{:<21}{RESET} ║ {SUBTEXT}{:<16}{RESET} ║ {YELLOW}{:<16}{RESET} ║ {GREEN}+{:<12} lines{RESET} ║",
        "Lines Cleared", initial_lines, population.best_lines, lines_delta
    );

    println!("{PEACH}╠═══════════════════════╩══════════════════╩══════════════════╩═════════════════╣{RESET}");
    println!(
        "║ {TEXT}Total Games Run:{RESET}       {TEAL}{:<53}{RESET} ║",
        format!("{} games (across all 22 CPU threads)", total_games)
    );
    println!(
        "║ {TEXT}Wall-Clock Time:{RESET}       {BLUE}{:<53}{RESET} ║",
        format!("{:.2} minutes ({:.1} seconds)", total_mins, total_elapsed.as_secs_f32())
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
        "║ {TEXT}Best Checkpoint:{RESET}       {YELLOW}{:<53}{RESET} ║",
        out_dir.join("checkpoints/best.bin").display()
    );
    println!("{PEACH}╚═══════════════════════════════════════════════════════════════════════════════╝{RESET}");
}
