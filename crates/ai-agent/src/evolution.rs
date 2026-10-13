use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

use crate::checkpoint::{CheckpointManager, CheckpointPayload, GenerationMetric};
use crate::fitness::{FitnessConfig, FitnessEvaluator};
use crate::model::EvaluationMLP;

#[derive(Debug, Clone)]
pub struct TrainerConfig {
    pub pop_size: usize,
    pub elite_count: usize,
    pub mutation_rate: f32,
    pub mutation_sigma: f32,
    pub start_level: u8,
    pub seeds: Vec<u16>,
    pub seed_count: usize,
    pub master_seed: u64,
    pub rotate_seeds: bool,
    pub dynamic_curriculum: bool,
    pub benchmark_interval: usize,
    pub checkpoint_interval: usize,
    pub fitness: FitnessConfig,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            pop_size: 128,
            elite_count: 12,
            mutation_rate: 0.10,
            mutation_sigma: 0.06,
            start_level: 9,
            seeds: Vec::new(),
            seed_count: 8,
            master_seed: 0x1337_CAFE_BEEF,
            rotate_seeds: true,
            dynamic_curriculum: false,
            benchmark_interval: 10,
            checkpoint_interval: 10,
            fitness: FitnessConfig {
                max_pieces_cap: u32::MAX,
                ..FitnessConfig::default()
            },
        }
    }
}

pub fn piece_cap_for_generation(gen: usize) -> u32 {
    if gen <= 30 {
        500
    } else if gen <= 60 {
        800
    } else if gen <= 120 {
        1200
    } else {
        1600
    }
}

pub fn generate_generational_seeds(master_seed: u64, generation: usize, count: usize) -> Vec<u16> {
    use rand::Rng;
    let mut h = (master_seed ^ 0x517c_c1b7_2722_0a95)
        .wrapping_add((generation as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let seed_key = h ^ (h >> 31);

    let mut rng = StdRng::seed_from_u64(seed_key);
    let mut seeds = Vec::with_capacity(count);
    let held_out = crate::benchmark::HELD_OUT_SEEDS;

    while seeds.len() < count {
        let candidate: u16 = rng.gen();
        if !held_out.contains(&candidate) && !seeds.contains(&candidate) {
            seeds.push(candidate);
        }
    }
    seeds
}

pub struct Population {
    pub generation: usize,
    pub individuals: Vec<EvaluationMLP>,
    pub best_model: EvaluationMLP,
    pub best_fitness: f32,
    pub best_score: u32,
    pub best_lines: u32,
    pub best_held_out_fitness: f32,
    pub all_time_best_score: u32,
    pub best_score_model: EvaluationMLP,
    pub config: TrainerConfig,
}

impl Population {
    pub fn evaluate_held_out(
        model: &EvaluationMLP,
        start_level: u8,
    ) -> (
        f32,
        bitboard_engine::sim::GameStats,
        bitboard_engine::sim::GameStats,
    ) {
        let config = FitnessConfig {
            max_pieces_cap: 1500,
            ..FitnessConfig::default()
        };
        Self::evaluate_held_out_with_config(model, start_level, &config)
    }

    pub fn evaluate_held_out_with_config(
        model: &EvaluationMLP,
        start_level: u8,
        config: &FitnessConfig,
    ) -> (
        f32,
        bitboard_engine::sim::GameStats,
        bitboard_engine::sim::GameStats,
    ) {
        FitnessEvaluator::evaluate_multi_seed(
            model,
            start_level,
            &crate::benchmark::HELD_OUT_SEEDS,
            config,
        )
    }

    pub fn new(config: TrainerConfig) -> Self {
        let mut rng = StdRng::seed_from_u64(1337);
        let mut individuals = Vec::with_capacity(config.pop_size);
        let base = EvaluationMLP::new_baseline();
        individuals.push(base.clone());
        for i in 1..config.pop_size {
            let mut ind = base.clone();
            let scale = match i % 3 {
                0 => 0.5,
                1 => 1.0,
                _ => 1.8,
            };
            ind.mutate(
                &mut rng,
                config.mutation_rate,
                config.mutation_sigma * scale,
            );
            individuals.push(ind);
        }

        let best_model = base.clone();
        let best_score_model = base;
        Self {
            generation: 0,
            individuals,
            best_model,
            best_fitness: 0.0,
            best_score: 0,
            best_lines: 0,
            best_held_out_fitness: 0.0,
            all_time_best_score: 0,
            best_score_model,
            config,
        }
    }

    pub fn from_checkpoint(payload: CheckpointPayload, config: TrainerConfig) -> Self {
        let mut rng = StdRng::seed_from_u64(1337 + payload.generation as u64);
        let mut individuals = Vec::with_capacity(config.pop_size);

        individuals.push(payload.best_model.clone());

        for w in payload.population_weights.iter() {
            if individuals.len() >= config.pop_size {
                break;
            }
            let cand = EvaluationMLP::from_weights(w.clone());
            if cand != payload.best_model {
                individuals.push(cand);
            }
        }

        let clean_base = EvaluationMLP::new_baseline();
        if config.pop_size >= 8 && !individuals.contains(&clean_base) {
            if individuals.len() < config.pop_size {
                individuals.push(clean_base.clone());
            } else if let Some(last) = individuals.last_mut() {
                *last = clean_base.clone();
            }
        }

        let mut fill_idx = 0usize;
        while individuals.len() < config.pop_size {
            let mut clone = if config.pop_size >= 8 && fill_idx % 3 == 2 {
                clean_base.clone()
            } else {
                payload.best_model.clone()
            };
            let scale = match fill_idx % 3 {
                0 => 0.5,
                1 => 1.0,
                _ => 1.8,
            };
            clone.mutate(
                &mut rng,
                config.mutation_rate,
                config.mutation_sigma * scale,
            );
            individuals.push(clone);
            fill_idx += 1;
        }

        let (baseline_fitness, baseline_stats, _) = Self::evaluate_held_out_with_config(
            &payload.best_model,
            config.start_level,
            &config.fitness,
        );

        let (all_time_best_score, best_score_model) = {
            let score_cp_path = std::path::Path::new("checkpoints/best_score.bin");
            if let Ok(p) = CheckpointManager::load_checkpoint(score_cp_path) {
                (p.best_score.max(payload.best_score), p.best_model)
            } else {
                (payload.best_score, payload.best_model.clone())
            }
        };

        if !individuals.contains(&best_score_model) {
            if individuals.len() < config.pop_size {
                individuals.push(best_score_model.clone());
            } else if individuals.len() > 1 {
                let last_idx = individuals.len() - 1;
                individuals[last_idx] = best_score_model.clone();
            }
        }

        Self {
            generation: payload.generation,
            individuals,
            best_model: payload.best_model,
            best_fitness: baseline_fitness,
            best_score: baseline_stats.score,
            best_lines: baseline_stats.lines,
            best_held_out_fitness: baseline_fitness,
            all_time_best_score,
            best_score_model,
            config,
        }
    }

    pub fn step_generation(&mut self, log_dir: impl AsRef<Path>) -> GenerationMetric {
        let start_time = Instant::now();
        self.generation += 1;
        let gen = self.generation;

        let start_level = self.config.start_level;
        let seeds = if !self.config.seeds.is_empty() && !self.config.rotate_seeds {
            self.config.seeds.clone()
        } else {
            generate_generational_seeds(self.config.master_seed, gen, self.config.seed_count)
        };
        let mut fitness_cfg = self.config.fitness.clone();
        if self.config.dynamic_curriculum && fitness_cfg.stop_level.is_none() {
            fitness_cfg.max_pieces_cap = piece_cap_for_generation(gen);
        }

        let results: Vec<(
            usize,
            f32,
            bitboard_engine::sim::GameStats,
            bitboard_engine::sim::GameStats,
        )> = self
            .individuals
            .par_iter()
            .enumerate()
            .map(|(idx, model)| {
                let (fitness, fit_stats, score_stats) =
                    FitnessEvaluator::evaluate_multi_seed(model, start_level, &seeds, &fitness_cfg);
                (idx, fitness, fit_stats, score_stats)
            })
            .collect();

        let mut ranked = results;
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let total_fit: f32 = ranked.iter().map(|r| r.1).sum();
        let mean_fitness = total_fit / ranked.len() as f32;

        let (top_idx, top_fit, ref top_stats, _) = ranked[0];

        let log_base = log_dir.as_ref();
        for (idx, fit, _, score_stats) in &ranked {
            if score_stats.score > self.best_score {
                self.best_score = score_stats.score;
            }
            if score_stats.lines > self.best_lines {
                self.best_lines = score_stats.lines;
            }
            if score_stats.score > self.all_time_best_score {
                self.all_time_best_score = score_stats.score;
                self.best_score_model = self.individuals[*idx].clone();

                let payload = CheckpointPayload::new(
                    gen,
                    self.best_score_model.clone(),
                    *fit,
                    score_stats.score,
                    score_stats.lines,
                    vec![],
                );
                let _ = CheckpointManager::save_checkpoint(
                    log_base.join("checkpoints/best_score.bin"),
                    &payload,
                );
                let tr = (score_stats.tetrises * 4) as f32 / score_stats.lines.max(1) as f32;
                let json = format!(
                    "{{\n  \"generation\": {},\n  \"score\": {},\n  \"lines\": {},\n  \"level\": {},\n  \"pieces\": {},\n  \"tetrises\": {},\n  \"tetris_rate\": {:.4},\n  \"seed\": \"{:#06x}\"\n}}\n",
                    gen,
                    score_stats.score,
                    score_stats.lines,
                    score_stats.level,
                    score_stats.pieces_placed,
                    score_stats.tetrises,
                    tr,
                    score_stats.seed
                );
                let _ = std::fs::write(log_base.join("traces/best_score.json"), json);
            }
        }

        let elapsed = start_time.elapsed().as_millis();
        let tetris_rate = if top_stats.lines > 0 {
            (top_stats.tetrises * 4) as f32 / top_stats.lines as f32
        } else {
            0.0
        };

        let metric = GenerationMetric {
            gen,
            best_fitness: top_fit,
            mean_fitness,
            best_score: top_stats.score,
            best_lines: top_stats.lines,
            best_level: top_stats.level,
            tetrises: top_stats.tetrises,
            tetris_rate,
            elapsed_ms: elapsed,
        };

        let _ = CheckpointManager::append_metric(log_base.join("training_log.jsonl"), &metric);

        if gen == 1
            || (self.config.benchmark_interval > 0 && gen % self.config.benchmark_interval == 0)
            || top_fit > self.best_held_out_fitness
        {
            let (held_out_fit, held_out_stats, held_out_score_stats) =
                Self::evaluate_held_out_with_config(
                    &self.individuals[top_idx],
                    start_level,
                    &fitness_cfg,
                );
            if held_out_score_stats.score > self.all_time_best_score {
                self.all_time_best_score = held_out_score_stats.score;
                self.best_score_model = self.individuals[top_idx].clone();
                let payload = CheckpointPayload::new(
                    gen,
                    self.best_score_model.clone(),
                    held_out_fit,
                    held_out_score_stats.score,
                    held_out_score_stats.lines,
                    vec![],
                );
                let _ = CheckpointManager::save_checkpoint(
                    log_base.join("checkpoints/best_score.bin"),
                    &payload,
                );
                let tr = (held_out_score_stats.tetrises * 4) as f32
                    / held_out_score_stats.lines.max(1) as f32;
                let json = format!(
                    "{{\n  \"generation\": {},\n  \"score\": {},\n  \"lines\": {},\n  \"level\": {},\n  \"pieces\": {},\n  \"tetrises\": {},\n  \"tetris_rate\": {:.4},\n  \"seed\": \"{:#06x}\"\n}}\n",
                    gen,
                    held_out_score_stats.score,
                    held_out_score_stats.lines,
                    held_out_score_stats.level,
                    held_out_score_stats.pieces_placed,
                    held_out_score_stats.tetrises,
                    tr,
                    held_out_score_stats.seed
                );
                let _ = std::fs::write(log_base.join("traces/best_score.json"), json);
            }
            if held_out_fit > self.best_held_out_fitness {
                self.best_held_out_fitness = held_out_fit;
                self.best_fitness = held_out_fit;
                self.best_score = held_out_stats.score;
                self.best_lines = held_out_stats.lines;
                self.best_model = self.individuals[top_idx].clone();

                let payload = CheckpointPayload::new(
                    gen,
                    self.best_model.clone(),
                    self.best_fitness,
                    self.best_score,
                    self.best_lines,
                    self.individuals
                        .iter()
                        .map(|ind| ind.weights.clone())
                        .collect(),
                );
                let _ = CheckpointManager::save_checkpoint(
                    log_base.join("checkpoints/best.bin"),
                    &payload,
                );
                let _ = CheckpointManager::write_death_snapshot(
                    log_base.join(format!("traces/gen_{:04}_record.txt", gen)),
                    gen,
                    &held_out_stats,
                );
            }
        }

        let mut new_pop = Vec::with_capacity(self.config.pop_size);
        let mut rng = StdRng::seed_from_u64(gen as u64 * 31337 + 1);

        new_pop.push(self.best_model.clone());
        if !new_pop.contains(&self.best_score_model) {
            new_pop.push(self.best_score_model.clone());
        }
        for &(idx, _, _, _) in ranked.iter().take(self.config.elite_count) {
            if new_pop.len() < self.config.pop_size && !new_pop.contains(&self.individuals[idx]) {
                new_pop.push(self.individuals[idx].clone());
            }
        }
        while new_pop.len() < self.config.elite_count.min(self.config.pop_size) {
            let &(idx, _, _, _) = &ranked[new_pop.len() % ranked.len()];
            new_pop.push(self.individuals[idx].clone());
        }

        let mating_pool_size = (self.config.pop_size / 2).max(self.config.elite_count);
        let top_indices: Vec<usize> = ranked.iter().take(mating_pool_size).map(|r| r.0).collect();

        let mut child_idx = 0usize;
        while new_pop.len() < self.config.pop_size {
            let p1_idx = top_indices[rand::Rng::gen_range(&mut rng, 0..mating_pool_size)];
            let mut child = if child_idx % 4 == 0 {
                self.individuals[p1_idx].clone()
            } else {
                let p2_idx = top_indices[rand::Rng::gen_range(&mut rng, 0..mating_pool_size)];
                EvaluationMLP::crossover(
                    &self.individuals[p1_idx],
                    &self.individuals[p2_idx],
                    &mut rng,
                )
            };
            let sigma_scale = match child_idx % 3 {
                0 => 0.5,
                1 => 1.0,
                _ => 1.8,
            };
            child.mutate(
                &mut rng,
                self.config.mutation_rate,
                self.config.mutation_sigma * sigma_scale,
            );
            new_pop.push(child);
            child_idx += 1;
        }

        self.individuals = new_pop;

        if self.config.checkpoint_interval > 0 && gen % self.config.checkpoint_interval == 0 {
            let payload = CheckpointPayload::new(
                gen,
                self.best_model.clone(),
                self.best_fitness,
                self.best_score,
                self.best_lines,
                self.individuals
                    .iter()
                    .map(|ind| ind.weights.clone())
                    .collect(),
            );
            let _ = CheckpointManager::save_checkpoint(
                log_base.join("checkpoints/latest.bin"),
                &payload,
            );
        }

        metric
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::benchmark::HELD_OUT_SEEDS;

    #[test]
    fn seed_generation_is_deterministic() {
        let master = 0x1337_CAFE_BEEF;
        let gen1_a = generate_generational_seeds(master, 1, 8);
        let gen1_b = generate_generational_seeds(master, 1, 8);
        assert_eq!(
            gen1_a, gen1_b,
            "Seeds for the same generation must be deterministic"
        );
        assert_eq!(gen1_a.len(), 8);
    }

    #[test]
    fn generational_seeds_rotate_and_exclude_held_out_seeds() {
        let master = 0x1337_CAFE_BEEF;
        let gen1 = generate_generational_seeds(master, 1, 8);
        let gen2 = generate_generational_seeds(master, 2, 8);
        let gen3 = generate_generational_seeds(master, 3, 8);

        assert_ne!(gen1, gen2, "Seeds must rotate between generation 1 and 2");
        assert_ne!(gen2, gen3, "Seeds must rotate between generation 2 and 3");

        for seed in gen1.iter().chain(gen2.iter()).chain(gen3.iter()) {
            assert!(
                !HELD_OUT_SEEDS.contains(seed),
                "Generational seeds must never collide with held-out benchmark seeds: {:#06X}",
                seed
            );
        }
    }

    #[test]
    fn dynamic_curriculum_scales_piece_caps() {
        assert_eq!(piece_cap_for_generation(1), 500);
        assert_eq!(piece_cap_for_generation(20), 500);
        assert_eq!(piece_cap_for_generation(30), 500);
        assert_eq!(piece_cap_for_generation(31), 800);
        assert_eq!(piece_cap_for_generation(50), 800);
        assert_eq!(piece_cap_for_generation(60), 800);
        assert_eq!(piece_cap_for_generation(61), 1200);
        assert_eq!(piece_cap_for_generation(100), 1200);
    }

    #[test]
    fn resume_recalculates_baseline_fitness_preventing_carryover_lock() {
        let mut rng = StdRng::seed_from_u64(42);
        let model = EvaluationMLP::new_random(&mut rng);
        let artificially_inflated_fitness = 999_999.0;
        let payload = CheckpointPayload::new(
            20,
            model.clone(),
            artificially_inflated_fitness,
            500_000,
            120,
            vec![model.weights.clone()],
        );

        let config = TrainerConfig {
            pop_size: 4,
            start_level: 29,
            ..Default::default()
        };

        let pop = Population::from_checkpoint(payload, config);

        assert_ne!(
            pop.best_fitness, artificially_inflated_fitness,
            "Resuming must re-evaluate baseline on current environment"
        );
        assert_eq!(
            pop.best_held_out_fitness, pop.best_fitness,
            "best_held_out_fitness must match recalculated baseline fitness"
        );
        assert!(pop.best_fitness.is_finite());
    }

    #[test]
    fn checkpoint_lifecycle_saves_latest_and_best_correctly() {
        let temp_dir = std::env::temp_dir().join(format!("tetris_test_evo_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);
        let _ = std::fs::create_dir_all(&temp_dir);

        let config = TrainerConfig {
            pop_size: 4,
            elite_count: 2,
            seed_count: 2,
            start_level: 29,
            checkpoint_interval: 1,
            benchmark_interval: 1,
            fitness: FitnessConfig {
                max_pieces_cap: 10,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut pop = Population::new(config);
        let metric = pop.step_generation(&temp_dir);

        assert_eq!(metric.gen, 1);

        let latest_path = temp_dir.join("checkpoints/latest.bin");
        assert!(latest_path.exists(), "checkpoints/latest.bin must exist");
        let latest_payload = CheckpointManager::load_checkpoint(&latest_path)
            .expect("latest.bin must be valid checkpoint");
        assert_eq!(latest_payload.generation, 1);
        assert_eq!(latest_payload.population_weights.len(), 4);

        let best_path = temp_dir.join("checkpoints/best.bin");
        assert!(best_path.exists(), "checkpoints/best.bin must exist");
        let best_payload = CheckpointManager::load_checkpoint(&best_path)
            .expect("best.bin must be valid checkpoint");
        assert_eq!(best_payload.generation, 1);
        assert_eq!(best_payload.best_fitness, pop.best_held_out_fitness);

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
