//! Parallel evolutionary training across multicore CPU threads via Rayon.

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
            dynamic_curriculum: true,
            fitness: FitnessConfig {
                max_pieces_cap: 500,
                ..FitnessConfig::default()
            },
        }
    }
}

/// Returns the piece evaluation cap for a given generation according to the dynamic curriculum:
/// - Phase 1 (gen 1..30): 500 pieces (foundation & survival)
/// - Phase 2 (gen 31..60): 800 pieces (intermediate marathon)
/// - Phase 3 (gen 61+): 1,200 pieces (sustained killscreen mastery)
pub fn piece_cap_for_generation(gen: usize) -> u32 {
    if gen <= 30 {
        500
    } else if gen <= 60 {
        800
    } else {
        1200
    }
}

/// Generates deterministic pseudo-random seeds for a given generation.
/// Guarantees that none of the generated seeds collide with the 10 held-out benchmark seeds.
pub fn generate_generational_seeds(master_seed: u64, generation: usize, count: usize) -> Vec<u16> {
    use rand::Rng;
    let mut h = (master_seed ^ 0x517c_c1b7_2722_0a95).wrapping_add((generation as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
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
    pub config: TrainerConfig,
}

impl Population {
    pub fn new(config: TrainerConfig) -> Self {
        let mut rng = StdRng::seed_from_u64(1337);
        let mut individuals = Vec::with_capacity(config.pop_size);
        for _ in 0..config.pop_size {
            individuals.push(EvaluationMLP::new_random(&mut rng));
        }

        let best_model = individuals[0].clone();
        Self {
            generation: 0,
            individuals,
            best_model,
            best_fitness: 0.0,
            best_score: 0,
            best_lines: 0,
            config,
        }
    }

    pub fn from_checkpoint(payload: CheckpointPayload, config: TrainerConfig) -> Self {
        let mut rng = StdRng::seed_from_u64(1337 + payload.generation as u64);
        let mut individuals = Vec::with_capacity(config.pop_size);

        // Load saved population individuals
        for w in payload.population_weights.iter().take(config.pop_size) {
            individuals.push(EvaluationMLP::from_weights(w.clone()));
        }

        // If population size increased, seed from best model with small mutations
        while individuals.len() < config.pop_size {
            let mut clone = payload.best_model.clone();
            clone.mutate(&mut rng, config.mutation_rate, config.mutation_sigma);
            individuals.push(clone);
        }

        Self {
            generation: payload.generation,
            individuals,
            best_model: payload.best_model,
            best_fitness: payload.best_fitness,
            best_score: payload.best_score,
            best_lines: payload.best_lines,
            config,
        }
    }

    /// Run one generation of parallel evaluation across all CPU cores and reproduce.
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
        if self.config.dynamic_curriculum {
            fitness_cfg.max_pieces_cap = piece_cap_for_generation(gen);
        }

        // 1. Parallel evaluation of all individuals across Rayon thread pool
        let results: Vec<(usize, f32, bitboard_engine::sim::GameStats)> = self
            .individuals
            .par_iter()
            .enumerate()
            .map(|(idx, model)| {
                let (fitness, stats) =
                    FitnessEvaluator::evaluate_multi_seed(model, start_level, &seeds, &fitness_cfg);
                (idx, fitness, stats)
            })
            .collect();

        // 2. Rank individuals by fitness descending
        let mut ranked = results;
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let total_fit: f32 = ranked.iter().map(|r| r.1).sum();
        let mean_fitness = total_fit / ranked.len() as f32;

        let (top_idx, top_fit, ref top_stats) = ranked[0];

        for (_, _, stats) in &ranked {
            if stats.score > self.best_score {
                self.best_score = stats.score;
            }
            if stats.lines > self.best_lines {
                self.best_lines = stats.lines;
            }
        }

        let mut is_new_record = false;
        if top_fit > self.best_fitness {
            self.best_fitness = top_fit;
            self.best_model = self.individuals[top_idx].clone();
            is_new_record = true;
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

        // 3. Checkpoint & log
        let log_base = log_dir.as_ref();
        let _ = CheckpointManager::append_metric(log_base.join("training_log.jsonl"), &metric);

        if is_new_record {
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
            let _ =
                CheckpointManager::save_checkpoint(log_base.join("checkpoints/best.bin"), &payload);
            let _ = CheckpointManager::write_death_snapshot(
                log_base.join(format!("traces/gen_{:04}_record.txt", gen)),
                gen,
                top_stats,
            );
        }

        // Periodic checkpoint
        if gen.is_multiple_of(10) || is_new_record {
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

        // 4. Reproduce: Elites + Crossover + Gaussian Mutation
        let mut new_pop = Vec::with_capacity(self.config.pop_size);
        let mut rng = StdRng::seed_from_u64(gen as u64 * 31337 + 1);

        // Elitism: Preserve top K untouched
        for &(idx, _, _) in ranked.iter().take(self.config.elite_count) {
            new_pop.push(self.individuals[idx].clone());
        }

        // Fill remainder with mutated offspring of top 50%
        let mating_pool_size = (self.config.pop_size / 2).max(self.config.elite_count);
        let top_indices: Vec<usize> = ranked.iter().take(mating_pool_size).map(|r| r.0).collect();

        while new_pop.len() < self.config.pop_size {
            let p1_idx = top_indices[rand::Rng::gen_range(&mut rng, 0..mating_pool_size)];
            let p2_idx = top_indices[rand::Rng::gen_range(&mut rng, 0..mating_pool_size)];

            let mut child = EvaluationMLP::crossover(
                &self.individuals[p1_idx],
                &self.individuals[p2_idx],
                &mut rng,
            );
            child.mutate(
                &mut rng,
                self.config.mutation_rate,
                self.config.mutation_sigma,
            );
            new_pop.push(child);
        }

        self.individuals = new_pop;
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
        assert_eq!(gen1_a, gen1_b, "Seeds for the same generation must be deterministic");
        assert_eq!(gen1_a.len(), 8);
    }

    #[test]
    fn generational_seeds_rotate_and_exclude_held_out_seeds() {
        let master = 0x1337_CAFE_BEEF;
        let gen1 = generate_generational_seeds(master, 1, 8);
        let gen2 = generate_generational_seeds(master, 2, 8);
        let gen3 = generate_generational_seeds(master, 3, 8);

        // Rotating across generations
        assert_ne!(gen1, gen2, "Seeds must rotate between generation 1 and 2");
        assert_ne!(gen2, gen3, "Seeds must rotate between generation 2 and 3");

        // Verify none collide with 10 held-out benchmark seeds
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
}
