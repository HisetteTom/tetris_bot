//! Feedforward Evaluation MLP (Residual Hybrid Architecture v2) for board scoring.

use rand::Rng;
use serde::{Deserialize, Serialize};

use bitboard_engine::board::BitBoard;
use crate::features::FeatureExtractor;
use crate::hand_prior::HandPrior;

pub const INPUT_DIM: usize = 70;
pub const HIDDEN_1: usize = 64;
pub const HIDDEN_2: usize = 32;
pub const OUTPUT_DIM: usize = 1;

pub const L1_WEIGHTS: usize = INPUT_DIM * HIDDEN_1;
pub const L1_BIASES: usize = HIDDEN_1;
pub const L1_END: usize = L1_WEIGHTS + L1_BIASES;

pub const L2_WEIGHTS: usize = HIDDEN_1 * HIDDEN_2;
pub const L2_BIASES: usize = HIDDEN_2;
pub const L2_END: usize = L1_END + L2_WEIGHTS + L2_BIASES;

pub const L3_WEIGHTS: usize = HIDDEN_2 * OUTPUT_DIM;
pub const L3_BIASES: usize = OUTPUT_DIM;
pub const TOTAL_PARAMS: usize = L2_END + L3_WEIGHTS + L3_BIASES;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvaluationMLP {
    pub weights: Vec<f32>,
}

impl EvaluationMLP {
    pub fn new_random<R: Rng>(rng: &mut R) -> Self {
        // He/Xavier initialization
        let std1 = (2.0 / INPUT_DIM as f32).sqrt();
        let std2 = (2.0 / HIDDEN_1 as f32).sqrt();
        let std3 = (2.0 / HIDDEN_2 as f32).sqrt() * 0.1; // Small output scale so residual starts near 0

        let mut weights = Vec::with_capacity(TOTAL_PARAMS);

        // Layer 1: weights (70 * 64) + biases (64)
        weights.extend((0..L1_WEIGHTS).map(|_| rng.gen_range(-std1..std1)));
        weights.resize(L1_END, 0.0);

        // Layer 2: weights (64 * 32) + biases (32)
        weights.extend((0..L2_WEIGHTS).map(|_| rng.gen_range(-std2..std2)));
        weights.resize(L2_END, 0.0);

        // Layer 3: weights (32 * 1) + bias (1)
        weights.extend((0..L3_WEIGHTS).map(|_| rng.gen_range(-std3..std3)));
        weights.resize(TOTAL_PARAMS, 0.0);

        Self { weights }
    }

    pub fn new_seeded(seed: u64) -> Self {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        Self::new_random(&mut rng)
    }

    pub fn from_weights(weights: Vec<f32>) -> Self {
        assert_eq!(weights.len(), TOTAL_PARAMS);
        assert!(weights.iter().all(|weight| weight.is_finite()));
        Self { weights }
    }

    #[inline]
    pub fn forward(&self, x: &[f32; INPUT_DIM]) -> f32 {
        // Layer 1: INPUT_DIM (70) -> HIDDEN_1 (64)
        let mut h1 = [0.0f32; HIDDEN_1];
        let mut idx = 0;
        for (i, activation) in h1.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let w_slice = &self.weights[idx..(idx + INPUT_DIM)];
            idx += INPUT_DIM;
            for j in 0..INPUT_DIM {
                sum += x[j] * w_slice[j];
            }
            sum += self.weights[L1_WEIGHTS + i];
            // LeakyReLU activation
            *activation = if sum > 0.0 { sum } else { 0.01 * sum };
        }

        // Layer 2: HIDDEN_1 (64) -> HIDDEN_2 (32)
        let mut h2 = [0.0f32; HIDDEN_2];
        idx = L1_END;
        for (i, activation) in h2.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let w_slice = &self.weights[idx..(idx + HIDDEN_1)];
            idx += HIDDEN_1;
            for j in 0..HIDDEN_1 {
                sum += h1[j] * w_slice[j];
            }
            sum += self.weights[L1_END + L2_WEIGHTS + i];
            // LeakyReLU activation
            *activation = if sum > 0.0 { sum } else { 0.01 * sum };
        }

        // Layer 3: HIDDEN_2 (32) -> OUTPUT_DIM (1)
        idx = L2_END;
        let mut out = 0.0f32;
        let w_slice = &self.weights[idx..(idx + HIDDEN_2)];
        for (activation, weight) in h2.iter().zip(w_slice) {
            out += activation * weight;
        }
        out += self.weights[L2_END + L3_WEIGHTS];

        out
    }

    /// Residual score combining frozen HandPrior heuristic and learned MLP residual.
    #[inline]
    pub fn evaluate_residual(
        &self,
        board: &BitBoard,
        pre: &BitBoard,
        lines_cleared: u8,
        current_piece: u8,
        next_piece: Option<u8>,
        level: u8,
    ) -> f32 {
        let prior = HandPrior::evaluate(board, lines_cleared, level);
        let features =
            FeatureExtractor::extract(board, pre, lines_cleared, current_piece, next_piece, level);
        prior + self.forward(&features)
    }

    /// Mutate individual weights with Gaussian perturbation and occasional exploratory Cauchy jumps.
    pub fn mutate<R: Rng>(&mut self, rng: &mut R, mutation_rate: f32, sigma: f32) {
        for w in self.weights.iter_mut() {
            if rng.gen::<f32>() < mutation_rate {
                // 90% Gaussian perturbation, 10% heavy-tailed Cauchy jump
                let delta = if rng.gen::<f32>() < 0.90 {
                    let u1: f32 = rng.gen::<f32>().max(1e-7);
                    let u2: f32 = rng.gen();
                    let normal = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
                    normal * sigma
                } else {
                    let u: f32 = rng.gen_range(0.01f32..0.99f32);
                    let cauchy = (std::f32::consts::PI * (u - 0.5)).tan();
                    cauchy.clamp(-5.0, 5.0) * (sigma * 1.5)
                };
                *w += delta;
            }
        }
    }

    /// Arithmetic blend recombination (BLX-alpha) between two high-fitness parents.
    pub fn crossover<R: Rng>(parent1: &Self, parent2: &Self, rng: &mut R) -> Self {
        let mut child_weights = Vec::with_capacity(TOTAL_PARAMS);
        let alpha = rng.gen_range(-0.1f32..1.1f32);
        for i in 0..TOTAL_PARAMS {
            let blended = alpha * parent1.weights[i] + (1.0 - alpha) * parent2.weights[i];
            child_weights.push(blended);
        }
        Self {
            weights: child_weights,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn forward_pass_computes_finite_score() {
        let mut rng = StdRng::seed_from_u64(42);
        let model = EvaluationMLP::new_random(&mut rng);
        let input = [0.5f32; INPUT_DIM];
        let score = model.forward(&input);
        assert!(score.is_finite());
    }

    #[test]
    fn residual_evaluation_combines_hand_prior_and_mlp() {
        let mut rng = StdRng::seed_from_u64(42);
        let model = EvaluationMLP::new_random(&mut rng);
        let board = BitBoard::empty();
        let score = model.evaluate_residual(&board, &board, 0, 0x02, Some(0x07), 9);
        assert!(score.is_finite());
    }

    #[test]
    #[should_panic]
    fn from_weights_rejects_wrong_length() {
        EvaluationMLP::from_weights(vec![0.0; TOTAL_PARAMS - 1]);
    }

    #[test]
    #[should_panic]
    fn from_weights_rejects_nonfinite_parameters() {
        EvaluationMLP::from_weights(vec![f32::INFINITY; TOTAL_PARAMS]);
    }

    #[test]
    fn mutation_modifies_weights() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut model = EvaluationMLP::new_random(&mut rng);
        let original = model.weights.clone();
        model.mutate(&mut rng, 0.2, 0.1);
        assert_ne!(model.weights, original);
    }
}
