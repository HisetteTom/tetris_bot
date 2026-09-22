//! Feedforward Evaluation MLP for board scoring and candidate ranking.

use rand::Rng;
use serde::{Deserialize, Serialize};

pub const INPUT_DIM: usize = 16;
pub const HIDDEN_1: usize = 16;
pub const OUTPUT_DIM: usize = 1;

pub const TOTAL_PARAMS: usize =
    (INPUT_DIM * HIDDEN_1 + HIDDEN_1) + (HIDDEN_1 * OUTPUT_DIM + OUTPUT_DIM);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvaluationMLP {
    pub weights: Vec<f32>,
}

impl EvaluationMLP {
    pub fn new_random<R: Rng>(rng: &mut R) -> Self {
        // Xavier/He initialization variance
        let std1 = (2.0 / INPUT_DIM as f32).sqrt();
        let std2 = (2.0 / HIDDEN_1 as f32).sqrt();

        let mut weights = Vec::with_capacity(TOTAL_PARAMS);

        // Layer 1: weights + biases
        weights.extend((0..INPUT_DIM * HIDDEN_1).map(|_| rng.gen_range(-std1..std1)));
        weights.resize(INPUT_DIM * HIDDEN_1 + HIDDEN_1, 0.0);

        // Layer 2: weights + biases
        weights.extend((0..HIDDEN_1 * OUTPUT_DIM).map(|_| rng.gen_range(-std2..std2)));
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
        let mut idx = 0;

        // Layer 1: INPUT_DIM (16) -> HIDDEN_1 (16)
        let mut h1 = [0.0f32; HIDDEN_1];
        for (i, activation) in h1.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let w_slice = &self.weights[idx..(idx + INPUT_DIM)];
            idx += INPUT_DIM;
            for j in 0..INPUT_DIM {
                sum += x[j] * w_slice[j];
            }
            sum += self.weights[INPUT_DIM * HIDDEN_1 + i];
            // LeakyReLU activation
            *activation = if sum > 0.0 { sum } else { 0.01 * sum };
        }
        idx += HIDDEN_1;

        // Layer 2: HIDDEN_1 (16) -> 1
        let mut out = 0.0f32;
        let w_slice = &self.weights[idx..(idx + HIDDEN_1)];
        for (activation, weight) in h1.iter().zip(w_slice) {
            out += activation * weight;
        }
        out += self.weights[idx + HIDDEN_1];

        out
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
        // Alpha blend parameter per gene or per chromosome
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
    fn every_hidden_neuron_matches_hand_computed_inference() {
        let input = [
            1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0, 11.0, -12.0, 13.0, -14.0, 15.0,
            -16.0,
        ];
        let expected = [
            0.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0, 70.0, 77.0, 84.0, 91.0, 98.0,
            105.0,
        ];
        let mut weights = vec![0.0; TOTAL_PARAMS];
        for i in 0..HIDDEN_1 {
            weights[i * INPUT_DIM..(i + 1) * INPUT_DIM].fill(i as f32 + 1.0);
            weights[INPUT_DIM * HIDDEN_1 + i] = 15.0 * i as f32 + 8.0;
        }
        weights[TOTAL_PARAMS - 1] = 2.5;
        for (i, expected) in expected.into_iter().enumerate() {
            weights[INPUT_DIM * HIDDEN_1 + HIDDEN_1..TOTAL_PARAMS - 1].fill(0.0);
            weights[INPUT_DIM * HIDDEN_1 + HIDDEN_1 + i] = -2.0;
            let model = EvaluationMLP::from_weights(weights.clone());
            assert_eq!(model.forward(&input), 2.5 - 2.0 * expected, "neuron {i}");
            weights[INPUT_DIM * HIDDEN_1 + i] -= 200.0;
            let model = EvaluationMLP::from_weights(weights.clone());
            let expected_negative = 2.5 - 2.0 * (0.01 * (expected - 200.0));
            assert!(
                (model.forward(&input) - expected_negative).abs() < 1e-6,
                "neuron {i}"
            );
            weights[INPUT_DIM * HIDDEN_1 + i] += 200.0;
        }
        weights[INPUT_DIM * HIDDEN_1 + HIDDEN_1..TOTAL_PARAMS - 1].fill(1.0);
        assert_eq!(EvaluationMLP::from_weights(weights).forward(&input), 842.5);
    }

    #[test]
    fn every_input_weight_contributes_to_its_own_hidden_neuron() {
        let mut weights = vec![0.0; TOTAL_PARAMS];
        for i in 0..HIDDEN_1 {
            for j in 0..INPUT_DIM {
                weights[i * INPUT_DIM + j] = (100 * i + j + 1) as f32;
            }
            weights[INPUT_DIM * HIDDEN_1 + i] = (i + 1) as f32;
        }
        for i in 0..HIDDEN_1 {
            weights[INPUT_DIM * HIDDEN_1 + HIDDEN_1..TOTAL_PARAMS - 1].fill(0.0);
            weights[INPUT_DIM * HIDDEN_1 + HIDDEN_1 + i] = 1.0;
            let model = EvaluationMLP::from_weights(weights.clone());
            for j in 0..INPUT_DIM {
                let mut input = [0.0; INPUT_DIM];
                input[j] = 2.0;
                assert_eq!(model.forward(&input), (201 * i + 2 * j + 3) as f32);
            }
        }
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
