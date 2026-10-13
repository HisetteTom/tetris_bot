use rand::Rng;
use serde::{Deserialize, Serialize};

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
        let std1 = (2.0 / INPUT_DIM as f32).sqrt();
        let std2 = (2.0 / HIDDEN_1 as f32).sqrt();
        let std3 = (2.0 / HIDDEN_2 as f32).sqrt() * 0.1;

        let mut weights = Vec::with_capacity(TOTAL_PARAMS);

        weights.extend((0..L1_WEIGHTS).map(|_| rng.gen_range(-std1..std1)));
        weights.resize(L1_END, 0.0);

        weights.extend((0..L2_WEIGHTS).map(|_| rng.gen_range(-std2..std2)));
        weights.resize(L2_END, 0.0);

        weights.extend((0..L3_WEIGHTS).map(|_| rng.gen_range(-std3..std3)));
        weights.resize(TOTAL_PARAMS, 0.0);

        Self { weights }
    }

    pub fn new_seeded(seed: u64) -> Self {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        Self::new_random(&mut rng)
    }

    pub fn new_baseline() -> Self {
        let mut weights = vec![0.0f32; TOTAL_PARAMS];

        let mapping: [(usize, f32); 32] = [
            (40, -80.0),
            (41, -40.0),
            (42, -120.0),
            (43, -1000.0),
            (48, 30.0),
            (49, 20.0),
            (50, -150.0),
            (51, 250.0),
            (53, 30.0),
            (69, 80.0),
            (44, -30.0),
            (45, -40.0),
            (47, -300.0),
            (52, -40.0),
            (0, -15.0),
            (1, -15.0),
            (2, -15.0),
            (3, -35.0),
            (4, -40.0),
            (5, -35.0),
            (6, -15.0),
            (7, -15.0),
            (8, -15.0),
            (9, -20.0),
            (10, -50.0),
            (11, -50.0),
            (12, -50.0),
            (13, -50.0),
            (14, -50.0),
            (15, -50.0),
            (16, -50.0),
            (17, -50.0),
        ];

        for (k, &(feat_idx, coeff)) in mapping.iter().enumerate() {
            weights[(2 * k) * INPUT_DIM + feat_idx] = 1.0;
            weights[(2 * k + 1) * INPUT_DIM + feat_idx] = -1.0;

            weights[L1_END + k * HIDDEN_1 + (2 * k)] = 1.0;

            weights[L2_END + k] = coeff;
        }

        Self { weights }
    }

    pub fn from_weights(weights: Vec<f32>) -> Self {
        assert_eq!(weights.len(), TOTAL_PARAMS);
        assert!(weights.iter().all(|weight| weight.is_finite()));
        Self { weights }
    }

    #[inline(always)]
    fn dot_f32<const N: usize>(a: &[f32; N], b: &[f32]) -> f32 {
        debug_assert!(b.len() >= N);
        let mut acc = [0.0f32; 8];
        let chunks = N / 8;
        for c in 0..chunks {
            let base = c * 8;
            for k in 0..8 {
                acc[k] += a[base + k] * b[base + k];
            }
        }
        let rem_base = chunks * 8;
        for k in 0..(N % 8) {
            acc[k] += a[rem_base + k] * b[rem_base + k];
        }
        ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
    }

    #[inline]
    pub fn forward(&self, x: &[f32; INPUT_DIM]) -> f32 {
        let w = &self.weights;

        let mut h1 = [0.0f32; HIDDEN_1];
        for (i, activation) in h1.iter_mut().enumerate() {
            let row = &w[i * INPUT_DIM..(i + 1) * INPUT_DIM];
            let sum = Self::dot_f32(x, row);
            let s = sum + w[L1_WEIGHTS + i];
            *activation = if s > 0.0 { s } else { 0.01 * s };
        }

        let mut h2 = [0.0f32; HIDDEN_2];
        let l2_base = L1_END;
        for (i, activation) in h2.iter_mut().enumerate() {
            let row = &w[l2_base + i * HIDDEN_1..l2_base + (i + 1) * HIDDEN_1];
            let sum = Self::dot_f32(&h1, row);
            let s = sum + w[l2_base + L2_WEIGHTS + i];
            *activation = if s > 0.0 { s } else { 0.01 * s };
        }

        let l3 = &w[L2_END..L2_END + HIDDEN_2];
        let out = Self::dot_f32(&h2, l3) + w[L2_END + L3_WEIGHTS];
        out
    }

    pub fn mutate<R: Rng>(&mut self, rng: &mut R, mutation_rate: f32, sigma: f32) {
        for w in self.weights.iter_mut() {
            if rng.gen::<f32>() < mutation_rate {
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
