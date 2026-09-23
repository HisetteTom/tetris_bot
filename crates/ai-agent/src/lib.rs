//! Neural AI Tetris agent, hybrid feature extractor, and parallel evolutionary training.

pub mod benchmark;
pub mod checkpoint;
pub mod evolution;
pub mod features;
pub mod fitness;
pub mod hand_prior;
pub mod model;
pub mod phase;

pub use benchmark::{
    drought_seeds, max_i_drought, Benchmark, BenchmarkReport, SeedResult, DROUGHT_WINDOW,
    I_PIECE_ID,
};
pub use checkpoint::{CheckpointManager, CheckpointPayload, GenerationMetric};
pub use evolution::{Population, TrainerConfig};
pub use features::FeatureExtractor;
pub use fitness::{FitnessConfig, FitnessEvaluator};
pub use hand_prior::HandPrior;
pub use model::{EvaluationMLP, INPUT_DIM};
pub use phase::PhaseUs;
