//! Checkpointing, generation telemetry logging, and death snapshots.

use bincode::Options;
use bitboard_engine::sim::GameStats;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::model::{EvaluationMLP, TOTAL_PARAMS};

pub const CHECKPOINT_MAGIC: &[u8; 8] = b"TETRMLP\0";
pub const CHECKPOINT_VERSION: u32 = 2;
pub const CURRENT_ARCH: &str = "residual_mlp_v2";

fn validate_payload(payload: &CheckpointPayload) -> Result<(), String> {
    if payload.arch != CURRENT_ARCH {
        return Err(format!(
            "unsupported architecture '{}': expected '{CURRENT_ARCH}'",
            payload.arch
        ));
    }
    if !payload.best_fitness.is_finite() {
        return Err("best fitness must be finite".to_owned());
    }
    let validate_weights = |weights: &[f32], name: &str| {
        if weights.len() != TOTAL_PARAMS {
            return Err(format!(
                "{name}: expected {TOTAL_PARAMS} parameters, got {}",
                weights.len()
            ));
        }
        if weights.iter().any(|weight| !weight.is_finite()) {
            return Err(format!("{name}: parameters must be finite"));
        }
        Ok(())
    };
    validate_weights(&payload.best_model.weights, "best model")?;
    for (index, weights) in payload.population_weights.iter().enumerate() {
        validate_weights(weights, &format!("population model {index}"))?;
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointPayload {
    pub generation: usize,
    pub arch: String,
    pub best_model: EvaluationMLP,
    pub best_fitness: f32,
    pub best_score: u32,
    pub best_lines: u32,
    pub population_weights: Vec<Vec<f32>>,
}

impl CheckpointPayload {
    pub fn new(
        generation: usize,
        best_model: EvaluationMLP,
        best_fitness: f32,
        best_score: u32,
        best_lines: u32,
        population_weights: Vec<Vec<f32>>,
    ) -> Self {
        Self {
            generation,
            arch: CURRENT_ARCH.to_string(),
            best_model,
            best_fitness,
            best_score,
            best_lines,
            population_weights,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationMetric {
    pub gen: usize,
    pub best_fitness: f32,
    pub mean_fitness: f32,
    pub best_score: u32,
    pub best_lines: u32,
    pub best_level: u8,
    pub tetrises: u32,
    pub tetris_rate: f32,
    pub elapsed_ms: u128,
}

pub struct CheckpointManager;

impl CheckpointManager {
    pub fn save_checkpoint(
        path: impl AsRef<Path>,
        payload: &CheckpointPayload,
    ) -> std::io::Result<()> {
        validate_payload(payload)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(p)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(CHECKPOINT_MAGIC)?;
        writer.write_all(&CHECKPOINT_VERSION.to_le_bytes())?;
        bincode::serialize_into(&mut writer, payload).map_err(std::io::Error::other)?;
        writer.flush()
    }

    pub fn load_checkpoint(path: impl AsRef<Path>) -> std::io::Result<CheckpointPayload> {
        let bytes = fs::read(path)?;
        let encoded = if let Some(header) = bytes.strip_prefix(CHECKPOINT_MAGIC) {
            let version_bytes: [u8; 4] = header
                .get(..4)
                .and_then(|v| v.try_into().ok())
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "truncated checkpoint version",
                    )
                })?;
            let version = u32::from_le_bytes(version_bytes);
            if version != CHECKPOINT_VERSION {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "incompatible checkpoint version {version}: expected version {CHECKPOINT_VERSION} ({CURRENT_ARCH})"
                    ),
                ));
            }
            &header[4..]
        } else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("legacy checkpoint rejected: expected {CURRENT_ARCH} v{CHECKPOINT_VERSION}"),
            ));
        };

        let payload: CheckpointPayload = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(encoded.len() as u64)
            .reject_trailing_bytes()
            .deserialize(encoded)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        validate_payload(&payload)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(payload)
    }

    pub fn append_metric(path: impl AsRef<Path>, metric: &GenerationMetric) -> std::io::Result<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new().create(true).append(true).open(p)?;
        let line = serde_json::to_string(metric).map_err(std::io::Error::other)?;
        writeln!(file, "{}", line)?;
        Ok(())
    }

    pub fn write_death_snapshot(
        path: impl AsRef<Path>,
        gen: usize,
        stats: &GameStats,
    ) -> std::io::Result<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = File::create(p)?;
        writeln!(file, "==================================================")?;
        writeln!(file, "DEATH SNAPSHOT: Generation {}", gen)?;
        writeln!(
            file,
            "Score: {} | Lines: {} | Level: {}",
            stats.score, stats.lines, stats.level
        )?;
        writeln!(
            file,
            "Pieces Placed: {} | Tetrises: {}",
            stats.pieces_placed, stats.tetrises
        )?;
        writeln!(file, "Holes at Death: {}", stats.holes_at_death)?;
        writeln!(file, "Final Board:")?;
        write!(file, "{}", stats.final_board.to_ascii())?;
        writeln!(file, "==================================================")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn checkpoint_round_trip() {
        let mut rng = StdRng::seed_from_u64(42);
        let model = EvaluationMLP::new_random(&mut rng);
        let payload = CheckpointPayload::new(
            10,
            model.clone(),
            12345.0,
            99999,
            120,
            vec![model.weights.clone()],
        );

        let temp_dir = std::env::temp_dir().join("tetris_test_ckpt_v2.bin");
        CheckpointManager::save_checkpoint(&temp_dir, &payload).expect("save succeeds");
        let bytes = fs::read(&temp_dir).unwrap();
        assert_eq!(&bytes[..8], b"TETRMLP\0");
        assert_eq!(&bytes[8..12], &2u32.to_le_bytes());
        let loaded = CheckpointManager::load_checkpoint(&temp_dir).expect("load succeeds");
        assert_eq!(loaded.arch, CURRENT_ARCH);
        assert_eq!(loaded.generation, 10);
        assert_eq!(loaded.best_fitness, 12345.0);
        assert_eq!(loaded.best_model.weights, model.weights);
        let _ = fs::remove_file(temp_dir);
    }

    #[test]
    fn unknown_or_v1_checkpoint_version_is_rejected() {
        let mut rng = StdRng::seed_from_u64(3);
        let model = EvaluationMLP::new_random(&mut rng);
        let payload = CheckpointPayload::new(
            1,
            model.clone(),
            1.0,
            1,
            1,
            vec![model.weights],
        );

        let temp_dir = std::env::temp_dir().join("tetris_test_bad_version_v2.bin");
        let mut bytes = CHECKPOINT_MAGIC.to_vec();
        bytes.extend_from_slice(&1u32.to_le_bytes()); // Version 1
        bytes.extend_from_slice(&bincode::serialize(&payload).expect("serialize succeeds"));
        fs::write(&temp_dir, &bytes).expect("fixture write succeeds");

        let err =
            CheckpointManager::load_checkpoint(&temp_dir).expect_err("v1 version rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        let _ = fs::remove_file(temp_dir);
    }

    #[test]
    fn invalid_payloads_are_rejected_on_save_and_load() {
        let mut rng = StdRng::seed_from_u64(5);
        let model = EvaluationMLP::new_random(&mut rng);
        let mut short = model.weights.clone();
        short.pop();

        let temp_dir = std::env::temp_dir().join("tetris_test_invalid_save_v2.bin");
        let mut payload = CheckpointPayload::new(
            1,
            EvaluationMLP { weights: short.clone() },
            1.0,
            1,
            1,
            vec![model.weights.clone()],
        );
        assert!(CheckpointManager::save_checkpoint(&temp_dir, &payload).is_err());

        payload.best_model.weights = vec![f32::NAN; TOTAL_PARAMS];
        assert!(CheckpointManager::save_checkpoint(&temp_dir, &payload).is_err());
        let _ = fs::remove_file(temp_dir);

        let temp_dir = std::env::temp_dir().join("tetris_test_invalid_load_v2.bin");
        let mut bytes = CHECKPOINT_MAGIC.to_vec();
        bytes.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&bincode::serialize(&payload).expect("serialize succeeds"));
        fs::write(&temp_dir, &bytes).expect("fixture write succeeds");
        let err =
            CheckpointManager::load_checkpoint(&temp_dir).expect_err("invalid payload rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        let _ = fs::remove_file(temp_dir);
    }
}
