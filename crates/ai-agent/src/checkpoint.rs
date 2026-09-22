//! Checkpointing, generation telemetry logging, and death snapshots.

use bincode::Options;
use bitboard_engine::sim::GameStats;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::model::{EvaluationMLP, HIDDEN_1, INPUT_DIM, TOTAL_PARAMS};

const CHECKPOINT_MAGIC: &[u8; 8] = b"TETRMLP\0";
const CHECKPOINT_VERSION: u32 = 1;

fn validate_payload(payload: &CheckpointPayload) -> Result<(), String> {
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

fn convert_legacy_weights(weights: &mut [f32]) {
    let biases: [f32; HIDDEN_1] = std::array::from_fn(|i| weights[(i + 1) * INPUT_DIM + i]);
    weights[INPUT_DIM * HIDDEN_1..INPUT_DIM * HIDDEN_1 + HIDDEN_1].copy_from_slice(&biases);
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointPayload {
    pub generation: usize,
    pub best_model: EvaluationMLP,
    pub best_fitness: f32,
    pub best_score: u32,
    pub best_lines: u32,
    pub population_weights: Vec<Vec<f32>>,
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
        let (encoded, legacy) = if let Some(header) = bytes.strip_prefix(CHECKPOINT_MAGIC) {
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
                    format!("unsupported checkpoint version {version}"),
                ));
            }
            (&header[4..], false)
        } else if bytes.len() > 64 {
            (bytes.as_slice(), true)
        } else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "checkpoint is too short to contain a valid payload",
            ));
        };
        let mut payload: CheckpointPayload = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(encoded.len() as u64)
            .reject_trailing_bytes()
            .deserialize(encoded)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        validate_payload(&payload)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        if legacy {
            convert_legacy_weights(&mut payload.best_model.weights);
            for weights in &mut payload.population_weights {
                convert_legacy_weights(weights);
            }
        }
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
    use crate::model::OUTPUT_DIM;
    use rand::rngs::StdRng;
    use rand::Rng;
    use rand::SeedableRng;

    #[test]
    fn checkpoint_round_trip() {
        let mut rng = StdRng::seed_from_u64(42);
        let model = EvaluationMLP::new_random(&mut rng);
        let payload = CheckpointPayload {
            generation: 10,
            best_model: model.clone(),
            best_fitness: 12345.0,
            best_score: 99999,
            best_lines: 120,
            population_weights: vec![model.weights.clone()],
        };

        let temp_dir = std::env::temp_dir().join("tetris_test_ckpt.bin");
        CheckpointManager::save_checkpoint(&temp_dir, &payload).expect("save succeeds");
        let bytes = fs::read(&temp_dir).unwrap();
        assert_eq!(&bytes[..8], b"TETRMLP\0");
        assert_eq!(&bytes[8..12], &1u32.to_le_bytes());
        assert_eq!(&bytes[12..], bincode::serialize(&payload).unwrap());
        let loaded = CheckpointManager::load_checkpoint(&temp_dir).expect("load succeeds");
        assert_eq!(loaded.population_weights, payload.population_weights);

        assert_eq!(loaded.generation, 10);
        assert_eq!(loaded.best_fitness, 12345.0);
        assert_eq!(loaded.best_model.weights, model.weights);
        let _ = fs::remove_file(temp_dir);
    }

    fn legacy_bytes(payload: &CheckpointPayload) -> Vec<u8> {
        #[derive(Serialize)]
        struct OldModel {
            weights: Vec<f32>,
        }
        #[derive(Serialize)]
        struct OldPayload {
            generation: usize,
            best_model: OldModel,
            best_fitness: f32,
            best_score: u32,
            best_lines: u32,
            population_weights: Vec<Vec<f32>>,
        }
        bincode::serialize(&OldPayload {
            generation: payload.generation,
            best_model: OldModel {
                weights: payload.best_model.weights.clone(),
            },
            best_fitness: payload.best_fitness,
            best_score: payload.best_score,
            best_lines: payload.best_lines,
            population_weights: payload.population_weights.clone(),
        })
        .expect("legacy bincode serialization succeeds")
    }

    #[test]
    fn legacy_payload_round_trips_through_conversion() {
        let mut rng = StdRng::seed_from_u64(7);
        let model = EvaluationMLP::new_random(&mut rng);
        let mut legacy = model.weights.clone();
        for (i, weight) in legacy.iter_mut().enumerate() {
            *weight += i as f32 / 32.0;
        }
        let original_biases: Vec<f32> = (0..HIDDEN_1)
            .map(|i| legacy[(i + 1) * INPUT_DIM + i])
            .collect();
        let population: Vec<Vec<f32>> = (0..3).map(|k| synthetic_legacy_model(100 + k).0).collect();

        let payload = CheckpointPayload {
            generation: 188,
            best_model: EvaluationMLP {
                weights: legacy.clone(),
            },
            best_fitness: 51234.5,
            best_score: 466720,
            best_lines: 933,
            population_weights: population,
        };
        let bytes = legacy_bytes(&payload);
        assert_ne!(&bytes[..8], CHECKPOINT_MAGIC);

        let temp_dir = std::env::temp_dir().join("tetris_test_legacy_ckpt.bin");
        fs::write(&temp_dir, &bytes).expect("legacy fixture write succeeds");
        let loaded = CheckpointManager::load_checkpoint(&temp_dir).expect("legacy load succeeds");
        let _ = fs::remove_file(temp_dir);

        assert_eq!(loaded.generation, 188);
        for (i, bias) in original_biases.iter().enumerate() {
            assert_eq!(loaded.best_model.weights[INPUT_DIM * HIDDEN_1 + i], *bias);
        }
        assert_ne!(loaded.best_model.weights, payload.best_model.weights);
        for (original, converted) in
            std::iter::once((&payload.best_model.weights, &loaded.best_model.weights)).chain(
                payload
                    .population_weights
                    .iter()
                    .zip(&loaded.population_weights),
            )
        {
            assert_eq!(
                &original[..INPUT_DIM * HIDDEN_1],
                &converted[..INPUT_DIM * HIDDEN_1]
            );
            assert_eq!(
                &original[INPUT_DIM * HIDDEN_1 + HIDDEN_1..],
                &converted[INPUT_DIM * HIDDEN_1 + HIDDEN_1..]
            );
            for i in 0..HIDDEN_1 {
                assert_eq!(
                    converted[INPUT_DIM * HIDDEN_1 + i],
                    original[(i + 1) * INPUT_DIM + i]
                );
            }
            let model = EvaluationMLP::from_weights(converted.clone());
            for _ in 0..128 {
                let input = std::array::from_fn(|_| rng.gen_range(-4.0..4.0));
                assert_eq!(
                    model.forward(&input).to_bits(),
                    legacy_forward(original, &input).to_bits()
                );
            }
        }
        let saved = std::env::temp_dir().join("tetris_test_converted_version.bin");
        CheckpointManager::save_checkpoint(&saved, &loaded).unwrap();
        let reloaded = CheckpointManager::load_checkpoint(&saved).unwrap();
        assert_eq!(reloaded.best_model, loaded.best_model);
        assert_eq!(reloaded.population_weights, loaded.population_weights);
        assert_eq!(reloaded.best_score, payload.best_score);
        assert_eq!(reloaded.best_lines, payload.best_lines);
        fs::remove_file(saved).unwrap();
    }

    #[test]
    fn unknown_checkpoint_version_is_rejected() {
        let mut rng = StdRng::seed_from_u64(3);
        let model = EvaluationMLP::new_random(&mut rng);
        let payload = CheckpointPayload {
            generation: 1,
            best_model: model.clone(),
            best_fitness: 1.0,
            best_score: 1,
            best_lines: 1,
            population_weights: vec![model.weights],
        };

        let temp_dir = std::env::temp_dir().join("tetris_test_bad_version.bin");
        let mut bytes = CHECKPOINT_MAGIC.to_vec();
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&bincode::serialize(&payload).expect("serialize succeeds"));
        fs::write(&temp_dir, &bytes).expect("fixture write succeeds");

        let err =
            CheckpointManager::load_checkpoint(&temp_dir).expect_err("unknown version rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        let _ = fs::remove_file(temp_dir);
    }

    #[test]
    fn invalid_payloads_are_rejected_on_save_and_load() {
        let mut rng = StdRng::seed_from_u64(5);
        let model = EvaluationMLP::new_random(&mut rng);
        let mut short = model.weights.clone();
        short.pop();

        let temp_dir = std::env::temp_dir().join("tetris_test_invalid_save.bin");
        let mut payload = CheckpointPayload {
            generation: 1,
            best_model: EvaluationMLP {
                weights: short.clone(),
            },
            best_fitness: 1.0,
            best_score: 1,
            best_lines: 1,
            population_weights: vec![model.weights.clone()],
        };
        assert!(CheckpointManager::save_checkpoint(&temp_dir, &payload).is_err());

        payload.best_model.weights = vec![f32::NAN; TOTAL_PARAMS];
        assert!(CheckpointManager::save_checkpoint(&temp_dir, &payload).is_err());
        let _ = fs::remove_file(temp_dir);

        let temp_dir = std::env::temp_dir().join("tetris_test_invalid_load.bin");
        let mut bytes = CHECKPOINT_MAGIC.to_vec();
        bytes.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&bincode::serialize(&payload).expect("serialize succeeds"));
        fs::write(&temp_dir, &bytes).expect("fixture write succeeds");
        let err =
            CheckpointManager::load_checkpoint(&temp_dir).expect_err("invalid payload rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        let _ = fs::remove_file(temp_dir);
    }

    fn synthetic_legacy_model(seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut legacy = vec![0.0; INPUT_DIM * HIDDEN_1 + HIDDEN_1];
        let mut rng = StdRng::seed_from_u64(seed);
        for weight in legacy[..INPUT_DIM * HIDDEN_1].iter_mut() {
            *weight = rng.gen_range(-1.0..1.0);
        }
        for i in 0..HIDDEN_1 {
            legacy[(i + 1) * INPUT_DIM + i] = 0.25 + 0.1 * i as f32;
        }
        legacy.extend((0..HIDDEN_1 * OUTPUT_DIM).map(|_| rng.gen_range(-1.0..1.0)));
        legacy.extend((0..OUTPUT_DIM).map(|_| rng.gen_range(-1.0..1.0)));
        let mut converted = legacy.clone();
        convert_legacy_weights(&mut converted);
        (legacy, converted)
    }

    #[test]
    fn legacy_conversion_places_original_weights_in_bias_slots() {
        let (legacy, converted) = synthetic_legacy_model(7);

        for i in 0..HIDDEN_1 {
            assert_eq!(
                converted[INPUT_DIM * HIDDEN_1 + i],
                legacy[(i + 1) * INPUT_DIM + i],
                "bias slot {i} should hold the diagonal weight sentinel"
            );
        }
        for i in 0..HIDDEN_1 {
            for j in 0..INPUT_DIM {
                assert_eq!(converted[i * INPUT_DIM + j], legacy[i * INPUT_DIM + j]);
            }
        }
        for (index, value) in legacy
            .iter()
            .enumerate()
            .skip(INPUT_DIM * HIDDEN_1 + HIDDEN_1)
        {
            assert_eq!(converted[index], *value);
        }
    }

    #[test]
    fn converted_checkpoint_preserves_legacy_forward_output() {
        let (legacy, converted) = synthetic_legacy_model(11);
        let input = input_vector();
        let legacy_direct = legacy_forward(&legacy, &input);
        let converted_model = EvaluationMLP::from_weights(converted);
        let converted_output = converted_model.forward(&input);

        assert!((converted_output - legacy_direct).abs() < 1e-6);
    }

    fn legacy_forward(weights: &[f32], input: &[f32; INPUT_DIM]) -> f32 {
        let mut idx = 0;
        let mut hidden = [0.0; HIDDEN_1];
        for (i, activation) in hidden.iter_mut().enumerate() {
            let row = &weights[idx..idx + INPUT_DIM];
            idx += INPUT_DIM;
            let mut sum = 0.0;
            for j in 0..INPUT_DIM {
                sum += input[j] * row[j];
            }
            sum += weights[idx + i];
            *activation = if sum > 0.0 { sum } else { 0.01 * sum };
        }
        idx += HIDDEN_1;
        let mut out = 0.0;
        for activation in hidden {
            out += activation * weights[idx];
            idx += 1;
        }
        out + weights[idx]
    }

    #[test]
    fn manual_old_wire_layout_matches_current_inference_end_to_end() {
        let original = CheckpointPayload {
            generation: 188,
            best_model: EvaluationMLP::new_seeded(42),
            best_fitness: 123.5,
            best_score: 45600,
            best_lines: 120,
            population_weights: vec![EvaluationMLP::new_seeded(43).weights],
        };
        let mut corrected = original.clone();
        for (source, destination) in std::iter::once((
            &original.best_model.weights,
            &mut corrected.best_model.weights,
        ))
        .chain(
            original
                .population_weights
                .iter()
                .zip(&mut corrected.population_weights),
        ) {
            for i in 0..HIDDEN_1 {
                destination[INPUT_DIM * HIDDEN_1 + i] = source[(i + 1) * INPUT_DIM + i];
            }
        }
        let encoded = bincode::serialize(&corrected).unwrap();
        let current: CheckpointPayload = bincode::deserialize(&encoded).unwrap();
        let bytes = bincode::serialize(&original).unwrap();
        let path = std::env::temp_dir().join("tetris_test_manual_old_layout.bin");
        fs::write(&path, bytes).unwrap();
        let loaded = CheckpointManager::load_checkpoint(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(loaded.best_model, current.best_model);
        assert_eq!(loaded.population_weights, current.population_weights);
        for (old, new) in
            std::iter::once((&original.best_model.weights, &loaded.best_model.weights)).chain(
                original
                    .population_weights
                    .iter()
                    .zip(&loaded.population_weights),
            )
        {
            let model = EvaluationMLP::from_weights(new.clone());
            let mut rng = StdRng::seed_from_u64(44);
            for _ in 0..256 {
                let input = std::array::from_fn(|_| rng.gen_range(-2.0..2.0));
                let expected = legacy_forward(old, &input);
                let actual = model.forward(&input);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "actual={actual}, expected={expected}"
                );
            }
        }
    }

    fn input_vector() -> [f32; INPUT_DIM] {
        let mut input = [0.0f32; INPUT_DIM];
        for (value, slot) in input.iter_mut().zip(0..) {
            *value = 0.5 - 0.1 * slot as f32;
        }
        input
    }
}
