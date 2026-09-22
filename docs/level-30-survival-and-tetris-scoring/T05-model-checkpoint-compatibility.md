# T05: Model and Checkpoint Compatibility

Parent: [Level-30 Survival and Tetris Scoring PRD](PRD.md)

## Scope

Correct hidden-layer bias indexing in `EvaluationMLP`, add a hand-calculated inference test, and define how existing checkpoints are handled. Preserve old checkpoints through an explicit version or conversion path rather than silently changing their outputs.

## Acceptance Criteria

- Forward-pass indexing is independently verified for every hidden neuron.
- Checkpoint files identify the inference layout/version.
- Old checkpoints either load with legacy semantics or are converted with verified output equivalence.
- New and converted models are benchmarked against the pre-change model.

## Dependencies

- T01 benchmark.

## Training Impact

Avoid full retraining if checkpoint conversion preserves behavior; otherwise run only targeted fine-tuning in T07.

## Benchmark comparison (pre-change vs candidate)

Both runs: level 30, cap 600, 10 held-out seeds (`40000, 51161, 62322, 7947, 19108, 30269, 41430, 52591, 63752, 9377`), `validate --release`.

- **Baseline:** `checkpoints_backup_gen188/best.bin` (gen 178, fitness 26,273,174) — same-size pre-change backup that loads under the current `TOTAL_PARAMS=289` layout.
- **Candidate:** `checkpoints/best.bin` (gen 70, fitness 17,370,314) — current post-change candidate.
- **Not benchmarked:** `checkpoints/legacy/best.bin` (12,049 params) — different architecture, rejected by `CheckpointManager::load_checkpoint`; conversion tests in `checkpoint.rs` cover output equivalence instead.

| Metric | Baseline | Candidate |
| --- | --- | --- |
| Median pieces | 170 | **600** |
| Worst pieces | 83 | **97** |
| Median lines | 55 | **235** |
| Median Tetrises | 9 | **18** |
| Median TRate | 61.5% | 33.9% |
| Median score | 367,660 | **925,660** |
| Worst score | 120,280 | 77,500 |
| Avg latency (µs) | 34,328 | 38,236 |
| Median latency (µs) | 33,969 | 39,190 |
| planned≠actual | 0 | 0 |

Traces: baseline `traces/level30_1790096683_validate.json`, candidate `traces/level30_1790096875_validate.json`.

Baseline scores higher TRate but tops out early (median 170 pieces); candidate survives to the piece cap on the median seed. Candidate is the selected checkpoint for T07.

## Status: complete
