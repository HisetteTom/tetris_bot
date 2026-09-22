# T07: Targeted Validation and Short Fine-Tuning

Parent: [Level-30 Survival and Tetris Scoring PRD](PRD.md)

## Scope

Run corrected checkpoints through the level-30 benchmark, compare against the pre-change baseline, and perform a short resume run only if the policy still needs adaptation. Use held-out seeds and drought-focused sequences.

## Acceptance Criteria

- Baseline and candidate results use the same seeds, caps, and metrics.
- Report average, median, worst-case, and per-seed results rather than only the best run.
- No candidate is promoted based solely on a lucky seed or simulator cap.
- Fine-tuning is stopped when level-30 survival or Tetris rate regresses.
- The selected checkpoint is documented with model/checkpoint version and benchmark results.

## Dependencies

- T01 through T06.

## Training Impact

This is the only ticket expected to require training, and it should be a short targeted run rather than a new large campaign.

## Results

See [T07-results.md](T07-results.md).

## Status: complete
