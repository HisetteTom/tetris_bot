# 10. Direct Neural Evaluation Without Heuristic Gating

Date: 2026-10-05

## Status

Accepted

## Context

The agent suffered from scoring stagnation (~500k points), clearing single lines rather than setting up Tetrises.
Investigation revealed that candidate placements were pre-filtered by a frozen heuristic (`HandPrior`) that only passed the top 10 candidates (`SHORTLIST_K1 = 10`) to the neural network. Because `HandPrior` rewarded immediate line clears and penalized stack height and bumpiness, legitimate Tetris-building moves were routinely eliminated before the neural network ever evaluated them. Furthermore, residual scoring (`prior + forward(&f)`) gave the neural network negligible decision leverage.

Inference microbenchmarks demonstrated that forward passes across all candidate placements (~20–34 legal landings per piece) take under 1ms per decision, well within the 16.6ms budget of a 60 FPS NES frame.

## Decision

1. **Remove HandPrior Shortlisting Gate**: The candidate shortlist mechanism is eliminated. All legally reachable placements (~20–34 landings per piece) are evaluated directly by the neural network with lookahead.
2. **Direct Value Evaluation**: The neural network directly outputs the state value/goodness score rather than acting as a small residual perturbation on a frozen linear heuristic that favors line-burns.
3. **Auxiliary Heuristic Signal**: `HandPrior` metrics (or clean well depth / hole features) remain solely as input features within the feature extractor tensor rather than as an immutable gating filter.

## Consequences

### Positive
* The neural policy has unrestricted access to evaluate clean Tetris-stacking and column-9 well preparation moves.
* Eliminates the bias toward single-line clearing hardcoded into `HandPrior`.
* True end-to-end policy accountability across all legal landings.

### Negative / Trade-offs
* Increases rollout compute per piece by ~2–3× during headless neuroevolution (from ~270µs to ~800–1000µs per placement), requiring efficient batched/SIMD forward passes or slightly smaller population/generation settings to maintain wall-clock training velocity.
