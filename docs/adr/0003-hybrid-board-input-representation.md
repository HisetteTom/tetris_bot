# 3. Hybrid Board Input Representation for Evaluation MLP

Date: 2026-09-13

## Status

Accepted

## Context

The candidate evaluation model must assess hypothetical board states rapidly during beam search.
A pure raw grid (200 binary cells) without prior structure requires extensive search time and large populations to discover spatial concepts such as covered holes, column contours, and well cavities. Conversely, a purely linear feature model (e.g., El-Tetris/Dellacherie weights) cannot learn non-linear threshold behaviors or complex local piece cavity arrangements, capping its peak performance.

## Decision

We adopt a **Hybrid Feature Representation** feeding into a lightweight feedforward neural network (`Evaluation MLP`):
1. **Raw Grid Component**: Flattened 200-element binary array representing the locked $10 \times 20$ playfield.
2. **Topological Feature Component**:
   * 10 normalized column heights.
   * Maximum column height.
   * Total hole count and covered hole depth.
   * Aggregate bumpiness (absolute adjacent height deltas).
   * Rightmost well depth and clean well indicator flag.
   * Lines cleared on this specific transition.
   * One-hot encoding of the upcoming lookahead piece.
3. **Network Shape**: 2-layer MLP (e.g., $\sim 228 \to 64 \to 32 \to 1$) with activation functions designed for fast SIMD/AVX evaluation.

## Consequences

### Positive
* Fast convergence: spatial features immediately anchor basic survival and well-building behaviors.
* High expressiveness: raw grid features enable the network to learn subtle local parity, overhangs, and survival tucks that hand-crafted linear heuristics miss.
* Sub-microsecond CPU inference per candidate state; zero GPU requirement.

### Negative / Trade-offs
* Input feature vector dimension is larger than a pure feature model, requiring slightly more memory during population forward passes.
