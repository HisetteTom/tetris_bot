# Domain Context: Tetris AI & Simulator

## Glossary

### Placement Policy
An autonomous decision model evaluated once per active piece spawn that scores or selects a target landing tuple $(X, \text{orientation})$ from all legally reachable landing positions.

### Bitboard Simulator
A specialized headless game engine executing NES Tetris piece spawning, collision, line clearing, and scoring directly on compact 16-bit integer rows (`[u16; 20]`), bypassing cycle-by-cycle NES hardware emulation for maximum training throughput.

### Controller Walk
The deterministic input synthesizer that maps an active tetromino from its spawn anchor to a chosen target $(X, \text{orientation})$ using optimal, frame-timed joypad pulses (`Left`, `Right`, `A`, `B`, `Down`). Replayed directly in the desktop app with real-time RAM desync monitoring and dynamic mid-fall replanning ([ADR-0012](docs/adr/0012-exact-walk-replay-with-desync-replanning.md)).

### Reachability Filter
A geometric and timing constraint evaluator that filters candidate placements by verifying whether the placement can complete before gravity forces the piece to lock at the active level's drop cadence. Used analytically in headless training via `is_reachable` (microseconds), while the BFS `Controller Walk` generates exact button frames for live emulator execution.

### HandPrior Baseline Heuristic
A linear heuristic evaluating column heights, holes, bumpiness, usable right well depth, ready rows, and speed danger. In the direct evaluation architecture ([ADR-0010](docs/adr/0010-direct-neural-evaluation-without-heuristic-gating.md)), its components serve as informative features within the input vector rather than a restrictive pre-filter shortlist gate.

### Candidate Network
An individual neural network or parameter vector within an evolutionary population that evaluates post-placement board states and outputs a scalar preference score.

### Generation
A discrete cycle of the evolutionary loop in which an entire population of candidate networks plays benchmark games, receives fitness evaluations, and produces mutated offspring for the subsequent iteration.

### Fitness Function
A multi-signal scalar objective combining in-game score, quadratic Tetris-rate reward ($+200\text{k} \times \text{TRate}^2$), safe-height line burn penalties, piece survival floor, and hole penalties across multiple seeds ([ADR-0011](docs/adr/0011-tetris-dominant-fitness-and-rotating-evaluation.md)).

### Multi-Seed Evaluation
The protocol of assessing a candidate network across rotating pseudo-random seeds per generation, combined with a fixed held-out seed suite to measure drought resilience and prevent sequence overfitting.

### Curriculum Piece Scaling
The progressive scaling of the evaluation piece cap during training (e.g. from 500 up to 1,200+ pieces) ensuring evolutionary pressure continues toward multi-million marathon survival rather than plateauing at early survival caps.

### Cold-Start Gradient
Dense auxiliary feedback (such as piece placement counts) that provides non-zero fitness variance during initial generations before any network has learned to complete a line clear.

### Hybrid Feature Vector
A normalized 70-element input tensor combining column-by-column metrics (heights, holes, covered blocks, well depths), global topological summaries, piece one-hot encodings (active and next), level, and lines cleared.

### Evaluation MLP
A compact feedforward neural network evaluating the Hybrid Feature Vector of each prospective landing to produce a scalar goodness score used by the beam search.

### Generation Metric Record
A compact structured record appended once per generation tracking population fitness, top score, line counts, Tetris rate, and training throughput.

### Death Snapshot
A post-mortem record captured upon top-out containing the terminal board matrix, hole distribution, and final sequence of placements to diagnose the root cause of death.

### Checkpoint Resume
The capability to reload an evolutionary population around a saved model to continue training or branch into new curricula, re-establishing record baselines via standardized held-out benchmarks ([ADR-0013](docs/adr/0013-standardized-held-out-benchmark-checkpointing.md)).

### Neural Telemetry HUD
The right-hand desktop interface rendering active model generation, candidate rankings, inference latency, and live AI vs heuristic bot comparative predictions.

### Train-Observe-Resume Loop
The workflow cycle where an operator trains headlessly across multicore CPU threads, loads the checkpoint into the desktop application for visual inspection, and resumes training seamlessly from the saved generation.

### Bitboard Engine Crate
The standalone, zero-dependency library providing deterministic NES bitboard simulation, LFSR piece generation, and placement reachability rules.

### AI Agent Crate
The machine learning and evolutionary training crate encapsulating the Evaluation MLP, hybrid feature extraction, population evolution, and checkpoint serialization.

### Fast-Walk Path
An experimental placement mode (`--fast-walk`, off by default) that scores candidate landings with the cheap kinematic `fast_legal_moves` filter, then plans the frame-exact walk for the winning placement only via an early-exit BFS. Evaluated and **not adopted** because it drifts decisions away from the exact-physics enumeration and its speed win is marginal — see [ADR-0009](docs/adr/0009-fast-walk-placement-path-not-adopted.md) and [docs/perf/PERF.md](docs/perf/PERF.md).

### Placement Phase Timing
Per-decision latency attribution (`enum` / `prior` / `feat` / `mlp` / `look`) recorded by `PhaseUs`, surfaced in the validate JSON/printout and the desktop HUD. Used to show the controller-walk BFS — not the network — dominates placement latency.

### Killscreen Maxout Benchmark
The primary acceptance criteria: an autonomous run starting directly at Level 29 or 30 that achieves at least 1,000,000 points by maintaining a Tetris rate $\ge 50\%$ ($\approx 27+$ Tetrises within $\le 600$ pieces) across held-out deterministic seeds.
