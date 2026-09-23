# Domain Context: Tetris AI & Simulator

## Glossary

### Placement Policy
An autonomous decision model evaluated once per active piece spawn that scores or selects a target landing tuple $(X, \text{orientation})$ from all legally reachable landing positions.

### Bitboard Simulator
A specialized headless game engine executing NES Tetris piece spawning, collision, line clearing, and scoring directly on compact 16-bit integer rows (`[u16; 20]`), bypassing cycle-by-cycle NES hardware emulation for maximum training throughput.

### Controller Walk
The deterministic input synthesizer that maps an active tetromino from its spawn anchor to a chosen target $(X, \text{orientation})$ using optimal, frame-timed joypad pulses (`Left`, `Right`, `A`, `B`, `Down`).

### Reachability Filter
A geometric and timing constraint evaluator that filters candidate placements by verifying whether the placement can complete before gravity forces the piece to lock at the active level's drop cadence. Used analytically in headless training via `is_reachable` (microseconds), while the BFS `Controller Walk` generates exact button frames for live emulator execution.

### HandPrior Baseline Heuristic
A frozen, hardcoded linear heuristic (evaluating column heights, holes, bumpiness, usable right well depth, ready rows, and speed danger) providing instant baseline line-clearing and Tetris-building competence to the Residual MLP architecture from generation 0.

### Candidate Network
An individual neural network or parameter vector within an evolutionary population that evaluates post-placement board states and outputs a scalar preference score.

### Generation
A discrete cycle of the evolutionary loop in which an entire population of candidate networks plays benchmark games, receives fitness evaluations, and produces mutated offspring for the subsequent iteration.

### Fitness Function
A multi-signal scalar objective combining in-game score, scaled Tetris clears, piece survival count, and hole penalties across multiple deterministic seeds to rank individuals for elite selection.

### Multi-Seed Evaluation
The protocol of assessing a candidate network across multiple deterministic PRNG seeds to filter out lucky piece sequences and measure drought resilience.

### Cold-Start Gradient
Dense auxiliary feedback (such as piece placement counts) that provides non-zero fitness variance during initial generations before any network has learned to complete a line clear.

### Hybrid Feature Vector
A normalized input tensor combining the 200-bit post-placement board state with explicit topological summaries (column heights, hole counts, bumpiness, well depth, and cleared lines) and lookahead piece encoding.

### Evaluation MLP
A compact feedforward neural network evaluating the Hybrid Feature Vector of each prospective landing to produce a scalar goodness score used by the beam search.

### Generation Metric Record
A compact structured record appended once per generation tracking population fitness, top score, line counts, Tetris rate, and training throughput.

### Death Snapshot
A post-mortem record captured upon top-out containing the terminal board matrix, hole distribution, and final sequence of placements to diagnose the root cause of death.

### Checkpoint Resume
The capability to re-seed an evolutionary population around the parameters of a previously saved elite network to continue training or branch into new curricula.

### Neural Telemetry HUD
The right-hand desktop interface rendering active model generation, candidate rankings, inference latency, and live AI vs heuristic bot comparative predictions.

### Train-Observe-Resume Loop
The workflow cycle where an operator trains headlessly across multicore CPU threads, loads the checkpoint into the desktop application for visual inspection, and resumes training seamlessly from the saved generation.

### Bitboard Engine Crate
The standalone, zero-dependency library providing deterministic NES bitboard simulation, LFSR piece generation, and placement reachability rules.

### AI Agent Crate
The machine learning and evolutionary training crate encapsulating the Evaluation MLP, hybrid feature extraction, population evolution, and checkpoint serialization.
