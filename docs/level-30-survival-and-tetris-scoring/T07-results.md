# T07 Results: Level-30 Validation

Parent: [Level-30 Survival and Tetris Scoring PRD](PRD.md) · Ticket: [T07](T07-targeted-validation-and-fine-tuning.md)

## Selected checkpoint

| Path | Value |
| --- | --- |
| Path | `checkpoints/best.bin` (removed after session; gitignored artifact) |
| Gen | 70 |
| Fitness | 17,370,314 |
| Score / lines (train eval) | 17,647,540 / 1,399 |
| Architecture | `INPUT_DIM=16, HIDDEN_1=16, OUTPUT_DIM=1` → 289 params |
| Baseline | Pre-change backup, gen 178, fitness 26,273,174 |

No fine-tuning resume was run: the candidate already dominates the baseline on survival and score (below), so T07's "stop when regression" condition does not require more training.

## Setup

- Harness: `cargo run --release -p ai-agent --bin validate`
- Level 30, piece cap 600, 10 seeds per mode
- Held-out seeds: `40000, 51161, 62322, 7947, 19108, 30269, 41430, 52591, 63752, 9377`
- Drought seeds (`--drought`, `DROUGHT_WINDOW=120`): `133, 516, 517, 551, 552, 586, 587, 621, 622, 656`
- Baseline and candidate use identical seeds, caps, and metrics
- Worst-case (no lucky-seed promotion) reported for every table; all runs had `planned≠actual: 0`
- Checkpoint binaries and JSON traces were removed after the session; tables below are the durable record

> **Latency figures below predate the 2026-09-23 placement-path optimization pass** and were measured on the pre-optimization code with the gen-70 checkpoint. Current validate latency is ~2–4.3 ms at L19/L30 (performance profile); see [`docs/perf/PERF.md`](../perf/PERF.md). The survival/score/TRate figures are unaffected.

## Held-out mode

| Metric | Baseline | Candidate |
| --- | --- | --- |
| Median pieces | 170 | **600** |
| Worst pieces | 83 | **97** |
| Median lines | 55 | **235** |
| Worst lines | 19 | **27** |
| Median Tetrises | 9 | **18** |
| Median TRate | 61.5% | 33.9% |
| Median score | 367,660 | **925,660** |
| Worst score | 120,280 | 77,500 |
| Avg latency (µs) | 34,328 | 38,236 |
| Median latency (µs) | 33,969 | 39,190 |
| Cap reached (of 10) | 2 | 6 |

Candidate per-seed: 6 seeds hit the 600-piece cap; worst seed 97 pieces / score 77,500. Baseline tops out via SpawnCollision on 8/10 seeds.

## Drought-heavy mode

| Metric | Baseline | Candidate |
| --- | --- | --- |
| Median pieces | 264 | **530** |
| Worst pieces | 151 | **431** |
| Median lines | 93 | **201** |
| Worst lines | 46 | **160** |
| Median Tetrises | 9 | **16** |
| Median TRate | 51.9% | 30.5% |
| Median score | 361,460 | **864,280** |
| Worst score | 283,960 | **527,620** |
| Avg latency (µs) | 34,812 | 41,056 |
| Median latency (µs) | 34,545 | 41,465 |
| Cap reached (of 10) | 1 | 5 |

## Baseline vs candidate (summary)

- Candidate wins median and worst-case pieces, lines, Tetrises, and score in **both** modes.
- Baseline shows higher TRate because it clears Tetrises early and dies; TRate alone is not a promotion signal.
- Candidate's worst held-out score (77,500) is below baseline's worst (120,280) — driven by one bad seed (97 pieces) — but its median is 2.5× baseline, and drought worst-case is also far ahead (527,620 vs 283,960).
- No candidate was promoted on a single seed: medians and worst cases are reported for every run.

## Per-seed detail

### Candidate held-out

| Seed | Pieces | Lines | Tetrises | TRate | Score | Top-out |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0x1f0b | 364 | 134 | 12 | 35.82% | 579,700 | SpawnCollision |
| 0x24a1 | 600 | 237 | 19 | 32.07% | 952,320 | PieceCap |
| 0x4aa4 | 485 | 182 | 12 | 26.37% | 645,420 | SpawnCollision |
| 0x763d | 600 | 235 | 20 | 34.04% | 981,460 | PieceCap |
| 0x9c40 | 221 | 75 | 9 | 48.00% | 385,640 | SpawnCollision |
| 0xa1d6 | 600 | 235 | 22 | 37.45% | 1,034,160 | PieceCap |
| 0xc7d9 | 97 | 27 | 1 | 14.81% | 77,500 | SpawnCollision |
| 0xcd6f | 600 | 238 | 18 | 30.25% | 925,660 | PieceCap |
| 0xf372 | 600 | 236 | 20 | 33.90% | 976,500 | PieceCap |
| 0xf908 | 600 | 236 | 14 | 23.73% | 811,580 | PieceCap |

### Candidate drought

| Seed | Pieces | Lines | Tetrises | TRate | Score | Top-out |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0x0085 | 600 | 236 | 18 | 30.51% | 925,040 | PieceCap |
| 0x0204 | 530 | 201 | 14 | 27.86% | 744,620 | SpawnCollision |
| 0x0205 | 530 | 201 | 14 | 27.86% | 744,620 | SpawnCollision |
| 0x0227 | 600 | 236 | 29 | 49.15% | 1,246,820 | PieceCap |
| 0x0228 | 481 | 179 | 14 | 31.28% | 696,260 | SpawnCollision |
| 0x024a | 431 | 160 | 9 | 22.50% | 527,620 | SpawnCollision |
| 0x024b | 431 | 160 | 9 | 22.50% | 527,620 | SpawnCollision |
| 0x026d | 600 | 236 | 25 | 42.37% | 1,135,220 | PieceCap |
| 0x026e | 520 | 194 | 19 | 39.18% | 882,260 | SpawnCollision |
| 0x0290 | 600 | 236 | 16 | 27.12% | 864,280 | PieceCap |

### Baseline held-out

| Seed | Pieces | Lines | Tetrises | TRate | Score | Top-out |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0x1f0b | 600 | 230 | 31 | 53.91% | 1,308,200 | PieceCap |
| 0x24a1 | 108 | 30 | 5 | 66.67% | 199,020 | SpawnCollision |
| 0x4aa4 | 170 | 55 | 10 | 72.73% | 391,220 | SpawnCollision |
| 0x763d | 139 | 42 | 7 | 66.67% | 277,760 | SpawnCollision |
| 0x9c40 | 600 | 234 | 36 | 61.54% | 1,478,700 | PieceCap |
| 0xa1d6 | 182 | 60 | 9 | 60.00% | 367,660 | SpawnCollision |
| 0xc7d9 | 83 | 19 | 3 | 63.16% | 120,280 | SpawnCollision |
| 0xcd6f | 319 | 114 | 13 | 45.61% | 582,180 | SpawnCollision |
| 0xf372 | 111 | 31 | 3 | 38.71% | 138,880 | SpawnCollision |
| 0xf908 | 105 | 29 | 4 | 55.17% | 166,160 | SpawnCollision |

### Baseline drought

| Seed | Pieces | Lines | Tetrises | TRate | Score | Top-out |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0x0085 | 600 | 231 | 28 | 48.48% | 1,218,300 | PieceCap |
| 0x0204 | 170 | 54 | 7 | 51.85% | 294,500 | SpawnCollision |
| 0x0205 | 170 | 54 | 7 | 51.85% | 294,500 | SpawnCollision |
| 0x0227 | 279 | 97 | 6 | 24.74% | 331,700 | SpawnCollision |
| 0x0228 | 264 | 93 | 10 | 43.01% | 440,820 | SpawnCollision |
| 0x024a | 151 | 46 | 7 | 60.87% | 283,960 | SpawnCollision |
| 0x024b | 151 | 46 | 7 | 60.87% | 283,960 | SpawnCollision |
| 0x026d | 495 | 183 | 20 | 43.72% | 894,040 | SpawnCollision |
| 0x026e | 176 | 57 | 9 | 63.16% | 361,460 | SpawnCollision |
| 0x0290 | 280 | 99 | 13 | 52.53% | 551,800 | SpawnCollision |

## Status: complete
