//! Micro-benchmarks for placement hot path (MLP, features, prior, lookahead).

use std::hint::black_box;

use ai_agent::{EvaluationMLP, FeatureExtractor, FitnessEvaluator, HandPrior};
use bitboard_engine::BitBoard;
use criterion::{criterion_group, criterion_main, Criterion};

fn sample_board() -> BitBoard {
    let mut b = BitBoard::empty();
    for r in 16..20 {
        b.0[r] = 0x01FF;
    }
    b.0[15] |= 1 << 3;
    b.0[14] |= 1 << 0;
    b
}

fn bench_hotpath(c: &mut Criterion) {
    let model = EvaluationMLP::new_seeded(42);
    let board = sample_board();
    let pre = board;
    let feats = FeatureExtractor::extract(&board, &pre, 2, 0x11, Some(0x15), 19);

    c.bench_function("mlp_forward", |b| {
        b.iter(|| black_box(model.forward(black_box(&feats))))
    });

    c.bench_function("hand_prior", |b| {
        b.iter(|| black_box(HandPrior::evaluate(black_box(&board), 2, 19)))
    });

    c.bench_function("feature_extract", |b| {
        b.iter(|| {
            black_box(FeatureExtractor::extract(
                black_box(&board),
                black_box(&pre),
                2,
                0x11,
                Some(0x15),
                19,
            ))
        })
    });

    c.bench_function("board_stats", |b| {
        b.iter(|| black_box(board.stats()))
    });

    c.bench_function("best_next_score", |b| {
        b.iter(|| {
            black_box(FitnessEvaluator::best_next_score(
                black_box(&board),
                0x15,
                19,
                &model,
            ))
        })
    });

    // Desktop-like decision: kinematic candidates + shortlist + 2-ply (no BFS walk).
    c.bench_function("desktop_choose_like", |b| {
        b.iter(|| {
            let mut best = f32::NEG_INFINITY;
            let mut cands: Vec<(f32, BitBoard, u8)> = Vec::with_capacity(36);
            for &ori in &[0x02u8, 0x03, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x11, 0x12, 0x13, 0x14, 0x15] {
                let Some(cells) = bitboard_engine::pieces::cells(ori) else { continue };
                let min_dx = cells.iter().map(|c| c.0).min().unwrap_or(0);
                let max_dx = cells.iter().map(|c| c.0).max().unwrap_or(0);
                for x in (-min_dx)..=(9 - max_dx) {
                    let Some(y) = board.landing(&cells, x) else { continue };
                    let (rb, lines) = board.place(&cells, x, y);
                    let prior = HandPrior::evaluate(&rb, lines, 19);
                    cands.push((prior, rb, lines));
                }
            }
            cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for (prior, rb, lines) in cands.iter().take(10) {
                let f = FeatureExtractor::extract(rb, &board, *lines, 0x02, Some(0x15), 19);
                let s1 = prior + model.forward(&f);
                let s2 = FitnessEvaluator::best_next_score(rb, 0x15, 19, &model);
                let total = s1 + 0.5 * s2;
                if total > best {
                    best = total;
                }
            }
            black_box(best)
        })
    });

    // Frame-exact walk generation (validate / ROM parity path).
    c.bench_function("plan_walks_l30", |b| {
        use bitboard_engine::walk::{plan_walks, spawn_anchor};
        b.iter(|| {
            black_box(plan_walks(
                30,
                black_box(&board),
                0x02,
                spawn_anchor(0x02),
                40,
            ))
        })
    });
}

criterion_group!(benches, bench_hotpath);
criterion_main!(benches);
