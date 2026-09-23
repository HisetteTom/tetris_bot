//! High-performance NES Tetris bitboard engine and deterministic simulator.

pub mod board;
pub mod pieces;
pub mod prng;
pub mod reachability;
pub mod sim;
pub mod walk;

pub use board::{BitBoard, BoardStats};
pub use prng::NesRng;
pub use reachability::Reach;
pub use sim::{GameSimulator, GameStats, MoveCandidate};
