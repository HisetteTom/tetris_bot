//! 1:1 reproduction of the NES Tetris 16-bit LFSR PRNG and piece picker (`src/util/core.asm`).

use crate::pieces::SPAWN_TABLE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NesRng {
    pub seed: u16,
    pub spawn_count: u8,
    pub spawn_id: u8,
}

impl NesRng {
    pub fn new(seed: u16) -> Self {
        Self {
            seed,
            spawn_count: 0,
            spawn_id: 0,
        }
    }

    /// Step the 16-bit LFSR once: taps at bit 9 and bit 1.
    #[inline]
    pub fn step_lfsr(&mut self) -> u16 {
        let new_bit = ((self.seed >> 9) ^ (self.seed >> 1)) & 1;
        self.seed = (new_bit << 15) | (self.seed >> 1);
        self.seed
    }

    /// Advance the PRNG 5 times (matching `generateNextPseudorandomNumber5x`).
    #[inline]
    pub fn step_5x(&mut self) {
        for _ in 0..5 {
            self.step_lfsr();
        }
    }

    /// Pick the next tetromino spawn ID using the exact NES logic (`pickRandomTetrimino`).
    pub fn next_tetromino(&mut self) -> u8 {
        self.spawn_count = self.spawn_count.wrapping_add(1);
        let mut index = (self.seed.to_be_bytes()[0].wrapping_add(self.spawn_count)) & 0x07;
        if index == 7 || SPAWN_TABLE[index as usize] == self.spawn_id {
            self.step_lfsr();
            index = ((self.seed.to_be_bytes()[0] & 0x07).wrapping_add(self.spawn_id)) % 7;
        }

        let new_spawn = SPAWN_TABLE[index as usize];
        self.spawn_id = new_spawn;
        new_spawn
    }
}

impl Default for NesRng {
    fn default() -> Self {
        Self::new(0x8988)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfsr_matches_expected_cycle() {
        let mut rng = NesRng::new(0x8988);
        let mut steps = 0;
        loop {
            rng.step_lfsr();
            steps += 1;
            if rng.seed == 0x8988 {
                break;
            }
        }
        assert_eq!(steps, 32767);
    }

    #[test]
    fn piece_distribution_is_valid() {
        let mut rng = NesRng::default();
        for _ in 0..1000 {
            let piece = rng.next_tetromino();
            assert!(SPAWN_TABLE.contains(&piece));
        }
    }
}
