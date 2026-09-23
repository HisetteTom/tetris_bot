//! Phase-level latency instrumentation for placement decisions.

use serde::Serialize;

/// Microseconds spent in each stage of one placement decision.
#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq, Eq)]
pub struct PhaseUs {
    pub enumerate_us: u64,
    pub prior_us: u64,
    pub extract_us: u64,
    pub forward_us: u64,
    pub lookahead_us: u64,
    pub total_us: u64,
}

impl PhaseUs {
    #[inline]
    pub fn accumulate(&mut self, other: &PhaseUs) {
        self.enumerate_us += other.enumerate_us;
        self.prior_us += other.prior_us;
        self.extract_us += other.extract_us;
        self.forward_us += other.forward_us;
        self.lookahead_us += other.lookahead_us;
        self.total_us += other.total_us;
    }

    pub fn averaged(&self, n: u64) -> PhaseUs {
        let n = n.max(1);
        PhaseUs {
            enumerate_us: self.enumerate_us / n,
            prior_us: self.prior_us / n,
            extract_us: self.extract_us / n,
            forward_us: self.forward_us / n,
            lookahead_us: self.lookahead_us / n,
            total_us: self.total_us / n,
        }
    }
}
