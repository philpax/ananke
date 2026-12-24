//! A sliding-window count of something that should not keep happening. The
//! auto-restart cap and the start-failure cap are both one of these, measured
//! against the same `max_restarts` and `flap_window`.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::time::Duration;

use tokio::time::Instant;

/// When something happened, oldest first. Monotonic, so a wall clock that
/// steps cannot empty or fill the window.
#[derive(Debug, Default)]
pub(crate) struct FlapHistory(Vec<Instant>);

impl FlapHistory {
    pub(crate) fn record(&mut self, now: Instant) {
        self.0.push(now);
    }

    /// How often it happened within the last `window`. Forgets the rest.
    pub(crate) fn count(&mut self, now: Instant, window: Duration) -> u32 {
        self.0.retain(|t| now.duration_since(*t) < window);
        self.0.len() as u32
    }

    /// The most recent time it happened.
    pub(crate) fn last(&self) -> Option<Instant> {
        self.0.last().copied()
    }

    /// Start over, with a fresh budget.
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_window_counts() {
        let window = Duration::from_secs(10);
        let start = Instant::now();
        let mut history = FlapHistory::default();
        assert_eq!(history.count(start, window), 0);
        assert_eq!(history.last(), None);

        history.record(start);
        history.record(start + Duration::from_secs(6));
        assert_eq!(history.count(start + Duration::from_secs(9), window), 2);
        assert_eq!(history.count(start + Duration::from_secs(10), window), 1);

        assert_eq!(history.last(), Some(start + Duration::from_secs(6)));

        history.clear();
        assert_eq!(history.count(start + Duration::from_secs(10), window), 0);
    }
}
