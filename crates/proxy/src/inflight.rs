//! Per-service in-flight request counting.
//!
//! Proxies hold an [`InflightGuard`] for each request (and for each spliced
//! WebSocket session). The supervisor's drain waits for the count to reach
//! zero, and live readers wake on the counter's [`ChangeSignal`], since a
//! request finishing publishes no event of its own.

use std::{sync::Arc, time::Duration};

use ananke_events::ChangeSignal;
use parking_lot::Mutex;
use tokio::time::Instant;

/// One service's in-flight count, paired with the signal it bumps on every
/// increment and decrement.
pub struct InflightCounter {
    load: Mutex<Load>,
    changed: ChangeSignal,
}

/// Both fields change under one lock, so a reader never sees a count of zero
/// without the time it got there.
#[derive(Default)]
struct Load {
    count: u64,
    last_zero: Option<Instant>,
}

impl InflightCounter {
    pub fn new(changed: ChangeSignal) -> Self {
        Self {
            load: Mutex::default(),
            changed,
        }
    }

    /// A counter whose signal nobody else holds, for callers that only need
    /// the count.
    pub fn detached() -> Arc<Self> {
        Arc::new(Self::new(ChangeSignal::new()))
    }

    pub fn current(&self) -> u64 {
        self.load.lock().count
    }

    /// Whether nothing is in flight at `now` and the count last reached zero at
    /// least `period` ago. A counter that was never raised is quiet.
    pub fn is_quiet(&self, period: Duration, now: Instant) -> bool {
        let load = self.load.lock();
        load.count == 0
            && load
                .last_zero
                .is_none_or(|at| now.saturating_duration_since(at) >= period)
    }
}

/// RAII guard that increments the counter on construction and decrements on
/// drop, notifying the counter's signal both times.
pub struct InflightGuard {
    counter: Arc<InflightCounter>,
}

impl InflightGuard {
    pub fn new(counter: Arc<InflightCounter>) -> Self {
        counter.load.lock().count += 1;
        counter.changed.notify();
        Self { counter }
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        {
            let mut load = self.counter.load.lock();
            load.count -= 1;
            if load.count == 0 {
                load.last_zero = Some(Instant::now());
            }
        }
        self.counter.changed.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_increments_and_decrements() {
        let c = InflightCounter::detached();
        {
            let _g = InflightGuard::new(c.clone());
            assert_eq!(c.current(), 1);
        }
        assert_eq!(c.current(), 0);
    }

    #[test]
    fn multiple_guards_stack() {
        let c = InflightCounter::detached();
        let _g1 = InflightGuard::new(c.clone());
        let _g2 = InflightGuard::new(c.clone());
        let _g3 = InflightGuard::new(c.clone());
        assert_eq!(c.current(), 3);
    }

    #[test]
    fn a_counter_that_was_never_raised_is_quiet() {
        let c = InflightCounter::detached();
        assert!(c.is_quiet(Duration::from_secs(30), Instant::now()));
    }

    /// The period runs from the last request to finish, not the first, and a
    /// new request starts it over.
    #[tokio::test(start_paused = true)]
    async fn quiet_period_runs_from_the_last_time_the_count_reached_zero() {
        const PERIOD: Duration = Duration::from_secs(30);
        let c = InflightCounter::detached();
        let is_quiet = || c.is_quiet(PERIOD, Instant::now());

        let first = InflightGuard::new(c.clone());
        let second = InflightGuard::new(c.clone());
        drop(first);
        tokio::time::advance(PERIOD).await;
        assert!(!is_quiet(), "a request is still in flight");

        drop(second);
        tokio::time::advance(PERIOD - Duration::from_millis(1)).await;
        assert!(!is_quiet());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(is_quiet());

        drop(InflightGuard::new(c.clone()));
        assert!(!is_quiet());
    }

    /// Admission passes no period, and must then see the bare count.
    #[test]
    fn without_a_period_quiet_means_nothing_in_flight() {
        let c = InflightCounter::detached();
        let guard = InflightGuard::new(c.clone());
        assert!(!c.is_quiet(Duration::ZERO, Instant::now()));
        drop(guard);
        assert!(c.is_quiet(Duration::ZERO, Instant::now()));
    }

    #[test]
    fn guard_notifies_on_increment_and_on_drop() {
        let signal = ChangeSignal::new();
        let c = Arc::new(InflightCounter::new(signal.clone()));
        let mut rx = signal.subscribe();

        let guard = InflightGuard::new(c.clone());
        assert!(rx.has_changed().unwrap());
        rx.borrow_and_update();

        drop(guard);
        assert!(rx.has_changed().unwrap());
        assert_eq!(c.current(), 0);
    }
}
