//! Holds a `does_not_fit` verdict steady while its cause comes and goes.
//!
//! A peer cannot be evicted while it serves a request and can be between
//! requests, so a blocked service's verdict alternates between `does_not_fit`
//! and `needs_eviction` as requests arrive. The preview reports
//! `needs_eviction` only once the peer has been idle for [`FIT_HOLD`]. Only
//! the reported verdict is held; admission never reads it.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use ananke_api::internal::fit_verdict::FitVerdict;
use parking_lot::Mutex;
use smol_str::SmolStr;
use tokio::time::Instant;

/// When each service's computed verdict was last `does_not_fit`.
#[derive(Clone, Default)]
pub struct FitHold {
    last_unplaceable: Arc<Mutex<BTreeMap<SmolStr, Instant>>>,
}

impl FitHold {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget every service that `is_configured` rejects, so one that is
    /// removed and added again does not inherit a hold.
    pub fn prune(&self, is_configured: impl Fn(&SmolStr) -> bool) {
        self.last_unplaceable
            .lock()
            .retain(|name, _| is_configured(name));
    }

    /// Record the verdict computed at `now` and return the one to report.
    pub fn apply(&self, name: &SmolStr, fresh: FitVerdict, now: Instant) -> FitVerdict {
        let mut last_unplaceable = self.last_unplaceable.lock();
        let (reported, stamp) = hold(fresh, last_unplaceable.get(name).copied(), now);
        match stamp {
            Some(at) => last_unplaceable.insert(name.clone(), at),
            None => last_unplaceable.remove(name),
        };
        reported
    }
}

/// How long `needs_eviction` is reported as `does_not_fit` after the last
/// computation that said `does_not_fit`.
const FIT_HOLD: Duration = Duration::from_secs(30);

/// The verdict to report, and the `does_not_fit` time to remember.
///
/// `fits` is never held. When a peer stops, its pledge goes before the sampler
/// sees its memory come back, and a computation in between says `does_not_fit`.
/// Holding past that would report an empty card as full. It also means that a
/// running service, whose computed verdict is always `fits`, is never held.
fn hold(
    fresh: FitVerdict,
    last_unplaceable: Option<Instant>,
    now: Instant,
) -> (FitVerdict, Option<Instant>) {
    match fresh {
        FitVerdict::Fits => (FitVerdict::Fits, None),
        FitVerdict::DoesNotFit { .. } => (fresh, Some(now)),
        FitVerdict::NeedsEviction { shortfalls } => {
            let held = last_unplaceable.filter(|at| now.saturating_duration_since(*at) < FIT_HOLD);
            let reported = if held.is_some() {
                FitVerdict::DoesNotFit { shortfalls }
            } else {
                FitVerdict::NeedsEviction { shortfalls }
            };
            (reported, held)
        }
    }
}

#[cfg(test)]
mod tests {
    use ananke_api::internal::fit_verdict::DeviceShortfall;

    use super::*;

    fn short_by(available_bytes: u64) -> Vec<DeviceShortfall> {
        vec![DeviceShortfall {
            device: "gpu:0".into(),
            requested_bytes: 100,
            available_bytes,
        }]
    }

    fn does_not_fit(available_bytes: u64) -> FitVerdict {
        FitVerdict::DoesNotFit {
            shortfalls: short_by(available_bytes),
        }
    }

    fn needs_eviction(available_bytes: u64) -> FitVerdict {
        FitVerdict::NeedsEviction {
            shortfalls: short_by(available_bytes),
        }
    }

    #[test]
    fn needs_eviction_is_not_held_without_an_earlier_does_not_fit() {
        let now = Instant::now();
        assert_eq!(
            hold(needs_eviction(1), None, now),
            (needs_eviction(1), None)
        );
    }

    /// The held verdict keeps its kind, not its numbers.
    #[test]
    fn a_held_verdict_reports_the_current_shortfalls_until_the_hold_ends() {
        let start = Instant::now();
        let (reported, stamp) = hold(does_not_fit(1), None, start);
        assert_eq!((reported, stamp), (does_not_fit(1), Some(start)));

        let last_held = start + FIT_HOLD - Duration::from_millis(1);
        assert_eq!(
            hold(needs_eviction(2), stamp, last_held),
            (does_not_fit(2), Some(start))
        );
        assert_eq!(
            hold(needs_eviction(3), stamp, start + FIT_HOLD),
            (needs_eviction(3), None)
        );
    }

    #[test]
    fn a_repeated_does_not_fit_restarts_the_hold() {
        let start = Instant::now();
        let again = start + FIT_HOLD / 2;
        assert_eq!(
            hold(does_not_fit(1), Some(start), again),
            (does_not_fit(1), Some(again))
        );
    }

    #[test]
    fn fits_ends_the_hold() {
        let now = Instant::now();
        assert_eq!(
            hold(FitVerdict::Fits, Some(now), now),
            (FitVerdict::Fits, None)
        );
    }
}
