//! Placement verdicts for the estimator, override, and command-template paths.

#[cfg(test)]
mod tests;

use std::{collections::BTreeMap, sync::Arc};

use ananke_allocator::{
    AllocationTable, available_bytes,
    eviction::{EvictionCandidate, plan_eviction},
    placement::{self, PackError},
    pledged_bytes,
};
use ananke_api::internal::fit_verdict::{DeviceShortfall, FitVerdict};
use ananke_config::{AllocationMode, DeviceSlot, PlacementPolicy, ServiceConfig};
use ananke_devices::{DeviceId, DeviceSnapshot};
use ananke_estimate::Estimate;
use ananke_placement::service_inputs::placement_inputs;
use ananke_tracking::rolling::Corrections;
use parking_lot::Mutex;
use smol_str::SmolStr;

use crate::preview::PlacementOutcome;

#[derive(Clone, Copy, Default)]
pub struct PreviewContext<'a> {
    pub running: bool,
    pub candidates: &'a [EvictionCandidate],
}

/// Check strict placement, then eligible victim prefixes in eviction order.
/// Running services always report `Fits`; corrections match the supervisor.
pub fn preview_placement(
    svc: &ServiceConfig,
    est: &Estimate,
    snapshot: &DeviceSnapshot,
    table: &AllocationTable,
    context: PreviewContext<'_>,
    corrections: Corrections,
) -> PlacementOutcome {
    let planned = plan_eviction_capturing_strict(
        snapshot,
        table,
        context.candidates,
        svc,
        |snap, remaining| {
            let packed = placement::pack_corrected(
                est,
                &placement_inputs(svc),
                snap,
                remaining,
                corrections,
                false,
            )?;
            let want = packed
                .allocation
                .bytes
                .iter()
                .map(|(device, bytes)| (device.to_slot(), bytes.div_ceil(1024 * 1024)))
                .collect();
            ananke_allocator::can_fit(&want, snap, remaining, Some(&svc.name)).map_err(|err| {
                PackError::WeightsDoNotFit {
                    shortfalls: vec![placement::DeviceShortfall {
                        device: DeviceId::from_slot(&err.slot),
                        requested_bytes: err.needed_bytes,
                        available_bytes: err.available_bytes,
                    }],
                }
            })?;
            Ok(packed)
        },
    );
    let verdict = verdict(&planned.plan, planned.strict_shortfalls, context.running);
    let packed = planned.plan.ok().map(|(packed, _)| packed).or_else(|| {
        placement::pack_corrected(
            est,
            &placement_inputs(svc),
            snapshot,
            table,
            corrections,
            true,
        )
        .or_else(|_| {
            placement::pack_corrected(
                est,
                &placement_inputs(svc),
                snapshot,
                &AllocationTable::new(),
                corrections,
                true,
            )
        })
        .ok()
    });
    let (devices, expert_offload_bytes, expert_offload_layers) = packed
        .map(|packed| {
            (
                packed.allocation.bytes,
                packed.expert_offload_bytes,
                packed.expert_offload_layers,
            )
        })
        .unwrap_or_default();
    PlacementOutcome {
        devices,
        verdict,
        expert_offload_bytes,
        expert_offload_layers,
    }
}

/// Honour the declared per-device split and test achievable reclamation.
pub fn preview_override_placement(
    svc: &ServiceConfig,
    snapshot: &DeviceSnapshot,
    table: &AllocationTable,
    context: PreviewContext<'_>,
) -> PlacementOutcome {
    let planned = plan_eviction_capturing_strict(
        snapshot,
        table,
        context.candidates,
        svc,
        |snap, remaining| {
            placement::check_command_placement_override(
                &placement_inputs(svc),
                snap,
                remaining,
                false,
            )?;
            ananke_allocator::can_fit(&svc.placement_override, snap, remaining, Some(&svc.name))
                .map_err(|err| PackError::WeightsDoNotFit {
                    shortfalls: vec![placement::DeviceShortfall {
                        device: DeviceId::from_slot(&err.slot),
                        requested_bytes: err.needed_bytes,
                        available_bytes: err.available_bytes,
                    }],
                })
        },
    );
    PlacementOutcome {
        devices: svc
            .placement_override
            .iter()
            .map(|(slot, mib)| (DeviceId::from_slot(slot), mib.saturating_mul(1024 * 1024)))
            .collect(),
        verdict: verdict(&planned.plan, planned.strict_shortfalls, context.running),
        expert_offload_bytes: 0,
        expert_offload_layers: 0,
    }
}

/// Reserve the command's floor on an allowed device, or return `None` without a reservation.
pub fn preview_command_placement(
    svc: &ServiceConfig,
    snapshot: &DeviceSnapshot,
    table: &AllocationTable,
    context: PreviewContext<'_>,
) -> Option<PlacementOutcome> {
    let (min_mb, prefer_mb) = match svc.allocation_mode {
        AllocationMode::Static { reserve_mb } => (reserve_mb, Some(reserve_mb)),
        AllocationMode::Dynamic { min_mb, max_mb, .. } => (min_mb, Some(max_mb)),
        AllocationMode::None => return None,
    };
    if min_mb == 0 {
        return None;
    }
    let planned = plan_eviction_capturing_strict(
        snapshot,
        table,
        context.candidates,
        svc,
        |snap, remaining| command_device(svc, snap, remaining, min_mb, prefer_mb, false),
    );
    let verdict = verdict(&planned.plan, planned.strict_shortfalls, context.running);
    let device = planned.plan.ok().map(|(device, _)| device).or_else(|| {
        command_device(
            svc,
            snapshot,
            &AllocationTable::new(),
            min_mb,
            prefer_mb,
            true,
        )
        .ok()
    });
    Some(PlacementOutcome {
        devices: device
            .into_iter()
            .map(|device| (device, min_mb.saturating_mul(1024 * 1024)))
            .collect(),
        verdict,
        expert_offload_bytes: 0,
        expert_offload_layers: 0,
    })
}

fn command_device(
    svc: &ServiceConfig,
    snapshot: &DeviceSnapshot,
    table: &AllocationTable,
    min_mb: u64,
    prefer_mb: Option<u64>,
    optimistic: bool,
) -> Result<DeviceId, PackError> {
    if matches!(svc.placement_policy, PlacementPolicy::CpuOnly) || snapshot.gpus.is_empty() {
        let want = BTreeMap::from([(DeviceSlot::Cpu, min_mb)]);
        ananke_allocator::can_fit(&want, snapshot, table, Some(&svc.name)).map_err(|err| {
            PackError::WeightsDoNotFit {
                shortfalls: vec![placement::DeviceShortfall {
                    device: DeviceId::Cpu,
                    requested_bytes: err.needed_bytes,
                    available_bytes: err.available_bytes,
                }],
            }
        })?;
        return Ok(DeviceId::Cpu);
    }
    placement::pick_command_gpu(
        &placement_inputs(svc),
        snapshot,
        table,
        min_mb,
        prefer_mb,
        optimistic,
    )
    .map(DeviceId::Gpu)
    .ok_or_else(|| PackError::WeightsDoNotFit {
        shortfalls: placement::command_gpu_shortfalls(
            &placement_inputs(svc),
            snapshot,
            table,
            min_mb,
            optimistic,
        ),
    })
}

/// The planner's outcome paired with the strict attempt's per-device
/// shortfalls: the planner's first probe is the strict placement, and its
/// shortfalls are what a `NeedsEviction` verdict reports.
struct PlannedEviction<T> {
    plan: Result<(T, Vec<smol_str::SmolStr>), PackError>,
    strict_shortfalls: Option<Vec<DeviceShortfall>>,
}

fn plan_eviction_capturing_strict<T>(
    snapshot: &DeviceSnapshot,
    table: &AllocationTable,
    candidates: &[EvictionCandidate],
    svc: &ServiceConfig,
    mut try_fit: impl FnMut(&DeviceSnapshot, &AllocationTable) -> Result<T, PackError>,
) -> PlannedEviction<T> {
    let mut strict_shortfalls: Option<Vec<DeviceShortfall>> = None;
    let plan = plan_eviction(snapshot, table, candidates, svc, |snap, remaining| {
        let outcome = try_fit(snap, remaining);
        if strict_shortfalls.is_none() {
            strict_shortfalls = outcome.as_ref().err().map(wire_shortfalls);
        }
        outcome
    });
    PlannedEviction {
        plan,
        strict_shortfalls,
    }
}

fn verdict<T>(
    result: &Result<(T, Vec<smol_str::SmolStr>), PackError>,
    strict_shortfalls: Option<Vec<DeviceShortfall>>,
    running: bool,
) -> FitVerdict {
    if running {
        return FitVerdict::Fits;
    }
    match result {
        Ok((_, victims)) if victims.is_empty() => FitVerdict::Fits,
        // The strict attempt failed on currently-free memory; its shortfalls
        // name the devices the planned victims must make room on.
        Ok(_) => FitVerdict::NeedsEviction {
            shortfalls: strict_shortfalls.unwrap_or_default(),
        },
        Err(err) => does_not_fit(err),
    }
}

fn does_not_fit(err: &PackError) -> FitVerdict {
    FitVerdict::DoesNotFit {
        shortfalls: wire_shortfalls(err),
    }
}

/// The wire form of a packer failure's per-device shortfalls.
fn wire_shortfalls(err: &PackError) -> Vec<DeviceShortfall> {
    err.shortfalls()
        .into_iter()
        .map(|s| DeviceShortfall {
            device: s.device.as_display(),
            requested_bytes: s.requested_bytes,
            available_bytes: s.available_bytes,
        })
        .collect()
}

/// Whether a placement fits with enough headroom to clear a latched
/// `does_not_fit` verdict.
///
/// A plain strict fit is not enough to clear the latch: the verdict is
/// computed from the live NVML free bytes and the blocking peer's
/// in-flight state, both of which wobble request-by-request, so a model
/// sitting exactly on the fit boundary would flash between fits and
/// does-not-fit on successive snapshots. Clearing therefore requires
/// [`CLEAR_MARGIN_PERCENT`] percent more room than the placement needs
/// on every device it would occupy — the verdict only flips back once
/// the fit is no longer marginal.
///
/// Two attainability guards keep that margin from stranding a model
/// forever:
///
/// - The margin is capped at the device's total capacity, so a model
///   that only fits a bare card can still clear in principle.
/// - NVML's bare-card free bytes are never the total — driver and
///   context overhead hold back hundreds of MiB — so that cap alone is
///   not enough. When no other service pledges the device, the only
///   remaining deficit is that fixed overhead, which does not wobble
///   away with requests; a strict fit then clears on its own. Any peer
///   pledge restores the full margin requirement (and the cap).
pub fn fits_with_margin(
    devices: &BTreeMap<DeviceId, u64>,
    snapshot: &DeviceSnapshot,
    table: &AllocationTable,
    name: &SmolStr,
) -> bool {
    // A placement that occupies nothing has no device to hold a margin
    // against; report it as clearing so the latch cannot strand a service
    // whose placement simply names no devices.
    devices.iter().all(|(device, bytes)| {
        let slot = device.to_slot();
        let available = available_bytes(&slot, snapshot, table, Some(name));
        if available < *bytes {
            return false;
        }
        let needed_with_margin = bytes.saturating_mul(100 + CLEAR_MARGIN_PERCENT) / 100;
        if needed_with_margin <= available {
            return true;
        }
        // Under the margin: clear only on a device no peer pledges, where
        // the strict fit above is all the attainment there is — NVML free
        // on a bare card is total minus fixed driver overhead, so the
        // capped requirement can otherwise never be met.
        pledged_bytes(&slot, table, Some(name)) == 0
    })
}

/// Headroom, as a percentage of the placement's own size, that a latched
/// `does_not_fit` verdict needs before it may clear. See
/// [`fits_with_margin`].
const CLEAR_MARGIN_PERCENT: u64 = 5;

/// Sticky `does_not_fit` state for the management preview.
///
/// The fresh verdict behind a snapshot is a pure function of two live
/// inputs that oscillate while requests are in flight: NVML free bytes
/// (resampled every 2 s and clamped via `min(free, total - pledged)`)
/// and the blocking peer's eviction eligibility (an in-flight request
/// makes it busy and untouchable; between requests it is idle and
/// evictable). A model on the fit boundary therefore flips between
/// `does_not_fit` and `needs_eviction`/`fits` snapshot-to-snapshot, and
/// the list flashes its label red on every busy tick.
///
/// The latch is asymmetric: it sets the instant the fresh verdict is
/// `does_not_fit` (red is never debounced), holds that verdict while the
/// fresh verdicts say `needs_eviction` or a marginal `fits`, and clears
/// only on a fit with margin ([`fits_with_margin`]) or once the service
/// is running. The latch stores membership only — never a verdict — so
/// every held `does_not_fit` is synthesised from the freshest
/// computation at hold time and its numbers cannot go stale: a held
/// `needs_eviction` reports that strict attempt's shortfalls (the
/// devices where currently-free memory came up short, which is exactly
/// what "does not fit under current conditions" means while the peer is
/// busy), and a held marginal `fits` derives per-device shortfalls from
/// the current placement and availability. Admission is unaffected: the
/// supervisor keeps planning against [`plan_eviction`] directly; the
/// latch lives only in the preview projection.
#[derive(Clone, Default)]
pub struct FitLatch {
    inner: Arc<Mutex<std::collections::BTreeSet<SmolStr>>>,
}

impl FitLatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop latch entries for services that no longer exist in the
    /// config, so a reload cannot leak a stale name into the table.
    pub fn prune(&self, live: &std::collections::BTreeSet<SmolStr>) {
        self.inner.lock().retain(|name| live.contains(name));
    }

    /// Apply the latch to a freshly computed verdict and return the
    /// verdict to report.
    ///
    /// `devices` is the placement behind `fresh` — the per-device bytes
    /// the fresh computation would occupy (`None` in tests that only
    /// exercise the kind rules). `fits_with_margin` is consulted only
    /// when the service is latched and the fresh verdict is `fits`, and
    /// a running service always clears, since a live pledge is a
    /// placement that demonstrably happened. The margin is computed by
    /// [`fits_with_margin`] here, under the lock, from the caller's
    /// snapshot/table clones — the caller supplies the inputs, never a
    /// precomputed verdict about them.
    pub fn apply(
        &self,
        name: &SmolStr,
        fresh: FitVerdict,
        running: bool,
        devices: Option<&BTreeMap<DeviceId, u64>>,
        snapshot: &DeviceSnapshot,
        table: &AllocationTable,
    ) -> FitVerdict {
        let mut guard = self.inner.lock();
        if running {
            guard.remove(name);
            return fresh;
        }
        match fresh {
            FitVerdict::DoesNotFit { .. } => {
                guard.insert(name.clone());
                fresh
            }
            FitVerdict::NeedsEviction { shortfalls } => {
                if guard.contains(name) {
                    // Hold the latched kind with this attempt's fresh
                    // shortfalls: they name where currently-free memory
                    // came up short, which is the honest deficit to show
                    // under `does_not_fit` while the peer is busy.
                    FitVerdict::DoesNotFit { shortfalls }
                } else {
                    FitVerdict::NeedsEviction { shortfalls }
                }
            }
            FitVerdict::Fits => {
                if !guard.contains(name) {
                    return fresh;
                }
                let clears = match devices {
                    Some(devices) => fits_with_margin(devices, snapshot, table, name),
                    None => true,
                };
                if clears {
                    guard.remove(name);
                    fresh
                } else {
                    // Marginal fit: still held. Synthesise the shortfalls
                    // from the placement and the current availability —
                    // never replay a stored verdict, whose numbers froze
                    // when the latch first set.
                    let shortfalls = match devices {
                        Some(devices) => devices
                            .iter()
                            .map(|(device, bytes)| {
                                let slot = device.to_slot();
                                DeviceShortfall {
                                    device: device.as_display(),
                                    requested_bytes: *bytes,
                                    available_bytes: available_bytes(
                                        &slot,
                                        snapshot,
                                        table,
                                        Some(name),
                                    ),
                                }
                            })
                            .collect(),
                        None => Vec::new(),
                    };
                    FitVerdict::DoesNotFit { shortfalls }
                }
            }
        }
    }
}
