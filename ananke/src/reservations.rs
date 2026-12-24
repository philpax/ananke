//! Manual reservations: operator-placed holds on device memory.
//!
//! A reservation is stored in the database, so it survives daemon and host
//! restarts until an operator removes it, and mirrored into the shared
//! allocation table under a `reservation:<id>` key. Every placement check
//! sums that row like a service pledge, so ananke never places a service
//! into it, while processes outside ananke may use the memory. No
//! supervisor owns the row, so nothing evicts it. A reservation outranks
//! every service: placing one evicts whatever is in the way, busy and
//! persistent services included; see [`crate::supervise::manual_reservation`].
//!
//! Placing one claims the memory before anything releases it. The row goes
//! into the table under the same lock the evictions are planned under, the
//! database stores it, and only then do the victims drain. Until the last
//! one stops, the reservation and its victims are both pledged, so a device
//! can be pledged past its total; a capacity check reads that as nothing
//! free, and no start can take what a victim releases. Once stored, a
//! reservation stands whatever becomes of the drains: a slow one only delays
//! the memory, and a daemon that stops midway loads the reservation again at
//! boot, before it starts any service.
//!
//! A dynamic service that is already running can still allocate past the room
//! beside a reservation. Its balloon resolver catches that at the next
//! sample and stops the service; see [`ananke_allocator::balloon`].

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use ananke_allocator::AllocationTable;
use ananke_api::{
    events::Event,
    reservations::{
        CreateReservationRequest, CreateReservationResponse, ManualReservation,
        ReservationsResponse, ServiceReservation,
    },
};
use ananke_config::DeviceSlot;
use parking_lot::Mutex;
use smol_str::SmolStr;
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::{
    api::errors::ApiErrorCode,
    daemon::app_state::AppState,
    supervise::{
        SupervisorHandle,
        drain::DrainReason,
        handle::DrainNotice,
        manual_reservation::{
            CandidateUse, ReservationPlanFailure, manual_reservation_id, manual_reservation_key,
            plan_evictions,
        },
        preview::eviction_candidates,
        state::ServiceState,
    },
};

/// The id a reservation is claimed under until the database assigns one.
/// SQLite counts from 1, so no stored reservation has it.
const UNSTORED_ID: i64 = 0;

/// Longest label accepted, in bytes.
const MAX_LABEL_BYTES: usize = 200;

/// The daemon's manual reservations, keyed by id, plus the lock that
/// serialises placing and removing them.
#[derive(Clone, Default)]
pub struct ReservationStore {
    entries: Arc<Mutex<BTreeMap<i64, ManualReservation>>>,
    changes: Arc<tokio::sync::Mutex<()>>,
}

impl ReservationStore {
    /// The stored reservations, oldest first.
    pub fn list(&self) -> Vec<ManualReservation> {
        self.entries.lock().values().cloned().collect()
    }
}

/// Load every stored reservation into the store and the allocation table.
/// Called at boot before any service is provisioned, so services start
/// around the reservations rather than the reverse.
pub async fn load(state: &AppState) -> Result<(), ananke_errors::ExpectedError> {
    let rows = state.db.list_manual_reservations().await?;
    let mut entries = state.reservations.entries.lock();
    let mut table = state.allocations.lock();
    for row in rows {
        let mut want = BTreeMap::new();
        let mut devices = BTreeMap::new();
        for (key, mb) in &row.devices {
            let Some(slot) = parse_device(key) else {
                warn!(id = row.reservation_id, device = %key, "skipping reserved device ananke does not know");
                continue;
            };
            want.insert(slot, *mb as u64);
            devices.insert(key.clone(), *mb as u64 * 1024 * 1024);
        }
        table.insert(manual_reservation_key(row.reservation_id), want);
        let reservation = ManualReservation {
            id: row.reservation_id,
            label: row.label,
            created_at_ms: row.created_at_ms,
            devices,
        };
        info!(id = reservation.id, label = ?reservation.label, devices = ?reservation.devices, "manual reservation restored");
        entries.insert(reservation.id, reservation);
    }
    Ok(())
}

/// The `GET /api/reservations` body; the live `reservations` resource
/// shares it.
pub fn reservations_snapshot(state: &AppState) -> ReservationsResponse {
    let table = state.allocations.lock().clone();
    let config = state.config.effective();
    let services = table
        .iter()
        .filter(|(key, _)| manual_reservation_id(key).is_none())
        .filter(|(_, row)| row.values().any(|mb| *mb > 0))
        .filter_map(|(name, row)| {
            let handle = state.registry.get(name)?;
            config.services.iter().find(|s| &s.name == name)?;
            Some(ServiceReservation {
                service: name.to_string(),
                state: handle.peek_state().kind(),
                inflight_count: state.inflight.current(name),
                devices: device_bytes(row),
            })
        })
        .collect();
    ReservationsResponse {
        manual: state.reservations.list(),
        services,
    }
}

/// Place a manual reservation, evicting whatever services are in the way.
/// Unless the request says otherwise, wait for them to stop.
pub async fn create(
    state: &AppState,
    req: CreateReservationRequest,
) -> Result<CreateReservationResponse, ApiErrorCode> {
    let label = match req.label.map(|l| l.trim().to_string()) {
        Some(l) if l.len() > MAX_LABEL_BYTES => {
            return Err(invalid(format!(
                "label is longer than {MAX_LABEL_BYTES} bytes"
            )));
        }
        Some(l) if l.is_empty() => None,
        other => other,
    };
    let want = requested_mb(state, &req.devices)?;

    let serial = state.reservations.changes.lock().await;
    let (claim, victims) = claim_memory(state, &want)?;

    let created_at_ms = ananke_tracking::now_unix_ms();
    let stored_mb: BTreeMap<String, i64> = want
        .iter()
        .map(|(slot, mb)| (ananke_supervise::slot_to_key(slot), *mb as i64))
        .collect();
    let id = state
        .db
        .insert_manual_reservation(label.as_deref(), created_at_ms, &stored_mb)
        .await
        .map_err(|e| ApiErrorCode::PersistFailed {
            reason: e.to_string(),
        })?;
    let departures = claim.store(id);
    let reservation = ManualReservation {
        id,
        label,
        created_at_ms,
        devices: device_bytes(&want),
    };
    state
        .reservations
        .entries
        .lock()
        .insert(id, reservation.clone());
    info!(id, label = ?reservation.label, devices = ?reservation.devices, evicted = ?victims, "manual reservation placed");
    state.events.publish(Event::ReservationPlaced {
        id,
        label: reservation.label.clone(),
        devices: reservation.devices.clone(),
        evicted: victims.clone(),
        at_ms: created_at_ms,
    });

    let drains = start_drains(departures);
    // The memory is claimed, so another placement or a removal need not wait
    // for these drains.
    drop(serial);

    if req.wait.unwrap_or(true) {
        for drain in drains {
            if let Err(e) = drain.await {
                warn!(id, error = %e, "eviction task failed");
            }
        }
    }
    Ok(CreateReservationResponse {
        reservation,
        evicted: victims.iter().map(ToString::to_string).collect(),
    })
}

/// Remove a manual reservation, releasing its memory to placement.
pub async fn remove(state: &AppState, id: i64) -> Result<(), ApiErrorCode> {
    let _serial = state.reservations.changes.lock().await;
    let Some(reservation) = state.reservations.entries.lock().get(&id).cloned() else {
        return Err(ApiErrorCode::ReservationNotFound { id });
    };
    state
        .db
        .delete_manual_reservation(id)
        .await
        .map_err(|e| ApiErrorCode::PersistFailed {
            reason: e.to_string(),
        })?;
    state.allocations.lock().remove(&manual_reservation_key(id));
    state.reservations.entries.lock().remove(&id);
    info!(id, label = ?reservation.label, "manual reservation removed");
    state.events.publish(Event::ReservationRemoved {
        id,
        label: reservation.label,
        at_ms: ananke_tracking::now_unix_ms(),
    });
    Ok(())
}

/// Plan which services to evict for `want` and claim its memory, under one
/// hold of the table lock, so no start is admitted between the two.
fn claim_memory(
    state: &AppState,
    want: &BTreeMap<DeviceSlot, u64>,
) -> Result<(Claim, Vec<SmolStr>), ApiErrorCode> {
    let snapshot = state.snapshot.read().clone();
    let deps = state.supervisor_deps();
    let now = tokio::time::Instant::now();
    let key = manual_reservation_key(UNSTORED_ID);

    let mut table = state.allocations.lock();
    let candidates = eviction_candidates(&key, &deps, &table, Duration::ZERO);
    let in_use = |name: &str| {
        let handle = state.registry.get(name);
        let name = SmolStr::new(name);
        // Callers waiting on a start are not in flight until it succeeds.
        let starting = handle
            .as_ref()
            .is_some_and(|handle| handle.peek_state() == ServiceState::Starting);
        CandidateUse {
            stopping: handle.is_some_and(|handle| handle.is_draining()),
            in_flight: state.inflight.current(&name).max(u64::from(starting)),
            last_used_age_ms: state
                .activity
                .last(&name)
                .map(|t| now.saturating_duration_since(t).as_millis()),
        }
    };
    let victims = plan_evictions(want, &snapshot, &table, &candidates, in_use).map_err(
        |ReservationPlanFailure::NoFit { reason }| ApiErrorCode::ReservationNoFit { reason },
    )?;
    table.insert(key, want.clone());
    // Announced under the same lock, so nobody sees the reservation beside
    // victims that look set to stay.
    let departures = victims
        .iter()
        .filter_map(|victim| state.registry.get(victim))
        .map(|handle| {
            let notice = handle.announce_drain();
            (handle, notice)
        })
        .collect();
    let claim = Claim {
        allocations: state.allocations.clone(),
        departures,
    };
    Ok((claim, victims))
}

/// A service to evict, marked as leaving until its notice is dropped.
type Departure = (Arc<SupervisorHandle>, DrainNotice);

/// A reservation's memory, held in the allocation table while the database
/// stores the reservation. Dropping the claim releases the memory, so one
/// that could not be stored leaves nothing behind.
struct Claim {
    allocations: Arc<Mutex<AllocationTable>>,
    departures: Vec<Departure>,
}

impl Claim {
    /// Move the claimed row to the id the database assigned, and hand over
    /// the services to evict.
    fn store(mut self, id: i64) -> Vec<Departure> {
        let departures = std::mem::take(&mut self.departures);
        let mut table = self.allocations.lock();
        if let Some(row) = table.remove(&manual_reservation_key(UNSTORED_ID)) {
            table.insert(manual_reservation_key(id), row);
        }
        departures
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.allocations
            .lock()
            .remove(&manual_reservation_key(UNSTORED_ID));
    }
}

/// Drain every victim, each in a task of its own. Dropping the handles
/// detaches the tasks, so the drains finish whether or not the request that
/// started them is still there to wait.
fn start_drains(departures: Vec<Departure>) -> Vec<JoinHandle<()>> {
    departures
        .into_iter()
        .map(|(handle, notice)| {
            info!(service = %handle.name, "evicting for manual reservation");
            tokio::spawn(async move {
                handle.begin_drain(DrainReason::Eviction).await;
                drop(notice);
            })
        })
        .collect()
}

/// Validate the requested devices against the current snapshot and convert
/// bytes to whole MiB: rounded up, but to no more than the device holds. A
/// device's size is rarely a whole number of MiB, and services are pledged
/// whole ones, so none can use what is left over.
fn requested_mb(
    state: &AppState,
    devices: &BTreeMap<String, u64>,
) -> Result<BTreeMap<DeviceSlot, u64>, ApiErrorCode> {
    if devices.is_empty() {
        return Err(invalid("a reservation needs at least one device".into()));
    }
    let snapshot = state.snapshot.read().clone();
    let mut want = BTreeMap::new();
    for (key, bytes) in devices {
        let slot = parse_device(key)
            .ok_or_else(|| invalid(format!("unknown device `{key}`; use `cpu` or `gpu:N`")))?;
        let Some(total) = snapshot.total_bytes(&slot) else {
            return Err(invalid(format!("device `{key}` is not present")));
        };
        if *bytes == 0 {
            return Err(invalid(format!(
                "device `{key}`: the amount must be positive"
            )));
        }
        if *bytes > total {
            return Err(invalid(format!(
                "device `{key}`: {bytes} bytes is more than its {total} total"
            )));
        }
        want.insert(slot, bytes.div_ceil(1024 * 1024).min(total / (1024 * 1024)));
    }
    Ok(want)
}

/// Parse a device id (`"cpu"` or `"gpu:N"`), in the one spelling the daemon
/// writes. Accepting `gpu:00` as well would let two entries of a request name
/// one GPU, and the later amount would replace the earlier.
fn parse_device(key: &str) -> Option<DeviceSlot> {
    if key == "cpu" {
        return Some(DeviceSlot::Cpu);
    }
    let slot = DeviceSlot::Gpu(key.strip_prefix("gpu:")?.parse().ok()?);
    (ananke_supervise::slot_to_key(&slot) == key).then_some(slot)
}

fn device_bytes(row: &BTreeMap<DeviceSlot, u64>) -> BTreeMap<String, u64> {
    row.iter()
        .map(|(slot, mb)| (ananke_supervise::slot_to_key(slot), mb * 1024 * 1024))
        .collect()
}

fn invalid(reason: String) -> ApiErrorCode {
    ApiErrorCode::InvalidRequest { reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn claimed() -> (Claim, Arc<Mutex<AllocationTable>>) {
        let allocations = Arc::new(Mutex::new(AllocationTable::from([(
            manual_reservation_key(UNSTORED_ID),
            BTreeMap::from([(DeviceSlot::Cpu, 1024)]),
        )])));
        let claim = Claim {
            allocations: allocations.clone(),
            departures: Vec::new(),
        };
        (claim, allocations)
    }

    #[test]
    fn a_stored_claim_holds_its_memory_under_the_assigned_id() {
        let (claim, allocations) = claimed();
        claim.store(7);
        assert_eq!(
            *allocations.lock(),
            AllocationTable::from([(
                manual_reservation_key(7),
                BTreeMap::from([(DeviceSlot::Cpu, 1024)]),
            )])
        );
    }

    #[test]
    fn a_claim_that_was_not_stored_releases_its_memory() {
        let (claim, allocations) = claimed();
        drop(claim);
        assert!(allocations.lock().is_empty());
    }

    #[test]
    fn device_ids_parse() {
        assert_eq!(parse_device("cpu"), Some(DeviceSlot::Cpu));
        assert_eq!(parse_device("gpu:1"), Some(DeviceSlot::Gpu(1)));
        assert_eq!(parse_device("gpu:x"), None);
        assert_eq!(parse_device("GPU0"), None);
        assert_eq!(parse_device("gpu:00"), None);
        assert_eq!(parse_device("gpu:+1"), None);
    }
}
