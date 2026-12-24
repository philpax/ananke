//! Manual reservation commands: list, place, and remove.

use std::{collections::BTreeMap, time::Duration};

use ananke_api::{
    reservations::{CreateReservationRequest, CreateReservationResponse, ReservationsResponse},
    shared::ServiceStateKind,
};
use ananke_config::units::{GIB, MIB};

use crate::{
    client::{ApiClient, ApiClientError},
    output,
};

/// How often `reserve` checks whether the evicted services have stopped.
const POLL_INTERVAL: Duration = Duration::from_millis(500);

pub async fn list(client: &ApiClient, json: bool) -> Result<(), ApiClientError> {
    let resp: ReservationsResponse = client.get_json("/api/reservations").await?;
    if json {
        output::print_json(&resp);
    } else {
        output::print_reservations(&resp);
    }
    Ok(())
}

/// Place a reservation and, unless `no_wait`, wait until its memory is free.
///
/// The daemon answers before the evicted services stop, so the id is on
/// screen before the wait begins. Interrupting the command then leaves a
/// reservation the operator knows about and can remove.
pub async fn reserve(
    client: &ApiClient,
    json: bool,
    devices: &[String],
    label: Option<String>,
    no_wait: bool,
) -> Result<(), ApiClientError> {
    let devices = parse_devices(devices).map_err(ApiClientError::Usage)?;
    let req = placement_request(devices, label);
    let placed: CreateReservationResponse = client.post_json("/api/reservations", &req).await?;
    let evicted = placed.evicted.join(", ");
    if json {
        output::print_json(&placed);
    } else {
        let r = &placed.reservation;
        let held = r
            .devices
            .iter()
            .map(|(id, bytes)| format!("{id} {}", output::format_bytes(*bytes)))
            .collect::<Vec<_>>()
            .join(", ");
        println!("ok: placed reservation {} ({held})", r.id);
        if !evicted.is_empty() {
            println!("evicting: {evicted}");
        }
    }
    if no_wait || evicted.is_empty() {
        return Ok(());
    }
    wait_until_free(&placed, || client.get_json("/api/reservations")).await?;
    if !json {
        println!("evicted: {evicted}");
    }
    Ok(())
}

fn placement_request(
    devices: BTreeMap<String, u64>,
    label: Option<String>,
) -> CreateReservationRequest {
    CreateReservationRequest {
        devices,
        label,
        wait: Some(false),
    }
}

/// Poll `reservations` until the services evicted for `placed` have released
/// their memory.
async fn wait_until_free<F>(
    placed: &CreateReservationResponse,
    mut reservations: impl FnMut() -> F,
) -> Result<(), ApiClientError>
where
    F: Future<Output = Result<ReservationsResponse, ApiClientError>>,
{
    loop {
        match progress(placed, &reservations().await?) {
            Progress::Free => return Ok(()),
            Progress::Waiting => tokio::time::sleep(POLL_INTERVAL).await,
            Progress::Removed => {
                return Err(ApiClientError::ReservationRemoved {
                    id: placed.reservation.id,
                });
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Progress {
    Free,
    Waiting,
    /// Someone removed the reservation, so nothing holds the memory.
    Removed,
}

/// Whether `placed` has its memory yet, which is once none of the services
/// evicted for it is stopping. The pledges do not tell: the reservation took
/// them over. A service that is up again has started beside the reservation.
fn progress(placed: &CreateReservationResponse, now: &ReservationsResponse) -> Progress {
    if !now.manual.iter().any(|r| r.id == placed.reservation.id) {
        return Progress::Removed;
    }
    let stopping = now
        .services
        .iter()
        .any(|s| s.state == ServiceStateKind::Draining && placed.evicted.contains(&s.service));
    if stopping {
        Progress::Waiting
    } else {
        Progress::Free
    }
}

pub async fn unreserve(client: &ApiClient, json: bool, id: i64) -> Result<(), ApiClientError> {
    client.delete(&format!("/api/reservations/{id}")).await?;
    if json {
        output::print_json(&serde_json::json!({ "removed": id }));
    } else {
        println!("ok: removed reservation {id}");
    }
    Ok(())
}

/// Parse every `DEVICE=SIZE` argument, refusing a device given twice.
fn parse_devices(args: &[String]) -> Result<BTreeMap<String, u64>, String> {
    let mut devices = BTreeMap::new();
    for arg in args {
        let (device, bytes) = parse_device_amount(arg)?;
        if devices.insert(device.clone(), bytes).is_some() {
            return Err(format!("`{device}` is given twice"));
        }
    }
    Ok(devices)
}

/// Parse `DEVICE=SIZE`, such as `gpu:0=18G` or `cpu=512MiB`, into the
/// device id and a byte count. Sizes are binary and need a unit (`M`, `MiB`,
/// `G`, or `GiB`); fractions are allowed.
fn parse_device_amount(arg: &str) -> Result<(String, u64), String> {
    let (device, size) = arg
        .split_once('=')
        .ok_or_else(|| format!("`{arg}`: expected DEVICE=SIZE, such as gpu:0=18G"))?;
    let device = device.trim();
    // The daemon knows each GPU by one spelling, so `gpu:00` is refused.
    if device != "cpu"
        && !device
            .strip_prefix("gpu:")
            .and_then(|n| n.parse::<u32>().ok())
            .is_some_and(|index| format!("gpu:{index}") == device)
    {
        return Err(format!("`{device}`: expected `cpu` or `gpu:N`"));
    }
    let size = size.trim();
    let split = size
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .ok_or_else(|| format!("`{size}`: add a unit, such as 18G or 512M"))?;
    let (number, unit) = size.split_at(split);
    let number: f64 = number
        .parse()
        .map_err(|_| format!("`{size}`: not a number"))?;
    let unit_bytes = match unit.trim() {
        "M" | "MiB" | "m" => MIB,
        "G" | "GiB" | "g" => GIB,
        other => return Err(format!("`{other}`: unknown unit; use M, MiB, G, or GiB")),
    };
    let bytes = (number * unit_bytes as f64).ceil();
    if bytes < 1.0 {
        return Err(format!("`{size}`: the size must be positive"));
    }
    Ok((device.to_string(), bytes as u64))
}

#[cfg(test)]
mod tests {
    use ananke_api::reservations::{ManualReservation, ServiceReservation};

    use super::*;

    /// Reservation 3, which holds 18 GiB of `gpu:0` and evicts `alpha`.
    fn placed() -> CreateReservationResponse {
        CreateReservationResponse {
            reservation: ManualReservation {
                id: 3,
                label: None,
                created_at_ms: 0,
                devices: BTreeMap::from([("gpu:0".into(), 18 * GIB)]),
            },
            evicted: vec!["alpha".into()],
        }
    }

    /// The daemon's reservations: `manual` by id, and each service's state.
    fn reservations(manual: &[i64], services: &[(&str, ServiceStateKind)]) -> ReservationsResponse {
        ReservationsResponse {
            manual: manual
                .iter()
                .map(|id| ManualReservation {
                    id: *id,
                    ..placed().reservation
                })
                .collect(),
            services: services
                .iter()
                .map(|(service, state)| ServiceReservation {
                    service: service.to_string(),
                    state: *state,
                    inflight_count: 0,
                    devices: BTreeMap::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn placing_never_waits_in_the_request() {
        // A request that waited would hold the id back until the evicted
        // services had stopped.
        let req = placement_request(BTreeMap::from([("gpu:0".into(), GIB)]), None);
        assert_eq!(req.wait, Some(false));
    }

    #[tokio::test(start_paused = true)]
    async fn the_wait_ends_when_the_evicted_service_is_gone() {
        let draining = [("alpha", ServiceStateKind::Draining)];
        let mut polls = vec![
            reservations(&[3], &[]),
            reservations(&[3], &draining),
            reservations(&[3], &draining),
        ];
        let result = wait_until_free(&placed(), || {
            let now = polls.pop().expect("polled after the memory was free");
            async move { Ok(now) }
        })
        .await;
        assert!(result.is_ok());
        assert!(polls.is_empty(), "stopped waiting too early");
    }

    #[test]
    fn an_evicted_service_that_fits_again_is_not_waited_for() {
        let up = [("alpha", ServiceStateKind::Starting)];
        assert_eq!(
            progress(&placed(), &reservations(&[3], &up)),
            Progress::Free
        );
        // Another reservation's evictions are not this one's concern.
        let other = [("beta", ServiceStateKind::Draining)];
        assert_eq!(
            progress(&placed(), &reservations(&[3], &other)),
            Progress::Free
        );
    }

    #[test]
    fn a_reservation_removed_meanwhile_ends_the_wait() {
        let draining = [("alpha", ServiceStateKind::Draining)];
        assert_eq!(
            progress(&placed(), &reservations(&[4], &draining)),
            Progress::Removed
        );
    }

    #[test]
    fn parses_device_amounts() {
        assert_eq!(
            parse_device_amount("gpu:0=18G"),
            Ok(("gpu:0".into(), 18 * GIB))
        );
        assert_eq!(
            parse_device_amount("cpu=512MiB"),
            Ok(("cpu".into(), 512 * MIB))
        );
        assert_eq!(
            parse_device_amount("gpu:1=1.5GiB"),
            Ok(("gpu:1".into(), 3 * GIB / 2))
        );
        assert!(parse_device_amount("gpu:0=18").is_err());
        assert!(parse_device_amount("gpu:0=0G").is_err());
        assert!(parse_device_amount("tpu=1G").is_err());
        assert!(parse_device_amount("gpu:0").is_err());
        assert!(parse_device_amount("gpu:0=5T").is_err());
        assert!(parse_device_amount("gpu:00=1G").is_err());
    }

    #[test]
    fn a_device_given_twice_is_refused() {
        let args = |args: &[&str]| args.iter().map(ToString::to_string).collect::<Vec<_>>();
        assert_eq!(
            parse_devices(&args(&["gpu:0=1G", "gpu:1=2G"])),
            Ok(BTreeMap::from([
                ("gpu:0".into(), GIB),
                ("gpu:1".into(), 2 * GIB)
            ]))
        );
        assert_eq!(
            parse_devices(&args(&["gpu:0=1G", "gpu:0=2G"])),
            Err("`gpu:0` is given twice".into())
        );
    }
}
