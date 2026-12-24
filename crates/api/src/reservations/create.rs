//! `POST /api/reservations` — place a manual reservation.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    fmt,
};

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{Error, MapAccess, Visitor},
};
use utoipa::ToSchema;

use crate::reservations::list::ManualReservation;

/// Request body for `POST /api/reservations`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CreateReservationRequest {
    /// Bytes to reserve per device id (`"cpu"` or `"gpu:N"`). At least one
    /// device; each amount is rounded up to a whole MiB, or to the last
    /// whole MiB the device holds.
    #[serde(deserialize_with = "distinct_devices")]
    pub devices: BTreeMap<String, u64>,
    /// Free-form label naming what the memory is for.
    #[serde(default)]
    pub label: Option<String>,
    /// Whether to answer only once evicted services have stopped and
    /// released their memory, so a job started on the reply finds it free.
    /// Defaults to `true`; with `false` the reply comes straight after the
    /// evictions begin, and the reservation already holds its memory
    /// against services either way.
    #[serde(default)]
    pub wait: Option<bool>,
}

/// Response from `POST /api/reservations`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, ToSchema)]
pub struct CreateReservationResponse {
    /// The reservation as stored.
    pub reservation: ManualReservation,
    /// Services evicted to make room. With `wait`, they have stopped by
    /// the time of the response; without it, they may still be stopping.
    pub evicted: Vec<String>,
}

/// Read the `devices` map, refusing a device given twice. A plain map keeps
/// the later amount and drops the earlier one without a word.
fn distinct_devices<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, u64>, D::Error> {
    struct Devices;

    impl<'de> Visitor<'de> for Devices {
        type Value = BTreeMap<String, u64>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a map of device ids to bytes")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut devices = BTreeMap::new();
            while let Some((device, bytes)) = map.next_entry()? {
                match devices.entry(device) {
                    Entry::Vacant(entry) => entry.insert(bytes),
                    Entry::Occupied(entry) => {
                        return Err(A::Error::custom(format!(
                            "device `{}` is given twice",
                            entry.key()
                        )));
                    }
                };
            }
            Ok(devices)
        }
    }

    deserializer.deserialize_map(Devices)
}
