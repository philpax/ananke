//! One 24 GiB GPU, and services that each need 16 GiB of it, so any two of
//! them contend.

use std::collections::BTreeMap;

use ananke::config::{DeviceSlot, PlacementPolicy, ServiceConfig};
use ananke_placement::devices::{CpuSnapshot, DeviceSnapshot, GpuSnapshot};

use crate::common::minimal_llama_service;

pub const GIB: u64 = 1024 * 1024 * 1024;

pub fn gpu_service(name: &str) -> ServiceConfig {
    let mut svc = minimal_llama_service(name, 0);
    svc.placement_policy = PlacementPolicy::GpuOnly;
    svc.placement_override = BTreeMap::from([(DeviceSlot::Gpu(0), 16 * 1024)]);
    svc
}

pub fn one_gpu(free_bytes: u64) -> DeviceSnapshot {
    DeviceSnapshot {
        gpus: vec![GpuSnapshot {
            id: 0,
            name: "test gpu".into(),
            total_bytes: 24 * GIB,
            driver_reserved_bytes: 0,
            free_bytes,
        }],
        cpu: Some(CpuSnapshot {
            total_bytes: 64 * GIB,
            available_bytes: 64 * GIB,
        }),
        taken_at_ms: 0,
    }
}
