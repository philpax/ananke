//! A fake 24 GiB GPU for tests that run supervisors on `FakeSpawner`: each
//! child holds the VRAM its service reserved, for as long as it lives. A second
//! GPU of the same size is there to be pledged, but its use is not simulated.

use std::{sync::Arc, time::Duration};

use ananke::config::{
    AllocationMode, CommandConfig, PlacementPolicy, ServiceConfig, TemplateConfig,
};
use ananke_placement::devices::{CpuSnapshot, DeviceSnapshot, GpuSnapshot};
use ananke_system::{FakeProcessState, FakeSpawner};
use tokio::task::JoinHandle;

use crate::common::{TestHarness, minimal_llama_service};

pub const GIB: u64 = 1024 * 1024 * 1024;
pub const GPU_TOTAL: u64 = 24 * GIB;

/// The argument that tells [`live_vram`] what a child holds.
const VRAM_ARG: &str = "--vram-gib";

/// A command service pinned to GPU 0 that reserves `gib` GiB and uses it all.
pub fn gpu_service(name: &str, gib: u64) -> ServiceConfig {
    let mut s = minimal_llama_service(name, 0);
    s.template_config = TemplateConfig::Command(CommandConfig {
        command: vec![format!("/fake/{name}"), VRAM_ARG.into(), gib.to_string()],
        workdir: None,
        shutdown_command: None,
        private_port_override: None,
        openai_proxy: None,
        context_limits: Default::default(),
    });
    s.placement_override.clear();
    s.placement_policy = PlacementPolicy::GpuOnly;
    s.gpu_allow = vec![0];
    s.allocation_mode = AllocationMode::Static {
        reserve_mb: gib * 1024,
    };
    s
}

/// What the live children hold on GPU 0, as NVML would see it.
pub fn live_vram(spawner: &FakeSpawner) -> u64 {
    spawner
        .children()
        .iter()
        .filter(|c| c.state == FakeProcessState::Running)
        .filter_map(|c| {
            let arg = c.args.iter().position(|a| a == VRAM_ARG)?;
            c.args.get(arg + 1)?.parse::<u64>().ok()
        })
        .sum::<u64>()
        * GIB
}

/// Both GPUs, with `used` bytes in use on GPU 0.
pub fn snapshot_with_used(used: u64) -> DeviceSnapshot {
    let gpu = |id, used| GpuSnapshot {
        id,
        name: format!("GPU {id}"),
        total_bytes: GPU_TOTAL,
        driver_reserved_bytes: 0,
        free_bytes: GPU_TOTAL.saturating_sub(used),
    };
    DeviceSnapshot {
        gpus: vec![gpu(0, used), gpu(1, 0)],
        cpu: Some(CpuSnapshot {
            total_bytes: 64 * GIB,
            available_bytes: 64 * GIB,
        }),
        taken_at_ms: ananke_time::now_unix_ms_u64(),
    }
}

/// Put an empty card in the harness and sample it on request. Stands in for
/// the device snapshotter, minus its cadence, so the snapshot stays stale
/// unless a refresh is requested.
pub fn spawn_on_demand_sampler(h: &TestHarness) -> JoinHandle<()> {
    let snapshot = h.state.snapshot.clone();
    let spawner: Arc<FakeSpawner> = h.process_spawner.clone();
    *snapshot.write() = snapshot_with_used(0);
    let sampler = snapshot.attach_sampler();
    tokio::spawn(async move {
        loop {
            sampler.requested().await;
            let ticket = sampler.begin();
            *snapshot.write() = snapshot_with_used(live_vram(&spawner));
            sampler.served(ticket);
        }
    })
}

/// Take the sample a cadence tick would.
pub async fn sample_now(h: &TestHarness) {
    assert!(h.state.snapshot.refresh(Duration::from_secs(1)).await);
    assert_eq!(
        h.state.snapshot.read().gpus[0].free_bytes,
        GPU_TOTAL - live_vram(&h.process_spawner),
        "the sampler should see the running children"
    );
}
