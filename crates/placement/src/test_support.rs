//! Shared fixtures for the placement test modules: a minimal service/snapshot
//! builder pair, plus trivial and MoE `Estimate` builders.

use std::collections::BTreeMap;

use ananke_config::placement::{DeviceSlot, OffloadMode, PlacementInputs, PlacementPolicy};
pub(crate) use ananke_config::units::{GIB, MIB};
use ananke_estimate::{Buffers, Estimate, ExpertKind, ExpertTensor, Layout};
use ananke_gguf::Architecture;

use crate::{
    AllocationTable, Packed,
    devices::{CpuSnapshot, DeviceId, DeviceSnapshot, GpuSnapshot},
};

/// A placement with a pinned override, built through the same distiller the
/// daemon uses so the tests exercise that conversion rather than bypassing it.
pub(crate) fn svc(policy: PlacementPolicy, gpu_allow: Option<Vec<u32>>) -> PlacementInputs {
    let mut overrides = BTreeMap::new();
    overrides.insert(DeviceSlot::Gpu(0), 1000);
    PlacementInputs {
        policy,
        placement_override: overrides,
        gpu_allow: gpu_allow.unwrap_or_default(),
        ..PlacementInputs::named("demo")
    }
}

pub(crate) fn snapshot(free_gpu_gb: &[u64]) -> DeviceSnapshot {
    let gpus = free_gpu_gb
        .iter()
        .enumerate()
        .map(|(i, gb)| GpuSnapshot {
            id: i as u32,
            name: format!("GPU {i}"),
            total_bytes: 24 * 1024 * 1024 * 1024,
            driver_reserved_bytes: 0,
            free_bytes: gb * 1024 * 1024 * 1024,
        })
        .collect();
    DeviceSnapshot {
        gpus,
        cpu: Some(CpuSnapshot {
            total_bytes: 128 * 1024 * 1024 * 1024,
            available_bytes: 64 * 1024 * 1024 * 1024,
        }),
        taken_at_ms: 0,
    }
}

/// Three cards that the packer ranks in the order 2, 0, 1: every total differs,
/// and a resident peer has pledged unevenly across them.
pub(crate) fn uneven_cards() -> (DeviceSnapshot, AllocationTable) {
    let mut snap = snapshot(&[10, 6, 20]);
    for (gpu, total_gb) in snap.gpus.iter_mut().zip([12, 16, 24]) {
        gpu.total_bytes = total_gb * GIB;
    }
    let pledges = [(0, 2), (1, 10), (2, 4)];
    let peer = pledges.map(|(gpu, gb)| (DeviceSlot::Gpu(gpu), gb * 1024));
    (snap, [("peer".into(), peer.into())].into())
}

/// A dense estimate with one layer per entry of `layer_mib`.
pub(crate) fn uneven_estimate(layer_mib: &[u64]) -> Estimate {
    let mut estimate = trivial_estimate(0, 0);
    let per_layer: Vec<u64> = layer_mib.iter().map(|mib| mib * MIB).collect();
    estimate.weights_bytes = per_layer.iter().sum();
    estimate.layout.per_layer_bytes = Some(per_layer);
    estimate
}

pub(crate) fn trivial_estimate(n_layers: u32, per_layer_mb: u64) -> Estimate {
    Estimate {
        weights_bytes: per_layer_mb * 1024 * 1024 * n_layers as u64,
        kv_per_token: 0,
        layout: Layout {
            per_layer_bytes: Some(vec![per_layer_mb * 1024 * 1024; n_layers as usize]),
            ..Layout::default()
        },
        buffers: Buffers {
            compute_mb: 400,
            ..Buffers::default()
        },
        ..Estimate::empty(Architecture::Qwen3, 4096)
    }
}

/// A Hybrid llama-cpp service with `expert_offload` set, for the
/// expert-aware packer path. `placement_override` is cleared so `pack`
/// takes the estimator path.
pub(crate) fn moe_svc(offload: OffloadMode) -> PlacementInputs {
    PlacementInputs {
        policy: PlacementPolicy::Hybrid,
        expert_offload: offload,
        ..PlacementInputs::named("moe")
    }
}

/// A MoE estimate: every layer carries `nonexp_mb` of non-expert weight
/// plus three fused expert tensors of `exp_mb` each. `per_layer_bytes`
/// holds the full cost; `expert_tensors` itemises the experts (already
/// counted in the per-layer total).
pub(crate) fn moe_estimate(n_layers: u32, nonexp_mb: u64, exp_mb: u64) -> Estimate {
    let layer_total = (nonexp_mb + 3 * exp_mb) * MIB;
    let mut per_layer = Vec::new();
    let mut experts = Vec::new();
    for layer in 0..n_layers {
        per_layer.push(layer_total);
        for kind in [ExpertKind::Gate, ExpertKind::Up, ExpertKind::Down] {
            experts.push(ExpertTensor {
                layer,
                kind,
                bytes: exp_mb * MIB,
            });
        }
    }
    Estimate {
        weights_bytes: layer_total * n_layers as u64,
        kv_per_token: 0,
        layout: Layout {
            per_layer_bytes: Some(per_layer),
            expert_layers: (0..n_layers).collect(),
            expert_tensors: Some(experts),
            ..Layout::default()
        },
        buffers: Buffers {
            compute_mb: 400,
            ..Buffers::default()
        },
        ..Estimate::empty(Architecture::Qwen3Moe, 4096)
    }
}

/// A MoE whose first three layers are dense and whose experts widen with depth.
pub(crate) fn uneven_moe() -> Estimate {
    let mut estimate = moe_estimate(0, 0, 0);
    let mut per_layer = Vec::new();
    let mut experts = Vec::new();
    for layer in 0..24u32 {
        let expert_mib = if layer < 3 {
            0
        } else {
            200 + 20 * u64::from(layer)
        };
        per_layer.push((200 + 3 * expert_mib) * MIB);
        for kind in [ExpertKind::Gate, ExpertKind::Up, ExpertKind::Down] {
            if expert_mib > 0 {
                experts.push(ExpertTensor {
                    layer,
                    kind,
                    bytes: expert_mib * MIB,
                });
            }
        }
    }
    estimate.weights_bytes = per_layer.iter().sum();
    estimate.layout.per_layer_bytes = Some(per_layer);
    estimate.layout.expert_layers = (3..24).collect();
    estimate.layout.expert_tensors = Some(experts);
    estimate
}

pub(crate) fn cpu_bytes(p: &Packed) -> u64 {
    p.allocation.bytes.get(&DeviceId::Cpu).copied().unwrap_or(0)
}
