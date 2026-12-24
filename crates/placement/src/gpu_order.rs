//! Tests that each split mode books its layers on the cards llama.cpp loads
//! them on. The packer ranks cards by headroom, while llama.cpp hands contiguous
//! layer ranges to the visible devices in ascending id order.

use std::collections::BTreeMap;

use ananke_config::placement::{
    DeviceSlot, OffloadMode, PlacementInputs, PlacementPolicy, SplitMode,
};
use ananke_estimate::{Estimate, Mtp};

use crate::{
    AllocationTable, Corrections, Packed,
    devices::{DeviceId, DeviceSnapshot},
    entry::{PackMode, pack},
    packer::Packer,
    test_support::{
        GIB, MIB, moe_svc, snapshot, trivial_estimate, uneven_cards, uneven_estimate, uneven_moe,
    },
    types::{CommandArgs, PackError},
};

fn gpu_only(name: &str) -> PlacementInputs {
    PlacementInputs {
        policy: PlacementPolicy::GpuOnly,
        ..PlacementInputs::named(name)
    }
}

fn hybrid(name: &str) -> PlacementInputs {
    PlacementInputs {
        policy: PlacementPolicy::Hybrid,
        ..PlacementInputs::named(name)
    }
}

/// Dense blocks followed by blocks three times their size, the shape of a
/// model whose first blocks carry no experts.
fn dense_then_heavy() -> Estimate {
    let mut layers = vec![400; 8];
    layers.extend([1200; 16]);
    uneven_estimate(&layers)
}

/// The home of each layer after the default layer walk, `None` for the host.
fn walked_homes(
    estimate: &Estimate,
    placement: &PlacementInputs,
    snap: &DeviceSnapshot,
    reserved: &AllocationTable,
) -> Vec<Option<u32>> {
    let mut packer = packer(estimate, placement, snap, reserved);
    packer.walk_layers().unwrap();
    (0..estimate.layout.per_layer_bytes.as_ref().unwrap().len() as u32)
        .map(|layer| packer.layer_home.get(&layer).copied())
        .collect()
}

fn packer<'a>(
    estimate: &'a Estimate,
    placement: &'a PlacementInputs,
    snap: &'a DeviceSnapshot,
    reserved: &'a AllocationTable,
) -> Packer<'a> {
    Packer::new(
        estimate,
        placement,
        snap,
        reserved,
        PackMode::Strict,
        Corrections::NEUTRAL,
    )
}

/// Where mainline loads each layer, by the arithmetic in `load_tensors`
/// (`llama-model.cpp`). The split is positional over the visible cards, and the
/// output layer takes the last of the `-ngl` slots.
fn replay_mainline(args: &CommandArgs, visible: &[u32], n_layers: usize) -> Vec<Option<u32>> {
    let slots = (args.ngl.unwrap() as usize).min(n_layers + 1);
    let first = n_layers + 1 - slots;
    let split = &args.tensor_split.as_ref().unwrap()[..visible.len()];
    let sum = split.iter().sum::<u32>() as f32;
    assert!(sum > 0.0, "llama.cpp splits by free memory instead");
    let mut cumulative = 0.0;
    let points: Vec<f32> = split
        .iter()
        .map(|&share| {
            cumulative += share as f32;
            cumulative / sum
        })
        .collect();
    (0..n_layers)
        .map(|layer| {
            let fraction = layer.checked_sub(first)? as f32 / slots as f32;
            Some(visible[points.iter().position(|&point| point > fraction).unwrap()])
        })
        .collect()
}

fn reserved_on(packed: &Packed, gpu: u32) -> u64 {
    packed.allocation.bytes[&DeviceId::Gpu(gpu)]
}

#[test]
fn the_uneven_cards_are_ranked_out_of_id_order() {
    let (snap, reserved) = uneven_cards();
    let estimate = dense_then_heavy();
    let placement = gpu_only("rank");
    let packer = packer(&estimate, &placement, &snap, &reserved);
    assert_eq!(packer.allowed_gpus, [2, 0, 1]);
}

/// The expert path replays llama.cpp's own arithmetic, so its reservation is
/// exact rather than merely sufficient.
#[test]
fn expert_reservation_matches_the_replayed_command() {
    let (snap, reserved) = uneven_cards();
    let estimate = uneven_moe();
    for offload in [OffloadMode::Auto, OffloadMode::Layers(20)] {
        let packed = pack(&estimate, &moe_svc(offload), &snap, &reserved).unwrap();
        assert!(packed.args.override_tensor.is_empty());
        let visible = packed.allocation.gpu_ids();
        assert_eq!(visible, [0, 1, 2]);
        let layers = estimate.layout.per_layer_bytes.as_ref().unwrap();
        let homes = replay_mainline(&packed.args, &visible, layers.len());
        assert!(homes.is_sorted(), "{homes:?}");
        let offloaded = packed.args.n_cpu_moe.unwrap_or(0) as usize;
        for gpu in visible {
            let loaded: u64 = (0..layers.len())
                .filter(|&layer| homes[layer] == Some(gpu))
                .map(|layer| {
                    if layer < offloaded {
                        200 * MIB
                    } else {
                        layers[layer]
                    }
                })
                .sum();
            let fixed = (u64::from(estimate.buffers.compute_mb) + 200) * MIB;
            assert_eq!(reserved_on(&packed, gpu), loaded + fixed);
        }
    }
}

/// A sharded split divides every tensor, so neither the ranking of the cards nor
/// the order of the layers can move a byte. The weights stay in id order.
#[test]
fn sharded_shares_ignore_rank_and_layer_order() {
    let (snap, reserved) = uneven_cards();
    let mut placement = gpu_only("sharded");
    placement.split_mode = SplitMode::Tensor;
    placement.tensor_split_weights = Some(vec![2.0, 1.0, 4.0]);
    let ascending = dense_then_heavy();
    let mut descending = ascending.clone();
    descending
        .layout
        .per_layer_bytes
        .as_mut()
        .unwrap()
        .reverse();
    let packed = pack(&ascending, &placement, &snap, &reserved).unwrap();
    let reversed = pack(&descending, &placement, &snap, &reserved).unwrap();
    assert_eq!(packed.args.tensor_split, Some(vec![2, 1, 4]));
    assert_eq!(packed.allocation.gpu_ids(), [0, 1, 2]);
    assert_eq!(packed.allocation.bytes, reversed.allocation.bytes);
    let fixed = u64::from(ascending.buffers.compute_mb) * MIB;
    let share = |gpu| (reserved_on(&packed, gpu) - fixed) as f64;
    assert!((share(0) / share(1) - 2.0).abs() < 1e-3);
    assert!((share(2) / share(1) - 4.0).abs() < 1e-3);
}
