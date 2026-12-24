//! Tests that each split mode books its layers on the cards llama.cpp loads
//! them on. The packer ranks cards by headroom, while llama.cpp hands contiguous
//! layer ranges to the visible devices in ascending id order.

use std::collections::BTreeMap;

use ananke_config::placement::{
    DeviceSlot, OffloadMode, PlacementInputs, PlacementPolicy, SplitMode,
};
use ananke_estimate::{Estimate, Mtp};
use proptest::{collection::vec, prelude::*};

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

/// Where mainline loads each block, with the output layer last, by the arithmetic
/// in `load_tensors` (`llama-model.cpp`). `None` is the host. The slots are
/// filled from the end of the model, and the split is positional over the visible
/// cards.
fn replay_mainline(args: &CommandArgs, visible: &[u32], n_layers: usize) -> Vec<Option<u32>> {
    let slots = (args.ngl.unwrap() as usize).min(n_layers + 1);
    let first = n_layers + 1 - slots;
    let split = match &args.tensor_split {
        Some(split) => split[..visible.len()].to_vec(),
        None => vec![1; visible.len()],
    };
    let sum = split.iter().sum::<u32>() as f32;
    assert!(
        slots == 0 || sum > 0.0,
        "llama.cpp splits by free memory instead"
    );
    let mut cumulative = 0.0;
    let points: Vec<f32> = split
        .iter()
        .map(|&share| {
            cumulative += share as f32;
            cumulative / sum
        })
        .collect();
    (0..=n_layers)
        .map(|layer| {
            let fraction = layer.checked_sub(first)? as f32 / slots as f32;
            Some(visible[points.iter().position(|&point| point > fraction).unwrap()])
        })
        .collect()
}

/// What each visible card holds once a default-path command has loaded, less the
/// one-layer fudge that the packer adds on purpose.
fn replayed_bytes(estimate: &Estimate, packed: &Packed) -> BTreeMap<u32, u64> {
    let layers = estimate.layout.per_layer_bytes.as_ref().unwrap();
    let kv = estimate.kv_per_token * u64::from(estimate.context) / layers.len() as u64;
    let visible = packed.allocation.gpu_ids();
    let homes = replay_mainline(&packed.args, &visible, layers.len());
    let (output, homes) = homes.split_last().unwrap();
    let non_layer = &estimate.layout.non_layer;
    let compute = u64::from(estimate.buffers.compute_mb) * MIB;

    let mut held = BTreeMap::new();
    for (index, &gpu) in visible.iter().enumerate() {
        let mut bytes = if index == 0 {
            compute + non_layer.other_bytes + estimate.buffers.mmproj_graph_bytes
        } else {
            compute - estimate.buffers.output_bytes.min(compute / 2)
        };
        for (home, weight) in homes.iter().zip(layers) {
            if *home == Some(gpu) {
                bytes += weight + kv;
            }
        }
        if *output == Some(gpu) {
            bytes += non_layer.output_head_bytes + non_layer.tied_head_bytes;
        }
        if homes.iter().flatten().max() == Some(&gpu) {
            bytes += estimate.mtp.bytes;
        }
        held.insert(gpu, bytes);
    }
    held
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

#[test]
fn default_walk_hands_contiguous_ranges_to_ascending_ids() {
    let (snap, reserved) = uneven_cards();
    let estimate = dense_then_heavy();
    let placement = gpu_only("walk");
    let homes = walked_homes(&estimate, &placement, &snap, &reserved);
    assert!(homes.iter().all(Option::is_some));
    assert!(homes.is_sorted(), "{homes:?}");

    let packed = pack(&estimate, &placement, &snap, &reserved).unwrap();
    let mut replayed = replay_mainline(&packed.args, &packed.allocation.gpu_ids(), homes.len());
    let output = replayed.pop().unwrap();
    assert_eq!(replayed, homes);
    assert_eq!(output, homes.last().copied().flatten());
}

#[derive(Debug, Clone)]
struct Case {
    estimate: Estimate,
    placement: PlacementInputs,
    snap: DeviceSnapshot,
    reserved: AllocationTable,
}

prop_compose! {
    fn any_case()(
        layer_mib in vec(60u64..1200, 1..64),
        // Per card: total GiB, and how much of it a peer has pledged.
        cards in vec((6u64..48, 0u64..24), 1..5),
        head_mib in 0u64..4000,
        tied in any::<bool>(),
        projector_mib in prop_oneof![Just(0u64), 400u64..1500],
        kv_per_token in 0u64..200 * 1024,
        compute_mb in 200u32..2500,
        surplus_mib in 0u64..1500,
        draft_mib in prop_oneof![Just(0u64), 200u64..3000],
        spill in any::<bool>(),
    ) -> Case {
        let mut estimate = uneven_estimate(&layer_mib);
        estimate.kv_per_token = kv_per_token;
        estimate.buffers.compute_mb = compute_mb;
        estimate.buffers.output_bytes = surplus_mib * MIB;
        estimate.mtp.bytes = draft_mib * MIB;
        let non_layer = &mut estimate.layout.non_layer;
        non_layer.token_embd_bytes = head_mib * MIB;
        if tied {
            non_layer.tied_head_bytes = head_mib * MIB;
        } else {
            non_layer.output_head_bytes = head_mib * MIB;
        }
        // Every real model has an output norm, which counts as "other".
        non_layer.other_bytes = projector_mib * MIB + 4096;

        let mut snap = snapshot(&vec![0; cards.len()]);
        let mut peer = BTreeMap::new();
        for (gpu, (total, pledged)) in snap.gpus.iter_mut().zip(cards) {
            let pledged = pledged.min(total);
            gpu.total_bytes = total * GIB;
            gpu.free_bytes = (total - pledged) * GIB;
            peer.insert(DeviceSlot::Gpu(gpu.id), pledged * 1024);
        }
        let placement = if spill { hybrid("any") } else { gpu_only("any") };
        Case { estimate, placement, snap, reserved: [("peer".into(), peer)].into() }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// The reservation is what the emitted command loads, card by card, plus one
    /// layer of slop. Anything a card holds beyond it could run out of memory.
    #[test]
    fn default_reservation_matches_the_replayed_command(case in any_case()) {
        let Case { estimate, placement, snap, reserved } = case;
        if let Ok(packed) = pack(&estimate, &placement, &snap, &reserved) {
            let layers = estimate.layout.per_layer_bytes.as_ref().unwrap();
            let n = layers.len() as u64;
            let kv_total = estimate.kv_per_token * u64::from(estimate.context);
            let fudge = layers.iter().sum::<u64>() / n + kv_total / n;
            for (gpu, held) in replayed_bytes(&estimate, &packed) {
                let booked = reserved_on(&packed, gpu);
                // The cache is booked as one share of the total per card.
                prop_assert!(booked.abs_diff(held + fudge) <= n, "gpu {gpu}: holds {held}, booked {booked}");
                prop_assert!(booked <= snap.gpus[gpu as usize].free_bytes);
            }
            let booked_on_host = packed.rolling.cpu_weight_bytes;
            let homes = replay_mainline(&packed.args, &packed.allocation.gpu_ids(), layers.len());
            let spilled: u64 = homes.iter().zip(layers).filter(|(home, _)| home.is_none()).map(|(_, bytes)| bytes).sum();
            let non_layer = &estimate.layout.non_layer;
            let head = if homes.last() == Some(&None) { non_layer.output_head_bytes } else { 0 };
            prop_assert_eq!(booked_on_host, non_layer.token_embd_bytes + spilled + head);
        }
    }
}

/// With equal layers only the counts matter, and those stay driven by headroom:
/// the freest card fills first, whatever its id.
#[test]
fn equal_layers_still_fill_the_freest_card_first() {
    let (snap, reserved) = uneven_cards();
    let estimate = trivial_estimate(20, 1024);
    let packed = pack(&estimate, &gpu_only("equal"), &snap, &reserved).unwrap();
    assert_eq!(packed.allocation.gpu_ids(), [0, 2]);
    assert_eq!(packed.args.tensor_split, Some(vec![2, 19, 0]));
}

/// First-fit puts the heavy leading layer on the freest card and the rest around
/// it, but the first card is the one that would load it.
#[test]
fn a_heavy_leading_layer_cannot_skip_the_first_card() {
    let mut snap = snapshot(&[5, 14, 5]);
    for gpu in &mut snap.gpus {
        gpu.total_bytes = gpu.free_bytes;
    }
    let mut layers = vec![9 * 1024];
    layers.extend([1024; 8]);
    let mut estimate = uneven_estimate(&layers);
    estimate.buffers.compute_mb = 0;
    let reserved = AllocationTable::new();
    let error = pack(&estimate, &gpu_only("heavy"), &snap, &reserved).unwrap_err();
    assert!(
        matches!(error, PackError::LayerDoesNotFit { layer_index: 7, .. }),
        "{error:?}"
    );
    let short: Vec<_> = error.shortfalls().iter().map(|s| s.device).collect();
    assert_eq!(short, [DeviceId::Gpu(1), DeviceId::Gpu(2)]);
}

/// The reverse: first-fit spends the freest card on the leading layers and
/// strands the heavy one, though the ranges fit in id order.
#[test]
fn a_layout_that_only_fits_in_id_order_is_found() {
    let mut snap = snapshot(&[5, 5, 14]);
    for gpu in &mut snap.gpus {
        gpu.total_bytes = gpu.free_bytes;
    }
    let mut layers = vec![1024; 4];
    layers.push(10 * 1024);
    let mut estimate = uneven_estimate(&layers);
    estimate.buffers.compute_mb = 0;
    let packed = pack(&estimate, &gpu_only("id"), &snap, &AllocationTable::new()).unwrap();
    assert_eq!(packed.args.tensor_split, Some(vec![2, 2, 2]));
}

/// When the first-fit counts don't hold as ranges, the cards that first-fit
/// chose are refilled before any other is brought in. Card 1 has room too, and a
/// refill in plain id order would spread the model onto it.
#[test]
fn a_refill_stays_on_the_cards_first_fit_chose() {
    let (snap, reserved) = uneven_cards();
    let packed = pack(&dense_then_heavy(), &gpu_only("refill"), &snap, &reserved).unwrap();
    assert_eq!(packed.allocation.gpu_ids(), [0, 2]);
    assert_eq!(packed.args.tensor_split, Some(vec![12, 13, 0]));
}

/// `gpu_allow` may name a card twice. That must not double its budget, or give
/// it a second entry in a split the child reads by position.
#[test]
fn a_card_allowed_twice_counts_once() {
    let mut placement = gpu_only("twice");
    placement.gpu_allow = vec![0, 0];
    let none = AllocationTable::new();
    let too_big = trivial_estimate(30, 1024);
    let error = pack(&too_big, &placement, &snapshot(&[24]), &none).unwrap_err();
    assert!(matches!(error, PackError::LayerDoesNotFit { .. }));

    placement.gpu_allow = vec![0, 0, 1];
    let spans = trivial_estimate(30, 1024);
    let cards = snapshot(&[24, 24]);
    let packed = pack(&spans, &placement, &cards, &none).unwrap();
    assert_eq!(packed.args.tensor_split, Some(vec![22, 9]));

    placement.split_mode = SplitMode::Tensor;
    let sharded = pack(&spans, &placement, &cards, &none).unwrap();
    assert_eq!(sharded.args.tensor_split, Some(vec![1, 1]));
}

/// `-ngl` counts from the end of the model, so a partial offload leaves the
/// leading layers on the host.
#[test]
fn a_partial_offload_spills_the_leading_layers() {
    let (snap, reserved) = uneven_cards();
    let mut layers = vec![400; 8];
    layers.extend([1200; 40]);
    let estimate = uneven_estimate(&layers);
    let homes = walked_homes(&estimate, &hybrid("spill"), &snap, &reserved);
    let spilled = homes.iter().take_while(|home| home.is_none()).count();
    assert!(spilled > 8, "{homes:?}");
    assert!(homes[spilled..].iter().all(Option::is_some));
    assert!(homes.is_sorted(), "{homes:?}");

    let packed = pack(&estimate, &hybrid("spill"), &snap, &reserved).unwrap();
    assert_eq!(packed.args.ngl, Some((homes.len() - spilled) as u32 + 1));
    let host = packed.rolling.cpu_weight_bytes;
    assert_eq!(host, (8 * 400 + (spilled as u64 - 8) * 1200) * MIB);
}

/// `-ngl` counts blocks by position, so one whose tensors are all pinned to the
/// host still takes its slot, and its cache follows its card.
#[test]
fn a_layer_without_weight_keeps_its_slot() {
    let mut layers = vec![1024; 20];
    layers[15..].fill(0);
    let mut estimate = uneven_estimate(&layers);
    estimate.kv_per_token = 64 * 1024;
    let none = AllocationTable::new();
    let packed = pack(&estimate, &gpu_only("pinned"), &snapshot(&[24]), &none).unwrap();
    assert_eq!(packed.args.ngl, Some(21));
    let fudge = (15 * GIB + 256 * MIB) / 20;
    let held = replayed_bytes(&estimate, &packed)[&0];
    assert!(reserved_on(&packed, 0).abs_diff(held + fudge) <= 20);
}

/// ik_llama.cpp offloads the output layer once every other is offloaded, and
/// reads the split as shares of bytes. It gets the slot only where that is exact.
#[test]
fn ik_offloads_the_output_only_when_one_card_takes_the_model() {
    let mut estimate = trivial_estimate(20, 1024);
    estimate.layout.non_layer.output_head_bytes = GIB;
    let none = AllocationTable::new();
    let mut placement = hybrid("ik");
    placement.ik_llama = true;
    let pack_on = |cards: &[u64]| pack(&estimate, &placement, &snapshot(cards), &none).unwrap();

    let whole = pack_on(&[24]);
    assert_eq!(whole.args.ngl, Some(21));
    assert_eq!(whole.rolling.gpu_weight_bytes, 21 * GIB);
    let spans = pack_on(&[14, 14]);
    assert_eq!(spans.args.ngl, Some(20));
    assert_eq!(spans.args.tensor_split.unwrap().iter().sum::<u32>(), 20);
    let partial = pack_on(&[12]);
    let layers_on_gpu = (partial.rolling.gpu_weight_bytes / GIB) as u32 - 1;
    assert!(layers_on_gpu < 20);
    assert_eq!(partial.args.ngl, Some(layers_on_gpu));
}

/// The child sees only the cards that hold bytes, and reads the split by
/// position among them.
#[test]
fn an_unused_middle_card_does_not_shift_the_split() {
    let (snap, reserved) = uneven_cards();
    let mut estimate = trivial_estimate(20, 1024);
    estimate.layout.non_layer.output_head_bytes = 512 * MIB;
    let packed = pack(&estimate, &gpu_only("gap"), &snap, &reserved).unwrap();
    let visible = packed.allocation.gpu_ids();
    assert_eq!(visible, [0, 2]);
    let homes = replay_mainline(&packed.args, &visible, 20);
    let on_last = homes.iter().filter(|home| **home == Some(2)).count();
    assert!(on_last >= 16, "{homes:?}");
}

/// The output norm keeps card 0 visible even when every layer is on card 2.
#[test]
fn a_model_on_the_last_card_is_not_split_by_free_memory() {
    let (snap, reserved) = uneven_cards();
    let mut estimate = trivial_estimate(8, 1024);
    estimate.layout.non_layer.other_bytes = 4096;
    let packed = pack(&estimate, &gpu_only("last"), &snap, &reserved).unwrap();
    let visible = packed.allocation.gpu_ids();
    assert_eq!(visible, [0, 2]);
    let homes = replay_mainline(&packed.args, &visible, 8);
    assert!(homes.iter().flatten().all(|&gpu| gpu == 2), "{homes:?}");
}

/// The draft context lives with the trailing layer, so it is booked where that
/// layer is, not on the least free card or on the highest id that is allowed.
#[test]
fn the_draft_context_follows_the_trailing_layer() {
    let draft = |estimate: &mut Estimate| {
        estimate.mtp = Mtp {
            bytes: 3 * GIB,
            ..Mtp::default()
        }
    };
    let none = AllocationTable::new();

    // The whole model fits on the first of three equal cards.
    let mut small = trivial_estimate(8, 1024);
    draft(&mut small);
    let packed = pack(&small, &gpu_only("small"), &snapshot(&[24, 24, 24]), &none).unwrap();
    assert_eq!(packed.allocation.gpu_ids(), [0]);
    assert!(reserved_on(&packed, 0) >= 11 * GIB);

    // The least free card comes first, and the model ends on the other.
    let mut snap = snapshot(&[8, 24]);
    snap.gpus[0].total_bytes = 8 * GIB;
    let mut spans = trivial_estimate(24, 1024);
    let plain = pack(&spans, &gpu_only("plain"), &snap, &none).unwrap();
    draft(&mut spans);
    let packed = pack(&spans, &gpu_only("spans"), &snap, &none).unwrap();
    assert!(reserved_on(&packed, 0) <= 8 * GIB);
    let on = |packed: &Packed, gpu: usize| {
        u64::from(packed.args.tensor_split.as_ref().unwrap()[gpu] - 1) * GIB
    };
    let fixed = reserved_on(&plain, 1) - on(&plain, 1);
    assert_eq!(reserved_on(&packed, 1), on(&packed, 1) + fixed + 3 * GIB);
}

/// First-fit alone would leave no room for the draft context beside the trailing
/// layer. The layers move over instead of the start being refused.
#[test]
fn layers_make_room_for_the_draft_context() {
    let mut snap = snapshot(&[12, 14]);
    for gpu in &mut snap.gpus {
        gpu.total_bytes = gpu.free_bytes;
    }
    let mut estimate = trivial_estimate(18, 1024);
    estimate.mtp = Mtp {
        bytes: 3 * GIB,
        ..Mtp::default()
    };
    let none = AllocationTable::new();
    let packed = pack(&estimate, &gpu_only("room"), &snap, &none).unwrap();
    assert_eq!(packed.args.tensor_split, Some(vec![10, 9]));
    for gpu in 0..2 {
        assert!(reserved_on(&packed, gpu) <= snap.gpus[gpu as usize].free_bytes);
    }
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
