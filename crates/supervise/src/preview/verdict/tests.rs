//! Tests for the three placement-preview paths in
//! [`crate::preview::verdict`]: the estimator packer, a manual
//! `placement_override`, and a command-template GPU pick.

use std::collections::BTreeMap;

use ananke_config::validate::test_fixtures::{minimal_command_service, minimal_service};
use ananke_devices::{CpuSnapshot, GpuSnapshot};
use ananke_estimate::Layout;
use ananke_gguf::Architecture;
use ananke_system::SystemDeps;
use smol_str::SmolStr;

use super::*;
use crate::preview::preview_command;

fn two_gpu_snapshot() -> DeviceSnapshot {
    gpus_with_free(24)
}

/// Two 24 GiB GPUs with `free_gib` free each.
fn gpus_with_free(free_gib: u64) -> DeviceSnapshot {
    let free = free_gib << 30;
    DeviceSnapshot {
        gpus: vec![
            GpuSnapshot {
                id: 0,
                name: "gpu0".into(),
                total_bytes: 24 << 30,
                driver_reserved_bytes: 0,
                free_bytes: free,
            },
            GpuSnapshot {
                id: 1,
                name: "gpu1".into(),
                total_bytes: 24 << 30,
                driver_reserved_bytes: 0,
                free_bytes: free,
            },
        ],
        cpu: Some(CpuSnapshot {
            total_bytes: 64 << 30,
            available_bytes: 64 << 30,
        }),
        taken_at_ms: 0,
    }
}

/// A GPU-only llama service (the fixture defaults to CPU-only with an
/// override; clear both so placement actually packs onto GPUs).
fn llama_svc() -> ServiceConfig {
    let mut s = minimal_service("m");
    s.placement_override.clear();
    s.placement_policy = PlacementPolicy::GpuOnly;
    s
}

/// `n_layers × per_gib` GiB of pure layer weights — no KV, MTP, or
/// compute buffer — so the fit maths is easy to reason about.
fn estimate_gib(n_layers: u32, per_gib: u64) -> Estimate {
    let per = per_gib << 30;
    Estimate {
        weights_bytes: per * n_layers as u64,
        kv_per_token: 0,
        layout: Layout {
            per_layer_bytes: Some(vec![per; n_layers as usize]),
            ..Layout::default()
        },
        ..Estimate::empty(Architecture::Qwen3, 4096)
    }
}

/// A command-template preview picks the GPU with headroom in the pledge
/// book, renders the chosen device into `CUDA_VISIBLE_DEVICES`, and
/// substitutes argv placeholders — without spawning anything.
#[test]
fn command_preview_picks_free_gpu_and_renders_env() {
    let mut svc = minimal_command_service(
        "comfy",
        vec!["comfyui-start".into(), "--port".into(), "${port}".into()],
    );
    svc.placement_override.clear();
    svc.placement_policy = PlacementPolicy::GpuOnly;
    svc.allocation_mode = AllocationMode::Static { reserve_mb: 4096 };
    svc.private_port = 8200;

    // Peer holds 23 GiB on GPU 0 (in MB), so only GPU 1 can fit the 4 GiB
    // reservation — the optimistic planner reads the pledge book.
    let mut table = AllocationTable::new();
    let mut peer = BTreeMap::new();
    peer.insert(DeviceSlot::Gpu(0), 23_000u64);
    table.insert(SmolStr::new("peer"), peer);

    let snap = two_gpu_snapshot();
    let (deps, _fakes) = SystemDeps::fake();
    let cfg = preview_command(&svc, &snap, &table, deps.fs.as_ref(), Corrections::NEUTRAL)
        .expect("command preview must succeed");

    assert_eq!(cfg.binary, "comfyui-start");
    assert_eq!(
        cfg.env.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
        Some("1"),
        "must pick GPU 1 (GPU 0 is pledged out); env={:?}",
        cfg.env
    );
    assert!(
        cfg.args.contains(&"8200".to_string()),
        "the {{port}} placeholder must be substituted; got {:?}",
        cfg.args
    );
}

/// 20 GiB across two empty 24 GiB cards fits in currently-free VRAM.
#[test]
fn placement_fits_in_free_vram() {
    let out = preview_placement(
        &llama_svc(),
        &estimate_gib(20, 1),
        &gpus_with_free(24),
        &AllocationTable::new(),
        PreviewContext::default(),
        Corrections::NEUTRAL,
    );
    assert_eq!(out.verdict, FitVerdict::Fits);
    assert!(!out.devices.is_empty(), "a fitting placement names devices");
}

/// External pressure cannot be reclaimed by evicting managed services.
#[test]
fn placement_external_pressure_does_not_fit() {
    let out = preview_placement(
        &llama_svc(),
        &estimate_gib(20, 1),
        &gpus_with_free(1),
        &AllocationTable::new(),
        PreviewContext::default(),
        Corrections::NEUTRAL,
    );
    assert!(matches!(out.verdict, FitVerdict::DoesNotFit { .. }));
    assert!(
        !out.devices.is_empty(),
        "the hardware-only shape remains available for display"
    );
}

/// The same tight cards as `placement_external_pressure_does_not_fit`, but
/// with an evictable peer whose pledge makes room: the verdict is
/// needs-eviction, carrying the strict attempt's per-device shortfalls.
#[test]
fn placement_needs_eviction_when_free_is_low() {
    let svc = llama_svc();
    let mut table = AllocationTable::new();
    table.insert(
        SmolStr::new("peer"),
        BTreeMap::from([(DeviceSlot::Gpu(0), 20_480u64)]),
    );
    let candidates = [EvictionCandidate {
        name: "peer".into(),
        priority: svc.priority,
        lifecycle: ananke_config::Lifecycle::OnDemand,
        idle: true,
        allocation_bytes: 20 << 30,
    }];
    // 1 GiB free per card: the 16 GiB model fits the hardware but not
    // currently-free memory; evicting the idle peer's 20 GiB pledge on
    // GPU 0 makes room.
    let out = preview_placement(
        &svc,
        &estimate_gib(16, 1),
        &gpus_with_free(1),
        &table,
        PreviewContext {
            running: false,
            candidates: &candidates,
        },
        Corrections::NEUTRAL,
    );
    let shortfalls = needs_eviction_shortfalls(&out.verdict);
    assert!(
        !shortfalls.is_empty(),
        "needs-eviction names the devices where free memory came up short"
    );
    assert!(
        shortfalls
            .iter()
            .all(|s| s.device == "gpu:0" || s.device == "gpu:1"),
        "shortfalls name the snapshot's GPUs, got {:?}",
        shortfalls
            .iter()
            .map(|s| s.device.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        !out.devices.is_empty(),
        "needs-eviction still shows where it would land"
    );
}

/// 60 GiB can't fit on two 24 GiB cards even with everything else gone.
#[test]
fn placement_does_not_fit_when_too_large() {
    let out = preview_placement(
        &llama_svc(),
        &estimate_gib(60, 1),
        &gpus_with_free(24),
        &AllocationTable::new(),
        PreviewContext::default(),
        Corrections::NEUTRAL,
    );
    let FitVerdict::DoesNotFit { shortfalls } = &out.verdict else {
        panic!("expected DoesNotFit, got {:?}", out.verdict);
    };
    // Both allowed cards are named, with ids that cross-reference
    // `GET /api/devices`, and each is short of what the layer needed.
    assert_eq!(
        shortfalls
            .iter()
            .map(|s| s.device.as_str())
            .collect::<Vec<_>>(),
        vec!["gpu:0", "gpu:1"],
        "got {shortfalls:?}"
    );
    assert!(
        shortfalls
            .iter()
            .all(|s| s.available_bytes < s.requested_bytes),
        "every shortfall reports less available than requested, got {shortfalls:?}"
    );
    assert!(
        out.devices.is_empty(),
        "no valid placement names no devices"
    );
}

/// A hybrid model whose spill exceeds host RAM is unplaceable for a reason
/// that has nothing to do with the GPUs — the deepseek-v4-flash case, where
/// both cards were empty and RAM was the binding constraint. The verdict
/// must name `cpu`, not leave the operator inferring a VRAM problem.
#[test]
fn placement_that_overruns_host_ram_names_the_cpu() {
    let mut svc = llama_svc();
    svc.placement_policy = PlacementPolicy::Hybrid;
    // 60 GiB over two empty 24 GiB cards spills ~20 GiB to a host with 2.
    let mut snap = gpus_with_free(24);
    snap.cpu = Some(CpuSnapshot {
        total_bytes: 2 << 30,
        available_bytes: 2 << 30,
    });

    let out = preview_placement(
        &svc,
        &estimate_gib(60, 1),
        &snap,
        &AllocationTable::new(),
        PreviewContext::default(),
        Corrections::NEUTRAL,
    );
    let FitVerdict::DoesNotFit { shortfalls } = &out.verdict else {
        panic!("expected DoesNotFit, got {:?}", out.verdict);
    };
    assert_eq!(
        shortfalls
            .iter()
            .map(|s| s.device.as_str())
            .collect::<Vec<_>>(),
        vec!["cpu"],
        "host RAM is the binding constraint, not the GPUs; got {shortfalls:?}"
    );
    assert!(
        shortfalls[0].requested_bytes > shortfalls[0].available_bytes,
        "got {shortfalls:?}"
    );
}

/// A running service is reported as fitting even when free VRAM is low —
/// it is demonstrably placed, and the low free is its own resident VRAM.
#[test]
fn running_service_always_fits() {
    let out = preview_placement(
        &llama_svc(),
        &estimate_gib(20, 1),
        &gpus_with_free(1),
        &AllocationTable::new(),
        PreviewContext {
            running: true,
            candidates: &[],
        },
        Corrections::NEUTRAL,
    );
    assert_eq!(out.verdict, FitVerdict::Fits);
}

/// An override service reports the override as its per-device split, with a
/// verdict checked against the live snapshot the same way the packer path
/// is — without running the estimator at all.
#[test]
fn override_placement_uses_override_and_checks_fit() {
    let mut svc = minimal_service("ov");
    svc.placement_override.clear();
    svc.placement_override.insert(DeviceSlot::Gpu(1), 8000); // MB
    let table = AllocationTable::new();

    let fits =
        preview_override_placement(&svc, &gpus_with_free(24), &table, PreviewContext::default());
    assert_eq!(fits.verdict, FitVerdict::Fits);
    assert_eq!(
        fits.devices.get(&DeviceId::Gpu(1)).copied(),
        Some(8000 * 1024 * 1024),
        "override MB is reported as bytes on the declared device"
    );

    // Cards nearly full: fits the hardware but not currently-free VRAM.
    let tight =
        preview_override_placement(&svc, &gpus_with_free(1), &table, PreviewContext::default());
    assert!(matches!(tight.verdict, FitVerdict::DoesNotFit { .. }));

    // An evictable peer whose pledge lands on the override's GPU makes
    // room: the verdict is needs-eviction, and its shortfalls name the GPU
    // where currently-free memory came up short.
    let mut reclaimable_table = AllocationTable::new();
    reclaimable_table.insert(
        SmolStr::new("peer"),
        BTreeMap::from([(DeviceSlot::Gpu(1), 8_000u64)]),
    );
    let candidates = [EvictionCandidate {
        name: "peer".into(),
        priority: svc.priority,
        lifecycle: ananke_config::Lifecycle::OnDemand,
        idle: true,
        allocation_bytes: 8_000 * 1024 * 1024,
    }];
    let reclaimable = preview_override_placement(
        &svc,
        &gpus_with_free(1),
        &reclaimable_table,
        PreviewContext {
            running: false,
            candidates: &candidates,
        },
    );
    let shortfalls = needs_eviction_shortfalls(&reclaimable.verdict);
    assert_eq!(
        shortfalls
            .iter()
            .map(|s| s.device.as_str())
            .collect::<Vec<_>>(),
        vec!["gpu:1"],
        "the override's declared GPU is the device that came up short"
    );

    // A running override service is always reported as fitting.
    let live = preview_override_placement(
        &svc,
        &gpus_with_free(1),
        &table,
        PreviewContext {
            running: true,
            candidates: &[],
        },
    );
    assert_eq!(live.verdict, FitVerdict::Fits);
}

/// A dynamic command-template service (e.g. ComfyUI) reserves its `min_mb`
/// on the GPU with headroom — here GPU 1, since GPU 0 is nearly full.
#[test]
fn command_placement_reserves_min_on_picked_gpu() {
    let mut svc = minimal_command_service("comfy", vec!["comfyui".into()]);
    svc.placement_override.clear();
    svc.placement_policy = PlacementPolicy::GpuOnly;
    svc.allocation_mode = AllocationMode::Dynamic {
        min_mb: 2048,
        max_mb: 20480,
        min_borrower_runtime_ms: 0,
    };
    // GPU 0 has 1 GiB free (can't hold 2 GiB min), GPU 1 has 24 GiB.
    let mut snap = gpus_with_free(24);
    snap.gpus[0].free_bytes = 1 << 30;

    let out = preview_command_placement(
        &svc,
        &snap,
        &AllocationTable::new(),
        PreviewContext::default(),
    )
    .expect("a reserving command service has a placement");
    assert_eq!(out.verdict, FitVerdict::Fits);
    assert_eq!(
        out.devices.get(&DeviceId::Gpu(1)).copied(),
        Some(2048 * 1024 * 1024),
        "min_mb is reserved on the picked GPU"
    );
    assert!(!out.devices.contains_key(&DeviceId::Gpu(0)));
}

/// A command service that reserves no VRAM has no placement to show.
#[test]
fn command_placement_without_reservation_is_none() {
    let svc = minimal_command_service("ext", vec!["external".into()]);
    // The fixture's allocation_mode defaults to `None` (no reservation).
    let out = preview_command_placement(
        &svc,
        &gpus_with_free(24),
        &AllocationTable::new(),
        PreviewContext::default(),
    );
    assert!(out.is_none());
}

#[test]
fn eviction_preview_matrix_covers_all_paths() {
    let mut svc = llama_svc();
    svc.gpu_allow = vec![0];
    let mut command = minimal_command_service("command", vec!["run".into()]);
    command.placement_override.clear();
    command.placement_policy = PlacementPolicy::GpuOnly;
    command.gpu_allow = vec![0];
    command.priority = svc.priority;
    command.lifecycle = svc.lifecycle;
    command.allocation_mode = AllocationMode::Static { reserve_mb: 8192 };
    let mut overridden = svc.clone();
    overridden.placement_override = BTreeMap::from([(DeviceSlot::Gpu(0), 8192)]);

    for (case, slot, pledge_mb, idle, lifecycle, priority, free_gib, expected) in [
        (
            "external only",
            DeviceSlot::Gpu(0),
            0,
            true,
            ananke_config::Lifecycle::OnDemand,
            svc.priority,
            1,
            false,
        ),
        (
            "wrong device",
            DeviceSlot::Gpu(1),
            16384,
            true,
            ananke_config::Lifecycle::OnDemand,
            svc.priority,
            1,
            false,
        ),
        (
            "busy or starting",
            DeviceSlot::Gpu(0),
            16384,
            false,
            ananke_config::Lifecycle::OnDemand,
            svc.priority,
            1,
            false,
        ),
        (
            "persistent protected",
            DeviceSlot::Gpu(0),
            16384,
            true,
            ananke_config::Lifecycle::Persistent,
            svc.priority,
            1,
            false,
        ),
        (
            "priority protected",
            DeviceSlot::Gpu(0),
            16384,
            false,
            ananke_config::Lifecycle::OnDemand,
            svc.priority.saturating_add(1),
            1,
            false,
        ),
        (
            "insufficient managed",
            DeviceSlot::Gpu(0),
            1024,
            true,
            ananke_config::Lifecycle::OnDemand,
            svc.priority,
            1,
            false,
        ),
        (
            "sufficient managed",
            DeviceSlot::Gpu(0),
            16384,
            true,
            ananke_config::Lifecycle::OnDemand,
            svc.priority,
            1,
            true,
        ),
        (
            "mixed external insufficient",
            DeviceSlot::Gpu(0),
            4096,
            true,
            ananke_config::Lifecycle::OnDemand,
            svc.priority,
            0,
            false,
        ),
        (
            "strict priority wins",
            DeviceSlot::Gpu(0),
            16384,
            false,
            ananke_config::Lifecycle::Persistent,
            svc.priority.saturating_sub(1),
            1,
            true,
        ),
    ] {
        let snapshot = gpus_with_free(free_gib);
        let table = BTreeMap::from([(SmolStr::new("peer"), BTreeMap::from([(slot, pledge_mb)]))]);
        let candidates = [EvictionCandidate {
            name: "peer".into(),
            priority,
            lifecycle,
            idle,
            allocation_bytes: pledge_mb * 1024 * 1024,
        }];
        let outcomes = [
            preview_placement(
                &svc,
                &estimate_gib(8, 1),
                &snapshot,
                &table,
                PreviewContext {
                    running: false,
                    candidates: &candidates,
                },
                Corrections::NEUTRAL,
            ),
            preview_override_placement(
                &overridden,
                &snapshot,
                &table,
                PreviewContext {
                    running: false,
                    candidates: &candidates,
                },
            ),
            preview_command_placement(
                &command,
                &snapshot,
                &table,
                PreviewContext {
                    running: false,
                    candidates: &candidates,
                },
            )
            .unwrap(),
        ];
        for (path, outcome) in outcomes.into_iter().enumerate() {
            assert_eq!(
                matches!(outcome.verdict, FitVerdict::NeedsEviction { .. }),
                expected,
                "{case}, path {path}: {:?}",
                outcome.verdict
            );
            if !expected {
                assert!(
                    matches!(outcome.verdict, FitVerdict::DoesNotFit { .. }),
                    "{case}, path {path}"
                );
            }
        }
    }
}

#[test]
fn cpu_command_and_override_require_achievable_reclaim() {
    let mut command = minimal_command_service("cpu-command", vec!["run".into()]);
    command.placement_override.clear();
    command.placement_policy = PlacementPolicy::CpuOnly;
    command.allocation_mode = AllocationMode::Static { reserve_mb: 8192 };
    let mut overridden = command.clone();
    overridden.placement_override = BTreeMap::from([(DeviceSlot::Cpu, 8192)]);
    let mut snapshot = gpus_with_free(24);
    snapshot.cpu.as_mut().unwrap().available_bytes = 1 << 30;
    let table = BTreeMap::from([(
        SmolStr::new("peer"),
        BTreeMap::from([(DeviceSlot::Cpu, 8192)]),
    )]);
    let candidates = [EvictionCandidate {
        name: "peer".into(),
        priority: command.priority,
        lifecycle: ananke_config::Lifecycle::OnDemand,
        idle: true,
        allocation_bytes: 8 << 30,
    }];
    for peers in [&[][..], &candidates[..]] {
        let command_out = preview_command_placement(
            &command,
            &snapshot,
            &table,
            PreviewContext {
                running: false,
                candidates: peers,
            },
        )
        .unwrap();
        let override_out = preview_override_placement(
            &overridden,
            &snapshot,
            &table,
            PreviewContext {
                running: false,
                candidates: peers,
            },
        );
        for outcome in [command_out, override_out] {
            if peers.is_empty() {
                assert!(matches!(outcome.verdict, FitVerdict::DoesNotFit { .. }));
            } else {
                assert!(matches!(outcome.verdict, FitVerdict::NeedsEviction { .. }));
                assert_eq!(outcome.devices.get(&DeviceId::Cpu), Some(&(8 << 30)));
            }
        }
    }
    snapshot.cpu.as_mut().unwrap().available_bytes = 64 << 30;
    assert_eq!(
        preview_command_placement(
            &command,
            &snapshot,
            &AllocationTable::new(),
            PreviewContext::default()
        )
        .unwrap()
        .verdict,
        FitVerdict::Fits
    );
}

/// An override larger than the card can't fit even on bare hardware.
#[test]
fn override_placement_too_large_does_not_fit() {
    let mut svc = minimal_service("ov");
    svc.placement_override.clear();
    svc.placement_override.insert(DeviceSlot::Gpu(0), 30_000); // 30 GB > 24 GiB
    let out = preview_override_placement(
        &svc,
        &gpus_with_free(24),
        &AllocationTable::new(),
        PreviewContext::default(),
    );
    let FitVerdict::DoesNotFit { shortfalls } = &out.verdict else {
        panic!("expected DoesNotFit, got {:?}", out.verdict);
    };
    // The overflowing slot is named, so the operator sees that gpu:0 — not
    // the GPUs collectively — is where the 30 GB override overran.
    assert_eq!(shortfalls.len(), 1, "got {shortfalls:?}");
    assert_eq!(shortfalls[0].device, "gpu:0");
    assert_eq!(shortfalls[0].requested_bytes, 30_000 * 1024 * 1024);
    assert_eq!(shortfalls[0].available_bytes, 24 << 30);
}

#[test]
fn command_placement_needs_eviction_names_both_gpus() {
    let mut svc = minimal_command_service(
        "comfy",
        vec!["comfyui-start".into(), "--port".into(), "${port}".into()],
    );
    svc.placement_override.clear();
    svc.placement_policy = PlacementPolicy::GpuOnly;
    svc.allocation_mode = AllocationMode::Static { reserve_mb: 2048 };

    // 1 GiB free per card: the 2 GiB reservation fits neither card's free
    // memory. An evictable peer's pledge on GPU 0 makes room, so the verdict
    // is needs-eviction — and its shortfalls are the strict attempt's: both
    // GPUs at their currently-free memory.
    let mut table = AllocationTable::new();
    table.insert(
        SmolStr::new("peer"),
        BTreeMap::from([(DeviceSlot::Gpu(0), 4096u64)]),
    );
    let candidates = [EvictionCandidate {
        name: "peer".into(),
        priority: svc.priority,
        lifecycle: ananke_config::Lifecycle::OnDemand,
        idle: true,
        allocation_bytes: 4 << 30,
    }];
    let out = preview_command_placement(
        &svc,
        &gpus_with_free(1),
        &table,
        PreviewContext {
            running: false,
            candidates: &candidates,
        },
    )
    .expect("a reserving command service has a placement");

    let shortfalls = needs_eviction_shortfalls(&out.verdict);
    assert_eq!(
        shortfalls
            .iter()
            .map(|s| s.device.as_str())
            .collect::<Vec<_>>(),
        vec!["gpu:0", "gpu:1"],
        "both GPUs are named: each could offer only its free memory"
    );
    assert!(
        shortfalls.iter().all(|s| s.available_bytes == 1 << 30),
        "each GPU's available figure is its currently-free memory"
    );
}

fn shortfall(device: &str, requested_bytes: u64, available_bytes: u64) -> DeviceShortfall {
    DeviceShortfall {
        device: device.into(),
        requested_bytes,
        available_bytes,
    }
}

/// A placement carrying one GPU device at `bytes`, for driving the
/// latch's marginal-fit paths. The latch reads only the devices, so the
/// helper hands it the map directly.
fn devices_gb(bytes: u64) -> BTreeMap<DeviceId, u64> {
    BTreeMap::from([(DeviceId::Gpu(0), bytes << 30)])
}

/// A `does_not_fit` verdict sets the latch at once and holds it through a
/// `needs_eviction` fresh verdict carrying that attempt's shortfalls, so
/// a peer toggling busy/idle between requests cannot flash the label
/// off. The held shortfalls are the strict attempt's — the devices where
/// currently-free memory came up short — not the latched-forever ones.
#[test]
fn fit_latch_holds_through_needs_eviction_with_fresh_shortfalls() {
    let latch = FitLatch::new();
    let name = SmolStr::new("m");
    let snap = gpus_with_free(24);
    let empty = AllocationTable::new();

    let set = latch.apply(
        &name,
        FitVerdict::DoesNotFit {
            shortfalls: vec![shortfall("gpu:0", 20 << 30, 1 << 30)],
        },
        false,
        None,
        &snap,
        &empty,
    );
    assert!(matches!(set, FitVerdict::DoesNotFit { .. }));

    // The strict attempt's shortfall: 20 GiB requested, 18 GiB currently
    // free. Under the held kind it still reads available < requested.
    let held = latch.apply(
        &name,
        FitVerdict::NeedsEviction {
            shortfalls: vec![shortfall("gpu:0", 20 << 30, 18 << 30)],
        },
        false,
        None,
        &snap,
        &empty,
    );
    let FitVerdict::DoesNotFit { shortfalls } = &held else {
        panic!("latched needs_eviction must report does_not_fit, got {held:?}");
    };
    assert_eq!(
        shortfalls,
        &vec![shortfall("gpu:0", 20 << 30, 18 << 30)],
        "the held verdict carries the fresh strict-attempt shortfalls"
    );
}

/// An unlatched `needs_eviction` passes through unchanged, so the latch
/// never invents a failure for a service that was never unplaceable.
#[test]
fn fit_latch_passes_needs_eviction_through_when_unlatched() {
    let latch = FitLatch::new();
    let name = SmolStr::new("m");
    let snap = gpus_with_free(24);
    let empty = AllocationTable::new();
    let out = latch.apply(
        &name,
        FitVerdict::NeedsEviction {
            shortfalls: vec![shortfall("gpu:0", 8 << 30, 1 << 30)],
        },
        false,
        None,
        &snap,
        &empty,
    );
    assert!(matches!(out, FitVerdict::NeedsEviction { .. }));
}

/// A marginal strict fit does not clear the latch, and its held verdict
/// carries shortfalls synthesised from the *current* placement and
/// availability — not the numbers frozen when the latch set. A fit with
/// margin clears, and a running service clears immediately regardless.
#[test]
fn fit_latch_holds_marginal_fit_with_currently_synthesised_shortfalls() {
    let latch = FitLatch::new();
    let name = SmolStr::new("m");
    let mut snap = gpus_with_free(24);
    snap.gpus[0].free_bytes = (20u64 << 30) + (512u64 << 20);
    let mut pledged = AllocationTable::new();
    pledged.insert(
        SmolStr::new("peer"),
        BTreeMap::from([(DeviceSlot::Gpu(0), 5 * 1024)]),
    );
    let empty = AllocationTable::new();

    let _ = latch.apply(
        &name,
        FitVerdict::DoesNotFit {
            shortfalls: vec![shortfall("gpu:0", 20 << 30, 1 << 30)],
        },
        false,
        None,
        &snap,
        &empty,
    );

    // A strict pack fits (20.5 GiB free >= the 20 GiB placement) but a
    // 5 GiB peer pledge caps availability at 19 GiB — under both the
    // bytes and the 5% margin — so the latch holds and reports today's
    // numbers.
    let devices = devices_gb(20);
    let held = latch.apply(
        &name,
        FitVerdict::Fits,
        false,
        Some(&devices),
        &snap,
        &pledged,
    );
    let FitVerdict::DoesNotFit { shortfalls } = &held else {
        panic!("a held marginal fit must report does_not_fit, got {held:?}");
    };
    assert_eq!(
        shortfalls,
        &vec![shortfall("gpu:0", 20 << 30, 19 << 30)],
        "held shortfalls are synthesised now: available reflects the peer pledge, not the frozen 1 GiB"
    );

    // Bare card with a genuine margin clears.
    let roomy = gpus_with_free(24);
    let devices = devices_gb(20);
    let cleared = latch.apply(
        &name,
        FitVerdict::Fits,
        false,
        Some(&devices),
        &roomy,
        &empty,
    );
    assert_eq!(cleared, FitVerdict::Fits);

    // Running clears immediately, even back through a fresh latch set.
    let _ = latch.apply(
        &name,
        FitVerdict::DoesNotFit {
            shortfalls: vec![shortfall("gpu:0", 20 << 30, 1 << 30)],
        },
        false,
        None,
        &snap,
        &empty,
    );
    let devices = devices_gb(20);
    let running = latch.apply(
        &name,
        FitVerdict::Fits,
        true,
        Some(&devices),
        &snap,
        &pledged,
    );
    assert_eq!(running, FitVerdict::Fits);
}

/// Pruning drops latch entries for services removed from the config, so
/// a reload cannot strand a name in the table.
#[test]
fn fit_latch_prune_drops_removed_services() {
    let latch = FitLatch::new();
    let gone = SmolStr::new("gone");
    let staying = SmolStr::new("staying");
    let snap = gpus_with_free(24);
    let empty = AllocationTable::new();
    for name in [&gone, &staying] {
        let _ = latch.apply(
            name,
            FitVerdict::DoesNotFit {
                shortfalls: Vec::new(),
            },
            false,
            None,
            &snap,
            &empty,
        );
    }
    latch.prune(&std::collections::BTreeSet::from([staying.clone()]));
    // A removed-then-re-added name starts unlatched: a marginal fit for
    // it clears straight away instead of being held by the stale entry.
    let devices = devices_gb(20);
    assert_eq!(
        latch.apply(
            &gone,
            FitVerdict::Fits,
            false,
            Some(&devices),
            &snap,
            &empty
        ),
        FitVerdict::Fits
    );
    // The staying service is still latched and still held by a peer.
    let mut pledged = AllocationTable::new();
    pledged.insert(
        SmolStr::new("peer"),
        BTreeMap::from([(DeviceSlot::Gpu(0), 4 * 1024)]),
    );
    assert!(matches!(
        latch.apply(
            &staying,
            FitVerdict::Fits,
            false,
            Some(&devices),
            &snap,
            &pledged
        ),
        FitVerdict::DoesNotFit { .. }
    ));
}

fn margin_snapshot(free_gib: u64) -> DeviceSnapshot {
    let mut snap = gpus_with_free(free_gib);
    snap.gpus.retain(|g| g.id == 0);
    snap
}

/// The 5% clear margin: at 20 GiB requested on a 24 GiB card it needs
/// 21 GiB available, so a strict fit at 20.5 GiB free with a peer pledge
/// stays latched while a bare card with room clears. Peer pledges count
/// through the shared availability view.
#[test]
fn fits_with_margin_requires_five_percent_unless_unpledged() {
    let name = SmolStr::new("m");
    let empty = AllocationTable::new();
    let gib_bytes = |gib: f64| (gib * (1u64 << 30) as f64) as u64;
    let devices = BTreeMap::from([(DeviceId::Gpu(0), 20u64 << 30)]);

    assert!(
        fits_with_margin(&devices, &margin_snapshot(24), &empty, &name),
        "a bare card clears a 20 GiB placement"
    );
    // 20.5 GiB free is a strict fit but under the 21 GiB margin; a peer
    // pledge keeps the margin requirement in force, so it stays latched.
    let mut tight = gpus_with_free(24);
    tight.gpus[0].free_bytes = gib_bytes(20.5);
    let mut pledged = AllocationTable::new();
    pledged.insert(
        SmolStr::new("peer"),
        BTreeMap::from([(DeviceSlot::Gpu(0), 1024)]),
    );
    assert!(
        !fits_with_margin(&devices, &tight, &pledged, &name),
        "under-margin with a peer pledge must not clear"
    );
    // The same under-margin numbers on a device nobody pledges clear:
    // the only deficit left is fixed driver overhead.
    assert!(
        fits_with_margin(&devices, &tight, &empty, &name),
        "a strict fit on an unpledged device clears despite the thin margin"
    );

    let mut pledged = AllocationTable::new();
    pledged.insert(
        SmolStr::new("peer"),
        BTreeMap::from([(DeviceSlot::Gpu(0), 4 * 1024)]),
    );
    assert!(
        !fits_with_margin(&devices, &margin_snapshot(24), &pledged, &name),
        "a 4 GiB peer pledge leaves 20 GiB available, under the 21 GiB margin"
    );
    // The service's own pledge never counts against itself.
    let mut own = AllocationTable::new();
    own.insert(
        name.clone(),
        BTreeMap::from([(DeviceSlot::Gpu(0), 4 * 1024)]),
    );
    assert!(
        fits_with_margin(&devices, &margin_snapshot(24), &own, &name),
        "excluding self, the placement clears on the bare card"
    );
}

/// Regression: NVML free on a bare card is total minus fixed driver
/// overhead, never the total. A 23 GiB placement on a 24 GiB card with
/// 23.5 GiB free and no peer pledges is a strict fit that cannot meet
/// the capped margin — it must still clear, or the latch strands it
/// `does_not_fit` forever. With a peer pledge the cap is attainable
/// only at the full total, so the same numbers stay latched.
#[test]
fn fits_with_margin_clears_near_card_size_placement_on_bare_card() {
    let name = SmolStr::new("m");
    let empty = AllocationTable::new();
    let devices = BTreeMap::from([(DeviceId::Gpu(0), 23u64 << 30)]);

    let mut snap = gpus_with_free(24);
    snap.gpus[0].free_bytes = (23u64 << 30) + (512u64 << 20);

    assert!(
        fits_with_margin(&devices, &snap, &empty, &name),
        "a strict fit on an unpledged bare card clears despite driver overhead"
    );

    let mut pledged = AllocationTable::new();
    pledged.insert(
        SmolStr::new("peer"),
        BTreeMap::from([(DeviceSlot::Gpu(0), 512)]),
    );
    assert!(
        !fits_with_margin(&devices, &snap, &pledged, &name),
        "with a peer pledge the margin stays in force and the fit is marginal"
    );
}

/// The wire shortfalls of a `needs_eviction` verdict; panics on any other
/// verdict so a wrong one fails loudly.
fn needs_eviction_shortfalls(verdict: &FitVerdict) -> Vec<DeviceShortfall> {
    match verdict {
        FitVerdict::NeedsEviction { shortfalls } => shortfalls.clone(),
        other => panic!("expected needs_eviction, got {other:?}"),
    }
}
