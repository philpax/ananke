//! The default (non-expert-aware, non-sharded) placement path: a walk that
//! sizes each GPU's share of whole layers most-free-first and books them in the
//! order llama.cpp loads them, then reserves KV, the compute buffer, and the
//! one-layer fudge on top.

use ananke_config::placement::DeviceSlot;

use crate::{
    packer::{Charge, Packer},
    types::PackError,
};

impl<'a> Packer<'a> {
    /// Step 2: the layer walk. Pre-reserves per-GPU headroom for steps 3-5 so
    /// we don't fill to the brim and then overflow. Returns `PackError` if the
    /// layers don't fit on the allowed GPUs and CPU spill is disabled.
    ///
    /// First-fit over the most-free-first list decides how many layers each GPU
    /// takes, which keeps small models on the single least-busy GPU. Which
    /// layers those are is not ours to choose: llama.cpp loads the trailing
    /// `-ngl` layers and hands them out in contiguous ranges by ascending GPU
    /// id. Layers differ in size, so the ranges are checked against each GPU,
    /// and refilled in id order when the first-fit counts don't hold.
    ///
    /// The output layer takes an `-ngl` slot after the last layer, so its head is
    /// booked on the GPU that holds that layer.
    ///
    /// KV cost is folded into the per-layer fit check (`layer_bytes +
    /// kv_per_layer`) so KV headroom accumulates alongside the layers it
    /// belongs to, and large long-context models span GPUs correctly.
    pub(crate) fn walk_layers(&mut self) -> Result<(), PackError> {
        self.initialise_gpu_remaining();

        let n_layers = self.per_layer.len() as u64;
        let kv_total = self
            .estimate
            .kv_per_token
            .saturating_mul(self.estimate.context as u64);
        let kv_per_layer = kv_total.checked_div(n_layers).unwrap_or(0);

        // Layers without weight count too: `-ngl` and the split are positional,
        // and such a layer's KV cache still follows its GPU.
        let layers: Vec<(u32, u64)> = (0..).zip(self.per_layer.iter().copied()).collect();
        // Corrected, since `gpu_remaining` is a corrected budget: the headroom
        // pre-reservation and every other charge are scaled, so a raw layer
        // cost would fit more layers than the reservation can pay for.
        let mut costs: Vec<u64> = layers
            .iter()
            .map(|&(_, bytes)| self.vram_cost(bytes.saturating_add(kv_per_layer)))
            .collect();
        // The draft context joins the trailing layer, wherever that lands, and
        // so does an offloaded output head, so one GPU needs room for them all.
        if let Some(last) = costs.last_mut() {
            *last = last.saturating_add(self.mtp_cost());
        }
        let mut costs_with_output = costs.clone();
        if let Some(last) = costs_with_output.last_mut() {
            *last = last.saturating_add(self.vram_cost(self.output_head_bytes()));
        }
        let mut gpus = self.allowed_gpus.clone();
        gpus.sort_unstable();

        let mut fit = None;
        if self.placement.ik_llama {
            // ik offloads the output layer last, once every layer is, and reads
            // the split as shares of the bytes to load. The extra slot is exact
            // when one GPU takes everything. Over several it would move the cuts,
            // so the command leaves the layer on the host, and its head stays
            // booked on the primary GPU as slack for the cuts ik makes itself.
            fit = self
                .fill_gpus(&costs_with_output, 0, &gpus)
                .filter(|counts| counts.iter().filter(|count| **count > 0).count() == 1)
                .map(|counts| (0, counts));
            if fit.is_none() {
                let primary = self.primary_gpu();
                self.charge_output_head(primary.map_or(DeviceSlot::Cpu, DeviceSlot::Gpu));
                self.initialise_gpu_remaining();
            }
        }
        // Mainline offloads the output layer first, so it always has a slot.
        // Builds from before December 2025 (ggml-org/llama.cpp#18148) count like
        // ik: they place a whole model the same way, and spend the slot of a
        // partial offload on one more layer in place of the head.
        let output_has_slot = fit.is_some() || !self.placement.ik_llama;
        if output_has_slot {
            costs = costs_with_output;
        }
        let max_spill = if self.allow_cpu { layers.len() } else { 0 };
        let fit = fit.or_else(|| {
            (0..=max_spill)
                .find_map(|spilled| Some((spilled, self.fill_gpus(&costs, spilled, &gpus)?)))
        });
        let fits = fit.is_some();
        let (spilled, counts) = fit.unwrap_or_else(|| {
            let any_gpu = vec![usize::MAX; gpus.len()];
            (0, fill_in_order(&costs, &self.budgets(&gpus), &any_gpu))
        });
        let offloaded = &layers[spilled..];

        for &(_, bytes) in &layers[..spilled] {
            self.charge(DeviceSlot::Cpu, bytes, Charge::Weights);
            self.layers_on_cpu += 1;
        }
        let mut next = 0;
        for (gpu, count) in gpus.into_iter().zip(counts) {
            for (&(layer, bytes), cost) in offloaded[next..]
                .iter()
                .zip(&costs[spilled + next..])
                .take(count)
            {
                *self.gpu_remaining.entry(gpu).or_default() -= cost;
                self.charge(DeviceSlot::Gpu(gpu), bytes, Charge::Weights);
                *self.layers_per_gpu.entry(gpu).or_default() += 1;
                self.layer_home.insert(layer, gpu);
            }
            next += count;
        }
        if !fits {
            let (layer_index, bytes) = offloaded[next];
            return Err(PackError::LayerDoesNotFit {
                layer_index,
                bytes,
                shortfalls: self.gpu_shortfalls(costs[spilled + next]),
            });
        }
        if !self.per_layer.is_empty() {
            let trailing = self.layer_home.last_key_value().map(|(_, gpu)| *gpu);
            let slot = trailing.map_or(DeviceSlot::Cpu, DeviceSlot::Gpu);
            self.charge_mtp(slot.clone());
            if output_has_slot {
                self.charge_output_head(slot);
                self.output_on_gpu = trailing.is_some();
            }
        }
        Ok(())
    }

    fn budgets(&self, gpus: &[u32]) -> Vec<u64> {
        gpus.iter()
            .map(|gpu| self.gpu_remaining.get(gpu).copied().unwrap_or(0))
            .collect()
    }

    /// How many of the layers after the first `spilled` each of `gpus` takes, or
    /// `None` when they don't all fit. Tries the first-fit counts, then a refill
    /// of the same GPUs, then of any.
    fn fill_gpus(&self, costs: &[u64], spilled: usize, gpus: &[u32]) -> Option<Vec<usize>> {
        let first_fit = self.first_fit_counts(costs, gpus);
        let same_gpus = first_fit
            .iter()
            .map(|&count| if count > 0 { usize::MAX } else { 0 })
            .collect();
        let any_gpu = vec![usize::MAX; gpus.len()];
        let (budgets, costs) = (self.budgets(gpus), &costs[spilled..]);
        [first_fit, same_gpus, any_gpu]
            .iter()
            .map(|limits| fill_in_order(costs, &budgets, limits))
            .find(|counts| counts.iter().sum::<usize>() == costs.len())
    }

    /// How many layers each of `gpus` takes when every layer goes to the
    /// most-free GPU with room for it.
    fn first_fit_counts(&self, costs: &[u64], gpus: &[u32]) -> Vec<usize> {
        let mut remaining = self.gpu_remaining.clone();
        let mut counts = vec![0; gpus.len()];
        for &cost in costs {
            let placed = self
                .allowed_gpus
                .iter()
                .find(|gpu| remaining.get(gpu).is_some_and(|&room| room >= cost));
            if let Some(gpu) = placed {
                *remaining.entry(*gpu).or_default() -= cost;
                counts[gpus.partition_point(|id| id < gpu)] += 1;
            }
        }
        counts
    }

    /// Fallback for architectures (Mamba, unknown) that didn't supply a
    /// per-layer breakdown: place the entire weights bundle on the first GPU
    /// with room, or spill to CPU.
    pub(crate) fn place_fallback_weights(&mut self) -> Result<(), PackError> {
        if !self.per_layer.is_empty() || self.estimate.weights_bytes == 0 {
            return Ok(());
        }
        let bytes = self.estimate.weights_bytes;
        let cost = self.vram_cost(bytes);
        for gpu in self.allowed_gpus.clone() {
            let rem = self.gpu_remaining.entry(gpu).or_default();
            if *rem >= cost {
                *rem -= cost;
                self.charge(DeviceSlot::Gpu(gpu), bytes, Charge::Weights);
                self.fallback_on_gpu = true;
                return Ok(());
            }
        }
        if self.allow_cpu {
            self.charge(DeviceSlot::Cpu, bytes, Charge::Weights);
            Ok(())
        } else {
            Err(PackError::WeightsDoNotFit {
                shortfalls: self.gpu_shortfalls(cost),
            })
        }
    }

    /// Step 3: add KV bytes to GPUs proportional to layers placed, or to CPU
    /// for layers that spilled.
    pub(crate) fn add_kv_bytes(&mut self) {
        let n_layers = self.per_layer.len() as u32;
        let kv_total = self
            .estimate
            .kv_per_token
            .saturating_mul(self.estimate.context as u64);
        if n_layers == 0 || kv_total == 0 {
            return;
        }
        for gpu in self.allowed_gpus.clone() {
            let share = self.layers_per_gpu.get(&gpu).copied().unwrap_or(0);
            if share > 0 {
                let bytes = kv_total * share as u64 / n_layers as u64;
                self.charge(DeviceSlot::Gpu(gpu), bytes, Charge::Runtime);
            }
        }
        if self.layers_on_cpu > 0 {
            let bytes = kv_total * self.layers_on_cpu as u64 / n_layers as u64;
            self.charge(DeviceSlot::Cpu, bytes, Charge::Runtime);
        }
    }

    /// Step 4: compute buffer per active *GPU*, plus the host-side overhead
    /// on the CPU slot.
    ///
    /// The two are different quantities, and the CPU slot must not be charged
    /// `compute_buffer_mb`: that is calibrated against device VRAM
    /// readings and says nothing about a host backend. What the host holds is
    /// the pinned graph arena and the prompt cache, which scale differently and
    /// exist even when every layer is on a GPU — see
    /// [`ananke_estimate::host_buffer`].
    pub(crate) fn add_compute_buffer(&mut self) {
        let compute_bytes = self.estimate.buffers.compute_mb as u64 * 1024 * 1024;
        // `compute_mb` is what the primary GPU holds, surplus included; every
        // *other* GPU's real compute buffer is smaller by that amount. Trim it
        // off the secondaries so their reservation reflects reality and the
        // freed VRAM fills with expert weight instead. Must use the same GPU +
        // trim as [`Packer::initialise_gpu_remaining`].
        let surplus = self.primary_surplus_bytes();
        let active_gpus: Vec<DeviceSlot> = self
            .per_device
            .keys()
            .filter(|s| matches!(s, DeviceSlot::Gpu(_)))
            .cloned()
            .collect();
        // The child sees only these, so the first of them is the primary even if
        // a lower id is allowed.
        for (index, slot) in active_gpus.into_iter().enumerate() {
            let add = if index == 0 {
                // The vision projector's CLIP graph buffer rides one device, and
                // llama.cpp names it: the same primary GPU that holds the
                // projector's weights.
                compute_bytes.saturating_add(self.estimate.buffers.mmproj_graph_bytes)
            } else {
                compute_bytes.saturating_sub(surplus)
            };
            self.charge(slot, add, Charge::Runtime);
        }
        self.add_host_overhead();
    }

    /// Charge the `Cpu` slot the host-side overhead. Unconditional, because it
    /// is held whatever the placement — a fully GPU-offloaded model still pins
    /// a KQ mask on the host and still runs a CUDA runtime there.
    ///
    /// The prompt cache is charged separately as slop: it is a *cap* the cache
    /// grows into rather than an allocation made at load, so reserving it is
    /// right but predicting it is not. Counted as a prediction it would make
    /// every host observation read as a large over-reservation — an 8 GiB
    /// default against tens of MiB actually held — and pin the correction to
    /// its clamp floor.
    pub(crate) fn add_host_overhead(&mut self) {
        if self.estimate.host.overhead_bytes > 0 {
            self.charge(
                DeviceSlot::Cpu,
                self.estimate.host.overhead_bytes,
                Charge::Runtime,
            );
        }
        if self.estimate.host.cache_bytes > 0 {
            self.charge(
                DeviceSlot::Cpu,
                self.estimate.host.cache_bytes,
                Charge::Slop,
            );
        }
        if self.estimate.host.slot_bytes > 0 {
            self.charge(DeviceSlot::Cpu, self.estimate.host.slot_bytes, Charge::Slop);
        }
    }

    /// Step 5: one-layer fudge for tensor-split slop.
    pub(crate) fn add_one_layer_fudge(&mut self) {
        let n_layers = self.per_layer.len() as u32;
        if n_layers == 0 || self.per_layer.is_empty() {
            return;
        }
        let kv_total = self
            .estimate
            .kv_per_token
            .saturating_mul(self.estimate.context as u64);
        let per_layer_avg = self.effective_layer_avg();
        let per_layer_kv = kv_total / n_layers as u64;
        let fudge_each = crate::entry::ONE_LAYER_FUDGE_MULTIPLIER * (per_layer_avg + per_layer_kv);
        let slots: Vec<DeviceSlot> = self.per_device.keys().cloned().collect();
        for slot in slots {
            match slot {
                DeviceSlot::Gpu(_) => {
                    self.charge(slot, fudge_each, Charge::Slop);
                }
                DeviceSlot::Cpu if self.layers_on_cpu > 0 => {
                    self.charge(slot, fudge_each, Charge::Slop);
                }
                _ => {}
            }
        }
    }
}

/// Fill each budget in turn with the next layers, at most `limits` of them, and
/// return how many each took. Layers left over have nowhere to go.
fn fill_in_order(costs: &[u64], budgets: &[u64], limits: &[usize]) -> Vec<usize> {
    let mut costs = costs.iter().peekable();
    budgets
        .iter()
        .zip(limits)
        .map(|(&budget, &limit)| {
            let mut room = budget;
            let mut count = 0;
            while count < limit
                && let Some(cost) = costs.next_if(|&&cost| cost <= room)
            {
                room -= cost;
                count += 1;
            }
            count
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ananke_config::placement::PlacementPolicy;
    use ananke_estimate::{Buffers, Estimate, Layout};
    use ananke_gguf::Architecture;
    use smol_str::SmolStr;

    use super::*;
    use crate::{
        AllocationTable,
        devices::DeviceId,
        entry::{pack, pack_optimistic},
        test_support::{snapshot, svc, trivial_estimate},
    };

    /// A model that fits one card emits an `-ngl` slot for each layer and one for
    /// the output layer, and no `--tensor-split`.
    #[test]
    fn single_gpu_fits() {
        let e = trivial_estimate(10, 100); // 10 layers × 100 MiB = 1 GiB
        let snap = snapshot(&[8]); // 8 GB free
        let alloc = AllocationTable::new();
        let packed = pack(&e, &svc(PlacementPolicy::GpuOnly, None), &snap, &alloc).unwrap();
        assert_eq!(packed.args.ngl, Some(11));
        assert!(packed.args.tensor_split.is_none());
    }

    /// llama.cpp names one device for the projector's CLIP graph buffer, so it
    /// is charged once and on the head GPU — not once per card the way the
    /// compute buffer is. Charging it per card would over-reserve a two-way
    /// span by 248 MiB.
    #[test]
    fn the_mmproj_graph_buffer_rides_the_head_gpu_alone() {
        let mut e = trivial_estimate(20, 200);
        let graph = 248 * 1024 * 1024;
        e.buffers.mmproj_graph_bytes = graph;
        let plain = {
            let mut without = e.clone();
            without.buffers.mmproj_graph_bytes = 0;
            pack(
                &without,
                &svc(PlacementPolicy::GpuOnly, Some(vec![0, 1])),
                &snapshot(&[12, 12]),
                &AllocationTable::new(),
            )
            .expect("fit")
        };
        let packed = pack(
            &e,
            &svc(PlacementPolicy::GpuOnly, Some(vec![0, 1])),
            &snapshot(&[12, 12]),
            &AllocationTable::new(),
        )
        .expect("fit");
        let total = |p: &crate::Packed| -> u64 {
            p.allocation
                .bytes
                .iter()
                .filter(|(id, _)| matches!(id, DeviceId::Gpu(_)))
                .map(|(_, b)| *b)
                .sum()
        };
        assert_eq!(
            total(&packed) - total(&plain),
            graph,
            "exactly one graph buffer across both cards"
        );
    }

    #[test]
    fn multi_gpu_split_ratios_match_layer_counts() {
        // 20 layers, 1 GiB each; 2 GPUs with 12 GB free each.
        let e = trivial_estimate(20, 1024); // 20 GiB
        let snap = snapshot(&[12, 12]);
        let alloc = AllocationTable::new();
        let packed = pack(&e, &svc(PlacementPolicy::GpuOnly, None), &snap, &alloc).unwrap();
        let split = packed.args.tensor_split.as_ref().unwrap();
        assert_eq!(split.len(), 2);
        assert_eq!(split.iter().sum::<u32>(), packed.args.ngl.unwrap());
    }

    #[test]
    fn hybrid_spills_to_cpu() {
        let e = trivial_estimate(10, 100);
        let snap = snapshot(&[0]); // GPU full
        let alloc = AllocationTable::new();
        let packed = pack(&e, &svc(PlacementPolicy::Hybrid, None), &snap, &alloc).unwrap();
        // All layers should have spilled to CPU.
        assert!(packed.allocation.bytes.contains_key(&DeviceId::Cpu));
    }

    #[test]
    fn cpu_only_emits_ngl_zero_and_no_split() {
        let e = trivial_estimate(10, 100);
        let snap = snapshot(&[8]);
        let alloc = AllocationTable::new();
        let packed = pack(&e, &svc(PlacementPolicy::CpuOnly, None), &snap, &alloc).unwrap();
        assert_eq!(packed.args.ngl, Some(0));
        assert!(packed.args.tensor_split.is_none());
    }

    /// Small models (fewer bytes than a single GPU's headroom-adjusted
    /// capacity) should land entirely on one GPU rather than being splayed
    /// across devices. With two equal-free GPUs and two layers that both fit
    /// on GPU 0, first-fit should produce [3, 0], output layer included, rather
    /// than splitting them.
    #[test]
    fn first_fit_packs_small_model_onto_one_gpu() {
        let e = trivial_estimate(2, 1024); // 2 layers, 1 GiB each
        let snap = snapshot(&[20, 20]); // 20 GB free on each of two GPUs
        let alloc = AllocationTable::new();
        let packed = pack(&e, &svc(PlacementPolicy::GpuOnly, None), &snap, &alloc).unwrap();
        // Both layers fit on GPU 0 — no reason to split across GPUs.
        assert_eq!(packed.args.ngl, Some(3));
        // tensor_split is emitted but GPU 1 carries zero layers.
        let split = packed.args.tensor_split.as_ref().unwrap();
        assert_eq!(split.iter().sum::<u32>(), 3);
        assert_eq!(
            split[0], 3,
            "all layers should be on GPU 0 (first in sorted order for equal capacity)"
        );
        assert_eq!(split[1], 0);
    }

    /// When GPU 0 already has reservations from other services, GPU 1 has
    /// more pledge-book headroom and is sorted first. A new model that fits
    /// on one GPU goes entirely to GPU 1, regardless of how nvml_free
    /// compares between the two devices.
    #[test]
    fn first_fit_targets_least_pledged_gpu() {
        let e = trivial_estimate(4, 1024); // 4 × 1 GiB layers
        // Free bytes differ from the pledge picture — the sort must ignore them.
        let snap = snapshot(&[10, 16]);
        // Another service has 6 GiB committed on GPU 0; GPU 1 is unencumbered.
        let mut reserved = AllocationTable::new();
        let mut other = BTreeMap::new();
        other.insert(DeviceSlot::Gpu(0), 6 * 1024u64); // MB
        reserved.insert(SmolStr::new("other"), other);
        let packed = pack(&e, &svc(PlacementPolicy::GpuOnly, None), &snap, &reserved).unwrap();
        let split = packed.args.tensor_split.as_ref().unwrap();
        assert_eq!(split.iter().sum::<u32>(), 5);
        // GPU 1 (more pledge headroom) is sorted first; all layers land there.
        assert!(
            split[1] >= split[0],
            "first-fit should place all layers on GPU 1 (less pledged); got {split:?}"
        );
    }

    /// Identical cards differ by a few MiB in what the driver reserves, which
    /// makes one's usable capacity marginally larger. That must not pull a
    /// model off the first card.
    #[test]
    fn driver_reservation_noise_does_not_reorder_identical_cards() {
        let e = trivial_estimate(4, 1024);
        let mut snap = snapshot(&[20, 20]);
        for (gpu, reserved_mib) in snap.gpus.iter_mut().zip([433, 431]) {
            gpu.driver_reserved_bytes = reserved_mib * 1024 * 1024;
            gpu.total_bytes -= gpu.driver_reserved_bytes;
        }
        let packed = pack(
            &e,
            &svc(PlacementPolicy::GpuOnly, None),
            &snap,
            &AllocationTable::new(),
        )
        .unwrap();
        assert_eq!(packed.allocation.gpu_ids(), vec![0]);
    }

    /// `pack_optimistic` ignores nvml's view of free bytes and trusts the
    /// pledge book (`total - reserved`) alone. Used on the retry-after-
    /// eviction path: the victims have been drained from `reserved`, but
    /// nvml still reports their realized usage until the drain actually
    /// lands. `pack` would reject the placement here; `pack_optimistic`
    /// should succeed.
    #[test]
    fn pack_optimistic_ignores_stale_nvml_free() {
        let e = trivial_estimate(4, 1024); // 4 GiB of layers
        let snap = snapshot(&[0]); // nvml says 0 free, but total = 24 GB
        let alloc = AllocationTable::new();

        // Conservative pack: `min(0, 24-0) = 0` per GPU, no spill allowed.
        let err = pack(&e, &svc(PlacementPolicy::GpuOnly, None), &snap, &alloc);
        assert!(
            err.is_err(),
            "pack must reject placement when nvml reports 0 free and spill is off"
        );

        // Optimistic pack: trust `total - reserved = 24 GB`, layers fit.
        let packed = pack_optimistic(&e, &svc(PlacementPolicy::GpuOnly, None), &snap, &alloc)
            .expect("pack_optimistic must succeed when the pledge book allows it");
        assert_eq!(packed.args.ngl, Some(5));
    }

    /// Regression for the 256K-context Gemma 4 31B repro: with KV cost folded
    /// into the per-layer fit check, this model must still pack across two
    /// GPUs. It (60 layers × 296 MB ≈ 17.8 GB weights + 11.85 GB KV) does not
    /// fit on a single 24 GB GPU once KV is included, so the walk spills part
    /// of it to the second GPU.
    #[test]
    fn long_context_moe_packs_across_two_gpus() {
        // Gemma 4 31B numbers from the live failure log: 60 layers at ~296 MB
        // avg (≈17.8 GB total), kv_per_token = 45220, 256 K context, compute
        // buffer 3792 MB.
        let per_layer_bytes: Vec<u64> = (0..60).map(|_| 296 * 1024 * 1024).collect();
        let weights_bytes: u64 = per_layer_bytes.iter().sum();
        let e = Estimate {
            weights_bytes,
            kv_per_token: 45220,
            layout: Layout {
                per_layer_bytes: Some(per_layer_bytes),
                ..Layout::default()
            },
            buffers: Buffers {
                compute_mb: 3792,
                ..Buffers::default()
            },
            ..Estimate::empty(Architecture::Gemma4, 262_144)
        };
        // Two 24 GB cards, fully free, empty pledge book.
        let snap = snapshot(&[24, 24]);
        let alloc = AllocationTable::new();
        let packed = pack(&e, &svc(PlacementPolicy::GpuOnly, None), &snap, &alloc)
            .expect("Gemma 4 31B at 256K context must pack on 2×24 GB");
        let split = packed.args.tensor_split.as_ref().expect("two-GPU split");
        // Total layers must add up, with the output layer after them.
        assert_eq!(split.iter().sum::<u32>(), 61);
        // KV cost folds layers onto the first GPU until full; the remainder
        // spills to the second. Both must carry layers.
        assert!(
            split[0] > 0 && split[1] > 0,
            "both GPUs must carry layers for this model; got {split:?}"
        );
    }

    /// A model whose KV-inclusive layer cost overflows even a single GPU must
    /// be rejected. With KV folded into the per-layer walk cost, the walker
    /// detects the overflow at the layer it happens on (`LayerDoesNotFit`).
    #[test]
    fn long_context_overflows_single_gpu() {
        // 60 layers × 200 MB = 12 GB weights. kv_total at 128K tokens with
        // kv_per_token = 120 KB ≈ 15 GB. Per-layer cost = 200 + 261 MB ≈
        // 461 MB. Only 47 layers fit on a 24 GB GPU once compute buffer (2 GB)
        // and fudge are reserved; layer 48 overflows.
        let per_layer_bytes: Vec<u64> = (0..60).map(|_| 200 * 1024 * 1024).collect();
        let weights_bytes: u64 = per_layer_bytes.iter().sum();
        let e = Estimate {
            weights_bytes,
            kv_per_token: 120_000,
            layout: Layout {
                per_layer_bytes: Some(per_layer_bytes),
                ..Layout::default()
            },
            buffers: Buffers {
                compute_mb: 2048,
                ..Buffers::default()
            },
            ..Estimate::empty(Architecture::Qwen3, 131_072)
        };
        // Single 24 GB GPU, no spill allowed.
        let snap = snapshot(&[24]);
        let alloc = AllocationTable::new();
        let err = pack(&e, &svc(PlacementPolicy::GpuOnly, None), &snap, &alloc)
            .expect_err("KV-inclusive layer cost must overflow the single GPU");
        assert!(
            matches!(err, PackError::LayerDoesNotFit { .. }),
            "expected LayerDoesNotFit when KV pushes layer cost past GPU capacity, got {err:?}"
        );
    }
}
