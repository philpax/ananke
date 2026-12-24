//! Reserving the MTP / NextN draft-context overhead.

use ananke_config::placement::DeviceSlot;

use crate::packer::{Charge, Packer};

impl<'a> Packer<'a> {
    /// The draft context's overhead (its KV cache plus compute buffer), split
    /// into model tensors and runtime allocation. Zero when MTP is off or the
    /// model carries no MTP head.
    ///
    /// A separate draft model's weights are read through its own mmap, so they
    /// belong in the weight tally the host observation subtracts; an embedded
    /// head's overhead is all runtime allocation.
    fn mtp_bytes(&self) -> (u64, u64) {
        let mtp = &self.estimate.mtp;
        let weights = mtp.weight_bytes.min(mtp.bytes);
        (weights, mtp.bytes - weights)
    }

    /// What the draft context takes from a GPU's corrected budget.
    pub(crate) fn mtp_cost(&self) -> u64 {
        let (weights, runtime) = self.mtp_bytes();
        self.vram_cost(weights)
            .saturating_add(self.vram_cost(runtime))
    }

    /// Reserve the draft context as a single lump on `target`: llama.cpp attaches
    /// this second context to the device that hosts the MTP head, the model's
    /// trailing layer.
    pub(crate) fn charge_mtp(&mut self, target: DeviceSlot) {
        let (weights, runtime) = self.mtp_bytes();
        if weights + runtime == 0 {
            return;
        }
        self.charge(target.clone(), weights, Charge::Weights);
        self.charge(target, runtime, Charge::Runtime);
    }

    /// Reserve the draft context ahead of a path that does not walk layers, on
    /// the highest-id allowed GPU: layers are handed out in ascending GPU id
    /// order, so a model that spans the cards ends there. The layer walk places
    /// it with the trailing layer instead.
    pub(crate) fn seed_mtp_overhead(&mut self) {
        let target = match self.allowed_gpus.iter().max() {
            Some(last_gpu) => DeviceSlot::Gpu(*last_gpu),
            None => DeviceSlot::Cpu,
        };
        self.charge_mtp(target);
    }
}

#[cfg(test)]
mod tests {

    use ananke_config::placement::PlacementPolicy;
    use ananke_estimate::{Buffers, Estimate, Layout, Mtp};
    use ananke_gguf::Architecture;

    use crate::{
        AllocationTable,
        devices::DeviceId,
        entry::pack,
        test_support::{snapshot, svc},
    };

    /// Regression for the live "insufficient_capacity on gpu:0" failure: the MTP
    /// draft-context lump must ride the *last* GPU (the spill target the
    /// trailing MTP head lands on), not pile onto the most-free GPU the
    /// first-fit walker is already filling to the brim. A model that spans
    /// both 24 GB cards plus a 3 GiB MTP lump must pack without overflowing
    /// GPU 0.
    #[test]
    fn mtp_overhead_rides_last_gpu_without_overflowing_first() {
        // 40 layers × 700 MiB ≈ 27.3 GiB of weights — does not fit one card,
        // so the walker spills onto GPU 1.
        let per_layer_bytes: Vec<u64> = (0..40).map(|_| 700 * 1024 * 1024).collect();
        let weights_bytes: u64 = per_layer_bytes.iter().sum();
        let mtp_bytes = 3 * 1024 * 1024 * 1024;
        let e = Estimate {
            weights_bytes,
            kv_per_token: 0,
            layout: Layout {
                per_layer_bytes: Some(per_layer_bytes),
                ..Layout::default()
            },
            buffers: Buffers {
                compute_mb: 1000,
                ..Buffers::default()
            },
            mtp: Mtp {
                bytes: mtp_bytes,
                ..Mtp::default()
            },
            ..Estimate::empty(Architecture::Qwen35, 4096)
        };
        let snap = snapshot(&[24, 24]);
        let alloc = AllocationTable::new();
        let packed = pack(&e, &svc(PlacementPolicy::GpuOnly, None), &snap, &alloc)
            .expect("MTP model spanning two cards must pack");
        let gpu0 = packed
            .allocation
            .bytes
            .get(&DeviceId::Gpu(0))
            .copied()
            .unwrap_or(0);
        let gpu1 = packed
            .allocation
            .bytes
            .get(&DeviceId::Gpu(1))
            .copied()
            .unwrap_or(0);
        let cap = 24u64 * 1024 * 1024 * 1024;
        assert!(
            gpu0 <= cap,
            "GPU 0 must not be over-pledged: {gpu0} > {cap}"
        );
        assert!(
            gpu1 >= mtp_bytes,
            "the MTP lump must ride the last GPU (gpu1={gpu1}, mtp={mtp_bytes})"
        );
    }

    /// A separate draft model (`-md`) contributes real GGUF tensors, read
    /// through its own mmap and therefore resident in the process's file RSS.
    /// They belong in `gpu_weight_bytes` rather than in the runtime tally,
    /// which is what keeps the weight and runtime totals meaning what they say.
    #[test]
    fn a_separate_draft_models_weights_are_tallied_as_weights() {
        let per_layer_bytes: Vec<u64> = (0..10).map(|_| 200 * 1024 * 1024).collect();
        let weights_bytes: u64 = per_layer_bytes.iter().sum();
        let draft_weights = 108 * 1024 * 1024;
        let compute = 300 * 1024 * 1024;
        let e = Estimate {
            weights_bytes,
            kv_per_token: 0,
            layout: Layout {
                per_layer_bytes: Some(per_layer_bytes),
                ..Layout::default()
            },
            buffers: Buffers {
                compute_mb: 400,
                ..Buffers::default()
            },
            mtp: Mtp {
                bytes: draft_weights + compute,
                weight_bytes: draft_weights,
                ..Mtp::default()
            },
            ..Estimate::empty(Architecture::Gemma4, 4096)
        };
        let packed = pack(
            &e,
            &svc(PlacementPolicy::GpuOnly, Some(vec![0])),
            &snapshot(&[24]),
            &AllocationTable::new(),
        )
        .expect("draft-MTP model must pack");

        assert_eq!(
            packed.rolling.gpu_weight_bytes,
            weights_bytes + draft_weights,
            "the draft's weights belong in the weight tally"
        );
        // The compute half stays out of it, but both halves are still reserved.
        let reserved: u64 = packed.allocation.bytes.values().copied().sum::<u64>();
        assert!(reserved >= weights_bytes + draft_weights + compute);
    }
}
