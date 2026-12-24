//! Render the CUDA device variables of a child from an `Allocation`.

use std::collections::BTreeMap;

use crate::Allocation;

/// The variable that decides how CUDA numbers the GPUs it can see.
pub const DEVICE_ORDER: &str = "CUDA_DEVICE_ORDER";

/// Expose the allocated GPUs, and only those, to the child that runs with `env`.
pub fn expose(env: &mut BTreeMap<String, String>, allocation: &Allocation) {
    env.insert("CUDA_VISIBLE_DEVICES".into(), render(allocation));
    number_by_pci_bus(env);
}

/// Make CUDA number GPUs as ananke does, unless `env` already chooses an order.
///
/// Ananke names GPUs by NVML index, which follows the PCI bus. CUDA numbers them
/// fastest first unless told otherwise, so on a machine with unlike GPUs the same
/// index can name another card, and a tensor split can reach the wrong ones.
pub fn number_by_pci_bus(env: &mut BTreeMap<String, String>) {
    env.entry(DEVICE_ORDER.into())
        .or_insert_with(|| "PCI_BUS_ID".into());
}

/// Return the value to set for `CUDA_VISIBLE_DEVICES` given the service's
/// allocation and policy.
///
/// - If the allocation has no GPU entries (CPU-only), returns `""` so the
///   child cannot grab a GPU.
/// - Otherwise, returns the NVML indices comma-separated in ascending order
///   (e.g. `"0,2"`).
pub fn render(allocation: &Allocation) -> String {
    let mut ids = allocation.gpu_ids();
    ids.sort();
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

#[cfg(test)]
mod tests {
    use ananke_config::placement::DeviceSlot;

    use super::*;

    fn alloc(pairs: &[(DeviceSlot, u64)]) -> Allocation {
        let mut m = BTreeMap::new();
        for (k, v) in pairs {
            m.insert(k.clone(), *v);
        }
        Allocation::from_override(&m)
    }

    #[test]
    fn devices_are_numbered_as_nvml_does_unless_the_operator_chose() {
        let a = alloc(&[(DeviceSlot::Gpu(1), 1000)]);
        let mut env = BTreeMap::new();
        expose(&mut env, &a);
        assert_eq!(env["CUDA_VISIBLE_DEVICES"], "1");
        assert_eq!(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID");

        let chosen = "FASTEST_FIRST".to_string();
        env.insert("CUDA_DEVICE_ORDER".into(), chosen.clone());
        expose(&mut env, &a);
        assert_eq!(env["CUDA_DEVICE_ORDER"], chosen);
    }

    #[test]
    fn cpu_only_is_empty() {
        let a = alloc(&[(DeviceSlot::Cpu, 1000)]);
        assert_eq!(render(&a), "");
    }

    #[test]
    fn single_gpu() {
        let a = alloc(&[(DeviceSlot::Gpu(1), 1000)]);
        assert_eq!(render(&a), "1");
    }

    #[test]
    fn multi_gpu_sorted() {
        let a = alloc(&[(DeviceSlot::Gpu(3), 1), (DeviceSlot::Gpu(0), 1)]);
        assert_eq!(render(&a), "0,3");
    }

    #[test]
    fn hybrid_includes_only_gpus() {
        let a = alloc(&[(DeviceSlot::Gpu(0), 1), (DeviceSlot::Cpu, 1)]);
        assert_eq!(render(&a), "0");
    }
}
