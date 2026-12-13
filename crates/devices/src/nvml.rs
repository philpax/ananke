//! Linux-only: NVML-backed [`GpuProbe`] impl (nvml-wrapper loads
//! `libnvidia-ml.so` at runtime; the crate compiles on other platforms
//! but the driver only ships on Linux).

use std::sync::Arc;

use nvml_wrapper::{Nvml, struct_wrappers::device::MemoryInfo};
use parking_lot::Mutex;
use tracing::warn;

use crate::probe::{GpuInfo, GpuMemory, GpuProbe, GpuProcess};

pub struct NvmlProbe {
    nvml: Arc<Nvml>,
    cache: Mutex<Vec<GpuInfo>>,
}

impl NvmlProbe {
    pub fn init() -> Result<Self, String> {
        // Unset CUDA_VISIBLE_DEVICES so NVML sees every GPU regardless of ambient env.
        // SAFETY: single-threaded at init time; no other threads are reading env vars.
        unsafe { std::env::remove_var("CUDA_VISIBLE_DEVICES") };

        let nvml = Nvml::init().map_err(|e| format!("NVML init failed: {e}"))?;
        let count = nvml
            .device_count()
            .map_err(|e| format!("NVML device_count failed: {e}"))?;
        let mut infos = Vec::with_capacity(count as usize);
        for i in 0..count {
            let dev = nvml
                .device_by_index(i)
                .map_err(|e| format!("NVML device_by_index({i}) failed: {e}"))?;
            let name = dev.name().unwrap_or_else(|_| format!("GPU {i}"));
            let memory = match dev.memory_info() {
                Ok(m) => gpu_memory(&m),
                Err(e) => {
                    warn!(gpu = i, error = %e, "NVML memory_info failed");
                    GpuMemory {
                        total_bytes: 0,
                        driver_reserved_bytes: 0,
                        free_bytes: 0,
                    }
                }
            };
            infos.push(GpuInfo {
                id: i,
                name,
                total_bytes: memory.total_bytes,
                driver_reserved_bytes: memory.driver_reserved_bytes,
            });
        }
        Ok(Self {
            nvml: Arc::new(nvml),
            cache: Mutex::new(infos),
        })
    }
}

impl NvmlProbe {
    pub fn running_pids_with_vram(&self, id: u32) -> Vec<(u32, u64)> {
        let Ok(dev) = self.nvml.device_by_index(id) else {
            return Vec::new();
        };
        dev.running_compute_processes()
            .map(|procs| {
                procs
                    .into_iter()
                    .filter_map(|p| {
                        let used = match p.used_gpu_memory {
                            nvml_wrapper::enums::device::UsedGpuMemory::Used(b) => b,
                            nvml_wrapper::enums::device::UsedGpuMemory::Unavailable => 0,
                        };
                        if used > 0 { Some((p.pid, used)) } else { None }
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

impl GpuProbe for NvmlProbe {
    fn list(&self) -> Vec<GpuInfo> {
        self.cache.lock().clone()
    }

    fn query(&self, id: u32) -> Option<GpuMemory> {
        match self.nvml.device_by_index(id) {
            Ok(dev) => match dev.memory_info() {
                Ok(m) => Some(gpu_memory(&m)),
                Err(e) => {
                    warn!(gpu = id, error = %e, "NVML memory_info failed");
                    None
                }
            },
            Err(e) => {
                warn!(gpu = id, error = %e, "NVML device_by_index failed");
                None
            }
        }
    }

    fn processes(&self, id: u32) -> Vec<GpuProcess> {
        let Ok(dev) = self.nvml.device_by_index(id) else {
            return Vec::new();
        };
        dev.running_compute_processes()
            .map(|procs| {
                procs
                    .into_iter()
                    .map(|p| {
                        let used = match p.used_gpu_memory {
                            nvml_wrapper::enums::device::UsedGpuMemory::Used(b) => b,
                            nvml_wrapper::enums::device::UsedGpuMemory::Unavailable => 0,
                        };
                        // `GpuProcess.name` is a diagnostic label that nothing
                        // surfaces, so it stays the `pid N` form. Resolving it
                        // from `/proc/<pid>/comm` here would read the
                        // filesystem behind `crate::system::Fs`'s back.
                        GpuProcess {
                            pid: p.pid,
                            used_bytes: used,
                            name: format!("pid {}", p.pid),
                        }
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// NVML's `total` is the installed memory, part of which the driver keeps for
/// itself; its `free` already excludes that part.
fn gpu_memory(info: &MemoryInfo) -> GpuMemory {
    GpuMemory {
        total_bytes: info.total.saturating_sub(info.reserved),
        driver_reserved_bytes: info.reserved,
        free_bytes: info.free,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    /// The figures an idle RTX 3090 reports. An idle card has to read as
    /// entirely available, or `total - free` charges the driver's share to
    /// whatever is running.
    #[test]
    fn capacity_excludes_the_driver_reservation() {
        let memory = gpu_memory(&MemoryInfo {
            total: 24_576 * MIB,
            reserved: 433 * MIB,
            free: 24_143 * MIB,
            used: 0,
            version: 2,
        });
        assert_eq!(
            memory,
            GpuMemory {
                total_bytes: 24_143 * MIB,
                driver_reserved_bytes: 433 * MIB,
                free_bytes: 24_143 * MIB,
            }
        );
    }
}
