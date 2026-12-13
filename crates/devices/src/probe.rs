//! GPU probe trait and associated data types.

/// Probe trait for querying GPU state.
pub trait GpuProbe: Send + Sync {
    fn list(&self) -> Vec<GpuInfo>;
    fn query(&self, id: u32) -> Option<GpuMemory>;
    fn processes(&self, id: u32) -> Vec<GpuProcess>;
}

/// Static information about a GPU device.
#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub id: u32,
    pub name: String,
    /// Usable capacity; see [`GpuMemory::total_bytes`].
    pub total_bytes: u64,
    pub driver_reserved_bytes: u64,
}

/// Current memory usage of a GPU device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuMemory {
    /// Usable capacity: the installed memory less `driver_reserved_bytes`.
    /// Implementations must subtract it, because everything downstream
    /// compares pledges against this figure and would otherwise admit a
    /// service into memory no process can allocate.
    pub total_bytes: u64,
    /// Memory the driver withholds from every process. It varies by card and
    /// driver version, so it is always read rather than assumed.
    pub driver_reserved_bytes: u64,
    pub free_bytes: u64,
}

/// A process using GPU memory.
#[derive(Debug, Clone)]
pub struct GpuProcess {
    pub pid: u32,
    pub used_bytes: u64,
    pub name: String,
}
