//! Hand out the private loopback ports supervised children bind to, from the
//! bounded range configured by `daemon.private_port_start` / `_end`.

use std::collections::{BTreeMap, BTreeSet};

use ananke_errors::ExpectedError;
use smol_str::SmolStr;

use crate::{
    parse::RawService,
    validate::{DEFAULT_PRIVATE_PORT_END, DEFAULT_PRIVATE_PORT_START, EffectiveConfig, fail},
};

// `DEFAULT_PRIVATE_PORT_START` / `DEFAULT_PRIVATE_PORT_END` are re-exported
// from `ananke_config` (see the `pub use` at the top of this module).

/// Inclusive `start..=end` range of loopback ports assigned to supervised
/// children. Derived from `daemon.private_port_start` / `_end` or the
/// compiled-in default.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrivatePortRange {
    pub(crate) start: u16,
    pub(crate) end: u16,
}

impl PrivatePortRange {
    pub(crate) fn width(self) -> u32 {
        (self.end as u32) - (self.start as u32) + 1
    }

    pub(crate) fn from_config(start: Option<u16>, end: Option<u16>) -> Result<Self, ExpectedError> {
        let start = start.unwrap_or(DEFAULT_PRIVATE_PORT_START);
        let end = end.unwrap_or(DEFAULT_PRIVATE_PORT_END);
        if end <= start {
            return Err(fail(format!(
                "daemon.private_port_end ({end}) must exceed daemon.private_port_start ({start})"
            )));
        }
        Ok(Self { start, end })
    }

    fn contains(self, port: u16) -> bool {
        (self.start..=self.end).contains(&port)
    }
}

/// The private ports that a reload has to work around. Empty at boot.
#[derive(Debug, Default)]
pub(crate) struct LivePorts {
    /// The port that ananke assigned to each service of the config in force.
    assigned: BTreeMap<SmolStr, u16>,
    /// The port that each service's child was launched on. The config in force
    /// may give the service another, or not have the service any more.
    running: BTreeMap<SmolStr, u16>,
}

impl LivePorts {
    pub(crate) fn new(config: &EffectiveConfig, running: BTreeMap<SmolStr, u16>) -> Self {
        let assigned = config
            .services
            .iter()
            .filter(|s| {
                s.command()
                    .is_none_or(|c| c.private_port_override.is_none())
            })
            .map(|s| (s.name.clone(), s.private_port))
            .collect();
        Self { assigned, running }
    }
}

/// Hand out unique private ports from a bounded range. A service that has a
/// port keeps it, and the others take the lowest free ones in config order.
/// External-process collisions are detected at spawn time by llama-server's
/// bind failure, not by this allocator — probing here would only narrow a race
/// window that the supervisor already surfaces as a `StartFailure`.
pub(crate) struct PrivatePortAllocator {
    range: PrivatePortRange,
    /// The ports of the services that keep theirs.
    kept: BTreeMap<SmolStr, u16>,
    /// The ports that services of the new config run on, other than those that
    /// it fixes for them.
    running: BTreeMap<SmolStr, u16>,
    /// Every port that is no longer free.
    taken: BTreeSet<u16>,
}

impl PrivatePortAllocator {
    pub(crate) fn new(range: PrivatePortRange, services: &[RawService], live: LivePorts) -> Self {
        let fixed: BTreeMap<_, _> = services
            .iter()
            .filter_map(|s| Some((s.common().name.as_ref()?, s.fixed_private_port())))
            .collect();
        // The ports of services that leave the config count too: such a service
        // may be stopping, and its child is on the port until it has.
        let taken = fixed
            .values()
            .flatten()
            .chain(live.assigned.values())
            .chain(live.running.values())
            .copied()
            .collect();
        let mut kept = live.assigned;
        kept.retain(|name, port| fixed.get(name) == Some(&None) && range.contains(*port));
        let mut running = live.running;
        running.retain(|name, port| fixed.get(name).is_some_and(|f| *f != Some(*port)));
        Self {
            range,
            kept,
            running,
            taken,
        }
    }

    /// The port for a service that the config fixes none for.
    pub(crate) fn allocate(&mut self, svc_name: &SmolStr) -> Result<u16, ExpectedError> {
        if let Some(port) = self.kept.get(svc_name) {
            return Ok(*port);
        }
        let PrivatePortRange { start, end } = self.range;
        let Some(port) = (start..=end).find(|port| !self.taken.contains(port)) else {
            return Err(fail(format!(
                "service {svc_name}: private_port_range [{start}, {end}] exhausted ({} slots, and a removed service holds its own until it has stopped) — widen the range or reduce service count",
                self.range.width()
            )));
        };
        self.taken.insert(port);
        Ok(port)
    }

    /// Check a port that the config fixes for a service. Services with the same
    /// fixed port are the operator's affair, but a port that another one has
    /// from ananke, or still runs on, would lead to that one's child.
    pub(crate) fn check_fixed(&self, svc_name: &SmolStr, port: u16) -> Result<(), ExpectedError> {
        let holder = |ports: &BTreeMap<SmolStr, u16>| {
            let mut others = ports.iter().filter(|(name, _)| *name != svc_name);
            others
                .find(|(_, held)| **held == port)
                .map(|(name, _)| name.clone())
        };
        if let Some(holder) = holder(&self.kept) {
            return Err(fail(format!(
                "service {svc_name}: private_port {port} is assigned to service {holder} — choose another, preferably outside private_port_range [{}, {}], which ananke assigns from",
                self.range.start, self.range.end
            )));
        }
        if let Some(holder) = holder(&self.running) {
            return Err(fail(format!(
                "service {svc_name}: service {holder} still runs on private_port {port}, which it leaves at its next start — stop {holder} first, or choose another port"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::validate::{test_fixtures::parse_and_merge, validate};

    #[test]
    fn private_port_range_is_configurable_and_exhausts_cleanly() {
        // A two-port window must fit exactly two services; the third triggers
        // the exhausted-range error with the requested bounds echoed back so
        // the operator knows which knobs to widen. The default 40_000–59_999
        // window is deliberately large, so this guard only matters on hosts
        // that shrink it to dodge a port collision.
        let cfg = parse_and_merge(
            r#"
[daemon]
private_port_start = 50000
private_port_end = 50001

[[service]]
name = "a"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11000
lifecycle = "persistent"
devices.placement_override = { "gpu:0" = 1000 }

[[service]]
name = "b"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11001
lifecycle = "persistent"
devices.placement_override = { "gpu:0" = 1000 }

[[service]]
name = "c"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11002
lifecycle = "persistent"
devices.placement_override = { "gpu:0" = 1000 }
"#,
        );
        let err = validate(&cfg).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("exhausted") && msg.contains("50000") && msg.contains("50001"),
            "expected range-exhausted error naming [50000, 50001]; got: {msg}"
        );
    }

    #[test]
    fn private_port_range_assigns_in_order_from_start() {
        // Two services in a custom window should get start, start+1 — not the
        // 40000-base default, and not duplicates. Deriving the private port
        // from the public one (`40_000 + (port - 11_000)`) ignores the window
        // and wraps to 65535 for every service.
        let cfg = parse_and_merge(
            r#"
[daemon]
private_port_start = 45000
private_port_end = 45099

[[service]]
name = "a"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11000
lifecycle = "persistent"
devices.placement_override = { "gpu:0" = 1000 }

[[service]]
name = "b"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11001
lifecycle = "persistent"
devices.placement_override = { "gpu:0" = 1000 }
"#,
        );
        let ec = validate(&cfg).unwrap();
        let ports: Vec<u16> = ec.services.iter().map(|s| s.private_port).collect();
        assert_eq!(ports, vec![45000, 45001]);
    }

    #[test]
    fn private_port_range_rejects_inverted_bounds() {
        let cfg = parse_and_merge(
            r#"
[daemon]
private_port_start = 50000
private_port_end = 49999

[[service]]
name = "a"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11000
lifecycle = "persistent"
devices.placement_override = { "gpu:0" = 1000 }
"#,
        );
        let err = validate(&cfg).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("private_port_end") && msg.contains("must exceed"),
            "expected inverted-bounds error; got: {msg}"
        );
    }
    #[test]
    fn private_port_override_outside_pool_does_not_warn() {
        // Smoke-test the code path; we don't capture tracing output,
        // but this at least exercises the branch.
        let cfg = parse_and_merge(
            r#"
[daemon]
private_port_start = 40000
private_port_end = 40100

[[service]]
name = "ext"
template = "command"
command = ["/bin/true"]
port = 8500
private_port = 18188
allocation.mode = "static"
allocation.reserve_gb = 1
"#,
        );
        assert!(validate(&cfg).is_ok());
    }
}
