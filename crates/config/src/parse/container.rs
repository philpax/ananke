//! Container configuration for Docker/Podman workloads: `RawContainerConfig`
//! and its nested mount and port-publication tables.

use std::collections::BTreeMap;

use ananke_config_schema::ConfigSchema;
use serde::Deserialize;
use smol_str::SmolStr;

/// `[service.container]` block. When present, the service runs inside a
/// container rather than as a native host process. Legal on both
/// `template = "llama-cpp"` and `template = "command"` services.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawContainerConfig {
    /// Container runtime to drive. One of `"docker"`, `"podman"`.
    #[config_schema(default = "docker")]
    pub runtime: Option<SmolStr>,
    /// Absolute path to the runtime binary. Set this when the binary isn't on the
    /// daemon's `$PATH` (e.g. a Nix store path). The value is recorded in the
    /// launch intent, so a container stays reconcilable across a runtime change.
    #[config_schema(doc_default = "the runtime name")]
    pub runtime_executable: Option<String>,
    /// Image reference to run, e.g. `vllm/vllm-openai:v0.26.0`. Must already be in
    /// the runtime's local store: ananke neither pulls nor builds, and a missing
    /// image fails the start with the runtime's own error.
    #[config_schema(doc_default = "*required*")]
    pub image: Option<String>,
    /// Replaces the image ENTRYPOINT. Unset, the image's own applies, including for
    /// `llama-cpp` services, whose `llama_server` is a host-side path and is not
    /// used inside the container.
    #[config_schema(doc_default = "the image's own")]
    pub entrypoint: Option<String>,
    /// Working directory inside the container.
    #[config_schema(doc_default = "the image's own")]
    pub workdir: Option<String>,
    /// Network mode, one of `"bridge"`, `"host"`. See [Networking](#networking) for
    /// what each resolves the service endpoint to.
    #[config_schema(default = "bridge")]
    pub network: Option<SmolStr>,
    /// Port the workload binds inside the container. ananke publishes
    /// `127.0.0.1:<private_port>:<container_port>`. Rejected as meaningless under
    /// host networking.
    #[config_schema(doc_default = "*required in bridge mode*")]
    pub container_port: Option<u16>,
    /// IPC namespace, one of `"private"`, `"host"`. `host` shares the host
    /// `/dev/shm`, which vLLM and other multi-worker runtimes need.
    #[config_schema(default = "private")]
    pub ipc: Option<SmolStr>,
    /// CDI device template expanded once per GPU ananke's placement picked, e.g.
    /// `nvidia.com/gpu=${id}`. Must contain `${id}` exactly once. Unset means no
    /// GPU is injected; there is no `/dev/nvidia*` fallback.
    pub gpu_device: Option<String>,
    /// Bind mounts (see [Mounts](#mounts)).
    pub mounts: Option<Vec<RawContainerMount>>,
    /// Port publications beyond the service endpoint (see [Extra
    /// publications](#extra-publications)). Bridge mode only.
    pub extra_publications: Option<Vec<RawPortPublication>>,
    /// Explicit environment for the container, merged over the service's own `env`.
    /// Container services never inherit the daemon's environment: `env_inherit`
    /// governs host processes only.
    pub env: Option<BTreeMap<String, String>>,
    /// Names of host environment variables forwarded into the container by name,
    /// e.g. `["HF_TOKEN"]`. Values are read from the daemon's environment at launch
    /// and never rendered into the API, previews, or logs.
    pub env_passthrough: Option<Vec<String>>,
    /// User labels applied to the container. The whole `io.ananke.*` namespace is
    /// reserved for ananke's ownership labels and rejected here.
    pub labels: Option<BTreeMap<String, String>>,
}

/// A structured bind mount for container configuration.
#[derive(Debug, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields)]
pub struct RawContainerMount {
    /// Absolute host path. Must exist when the container is created.
    pub source: String,
    /// Absolute container path. Two mounts may not share a target.
    pub target: String,
    /// Mount read-only.
    #[serde(default)]
    pub read_only: bool,
    /// SELinux relabel policy, one of `"z"`, `"Z"` (`z` is shared, `Z` is private).
    /// Omit on systems without SELinux.
    pub selinux: Option<SmolStr>,
}

/// An additional port publication beyond the service endpoint.
#[derive(Debug, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields)]
pub struct RawPortPublication {
    /// Host address to bind. The default keeps the port off the network, matching
    /// the service endpoint's own publication.
    #[serde(default = "default_host_ip")]
    pub host_ip: String,
    /// Host-side port.
    pub host_port: u16,
    /// Container-side port.
    pub container_port: u16,
    /// One of `"tcp"`, `"udp"`.
    #[serde(default = "default_protocol")]
    pub protocol: SmolStr,
}

fn default_host_ip() -> String {
    "127.0.0.1".to_string()
}

fn default_protocol() -> SmolStr {
    SmolStr::new("tcp")
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::parse::{RawService, parse_toml};

    #[test]
    fn parses_container_block_on_command_service() {
        let toml = r#"
[[service]]
name = "test"
template = "command"
port = 8500
command = ["run"]
allocation.mode = "static"
allocation.reserve_gb = 1

[service.container]
runtime = "docker"
image = "test:latest"
network = "bridge"
container_port = 8000
ipc = "host"
"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let RawService::Command(cmd) = &cfg.services[0] else {
            panic!("expected Command");
        };
        assert!(cmd.container.is_some());
        let ct = cmd.container.as_ref().unwrap();
        assert_eq!(ct.runtime.as_deref(), Some("docker"));
        assert_eq!(ct.image.as_deref(), Some("test:latest"));
        assert_eq!(ct.network.as_deref(), Some("bridge"));
        assert_eq!(ct.container_port, Some(8000));
        assert_eq!(ct.ipc.as_deref(), Some("host"));
    }

    #[test]
    fn parses_container_block_on_llama_cpp_service() {
        let toml = r#"
[[service]]
name = "test"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435

[service.container]
runtime = "podman"
image = "ghcr.io/ggml-org/llama.cpp:server-cuda"
network = "host"
"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let RawService::LlamaCpp(lc) = &cfg.services[0] else {
            panic!("expected LlamaCpp");
        };
        assert!(lc.container.is_some());
        let ct = lc.container.as_ref().unwrap();
        assert_eq!(ct.runtime.as_deref(), Some("podman"));
        assert_eq!(
            ct.image.as_deref(),
            Some("ghcr.io/ggml-org/llama.cpp:server-cuda")
        );
        assert_eq!(ct.network.as_deref(), Some("host"));
    }

    #[test]
    fn parses_mounts() {
        let toml = r#"
[[service]]
name = "test"
template = "command"
port = 8500
command = ["run"]
allocation.mode = "static"
allocation.reserve_gb = 1

[service.container]
image = "test:latest"
mounts = [
  { source = "/host/path", target = "/container/path", read_only = true },
  { source = "/cache", target = "/root/.cache", selinux = "z" },
]

"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let RawService::Command(cmd) = &cfg.services[0] else {
            panic!("expected Command");
        };
        let ct = cmd.container.as_ref().unwrap();
        assert_eq!(ct.mounts.as_ref().map(|m| m.len()), Some(2));
        let mounts = ct.mounts.as_ref().unwrap();
        assert_eq!(mounts[0].source, "/host/path");
        assert!(mounts[0].read_only);
        assert_eq!(mounts[1].selinux.as_deref(), Some("z"));
    }

    #[test]
    fn parses_extra_publications() {
        let toml = r#"
[[service]]
name = "test"
template = "command"
port = 8500
command = ["run"]
allocation.mode = "static"
allocation.reserve_gb = 1

[service.container]
image = "test:latest"
network = "bridge"
container_port = 8000
extra_publications = [
  { host_port = 9000, container_port = 9000 },
  { host_port = 9001, container_port = 9001, protocol = "udp" },
]
"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let RawService::Command(cmd) = &cfg.services[0] else {
            panic!("expected Command");
        };
        let ct = cmd.container.as_ref().unwrap();
        assert_eq!(ct.extra_publications.as_ref().map(|p| p.len()), Some(2));
        let pubs = ct.extra_publications.as_ref().unwrap();
        assert_eq!(pubs[0].host_ip, "127.0.0.1");
        assert_eq!(pubs[0].protocol.as_str(), "tcp");
        assert_eq!(pubs[1].protocol.as_str(), "udp");
    }
}
