#![cfg(feature = "test-fakes")]
use std::{collections::BTreeMap, sync::Arc};

use ananke::{
    config::{
        AllocationMode, CommandConfig, TemplateConfig,
        parse::DEFAULT_START_QUEUE_DEPTH,
        validate::{
            AutoRestartSettings, DeviceReserves, DeviceSlot, Filters, HealthSettings, Lifecycle,
            PlacementPolicy, ServiceConfig, SplitMode,
        },
    },
    supervise::render_argv,
};
use ananke_placement::devices::Allocation;
use smol_str::SmolStr;

#[test]
fn command_argv_substitutes_port() {
    let mut placement = BTreeMap::new();
    placement.insert(DeviceSlot::Gpu(0), 6144);

    let argv = vec![
        "python".into(),
        "main.py".into(),
        "--port".into(),
        "${port}".into(),
    ];

    let svc = ServiceConfig {
        name: SmolStr::new("comfy"),
        port: 8188,
        private_port: 48188,
        lifecycle: Lifecycle::OnDemand,
        priority: 50,
        health: HealthSettings {
            http_path: Some("/system_stats".into()),
            timeout_ms: 60_000,
            probe_interval_ms: 500,
        },
        placement_override: placement.clone(),
        placement_policy: PlacementPolicy::GpuOnly,
        gpu_allow: Vec::new(),
        split_mode: SplitMode::Layer,
        tensor_split_weights: None,
        gpu_headroom_mb: 0,
        reserves: Arc::new(DeviceReserves::default()),
        idle_timeout_ms: Some(600_000),
        drain_timeout_ms: 5_000,
        stop_grace_ms: 10_000,
        extended_stream_drain_ms: 5_000,
        max_request_duration_ms: 60_000,
        auto_restart: AutoRestartSettings::disabled(),
        filters: Filters::default(),
        allocation_mode: AllocationMode::Static { reserve_mb: 6144 },
        openai_compat: false,
        description: None,
        group: None,
        modality: ananke_api::shared::Modality::Chat,
        listed: true,
        aliases: Vec::new(),
        start_queue_depth: DEFAULT_START_QUEUE_DEPTH,
        extra_args: Vec::new(),
        env: BTreeMap::new(),
        env_inherit: true,
        tracking: ananke::config::TrackingSettings::default(),
        metadata: ananke_api::shared::AnankeMetadata::new(),
        template_config: TemplateConfig::Command(CommandConfig {
            command: argv,
            workdir: None,
            shutdown_command: None,
            private_port_override: None,
            openai_proxy: None,
            context_limits: Default::default(),
        }),
        container: None,
    };

    let alloc = Allocation::from_override(&placement);
    let cfg = render_argv(&svc, &alloc, None).unwrap();
    assert_eq!(cfg.binary, "python");
    // The private port (48188) is substituted into {port}.
    assert!(
        cfg.args.iter().any(|a| a == "48188"),
        "expected 48188 in args: {:?}",
        cfg.args
    );
}
