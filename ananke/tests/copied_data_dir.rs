//! A daemon started from a copy of another daemon's data directory.
//!
//! The copy arrives with the original's owner UUID and its records of running
//! workloads. Either is enough for startup or shutdown to stop the original's
//! services, so these tests run both on the copy and check that nothing the
//! original launched is touched.
#![cfg(feature = "test-fakes")]

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use ananke::supervise::{
    launch::{LaunchedWorkload, launch_workload},
    orphans::{OrphanDisposition, OwnedRemoval, reconcile, remove_owned_containers},
    relocation::{LeftBehind, LeftBehindContainer, LeftBehindProcess, survey},
};
use ananke_config::validate::{
    AllocationMode, DeviceSlot, PlacementPolicy, ServiceConfig,
    test_fixtures::{minimal_command_service, minimal_container_config},
};
use ananke_db::{Database, models::ContainerLaunchIntent};
use ananke_devices::Allocation;
use ananke_system::{FakeBag, FakeProcessState, SystemDeps, container::FakeContainerState};

const ORIGINAL: &str = "/srv/ananke";
const COPY: &str = "/srv/ananke-dev";

/// One host, shared by every daemon in a test.
struct Host {
    system: SystemDeps,
    fakes: FakeBag,
}

impl Host {
    fn new() -> Self {
        let (system, fakes) = SystemDeps::fake();
        Self { system, fakes }
    }

    /// The database of a daemon that has started in [`ORIGINAL`].
    async fn original(&self) -> Database {
        let db = Database::open_in_memory_at(Path::new(ORIGINAL))
            .await
            .unwrap();
        self.start(&db).await;
        db
    }

    /// Start `svc` from the daemon that owns `db`.
    async fn launch(&self, db: &Database, svc: &ServiceConfig) -> LaunchedWorkload {
        let service_id = db.upsert_service(&svc.name, 0).await.unwrap();
        let alloc = Allocation::from_override(&svc.placement_override);
        let launched = launch_workload(svc, &alloc, None, service_id, &self.system, db)
            .await
            .unwrap_or_else(|e| panic!("launch failed: {e}"));
        if launched.workload_kind == "process" {
            let pid = launched.host_pid.unwrap();
            self.fakes
                .proc
                .set_cmdline(pid, launched.command_line.clone());
        }
        launched
    }

    /// What a daemon does with leftovers when it starts on `db`.
    async fn start(&self, db: &Database) -> Vec<OrphanDisposition> {
        let owner = db.ensure_owner_uuid().await.unwrap();
        reconcile(
            self.system.proc.as_ref(),
            self.system.container_engine.as_ref(),
            Some(&owner),
            db,
        )
        .await
    }

    /// The sweep a daemon runs on `db` as it stops.
    async fn stop(&self, db: &Database) -> Vec<OwnedRemoval> {
        let owner = db.owner_uuid().await.unwrap().unwrap();
        remove_owned_containers(
            self.system.container_engine.as_ref(),
            &owner,
            &BTreeSet::new(),
        )
        .await
    }

    async fn survey(&self, db: &Database, configured: &[&str]) -> LeftBehind {
        survey(
            &db.take_relocation().expect("the copy is recognised"),
            &configured.iter().map(ToString::to_string).collect(),
            self.system.proc.as_ref(),
            self.system.container_engine.as_ref(),
        )
        .await
    }

    fn assert_untouched(&self, container: &LaunchedWorkload) {
        let id = container.container_id.as_deref().unwrap();
        let found = self.fakes.container_engine.find(id).unwrap();
        assert_eq!(found.state, FakeContainerState::Running);
        assert_eq!(found.operations, ["create", "start"]);
    }
}

fn native_service() -> ServiceConfig {
    let mut svc = minimal_command_service("comfy", vec!["python".into(), "main.py".into()]);
    svc.placement_override = BTreeMap::from([(DeviceSlot::Gpu(0), 1_000)]);
    svc.placement_policy = PlacementPolicy::GpuOnly;
    svc.allocation_mode = AllocationMode::Static { reserve_mb: 1_000 };
    svc
}

fn container_service() -> ServiceConfig {
    let mut svc = native_service();
    svc.name = "ninfer".into();
    svc.container = Some(minimal_container_config("ninfer:local"));
    svc
}

#[tokio::test]
async fn a_copy_leaves_the_originals_workloads_running() {
    // The steps from issue #62: run a container service, copy the data
    // directory, then start and stop a daemon on the copy.
    let host = Host::new();
    let original = host.original().await;
    let container = host.launch(&original, &container_service()).await;
    let native = host.launch(&original, &native_service()).await;

    let copy = original.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    let dispositions = host.start(&copy).await;
    let swept = host.stop(&copy).await;

    host.assert_untouched(&container);
    assert!(dispositions.is_empty(), "{dispositions:?}");
    assert!(swept.is_empty());
    let pid = native.host_pid.unwrap();
    assert_eq!(
        host.fakes
            .process_spawner
            .child(pid as u32)
            .expect("the native child exists")
            .state,
        FakeProcessState::Running
    );
    assert!(
        copy.list_running().await.unwrap().is_empty(),
        "the copy does not present the original's runs as its own"
    );

    // The operator is told what was left alone.
    let left = host.survey(&copy, &[]).await;
    assert_eq!(
        left.containers,
        [LeftBehindContainer {
            runtime: "docker".into(),
            name: container.container_name.clone().unwrap(),
            state: "running".into(),
        }]
    );
    assert_eq!(
        left.processes,
        [LeftBehindProcess {
            pid,
            command_line: native.command_line.clone(),
        }]
    );
    assert!(left.unanswered.is_empty());
    host.assert_untouched(&container);
}

#[tokio::test]
async fn each_daemon_still_cleans_up_only_its_own() {
    let host = Host::new();
    let original = host.original().await;
    let theirs = host.launch(&original, &container_service()).await;
    let copy = original.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    host.start(&copy).await;
    let ours = host.launch(&copy, &container_service()).await;

    // The copy crashes and restarts: its own container goes.
    let copy = copy.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    host.start(&copy).await;
    host.assert_untouched(&theirs);
    let ours = ours.container_id.unwrap();
    assert_eq!(
        host.fakes.container_engine.find(&ours).unwrap().state,
        FakeContainerState::Removed
    );

    // So does the original, with a second container from the copy running.
    let ours = host.launch(&copy, &container_service()).await;
    let original = original
        .copy_in_memory_to(Path::new(ORIGINAL))
        .await
        .unwrap();
    host.start(&original).await;
    host.stop(&original).await;
    host.assert_untouched(&ours);
    let theirs = theirs.container_id.unwrap();
    assert_eq!(
        host.fakes.container_engine.find(&theirs).unwrap().state,
        FakeContainerState::Removed
    );
}

#[tokio::test]
async fn a_launch_in_progress_when_copied_is_left_alone() {
    // Copied between the original's `create` and its running row, so only a
    // launch intent names the container.
    let host = Host::new();
    let original = host.original().await;
    let container = host.launch(&original, &container_service()).await;
    let row = original.list_running().await.unwrap().remove(0);
    original
        .delete_running(row.service_id, row.run_id)
        .await
        .unwrap();
    original
        .insert_launch_intent(&ContainerLaunchIntent {
            intent_id: 0,
            service_id: row.service_id,
            run_id: row.run_id,
            owner_uuid: original.owner_uuid().await.unwrap().unwrap(),
            workload_kind: "container".into(),
            runtime: "docker".into(),
            runtime_executable: "/nix/store/x/bin/docker".into(),
            container_name: container.container_name.clone().unwrap(),
            labels_json: "{}".into(),
            spec_json: "{}".into(),
            container_id: container.container_id.clone(),
            state: "attached".into(),
            created_at: 0,
        })
        .await
        .unwrap();

    let copy = original.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    host.start(&copy).await;
    host.stop(&copy).await;

    host.assert_untouched(&container);
    let left = host.survey(&copy, &[]).await;
    assert_eq!(
        left.containers.len(),
        1,
        "two binaries reach the same runtime, and the container is named once"
    );
}

#[tokio::test]
async fn containers_started_after_the_copy_are_found_through_the_config() {
    // Copied while nothing was running, so no record names Podman.
    let host = Host::new();
    let original = host.original().await;
    let copy = original.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    let container = host.launch(&original, &container_service()).await;

    let left = host.survey(&copy, &["podman"]).await;

    let asked = host.fakes.container_engine.requested_executables();
    assert!(asked.contains(&"podman".to_string()), "{asked:?}");
    assert_eq!(left.containers.len(), 1);
    host.assert_untouched(&container);
}

#[tokio::test]
async fn a_runtime_that_does_not_answer_is_reported() {
    // "Nothing was found" and "nothing could be asked" call for different
    // action from the operator.
    let host = Host::new();
    let original = host.original().await;
    host.launch(&original, &container_service()).await;
    let copy = original.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    host.fakes.container_engine.set_unreachable(true);

    let left = host.survey(&copy, &[]).await;

    assert!(left.containers.is_empty());
    assert_eq!(left.unanswered.len(), 1);
    assert_eq!(left.unanswered[0].runtime, "docker");
}

#[tokio::test]
async fn docker_is_only_asked_when_nothing_names_a_runtime() {
    let host = Host::new();
    let engine = &host.fakes.container_engine;
    let original = host.original().await;

    let copy = original.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    let before = engine.listed_under().len();
    host.survey(&copy, &["podman"]).await;
    assert_eq!(engine.listed_under()[before..], [Some("podman".into())]);

    let copy = original.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    let before = engine.listed_under().len();
    host.survey(&copy, &[]).await;
    assert_eq!(engine.listed_under()[before..], [Some("docker".into())]);
}

#[tokio::test]
async fn a_missing_runtime_is_only_reported_if_something_names_it() {
    let host = Host::new();
    let engine = &host.fakes.container_engine;
    let idle = host.original().await;
    let used = host.original().await;
    host.launch(&used, &container_service()).await;
    engine.set_not_installed(true);

    // Docker is a guess here, and a host without it has nothing to check.
    let copy = idle.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    assert!(host.survey(&copy, &[]).await.unanswered.is_empty());

    // The config or the records say there may be containers to look for.
    let copy = idle.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    let left = host.survey(&copy, &["podman"]).await;
    assert_eq!(left.unanswered.len(), 1);
    assert_eq!(left.unanswered[0].runtime, "podman");
    let copy = used.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    let left = host.survey(&copy, &[]).await;
    assert_eq!(left.unanswered.len(), 1);
    assert_eq!(left.unanswered[0].runtime, "docker");

    // An installed Docker that does not answer is still worth reporting.
    engine.set_not_installed(false);
    engine.set_unreachable(true);
    let copy = idle.copy_in_memory_to(Path::new(COPY)).await.unwrap();
    assert_eq!(host.survey(&copy, &[]).await.unanswered.len(), 1);
}

#[tokio::test]
async fn a_reused_pid_is_not_reported() {
    let host = Host::new();
    let original = host.original().await;
    let native = host.launch(&original, &native_service()).await;
    host.fakes
        .proc
        .set_cmdline(native.host_pid.unwrap(), "firefox");
    let copy = original.copy_in_memory_to(Path::new(COPY)).await.unwrap();

    assert!(host.survey(&copy, &[]).await.processes.is_empty());
}
