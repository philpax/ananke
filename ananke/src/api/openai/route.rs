//! Map the model name of a request to the service that handles it. The OpenAI
//! and the llama.cpp-native endpoints both route through here.

use std::sync::Arc;

use ananke_db::Database;
use ananke_proxy::errors::Subject;
use tracing::warn;

use crate::{
    api::errors::ApiErrorCode,
    config::{EffectiveConfig, ModelTarget, ServiceConfig},
    daemon::app_state::AppState,
    supervise::SupervisorHandle,
};

/// What a model name resolves to, and the supervisor to start it through.
pub struct Route<'a> {
    /// The service, and the alias that named it.
    pub target: ModelTarget<'a>,
    /// The service's supervisor.
    pub handle: Arc<SupervisorHandle>,
}

/// Why a request cannot be routed.
pub struct Unroutable<'a> {
    pub error: ApiErrorCode,
    /// The service that the request names, unless it names none.
    pub service: Option<&'a ServiceConfig>,
}

impl From<Unroutable<'_>> for ApiErrorCode {
    fn from(unroutable: Unroutable<'_>) -> Self {
        unroutable.error
    }
}

/// Resolve `model`, a service's name or an alias, for a request to `endpoint`.
///
/// Only the config decides what a name means. A reload changes the config
/// first and the registry afterwards, so for a while the registry can still
/// hold a removed service whose name is now an alias, and can lack a service
/// that the config has added.
pub async fn resolve<'a>(
    config: &'a EffectiveConfig,
    state: &AppState,
    endpoint: &str,
    model: &str,
) -> Result<Route<'a>, Unroutable<'a>> {
    let Some(target) = config.resolve_model(model) else {
        warn!(model = %model, endpoint, "request rejected: model_not_found");
        return Err(Unroutable {
            error: ApiErrorCode::ModelNotFound { name: model.into() },
            service: None,
        });
    };
    let service = &target.service.name;
    let Some(handle) = state.registry.get(service) else {
        let subject = Subject::Model(model.into());
        let error = if starts_disabled(&state.db, service).await {
            ApiErrorCode::ServiceDisabled {
                subject,
                reason: "service disabled".into(),
            }
        } else {
            ApiErrorCode::ServiceNotReady { subject }
        };
        return Err(Unroutable {
            error: rejected(endpoint, model, service, error),
            service: Some(target.service),
        });
    };
    Ok(Route { target, handle })
}

/// Whether a service that has no supervisor yet will be disabled once it has
/// one, because the operator disabled it, possibly under an earlier name. If
/// that cannot be read, the service counts as one that is being set up.
pub async fn starts_disabled(db: &Database, service: &str) -> bool {
    match db.service_disabled_at(service).await {
        Ok(at) => at.is_some(),
        Err(e) => {
            warn!(%service, error = %e, "failed to read whether a service is disabled");
            false
        }
    }
}

/// Log that a request for `model` failed with `error`, and return the error.
/// The client learns the name it sent; the log adds the service behind it.
pub fn rejected(endpoint: &str, model: &str, service: &str, error: ApiErrorCode) -> ApiErrorCode {
    warn!(
        model = %model,
        service = %service,
        endpoint,
        reason = %error.message(),
        "request rejected: {}",
        error.slug()
    );
    error
}
