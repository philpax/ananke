//! Map the model name of a request to the service that handles it. The OpenAI
//! and the llama.cpp-native endpoints both route through here.

use std::sync::Arc;

use ananke_proxy::errors::Subject;
use tracing::warn;

use crate::{
    api::errors::ApiErrorCode,
    config::{EffectiveConfig, ModelTarget},
    supervise::{SupervisorHandle, registry::SupervisorRegistry},
};

/// What a model name resolves to, and the supervisor to start it through.
pub struct Route<'a> {
    /// The service, and the alias that named it.
    pub target: ModelTarget<'a>,
    /// The service's supervisor.
    pub handle: Arc<SupervisorHandle>,
}

/// Resolve `model`, a service's name or an alias, for a request to `endpoint`.
///
/// Only the config decides what a name means. A reload changes the config
/// first and the registry afterwards, so for a while the registry can still
/// hold a removed service whose name is now an alias, and can lack a service
/// that the config has added.
pub fn resolve<'a>(
    config: &'a EffectiveConfig,
    registry: &SupervisorRegistry,
    endpoint: &str,
    model: &str,
) -> Result<Route<'a>, ApiErrorCode> {
    let Some(target) = config.resolve_model(model) else {
        warn!(model = %model, endpoint, "request rejected: model_not_found");
        return Err(ApiErrorCode::ModelNotFound { name: model.into() });
    };
    let service = &target.service.name;
    let Some(handle) = registry.get(service) else {
        let error = ApiErrorCode::ServiceNotReady {
            subject: Subject::Model(model.into()),
        };
        return Err(rejected(endpoint, model, service, error));
    };
    Ok(Route { target, handle })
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
