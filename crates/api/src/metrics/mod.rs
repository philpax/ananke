//! `/api/metrics`, `/api/restarts`, `/api/failures`, and `/metrics` endpoint types.

pub mod failures;
pub mod get;
pub mod prometheus;
pub mod restarts;

pub use failures::{FailuresResponse, ServiceFailureEntry};
pub use get::{MetricBucketResponse, MetricsResponse};
pub use restarts::{RestartsResponse, ServiceRestartEntry};
