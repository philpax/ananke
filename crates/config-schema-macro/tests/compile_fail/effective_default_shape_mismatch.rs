use serde::Deserialize;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
#[derive(ananke_config_schema::ConfigSchema)]
pub struct BadDefault {
    #[config_schema(duration, effective_default = "10m")]
    pub idle_timeout: Option<String>,
}

fn main() {}
