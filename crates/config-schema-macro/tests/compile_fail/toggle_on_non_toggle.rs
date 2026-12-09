use serde::Deserialize;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
#[derive(ananke_config_schema::ConfigSchema)]
pub struct BadToggle {
    #[config_schema(toggle)]
    pub enabled: Option<bool>,
}

fn main() {}
