use serde::Deserialize;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
#[derive(ananke_config_schema::ConfigSchema)]
pub struct BadKey {
    #[config_schema(bogus_key)]
    pub name: Option<String>,
}

fn main() {}
