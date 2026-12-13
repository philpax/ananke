//! Holds the documented defaults to the applied ones: writing a field's
//! documented default into a config must not change what it validates to.

use std::path::Path;

use ananke_config::{
    EffectiveConfig, docs::fmt_duration_ms, load_config_from_str, parse::RawConfig,
};
use ananke_config_schema::{ConfigDefault, ConfigField, ConfigSchema, ConfigType};
use toml::{Table, Value};

/// Enables every block that carries defaults, so that writing one key into a
/// block does not itself switch the block on.
const BASE: &str = r#"
[[service]]
name = "llama"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
spec_type = "draft-mtp"
auto_restart.periodic.interval = "6h"
container = { image = "llama", container_port = 8080 }

[[service]]
name = "command"
template = "command"
command = ["run", "${listen_host}", "${listen_port}"]
port = 11436
allocation = { mode = "dynamic", min_reserve_gb = 1, max_reserve_gb = 2 }
container = { image = "command", container_port = 8080 }
"#;

/// Fields that validation leaves unset, for the code that reads them to
/// default from `RawLlamaCppService::DEFAULT_*`.
const DEFAULTED_LATER: &[&str] = &[
    "context",
    "flash_attn",
    "cache_type_k",
    "cache_type_v",
    "mmap",
    "mlock",
    "parallel",
    "kv_unified",
    "cache_idle_slots",
    "cache_ram_mb",
    "slots",
    "jinja",
];

#[test]
fn documented_defaults_are_the_applied_defaults() {
    let base: Table = BASE.parse().unwrap();
    let expected = format!("{:?}", load(&base));
    let mut checked = 0;
    for (path, default) in defaults() {
        if path
            .iter()
            .any(|key| DEFAULTED_LATER.contains(&key.as_str()))
        {
            continue;
        }
        // The same table as the service's own, which this test covers.
        if path.starts_with(&["defaults".into(), "auto_restart".into()]) {
            continue;
        }
        let mut config = base.clone();
        set(&mut config, &path, default.clone());
        assert_eq!(
            format!("{:?}", load(&config)),
            expected,
            "{path:?} documents {default} but applies something else"
        );
        checked += 1;
    }
    assert!(checked > 40, "only reached {checked} defaults");
}

#[test]
fn services_fall_back_to_fleet_settings() {
    let mut config: Table = BASE.parse().unwrap();
    let mut set = |path: [&str; 2], value: Value| set(&mut config, &path.map(String::from), value);
    set(["defaults", "start_queue_depth"], 42.into());
    set(["openai_api", "max_request_duration"], "30s".into());
    let [inherits, _] = &load(&config).services[..] else {
        panic!("two services");
    };
    assert_eq!(inherits.start_queue_depth, 42);
    assert_eq!(inherits.max_request_duration_ms, 30_000);
}

/// Every `(path, documented default)` in the format. A path through the
/// service list starts with the index of the service in [`BASE`].
fn defaults() -> Vec<(Vec<String>, Value)> {
    let mut out = Vec::new();
    for field in RawConfig::TYPE.expect_struct().fields {
        let ConfigType::List(ConfigType::Tagged(service)) = field.ty else {
            collect(field, &[], &mut out);
            continue;
        };
        for (index, (_, variant)) in service.variants.iter().enumerate() {
            // The common fields are the same for every template.
            let fields = variant.fields.iter();
            for field in fields.filter(|field| index == 0 || !field.flatten) {
                collect(field, &["service".into(), index.to_string()], &mut out);
            }
        }
    }
    out
}

fn collect(field: &ConfigField, parent: &[String], out: &mut Vec<(Vec<String>, Value)>) {
    let mut path = parent.to_vec();
    if !field.flatten {
        path.push(field.name.to_string());
    }
    let ty = field.ty.non_optional();
    match field.default {
        ConfigDefault::Value(value) => {
            let value = value();
            let parsed = match ty {
                ConfigType::Primitive(_) => {
                    format!("v = {value}").parse::<Table>().unwrap()["v"].clone()
                }
                _ => Value::String(value),
            };
            out.push((path, parsed));
        }
        ConfigDefault::DurationMs(ms) => out.push((path, fmt_duration_ms(ms).into())),
        ConfigDefault::None | ConfigDefault::Doc(_) => {
            let ty = match ty {
                ConfigType::Toggle(settings) => *settings,
                other => other,
            };
            if let ConfigType::Struct(table) = ty {
                for field in table.fields {
                    collect(field, &path, out);
                }
            }
        }
    }
}

fn set(config: &mut Table, path: &[String], value: Value) {
    let (key, parents) = path.split_last().unwrap();
    let mut root = Value::Table(std::mem::take(config));
    let mut at = &mut root;
    for parent in parents {
        at = match at {
            Value::Array(items) => &mut items[parent.parse::<usize>().unwrap()],
            Value::Table(table) => table
                .entry(parent.clone())
                .or_insert_with(|| Table::new().into()),
            // A bare toggle, which settings replace.
            other => panic!("{parent} is inside {other}"),
        };
        if at.is_bool() {
            *at = Table::new().into();
        }
    }
    at.as_table_mut().unwrap().insert(key.clone(), value);
    *config = root.try_into().unwrap();
}

fn load(config: &Table) -> EffectiveConfig {
    load_config_from_str(&config.to_string(), Path::new("/tmp/config.toml"))
        .unwrap_or_else(|error| panic!("{error}\n{config}"))
        .0
}
