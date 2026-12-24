//! Validate `[[service.alias]]` blocks: each alias on its own, and then the
//! namespace that aliases share with service names.

use std::collections::{BTreeMap, BTreeSet};

use ananke_errors::ExpectedError;
use smol_str::SmolStr;

use crate::{
    parse::RawAlias,
    validate::{AliasConfig, ServiceConfig, fail, params_to_json},
};

/// Validate the aliases of the service called `name`. `openai_compat` is
/// whether the service is on the OpenAI-compatible API, the only place where
/// an alias means anything.
pub(crate) fn validate_aliases(
    name: &SmolStr,
    raw: &[RawAlias],
    openai_compat: bool,
) -> Result<Vec<AliasConfig>, ExpectedError> {
    if !openai_compat && !raw.is_empty() {
        return Err(fail(format!(
            "service {name}: an alias needs the service to be on the OpenAI-compatible API; add a [service.openai_proxy] block or remove the alias"
        )));
    }
    raw.iter()
        .map(|alias| {
            if alias.name.trim().is_empty() {
                return Err(fail(format!("service {name}: an alias has an empty name")));
            }
            if alias.name.trim() != alias.name {
                return Err(fail(format!(
                    "service {name}: alias `{}` has whitespace around its name",
                    alias.name
                )));
            }
            let context = format!("service {name}: alias `{}` set_params", alias.name);
            let set_params = params_to_json(&context, alias.set_params.as_ref())?;
            if set_params.contains_key("model") {
                return Err(fail(format!(
                    "{context} cannot set `model`, because the service decides the model name that its upstream receives"
                )));
            }
            Ok(AliasConfig {
                name: alias.name.clone(),
                set_params,
                listed: alias.listed.unwrap_or(RawAlias::DEFAULT_LISTED),
            })
        })
        .collect()
}

/// Check that every model name reaches one service. Aliases and service names
/// arrive in the same `model` field, so they share a namespace.
pub(crate) fn validate_alias_namespace(services: &[ServiceConfig]) -> Result<(), ExpectedError> {
    let service_names: BTreeSet<&SmolStr> = services.iter().map(|s| &s.name).collect();
    let mut owners: BTreeMap<&SmolStr, &SmolStr> = BTreeMap::new();
    for service in services {
        for alias in &service.aliases {
            if service_names.contains(&alias.name) {
                return Err(fail(format!(
                    "service {}: alias `{}` is already the name of a service",
                    service.name, alias.name
                )));
            }
            if let Some(owner) = owners.insert(&alias.name, &service.name) {
                return Err(fail(format!(
                    "service {}: alias `{}` is already an alias of service {owner}",
                    service.name, alias.name
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::validate::{EffectiveConfig, test_fixtures::parse_and_merge, validate};

    /// A config of llama-cpp services, each given as its name and extra TOML.
    fn config(services: &[(&str, &str)]) -> Result<EffectiveConfig, String> {
        let toml: String = services
            .iter()
            .enumerate()
            .map(|(i, (name, extra))| {
                format!(
                    "[[service]]\nname = \"{name}\"\ntemplate = \"llama-cpp\"\n\
                     model = \"/m/x.gguf\"\nport = {}\n{extra}\n",
                    11_500 + i
                )
            })
            .collect();
        validate(&parse_and_merge(&toml)).map_err(|e| e.to_string())
    }

    fn alias(name: &str) -> String {
        format!("[[service.alias]]\nname = \"{name}\"\n")
    }

    #[test]
    fn aliases_keep_their_own_settings() {
        let extra = format!(
            "listed = false\n{}{}set_params = {{ reasoning_effort = \"low\" }}\nlisted = false\n",
            alias("agent"),
            alias("fast"),
        );
        let cfg = config(&[("big", &extra)]).unwrap();
        let aliases = &cfg.services[0].aliases;
        assert_eq!(aliases[0].name, "agent");
        assert!(aliases[0].listed, "the service's `listed` does not apply");
        assert!(aliases[0].set_params.is_empty());
        assert_eq!(aliases[1].name, "fast");
        assert!(!aliases[1].listed);
        assert_eq!(aliases[1].set_params["reasoning_effort"], json!("low"));
    }

    #[test]
    fn a_name_resolves_to_its_service() {
        let cfg = config(&[("a", &alias("x")), ("b", &alias("y"))]).unwrap();
        let own = cfg.resolve_model("b").unwrap();
        assert_eq!(own.service.name, "b");
        assert!(own.alias.is_none());
        let aliased = cfg.resolve_model("y").unwrap();
        assert_eq!(aliased.service.name, "b");
        assert_eq!(aliased.alias.unwrap().name, "y");
        assert!(cfg.resolve_model("z").is_none());
    }

    #[test]
    fn a_name_can_reach_only_one_service() {
        let twice = alias("x") + &alias("x");
        for services in [
            // The alias comes before and after the service it collides with.
            [("a", alias("b")), ("b", String::new())],
            [("a", String::new()), ("b", alias("a"))],
            [("a", alias("a")), ("b", String::new())],
            [("a", alias("x")), ("b", alias("x"))],
            [("a", twice), ("b", String::new())],
        ] {
            let services: Vec<_> = services.iter().map(|(n, e)| (*n, e.as_str())).collect();
            let err = config(&services).unwrap_err();
            assert!(err.contains("is already"), "{services:?}: {err}");
        }
    }

    #[test]
    fn a_command_service_needs_the_openai_proxy_for_an_alias() {
        let command = |extra: &str| {
            let toml = format!(
                "[[service]]\nname = \"cmd\"\ntemplate = \"command\"\n\
                 command = [\"serve\", \"${{port}}\"]\nport = 11500\n\
                 allocation = {{ mode = \"static\", reserve_gb = 1 }}\n{extra}\n{}",
                alias("x")
            );
            validate(&parse_and_merge(&toml)).map_err(|e| e.to_string())
        };
        let err = command("").unwrap_err();
        assert!(err.contains("openai_proxy"), "{err}");
        let cfg = command("openai_proxy = { upstream_model = \"m\" }").unwrap();
        assert_eq!(cfg.resolve_model("x").unwrap().service.name, "cmd");
    }

    #[test]
    fn a_child_does_not_inherit_aliases() {
        let cfg = config(&[
            ("base", &alias("x")),
            ("child", "extends = \"base\""),
            ("own", &format!("extends = \"base\"\n{}", alias("y"))),
        ])
        .unwrap();
        let names = |service: &str| {
            let service = cfg.resolve_model(service).unwrap().service;
            service
                .aliases
                .iter()
                .map(|a| a.name.to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(names("base"), ["x"]);
        assert!(names("child").is_empty());
        assert_eq!(names("own"), ["y"]);
    }
}
