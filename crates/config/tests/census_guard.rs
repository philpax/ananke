//! The census guard (AC.9): registry enumeration against pinned counts.
//!
//! Two kinds of pin live here. The transcribed pins are the pre-migration
//! table transcription: `validate_required` 6, `duration` 21, `toggle` 5.
//! `Doc` and `Value` defaults are now self-counted (no exclusion arm): a
//! dropped annotation moves the totals and fails. The total moved 140 → 135
//! when the four enum-vocabulary fields (`lifecycle`, `modality`,
//! `placement`, `split`) became typed enum fields whose default variant is
//! recorded on the enum spec itself, and `CpuConfig.enabled` was deleted
//! as an inert field.

#![cfg(all(test, feature = "config-schema"))]

use ananke_config::parse::{
    AUTO_RESTART_SCHEMA_TYPES, COMMAND_SCHEMA_TYPES, COMMON_SCHEMA_TYPES, CONTAINER_SCHEMA_TYPES,
    LLAMA_CPP_SCHEMA_TYPES, SERVICE_SCHEMA_TYPES, TOP_LEVEL_SCHEMA_TYPES,
};
use ananke_config_schema::{ConfigDefault, ConfigSpecRef, ConfigType};

fn all_refs() -> Vec<ConfigSpecRef> {
    let mut out = Vec::new();
    out.extend(AUTO_RESTART_SCHEMA_TYPES.iter().copied());
    out.extend(COMMAND_SCHEMA_TYPES.iter().copied());
    out.extend(COMMON_SCHEMA_TYPES.iter().copied());
    out.extend(CONTAINER_SCHEMA_TYPES.iter().copied());
    out.extend(LLAMA_CPP_SCHEMA_TYPES.iter().copied());
    out.extend(SERVICE_SCHEMA_TYPES.iter().copied());
    out.extend(TOP_LEVEL_SCHEMA_TYPES.iter().copied());
    out
}

fn counts() -> (usize, usize, usize, usize, usize, usize) {
    let (mut defaults, mut required, mut durations, mut toggles, mut effective, mut doc) =
        (0, 0, 0, 0, 0, 0);
    for r in all_refs() {
        let ConfigSpecRef::Struct(s) = r else {
            continue;
        };
        for f in s.fields {
            match &f.default {
                ConfigDefault::None | ConfigDefault::SerdeBare | ConfigDefault::SerdeFn(_) => {}
                ConfigDefault::Doc(_) => {
                    defaults += 1;
                    doc += 1;
                }
                ConfigDefault::Value(_) => {
                    defaults += 1;
                    effective += 1;
                }
            }
            if f.validate_required.is_some() {
                required += 1;
            }
            if f.duration {
                durations += 1;
            }
            if matches!(f.ty, ConfigType::Option(t) if matches!(**t, ConfigType::Toggle { .. }))
                || matches!(f.ty, ConfigType::Toggle { .. })
            {
                toggles += 1;
            }
        }
    }
    (defaults, required, durations, toggles, effective, doc)
}

#[test]
fn census_guard_matches_transcribed_pins() {
    let (defaults, required, durations, toggles, effective, doc) = counts();
    assert_eq!(defaults, 135, "default-annotated fields total");
    assert_eq!(required, 6, "validate_required fields");
    assert_eq!(durations, 21, "duration fields");
    assert_eq!(toggles, 5, "toggle fields");
    // Self-counted conversion baseline (phase-2 diffs), updated for the
    // typed-enum conversion: lifecycle/modality/placement/split left the
    // effective column, and CpuConfig.enabled was deleted.
    assert_eq!((effective, doc), (55, 80), "effective/doc split baseline");
}
