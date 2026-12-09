//! The census guard (AC.9): registry enumeration against the pinned counts
//! transcribed programmatically from the pre-migration tables at migration
//! time (the tables are deleted; the pins below are their transcription).
//!
//! The pins are: default-annotated fields total 140, `validate_required` 6,
//! `duration` 21, `toggle` 5. A dropped annotation fails here. The total
//! moved 139 → 140 when both `enabled` fields became applied effective
//! defaults (`CpuConfig.enabled` was previously excluded as a serde-fn doc
//! cell). The
//! `effective_default` vs `doc_default` split baseline (60 / 80) is taken
//! from the phase-2 conversion diffs and labeled a conversion baseline, not
//! an independent transcription — its source is the classification judgment,
//! not an independent transcription.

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
                ConfigDefault::None | ConfigDefault::SerdeBare => {}
                ConfigDefault::Doc(_) if f.serde_default_fn => {
                    // A serde-fn cell recorded as doc_default (the historical
                    // SERDE_FN_DEFAULTS, not VALIDATE_DEFAULTS): not counted.
                }
                ConfigDefault::Doc(_) => {
                    defaults += 1;
                    doc += 1;
                }
                ConfigDefault::Value(_) => {
                    defaults += 1;
                    effective += 1;
                }
                ConfigDefault::SerdeFn(_) => {
                    // Serde-fn defaults are recorded on the spec but are not
                    // validate-defaults table entries; they do not count
                    // toward the 139.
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
    assert_eq!(defaults, 140, "default-annotated fields total");
    assert_eq!(required, 6, "validate_required fields");
    assert_eq!(durations, 21, "duration fields");
    assert_eq!(toggles, 5, "toggle fields");
    // Conversion baseline (phase-2 diffs), not an independent transcription.
    assert_eq!((effective, doc), (60, 80), "effective/doc split baseline");
}
