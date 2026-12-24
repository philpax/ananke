//! The display group a service names (`[[service]] group`).

use ananke_errors::ExpectedError;
use smol_str::SmolStr;

use crate::validate::fail;

/// Validate a group path and return it with the whitespace around each name
/// removed, so `"A / B"` and `"A/B"` are one group rather than two that look
/// alike. An empty name is an error: it is a stray slash or a forgotten value,
/// and the UI would have nothing to show for it.
pub(crate) fn validate_group(
    name: &SmolStr,
    raw: Option<&str>,
) -> Result<Option<String>, ExpectedError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let segments: Vec<&str> = raw.split('/').map(str::trim).collect();
    if segments.iter().any(|segment| segment.is_empty()) {
        return Err(fail(format!(
            "service {name}: group `{raw}` contains an empty group name; write names separated by single slashes, such as \"Qwen4 35B/Long context\", or omit `group`"
        )));
    }
    Ok(Some(segments.join("/")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(raw: &str) -> Result<Option<String>, ExpectedError> {
        validate_group(&SmolStr::new("a"), Some(raw))
    }

    #[test]
    fn whitespace_around_each_name_is_removed() {
        assert_eq!(
            group("  Qwen4 35B / Long context ").unwrap().as_deref(),
            Some("Qwen4 35B/Long context")
        );
    }

    #[test]
    fn a_missing_group_stays_missing() {
        assert_eq!(validate_group(&SmolStr::new("a"), None).unwrap(), None);
    }

    #[test]
    fn empty_names_are_rejected() {
        for raw in ["", "  ", "/", "/A", "A/", "A//B", "A/ /B"] {
            let err = group(raw).unwrap_err().to_string();
            assert!(err.contains("empty group name"), "{raw:?} gave: {err}");
        }
    }
}
