//! The display group a service names (`[[service]] group`).

use ananke_errors::ExpectedError;
use smol_str::SmolStr;

use crate::validate::fail;

/// Validate a group path and return it with the whitespace around each name
/// removed, so `"A / B"` and `"A/B"` are one group rather than two that look
/// alike. An empty name is an error: it is a stray slash or a forgotten value,
/// and the UI would have nothing to show for it. So is nesting too deep for the
/// UI, which indents every level and recurses through them.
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
    if segments.len() > MAX_GROUP_DEPTH {
        return Err(fail(format!(
            "service {name}: group is nested {} levels deep; the limit is {MAX_GROUP_DEPTH}",
            segments.len()
        )));
    }
    Ok(Some(segments.join("/")))
}

/// Deeper than an operator can use in a list a few hundred pixels wide, and far
/// short of the thousands of levels that crash the page.
const MAX_GROUP_DEPTH: usize = 8;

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

    #[test]
    fn nesting_stops_at_the_limit() {
        let path = |depth: usize| vec!["A"; depth].join("/");
        assert_eq!(
            group(&path(MAX_GROUP_DEPTH)).unwrap(),
            Some(path(MAX_GROUP_DEPTH))
        );
        let err = group(&path(MAX_GROUP_DEPTH + 1)).unwrap_err().to_string();
        assert!(err.contains("nested 9 levels deep"), "{err}");
    }
}
