//! Small helpers shared across the validation passes: unit conversion,
//! duration parsing, the vocabulary-table lookups, and the config-error
//! constructor.

use std::path::PathBuf;

use ananke_errors::ExpectedError;

pub use crate::{
    placement::{flag_variant, variant_flag},
    units::gib_to_mib,
};

/// Build a config error tagged with the `<config>` pseudo-path, for
/// validation failures that don't map to a specific file location.
pub fn fail(msg: String) -> ExpectedError {
    ExpectedError::config_unparseable(PathBuf::from("<config>"), msg)
}

/// Parse a duration string (`"10m"`, `"30s"`, `"500ms"`, `"2h"`) into
/// milliseconds. Returns the parse error text on an unrecognized suffix, or
/// if the milliseconds do not fit.
pub fn parse_duration_ms(s: &str) -> Result<u64, String> {
    let s = s.trim();
    // `ms` before `s`, which it ends with.
    let units = [("ms", 1), ("s", 1_000), ("m", 60_000), ("h", 3_600_000)];
    let (number, unit_ms) = units
        .into_iter()
        .find_map(|(suffix, ms)| Some((s.strip_suffix(suffix)?, ms)))
        .ok_or_else(|| format!("unrecognised duration: {s}"))?;
    number
        .parse::<u64>()
        .map_err(|e| e.to_string())?
        .checked_mul(unit_ms)
        .ok_or_else(|| format!("duration too long: {s}"))
}

/// Parse an `idle_timeout`: a duration, or `"never"`, which is `None`.
pub fn parse_idle_timeout_ms(s: &str) -> Result<Option<u64>, String> {
    if s.trim() == "never" {
        return Ok(None);
    }
    parse_duration_ms(s)
        .map(Some)
        .map_err(|e| format!("{e} (expected a duration such as \"1h\", or \"never\")"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_parser() {
        assert_eq!(parse_duration_ms("500ms").unwrap(), 500);
        assert_eq!(parse_duration_ms("30s").unwrap(), 30_000);
        assert_eq!(parse_duration_ms("10m").unwrap(), 600_000);
        assert_eq!(parse_duration_ms("2h").unwrap(), 7_200_000);
        assert!(parse_duration_ms("bogus").is_err());
        assert_eq!(parse_duration_ms("18446744073709551615ms"), Ok(u64::MAX));
        for too_long in ["18446744073709551615s", "5124095576031h"] {
            assert!(parse_duration_ms(too_long).is_err(), "{too_long}");
        }
    }
}
