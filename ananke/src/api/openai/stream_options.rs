//! Ask the upstream to end a stream with its token counts.
//!
//! An OpenAI-compatible server reports `usage` on a stream only when the
//! request sets `stream_options.include_usage`, and those counts are the only
//! source for the request's recorded token metrics.

use serde_json::{Map, Value};

/// Whether the endpoint at `path` accepts `stream_options`. Embeddings go
/// through the same forwarder, but their API does not define the field.
pub fn supported_by(path: &str) -> bool {
    matches!(path, "/v1/chat/completions" | "/v1/completions")
}

/// Set `stream_options.include_usage` unless the request already chose a value.
///
/// A null counts as no choice, because clients serialise an unset optional
/// field that way. A `stream_options` that is neither an object nor null is
/// left as it is, so that the upstream reports the client's mistake.
pub fn request_usage(body: &mut Value) {
    let Some(body) = body.as_object_mut() else {
        return;
    };
    let options = body.entry("stream_options").or_insert(Value::Null);
    if options.is_null() {
        *options = Value::Object(Map::new());
    }
    let Some(options) = options.as_object_mut() else {
        return;
    };
    let include_usage = options.entry("include_usage").or_insert(Value::Null);
    if include_usage.is_null() {
        *include_usage = Value::Bool(true);
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn requested(mut body: Value) -> Value {
        request_usage(&mut body);
        body
    }

    #[test]
    fn adds_the_option_when_absent() {
        assert_eq!(
            requested(json!({"model": "m", "stream": true})),
            json!({"model": "m", "stream": true, "stream_options": {"include_usage": true}})
        );
    }

    #[test]
    fn treats_null_as_absent() {
        let expected = json!({"stream_options": {"include_usage": true}});
        assert_eq!(requested(json!({"stream_options": null})), expected);
        assert_eq!(
            requested(json!({"stream_options": {"include_usage": null}})),
            expected
        );
    }

    #[test]
    fn preserves_other_stream_options() {
        assert_eq!(
            requested(json!({"stream_options": {"include_obfuscation": false}})),
            json!({"stream_options": {"include_obfuscation": false, "include_usage": true}})
        );
    }

    #[test]
    fn respects_an_explicit_choice() {
        for choice in [json!(false), json!(true), json!("yes")] {
            let body = json!({"stream_options": {"include_usage": choice}});
            assert_eq!(requested(body.clone()), body);
        }
    }

    #[test]
    fn leaves_other_types_for_the_upstream_to_reject() {
        for options in [json!("usage"), json!([1]), json!(true), json!(7)] {
            let body = json!({"stream_options": options});
            assert_eq!(requested(body.clone()), body);
        }
        assert_eq!(requested(json!([1, 2])), json!([1, 2]));
    }

    #[test]
    fn only_the_completion_endpoints_accept_the_field() {
        assert!(supported_by("/v1/chat/completions"));
        assert!(supported_by("/v1/completions"));
        assert!(!supported_by("/v1/embeddings"));
    }
}
