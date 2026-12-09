//! Compile-fail diagnostics for the derive (AC.5): each case must fail with
//! the pinned stderr naming the offending type, field, or key.

#[test]
fn derive_compile_fail() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/compile_fail/unmappable_field_type.rs");
    t.compile_fail("tests/compile_fail/unknown_schema_key.rs");
    t.compile_fail("tests/compile_fail/unknown_serde_form.rs");
    t.compile_fail("tests/compile_fail/effective_default_shape_mismatch.rs");
    t.compile_fail("tests/compile_fail/toggle_on_non_toggle.rs");
}
