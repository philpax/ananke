//! AC.7: under default features no spec exists; referencing one is a
//! compile error. Runs only in the dedicated single-package CI step
//! (`cargo test -p ananke-config`), where xtask's feature edge cannot
//! unify `config-schema` on.

#[cfg(not(feature = "config-schema"))]
#[test]
fn gating_spec_absent_under_default_features() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/compile_fail/gating_spec_absent.rs");
}
