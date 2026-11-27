//! With the `nixl` feature, links libnixl_capi from the directory named by
//! NIXL_LIB_DIR (the NIXL wheel's library directory, e.g.
//! `.venv/lib/python3.12/site-packages/.nixl_cu13.mesonpy.libs`) and records
//! it as an rpath. Without the feature nothing is linked and NIXL_LIB_DIR is
//! not needed.
fn main() {
    println!("cargo:rerun-if-env-changed=NIXL_LIB_DIR");
    if std::env::var_os("CARGO_FEATURE_NIXL").is_none() {
        return;
    }
    let dir = std::env::var("NIXL_LIB_DIR").expect("the nixl feature needs NIXL_LIB_DIR: the directory containing libnixl_capi.so");
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
}
