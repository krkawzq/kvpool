//! Links libnixl_capi from the directory named by NIXL_LIB_DIR (the NIXL
//! wheel's library directory) and records it as an rpath.
fn main() {
    println!("cargo:rerun-if-env-changed=NIXL_LIB_DIR");
    let dir = std::env::var("NIXL_LIB_DIR").expect("set NIXL_LIB_DIR to the directory containing libnixl_capi.so");
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
}
