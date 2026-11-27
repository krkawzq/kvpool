//! Compiles `src/kernels.cu` into a fatbin that the engine loads with the
//! driver API at run time (`cuModuleLoadData`), so nothing links against
//! the CUDA toolkit.
//!
//! nvcc is taken from `NVCC`, `$CUDA_HOME/bin`, `/usr/local/cuda/bin` or
//! `PATH`. Without nvcc the crate still builds (so `cargo check` works
//! anywhere) and the engine reports `Unsupported` at construction.
//! `KVPOOL_CUDA_ARCHS` overrides the real architectures (default `80,90`);
//! PTX for the newest one is embedded for later GPUs.

use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("NVCC") {
        return Some(PathBuf::from(p));
    }
    let mut candidates = Vec::new();
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(home) = std::env::var_os(var) {
            candidates.push(Path::new(&home).join("bin/nvcc"));
        }
    }
    candidates.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
    if let Some(path) = std::env::var_os("PATH") {
        candidates.extend(std::env::split_paths(&path).map(|d| d.join("nvcc")));
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn main() {
    println!("cargo:rerun-if-changed=src/kernels.cu");
    for var in ["NVCC", "CUDA_HOME", "CUDA_PATH", "KVPOOL_CUDA_ARCHS"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rustc-check-cfg=cfg(kvpool_no_kernels)");

    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let fatbin = out.join("kernels.fatbin");
    let archs: Vec<String> = std::env::var("KVPOOL_CUDA_ARCHS").unwrap_or_else(|_| "80,90".into()).split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();

    let built = find_nvcc().is_some_and(|nvcc| {
        let mut cmd = Command::new(&nvcc);
        cmd.args(["--fatbin", "-O3", "-std=c++17", "-o"]).arg(&fatbin).arg("src/kernels.cu");
        for a in &archs {
            cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
        }
        if let Some(last) = archs.last() {
            cmd.arg(format!("-gencode=arch=compute_{last},code=compute_{last}"));
        }
        match cmd.status() {
            Ok(s) if s.success() => true,
            Ok(s) => {
                println!("cargo:warning=nvcc failed ({s}); kvpool-cuda is built without kernels");
                false
            }
            Err(e) => {
                println!("cargo:warning=cannot run {}: {e}; kvpool-cuda is built without kernels", nvcc.display());
                false
            }
        }
    });
    if !built {
        std::fs::write(&fatbin, b"").expect("write empty fatbin");
        println!("cargo:rustc-cfg=kvpool_no_kernels");
    }
}
