//! Reads the native engine's backend list for load-time diagnostics. Cargo
//! features alone need not match the engine built by CMake or an installed engine.
//!
//! The speech engine comes from transcribe-cpp-sys as static archives, linked
//! from a manifest that names the libraries they need. In versions 0.4.2
//! through 0.6.0 that manifest names none of the CUDA libraries the CUDA
//! backend calls, so a `--features cuda` build fails to link (undefined
//! `cudaGetDeviceCount`, `cublasCreate_v2`, `cublasLtCreate`, ...).
//! CMake found those libraries when it built the vendored backend; `link_cuda`
//! uses that cache to match ggml-cuda's link choices. Installed engines (`TRANSCRIBE_DIR`) have no build cache to consult.
//! Remove the link workaround once transcribe-cpp lists the libraries itself.

use std::env;
use std::path::{Path, PathBuf};

#[derive(serde::Deserialize)]
struct LinkManifest {
    backends: Vec<String>,
    shared: bool,
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let lib_dir = PathBuf::from(
        env::var_os("DEP_TRANSCRIBE_CPP_LIB_DIR").expect("transcribe-cpp reports no lib_dir"),
    );
    let path = lib_dir.join("transcribe-link.json");
    println!("cargo:rerun-if-changed={}", path.display());
    let manifest: LinkManifest = serde_json::from_slice(
        &std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display())),
    )
    .expect("invalid transcribe-link.json");
    println!(
        "cargo:rustc-env=DIKTAT_BUILT_BACKENDS={}",
        manifest.backends.join(" ")
    );
    println!("cargo:rerun-if-env-changed=TRANSCRIBE_DIR");
    if env::var_os("TRANSCRIBE_DIR").is_none()
        && !manifest.shared
        && manifest.backends.iter().any(|b| b == "cuda")
    {
        link_cuda(&lib_dir);
    }
}

fn link_cuda(lib_dir: &Path) {
    let cache_path = lib_dir
        .parent()
        .expect("lib_dir has a parent")
        .join("build")
        .join("CMakeCache.txt");
    println!("cargo:rerun-if-changed={}", cache_path.display());
    let cache = std::fs::read_to_string(&cache_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", cache_path.display()));
    let cache = CMakeCache(&cache);

    if cache.is_on("GGML_STATIC") {
        panic!("the cuda feature does not support GGML_STATIC (static CUDA libraries)");
    }
    // The CUDA runtime, cuBLAS and cuBLASLt (called directly since 0.6.0)
    // always; the driver for virtual memory management unless
    // GGML_CUDA_NO_VMM; NCCL when CMake found it.
    let mut libraries = vec![
        "CUDA_cudart_LIBRARY",
        "CUDA_cublas_LIBRARY",
        "CUDA_cublasLt_LIBRARY",
    ];
    if !cache.is_on("GGML_CUDA_NO_VMM") {
        libraries.push("CUDA_cuda_driver_LIBRARY");
    }
    for key in libraries {
        match cache.path(key) {
            Some(path) => link(&path),
            None => panic!(
                "CMake found no {key} ({}); is the CUDA toolkit installed?",
                cache_path.display()
            ),
        }
    }
    if cache.is_on("GGML_CUDA_NCCL") {
        if let Some(path) = cache.path("NCCL_LIBRARY") {
            link(&path);
        }
    }
}

/// Entries of a CMakeCache.txt: `NAME:TYPE=VALUE` lines.
struct CMakeCache<'a>(&'a str);

impl CMakeCache<'_> {
    fn value(&self, key: &str) -> Option<&str> {
        self.0.lines().find_map(|line| {
            let (name, rest) = line.split_once(':')?;
            if name != key {
                return None;
            }
            rest.split_once('=').map(|(_, value)| value.trim())
        })
    }

    fn is_on(&self, key: &str) -> bool {
        let value = self.value(key).unwrap_or_default().to_ascii_uppercase();
        matches!(value.as_str(), "ON" | "TRUE" | "YES" | "Y" | "1")
    }

    /// A library CMake found; `None` when it was not found.
    fn path(&self, key: &str) -> Option<PathBuf> {
        self.value(key)
            .filter(|v| !v.is_empty() && !v.ends_with("-NOTFOUND"))
            .map(PathBuf::from)
    }
}

/// Link `/usr/local/cuda/lib64/libcublas.so` as `-lcublas`, searched in its
/// directory. A link argument reaches every linked target of this package
/// (the binary, the tests, the library's own test binary) and follows the
/// static archives that call the library, where a linker that drops unneeded
/// shared libraries (GNU ld with `--as-needed`) keeps it. (The driver may be
/// the toolkit's stub `libcuda.so`, which records the real driver,
/// `libcuda.so.1`, as the library to load at run time.)
fn link(path: &Path) {
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let name = file
        .strip_prefix("lib")
        .and_then(|f| f.split_once(".so"))
        .map(|(name, _)| name)
        .unwrap_or_else(|| panic!("not a shared library: {}", path.display()));
    let dir = path.parent().expect("library path has a directory");
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-arg=-l{name}");
}
