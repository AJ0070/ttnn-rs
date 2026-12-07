// Builds the C ABI shim (../shim) against the tt-metal build tree at $TT_METAL_HOME and links it.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let tt = env::var("TT_METAL_HOME").unwrap_or_else(|_| format!("{}/tt-metal", env::var("HOME").unwrap()));
    let shim = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../shim");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("shim");
    let st = Command::new("bash")
        .arg(shim.join("build_shim.sh"))
        .arg(&out)
        .env("TT_METAL_HOME", &tt)
        .status()
        .expect("run build_shim.sh");
    assert!(st.success(), "building libttrs_shim.so failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=dylib=ttrs_shim");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out.display());
    println!("cargo:rerun-if-changed={}", shim.join("tt_shim.cpp").display());
    println!("cargo:rerun-if-changed={}", shim.join("tt_shim.h").display());
    println!("cargo:rerun-if-env-changed=TT_METAL_HOME");
}
