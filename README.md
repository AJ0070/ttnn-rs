# ttnn-rs: Rust bindings to TT-NN with Candle interop (prototype)

Runs TT-NN ops on a Tenstorrent Wormhole or Blackhole card from Rust, with no Python in the process.

```
shim/          C ABI over the TT-NN C++ library (ttrs_* functions, exceptions -> ttrs_last_error)
  tt_shim.h      the ABI
  tt_shim.cpp    implementation (device, host<->device tensors, ~30 ops)
  build_shim.sh  builds libttrs_shim.so against an existing tt-metal build tree
ttnn/          Rust crate: safe Device/Tensor API, Candle conversions (feature "candle")
  build.rs       runs build_shim.sh with $TT_METAL_HOME, links libttrs_shim.so
  src/sys.rs     extern "C" declarations
  src/lib.rs     Device, Tensor, DType, Layout, ops, candle_interop::{to_tt, to_candle, ids_to_tt}
  examples/
    open.rs      open the card, upload, add, download
    smoke.rs     16 ops vs Candle CPU (PCC + max abs error)
    bert.rs      BERT encoder (real HF safetensors or random) vs candle-transformers BertModel
    qwen2.rs     Qwen2.5 greedy generation vs candle-transformers qwen2::Model, token by token (no cache)
    qwen2_decode.rs  Qwen2.5 prefill + KV-cache decode (paged_update_cache, sdpa_decode) vs candle
```

Build and run (Linux host with a Tenstorrent card and a tt-metal build at ~/tt-metal):

```
cd ttnn && cargo build --release --examples
export TT_METAL_HOME=$HOME/tt-metal TT_METAL_RUNTIME_ROOT=$HOME/tt-metal
./target/release/examples/smoke
BERT_CONFIG=.../config.json BERT_SAFETENSORS=.../model.safetensors TT_BERT_SDPA=1 ./target/release/examples/bert 8 128 12 20
./target/release/examples/qwen2 ~/hf/qwen25-05b <prompt ids> 32
./target/release/examples/qwen2_decode ~/hf/qwen25-05b <prompt ids> 32
```

Results: see [results/RESULTS.md](results/RESULTS.md).

Notes found while building it:
- The installed TT-NN CMake package does not configure from outside the tree at b0001c82eb5
  (build-tree config includes missing Metalium.cmake / TT-NN.cmake; the lib/cmake config then fails on
  nlohmann_json). build_shim.sh therefore reuses the in-tree example's exact compile flags.
- A C ABI must not use a `tt_` prefix: UMD's PCIe enumeration calls a global C symbol `tt_device_open`
  (tt-kmd-lib), so an exported `tt_device_open` is interposed and deadlocks MetalContext::instance().
- Candle 0.4.1 is used because the tested toolchain is rustc 1.75 (newer Candle needs 1.80+).
