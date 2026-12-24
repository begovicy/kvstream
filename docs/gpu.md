# WebGPU attention workbench

A separate FP32 backend executes single-query, single-head scaled dot-product attention with dimension 64 on WebGPU. The Rust dense and INT8 CPU implementations remain unchanged.

## Launch

From a trusted checkout, serve only the web directory on loopback:

    python -m http.server 8765 --bind 127.0.0.1 --directory web

Open http://127.0.0.1:8765. A compatible WebGPU-enabled browser and adapter are required. No browser security flags, accounts, dependencies from a CDN, or remote API calls are needed. Select a context length and seed, run the experiment, and export its measured JSON. Changing settings invalidates the previous result.

## Compute design

The first shader dispatch assigns 256 tokens to each 64-invocation workgroup. Invocations calculate scores and reduce their maximum and exponential denominator using workgroup barriers. Each invocation then accumulates one of the 64 weighted output coordinates. Each tile writes 66 floats: maximum, denominator and weighted numerator vector. A second dispatch merges tile records using their shared maximum and normalizes the numerator. Partial tiles are masked. No full length-n score vector is materialized in global storage.

At 65,536 tokens the global tile-record buffer uses 66 KiB, compared with 256 KiB for a hypothetical FP32 score vector. This is explicit intermediate buffer accounting only; it excludes input, query, output, workgroup scratch, staging and driver memory. GPU KV storage is FP32, not INT8. Inputs are bounded finite Float32Arrays, context 1–65,536, head dimension fixed at 64.

## Measured results

Recorded on the NVIDIA Blackwell non-fallback adapter exposed by Chrome on the local Windows laptop (RTX 5060 Laptop GPU present). Six contexts, fixed synthetic seed 2026. Each backend is warmed once, then measured seven times; the median is reported. WebGPU timings include command submission and mapped output readback, but exclude initial pipeline compilation, allocation and upload. CPU timings use a separate double-precision JavaScript reference. Timer resolution is browser-dependent, including zero-duration readings for very small work. This is not a controlled comparison against optimized Rust or CUDA, and does not establish end-to-end model speed.

| Tokens | JS reference (ms) | GPU dispatch + readback (ms) | Maximum absolute error |
| ---: | ---: | ---: | ---: |
| 1 | 0.0 | 3.0 | 0 |
| 257 | 0.1 | 3.1 | 4.60e-8 |
| 1,024 | 0.4 | 3.1 | 2.01e-8 |
| 8,192 | 3.0 | 2.7 | 6.36e-9 |
| 32,768 | 13.6 | 3.2 | 6.60e-9 |
| 65,536 | 32.8 | 3.3 | 4.27e-9 |

[Raw benchmark evidence](gpu-benchmark.json). UI screenshots are from additional measured runs, so latency values can differ from the tabulated run. The shader's FP32 outputs match the FP64 reference within the declared 2e-5 absolute error tolerance on all tested cases.

## Reproduce and test

    python -m pip install playwright
    python tools/test_gpu.py
    cargo test --offline --release
    cargo clippy --offline --all-targets -- -D warnings

The browser test uses installed Google Chrome and FFmpeg on PATH. It checks one-token and partial-tile contexts, full contexts, repeated numerical agreement, JSON download, invalid seed handling, stale-result invalidation, mobile width and uncaught page errors. It produces the actual screenshots and a 32-frame GIF/MP4 from runs of the UI. It requires working WebGPU hardware; there is no silent CPU fallback.

![Measured WebGPU workbench](gpu-workbench.png)

[Mobile screenshot](gpu-mobile.png) · [GIF](gpu-workbench.gif) · [MP4](gpu-workbench.mp4)

Limitations: synthetic single-head workloads only; no trained model, GPU quantized cache, multihead batching, GPU-only timestamp measurement, production-serving integration or external validation. The browser kernel is not a CUDA or FlashAttention implementation.

Reference: [W3C WebGPU Shading Language](https://www.w3.org/TR/WGSL/), [MDN WebGPU API](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API).
