# KVSTREAM

**Memory-bounded attention experiments in Rust.**

A CPU research implementation of single-query scaled dot-product attention, with mergeable online softmax statistics and symmetric per-token INT8 key/value storage. No unsafe Rust or third-party runtime dependencies.

![Recorded benchmark visualization](docs/benchmark.png)

[Animated benchmark](docs/benchmark.gif) · [MP4](docs/benchmark.mp4) · [Raw CSV](docs/benchmark.csv) · [Methods and limitations](docs/method.md)

## Run

Rust 1.87 or newer.

```sh
cargo test --offline --release
cargo clippy --offline --all-targets -- -D warnings
cargo run --offline --release --bin benchmark
```

```rust
use kvstream::Cache;
let cache = Cache::dense(
    2,
    vec![1., 0., 1., 0.],
    vec![2., 4., 4., 6.],
).unwrap();
let output = cache.attend(&[1., 0.], 0..2, 256).unwrap();
assert_eq!(output, vec![3., 5.]);
```

## Recorded results

Single attention query, head dimension 64, 65,536 synthetic key/value rows; three fixed seeds on an Intel Core i7-13620H laptop CPU.

| Metric | Dense reference | Dense streaming | INT8 streaming |
| --- | ---: | ---: | ---: |
| KV payload | 32 MiB | 32 MiB | 8.5 MiB |
| Auxiliary initialized vector payload | 512.5 KiB | 1 KiB | 1 KiB |
| Median of three per-seed median latencies | 10.085 ms | 13.653 ms | 15.147 ms |

Quantized KV payload is 73.4375% smaller, including per-row scales. Across all twelve benchmark cases, dense streaming differs from the dense reference by at most 1.30e-16 absolute output component error. INT8 maximum component error is at most 1.98e-4 on these bounded synthetic inputs.

The streaming implementations are **slower** than the dense reference at the largest tested context. This is a memory tradeoff, not a speedup claim. The payload calculation does not measure process RSS or peak allocation during cache construction. This CPU experiment does not establish trained-model quality, GPU performance, production throughput or novelty. See the separate WebGPU experiment below.

## Architecture

For a block with scores s and values v, maintain its maximum m, denominator l = sum(exp(s-m)), and numerator z = sum(exp(s-m)*v). Merge two blocks by rescaling both to their shared maximum. The final attention result is z/l. Streaming therefore needs no length-n score vector. Quantized keys and values have separate positive scales per row and are consumed without materializing a dequantized cache.

[Mathematical details, benchmark protocol and limitations](docs/method.md).

MIT license.

## Hardware-backed WebGPU compute workbench

The separate browser backend runs a two-dispatch FP32 attention kernel on a real WebGPU adapter, validates against a double-precision JavaScript reference and exports measurements. On the local non-fallback NVIDIA Blackwell adapter at 65,536 tokens, the recorded medians were 32.8 ms for the JavaScript reference and 3.3 ms for GPU dispatch plus readback, excluding setup/upload. Maximum output component error was 4.27e-9. These timings are not comparisons against the Rust implementation or end-to-end model inference.

![Actual running GPU experiment](docs/gpu-workbench.png)

[Launch instructions, benchmark method and limits](docs/gpu.md) · [Raw results](docs/gpu-benchmark.json) · [GIF](docs/gpu-workbench.gif) · [MP4](docs/gpu-workbench.mp4)
