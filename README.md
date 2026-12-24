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

The streaming implementations are **slower** than the dense reference at the largest tested context. This is a memory tradeoff, not a speedup claim. The payload calculation does not measure process RSS or peak allocation during cache construction. No trained model integration, GPU kernel, production throughput, model quality retention or novelty claim.

## Architecture

For a block with scores s and values v, maintain its maximum m, denominator l = sum(exp(s-m)), and numerator z = sum(exp(s-m)*v). Merge two blocks by rescaling both to their shared maximum. The final attention result is z/l. Streaming therefore needs no length-n score vector. Quantized keys and values have separate positive scales per row and are consumed without materializing a dequantized cache.

[Mathematical details, benchmark protocol and limitations](docs/method.md).

MIT license.
