# Numerical and benchmark protocol

## Scope

One query, one head, contiguous token range, equal key/value dimensions. Inputs are finite f32; scores, accumulation and output use f64. The cache is immutable. This is not a complete transformer runtime or a GPU implementation.

For scores s_i = dot(q,k_i)/sqrt(d), attention equals the softmax-weighted sum of value rows. For a token subset, represent the result before normalization as (m,l,z), with m = max(s_i), l = sum(exp(s_i-m)), and z = sum(exp(s_i-m) v_i). The empty subset is the identity. For two disjoint subsets of the same query/cache, let M = max(m_a,m_b). Then l = exp(m_a-M) l_a + exp(m_b-M) l_b; z follows the same rescaling. This is associative in exact arithmetic; floating-point merge order changes rounding. The public partial API requires callers to ensure disjoint ranges from the same cache/query.

For each key or value row, choose max(abs(x))/127, with a positive representable floor and a special zero-row scale. Round and clip to signed codes in [-127,127]. Reconstruct implicitly by multiplying the accumulated code products by the row scale. INT8 quantization is lossy.

For n rows and dimension d, initialized dense cache payload is 8nd bytes, quantized payload is 2nd+8n bytes. Streaming auxiliary vector payload is at most 16d bytes during merging, versus 8(n+d) bytes for the materialized reference. These count initialized vector elements, not allocator overhead, input tensors, transient construction memory, or total resident memory.

## Reproduction

```sh
cargo fmt --check
cargo clippy --offline --all-targets -- -D warnings
cargo test --offline --release
cargo run --offline --release --bin benchmark > benchmark-rerun.csv
python tools/render.py
```

The render script uses the committed CSV, Pillow and FFmpeg. To regenerate figures from a different run, replace docs/benchmark.csv intentionally. The recorded CPU is Intel Core i7-13620H, Windows, Rust 1.100.0. Benchmarks use one process/thread, synthetic uniform bounded f32 values from a deterministic integer generator, 64-dimensional rows, contexts 1,024 / 8,192 / 32,768 / 65,536 and seeds 2026–2028. Each algorithm is warmed once and timed seven times; each row records the median. Cache construction is excluded. Timing order is fixed; operating system scheduling, thermal state and frequency are uncontrolled. The per-context plotted latency is the median across the three recorded medians.

Tests include analytic softmax, extreme logits, partition/merge equivalence, contiguous masking, zero/subnormal rows and invalid input. Reference and streaming paths share scoring/storage code; these tests are not a fully independent numerical oracle. See also the separately implemented NumPy cross-check when available.

The method is established, not claimed as a new research discovery. The benchmark is not representative of trained-model activations or end-to-end generation. No GPU execution or throughput advantage is asserted.

Background: [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867); [FlashAttention](https://arxiv.org/abs/2205.14135). This CPU implementation is not FlashAttention's tiled GPU kernel.
