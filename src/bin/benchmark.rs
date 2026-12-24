use kvstream::Cache;
use std::hint::black_box;
use std::time::Instant;

fn sample(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*seed >> 40) as f32) / 16777216.0 - 0.5) * 2.0
}
fn median(mut f: impl FnMut() -> Vec<f64>) -> f64 {
    black_box(f());
    let mut times = Vec::new();
    for _ in 0..7 {
        let start = Instant::now();
        black_box(f());
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    times[3]
}
fn errors(a: &[f64], b: &[f64]) -> (f64, f64) {
    let max = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    let rms = (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
    (max, rms)
}
fn main() {
    println!("tokens,dim,seed,dense_bytes,int8_bytes,reference_ms,stream_ms,int8_ms,stream_max_error,int8_max_error,int8_rmse,stream_aux_payload_bytes,reference_aux_payload_bytes");
    let d = 64;
    for n in [1024, 8192, 32768, 65536] {
        for initial_seed in [2026_u64, 2027, 2028] {
            let mut seed = initial_seed;
            let k: Vec<f32> = (0..n * d).map(|_| sample(&mut seed)).collect();
            let v: Vec<f32> = (0..n * d).map(|_| sample(&mut seed)).collect();
            let q: Vec<f32> = (0..d).map(|_| sample(&mut seed)).collect();
            let quant = Cache::quantized(d, &k, &v).unwrap();
            let dense = Cache::dense(d, k, v).unwrap();
            let r = dense.reference(&q, 0..n).unwrap();
            let s = dense.attend(&q, 0..n, 256).unwrap();
            let t = quant.attend(&q, 0..n, 256).unwrap();
            let (se, _) = errors(&s, &r);
            let (qe, qr) = errors(&t, &r);
            assert!(se < 1e-10, "Dense streaming mismatch");
            let a = median(|| dense.reference(black_box(&q), 0..n).unwrap());
            let b = median(|| dense.attend(black_box(&q), 0..n, 256).unwrap());
            let c = median(|| quant.attend(black_box(&q), 0..n, 256).unwrap());
            // Peak initialized heap payload, excluding query/cache/result allocator overhead.
            // Two partial vectors coexist while merging; reference holds scores and output.
            println!("{n},{d},{initial_seed},{},{},{a:.6},{b:.6},{c:.6},{se:.12e},{qe:.12e},{qr:.12e},{},{}",dense.payload_bytes(),quant.payload_bytes(),2*d*8,(n+d)*8);
        }
    }
}
