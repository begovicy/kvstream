use kvstream::Cache;
fn main() {
    // Deterministic, exactly representable binary fractions.
    let d = 16;
    let n = 257;
    let k: Vec<f32> = (0..n * d)
        .map(|i| ((i * 73 % 251) as f32 - 125.) / 32.)
        .collect();
    let v: Vec<f32> = (0..n * d)
        .map(|i| ((i * 41 % 239) as f32 - 119.) / 64.)
        .collect();
    let q: Vec<f32> = (0..d).map(|i| ((i * 19 % 31) as f32 - 15.) / 16.).collect();
    let quant = Cache::quantized(d, &k, &v).unwrap();
    let dense = Cache::dense(d, k, v).unwrap();
    println!("kind,index,value");
    for (kind, cache) in [("dense", dense), ("int8", quant)] {
        for (i, x) in cache.attend(&q, 13..249, 31).unwrap().iter().enumerate() {
            println!("{kind},{i},{x:.17e}");
        }
    }
}
