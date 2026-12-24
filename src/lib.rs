//! Single-query scaled dot-product attention over a dense or rowwise int8 KV cache.
//! CPU research implementation; no unsafe code or third-party runtime dependencies.
#![forbid(unsafe_code)]
use std::ops::Range;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    NonFinite,
    Empty,
    Bounds,
    Overflow,
}

type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
enum Storage {
    F32 {
        keys: Vec<f32>,
        values: Vec<f32>,
    },
    I8 {
        keys: Vec<i8>,
        values: Vec<i8>,
        ks: Vec<f32>,
        vs: Vec<f32>,
    },
}
#[derive(Debug)]
pub struct Cache {
    dim: usize,
    len: usize,
    storage: Storage,
}

fn validate(d: usize, k: &[f32], v: &[f32]) -> Result<usize> {
    if d == 0 || d > 4096 || k.len() != v.len() || !k.len().is_multiple_of(d) {
        return Err(Error::Shape);
    }
    if k.is_empty() {
        return Err(Error::Empty);
    }
    if k.iter().chain(v).any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(k.len() / d)
}
fn quantize(x: &[f32], d: usize) -> (Vec<i8>, Vec<f32>) {
    let mut codes = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / d);
    for row in x.chunks_exact(d) {
        let max = row.iter().fold(0_f32, |m, x| m.max(x.abs()));
        // Keep nonzero scale even for subnormal f32 inputs.
        let scale = if max == 0.0 {
            1.0
        } else {
            (max / 127.0).max(f32::from_bits(1))
        };
        scales.push(scale);
        codes.extend(
            row.iter()
                .map(|v| (v / scale).round().clamp(-127., 127.) as i8),
        );
    }
    (codes, scales)
}

impl Cache {
    pub fn dense(dim: usize, keys: Vec<f32>, values: Vec<f32>) -> Result<Self> {
        let len = validate(dim, &keys, &values)?;
        Ok(Self {
            dim,
            len,
            storage: Storage::F32 { keys, values },
        })
    }
    pub fn quantized(dim: usize, keys: &[f32], values: &[f32]) -> Result<Self> {
        let len = validate(dim, keys, values)?;
        let (keys, ks) = quantize(keys, dim);
        let (values, vs) = quantize(values, dim);
        Ok(Self {
            dim,
            len,
            storage: Storage::I8 {
                keys,
                values,
                ks,
                vs,
            },
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// Initialized payload bytes only; excludes allocator capacity and metadata.
    pub fn payload_bytes(&self) -> usize {
        match &self.storage {
            Storage::F32 { keys, values } => 4 * (keys.len() + values.len()),
            Storage::I8 {
                keys,
                values,
                ks,
                vs,
            } => keys.len() + values.len() + 4 * (ks.len() + vs.len()),
        }
    }
    fn check(&self, q: &[f32], range: &Range<usize>) -> Result<()> {
        if q.len() != self.dim {
            return Err(Error::Shape);
        }
        if q.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        if range.start > range.end || range.end > self.len {
            return Err(Error::Bounds);
        }
        Ok(())
    }
    fn score(&self, q: &[f32], i: usize) -> f64 {
        let a = i * self.dim;
        let b = a + self.dim;
        let dot: f64 = match &self.storage {
            Storage::F32 { keys, .. } => q
                .iter()
                .zip(&keys[a..b])
                .map(|(&x, &y)| x as f64 * y as f64)
                .sum(),
            Storage::I8 { keys, ks, .. } => {
                q.iter()
                    .zip(&keys[a..b])
                    .map(|(&x, &y)| x as f64 * y as f64)
                    .sum::<f64>()
                    * ks[i] as f64
            }
        };
        dot / (self.dim as f64).sqrt()
    }
    fn add_value(&self, i: usize, weight: f64, output: &mut [f64]) {
        let a = i * self.dim;
        let b = a + self.dim;
        match &self.storage {
            Storage::F32 { values, .. } => output
                .iter_mut()
                .zip(&values[a..b])
                .for_each(|(o, &v)| *o += weight * v as f64),
            Storage::I8 { values, vs, .. } => {
                let w = weight * vs[i] as f64;
                output
                    .iter_mut()
                    .zip(&values[a..b])
                    .for_each(|(o, &v)| *o += w * v as f64);
            }
        }
    }
    /// Stable materialized-score reference; O(n+d) auxiliary storage.
    pub fn reference(&self, q: &[f32], range: Range<usize>) -> Result<Vec<f64>> {
        self.check(q, &range)?;
        if range.is_empty() {
            return Err(Error::Empty);
        }
        let scores: Vec<f64> = range.clone().map(|i| self.score(q, i)).collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut out = vec![0.; self.dim];
        let mut sum = 0.;
        for (i, s) in range.zip(scores) {
            let w = (s - max).exp();
            sum += w;
            self.add_value(i, w, &mut out);
        }
        for o in &mut out {
            *o /= sum;
        }
        Ok(out)
    }
    /// Compute mergeable sufficient statistics for a contiguous token range.
    pub fn partial(&self, q: &[f32], range: Range<usize>) -> Result<Partial> {
        self.check(q, &range)?;
        let mut p = Partial::empty(self.dim);
        for i in range {
            let s = self.score(q, i);
            let next = p.max.max(s);
            let old = if p.sum == 0. {
                0.
            } else {
                (p.max - next).exp()
            };
            let new = (s - next).exp();
            p.sum = p.sum * old + new;
            if old != 1. {
                for x in &mut p.weighted {
                    *x *= old;
                }
            }
            self.add_value(i, new, &mut p.weighted);
            p.max = next;
        }
        Ok(p)
    }
    /// Fixed block partition, merge in ascending order; O(d) auxiliary storage.
    pub fn attend(&self, q: &[f32], range: Range<usize>, block: usize) -> Result<Vec<f64>> {
        self.check(q, &range)?;
        if block == 0 {
            return Err(Error::Bounds);
        }
        let mut state = Partial::empty(self.dim);
        let mut start = range.start;
        while start < range.end {
            let end = start.saturating_add(block).min(range.end);
            state.merge(self.partial(q, start..end)?)?;
            start = end;
        }
        state.finish()
    }
}

/// Internal statistics; merge only disjoint token ranges of the same query/cache.
/// Private fields preserve numerical invariants, not provenance of ranges.
#[derive(Debug, Clone)]
pub struct Partial {
    max: f64,
    sum: f64,
    weighted: Vec<f64>,
}
impl Partial {
    fn empty(d: usize) -> Self {
        Self {
            max: f64::NEG_INFINITY,
            sum: 0.,
            weighted: vec![0.; d],
        }
    }
    pub fn merge(&mut self, other: Self) -> Result<()> {
        if self.weighted.len() != other.weighted.len() {
            return Err(Error::Shape);
        }
        if other.sum == 0. {
            return Ok(());
        }
        if self.sum == 0. {
            *self = other;
            return Ok(());
        }
        let m = self.max.max(other.max);
        let a = (self.max - m).exp();
        let b = (other.max - m).exp();
        let sum = a * self.sum + b * other.sum;
        if !sum.is_finite() {
            return Err(Error::Overflow);
        }
        for (x, y) in self.weighted.iter_mut().zip(other.weighted) {
            *x = a * *x + b * y;
        }
        self.max = m;
        self.sum = sum;
        Ok(())
    }
    pub fn finish(mut self) -> Result<Vec<f64>> {
        if self.sum == 0. {
            return Err(Error::Empty);
        }
        for x in &mut self.weighted {
            *x /= self.sum;
        }
        if self.weighted.iter().any(|x| !x.is_finite()) {
            return Err(Error::Overflow);
        }
        Ok(self.weighted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn close(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol * (1. + y.abs()), "{x} vs {y}");
        }
    }
    #[test]
    fn analytic_equal_weights() {
        let c = Cache::dense(2, vec![1., 0., 1., 0.], vec![2., 4., 4., 6.]).unwrap();
        close(&c.attend(&[1., 0.], 0..2, 1).unwrap(), &[3., 5.], 1e-14);
    }
    #[test]
    fn independent_analytic_softmax() {
        let c = Cache::dense(1, vec![0., 1.], vec![0., 1.]).unwrap();
        close(
            &c.attend(&[1.], 0..2, 1).unwrap(),
            &[1. / (1. + (-1_f64).exp())],
            1e-14,
        );
    }
    #[test]
    fn extreme_logits() {
        let c = Cache::dense(1, vec![-1e30, 1e30, 0.], vec![2., 9., 4.]).unwrap();
        assert_eq!(c.attend(&[1e30], 0..3, 2).unwrap(), vec![9.]);
    }
    #[test]
    fn partitions_and_mask() {
        let d = 7;
        let n = 103;
        let k = (0..n * d)
            .map(|i| ((i * 71 % 97) as f32 - 48.) / 11.)
            .collect::<Vec<_>>();
        let v = (0..n * d)
            .map(|i| ((i * 37 % 89) as f32 - 44.) / 13.)
            .collect::<Vec<_>>();
        let q = vec![0.5; d];
        for c in [
            Cache::quantized(d, &k, &v).unwrap(),
            Cache::dense(d, k, v).unwrap(),
        ] {
            let refv = c.reference(&q, 3..91).unwrap();
            for block in [1, 3, 16, 64, 1000] {
                close(&c.attend(&q, 3..91, block).unwrap(), &refv, 1e-12);
            }
            let mut p = c.partial(&q, 40..91).unwrap();
            p.merge(c.partial(&q, 3..40).unwrap()).unwrap();
            close(&p.finish().unwrap(), &refv, 1e-12);
        }
    }
    #[test]
    fn quantization_and_zero_rows() {
        let k = vec![0., 0., 1., -1.];
        let v = vec![0., 0., 2., -2.];
        let c = Cache::quantized(2, &k, &v).unwrap();
        let r = Cache::dense(2, k, v).unwrap();
        close(
            &c.attend(&[0.5, -0.5], 0..2, 2).unwrap(),
            &r.reference(&[0.5, -0.5], 0..2).unwrap(),
            1e-6,
        );
        assert_eq!(c.payload_bytes(), 24);
    }
    #[test]
    fn subnormal_scale() {
        let t = f32::from_bits(1);
        let c = Cache::quantized(1, &[t], &[t]).unwrap();
        assert_eq!(c.attend(&[1.], 0..1, 1).unwrap(), vec![t as f64]);
    }
    #[test]
    fn invalid_inputs() {
        assert_eq!(
            Cache::dense(0, vec![1.], vec![1.]).unwrap_err(),
            Error::Shape
        );
        assert_eq!(
            Cache::dense(1, vec![f32::NAN], vec![0.]).unwrap_err(),
            Error::NonFinite
        );
        let c = Cache::dense(1, vec![1.], vec![1.]).unwrap();
        assert_eq!(c.attend(&[1.], 0..2, 1).unwrap_err(), Error::Bounds);
        assert_eq!(c.attend(&[1.], 0..0, 1).unwrap_err(), Error::Empty);
        assert_eq!(c.attend(&[1.], 0..1, 0).unwrap_err(), Error::Bounds);
        assert_eq!(
            c.attend(&[f32::INFINITY], 0..1, 1).unwrap_err(),
            Error::NonFinite
        );
    }
}
