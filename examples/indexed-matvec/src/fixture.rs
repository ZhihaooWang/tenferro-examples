//! Deterministic inputs and an independent scalar check. See fixture.py for the
//! binary format. Each input is stored in column-major order.

use std::{fs, io, path::Path};

use serde::Serialize;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Shape {
    pub l: usize,
    pub r: usize,
    pub g: usize,
    pub rows: usize,
}

#[derive(Debug)]
pub struct Fixture {
    pub shape: Shape,
    pub matrices: Vec<f64>,
    pub vectors: Vec<f64>,
    pub indices: Vec<i64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Output {
    pub y: Vec<f64>,
    pub loss: f64,
    pub gradient: Vec<f64>,
}

impl Fixture {
    pub fn new(
        shape: Shape,
        matrices: Vec<f64>,
        vectors: Vec<f64>,
        indices: Vec<i64>,
    ) -> Result<Self> {
        if shape.l == 0 || shape.r == 0 || shape.g == 0 || shape.rows == 0 {
            return Err(invalid_data("fixture dimensions must be positive"));
        }
        if matrices.len() != shape.l * shape.r * shape.g {
            return Err(invalid_data("matrix buffer length does not match shape"));
        }
        if vectors.len() != shape.l * shape.rows {
            return Err(invalid_data("vector buffer length does not match shape"));
        }
        if indices.len() != shape.rows {
            return Err(invalid_data("index buffer length does not match shape"));
        }
        if indices
            .iter()
            .any(|&index| index < 0 || index as usize >= shape.g)
        {
            return Err(invalid_data("matrix index is outside the matrix stack"));
        }
        if matrices
            .iter()
            .chain(&vectors)
            .any(|value| !value.is_finite())
        {
            return Err(invalid_data("fixture contains a non-finite value"));
        }
        Ok(Self {
            shape,
            matrices,
            vectors,
            indices,
        })
    }

    pub fn read(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (chunks, remainder) = bytes.as_chunks::<8>();
        if chunks.len() < 4 || !remainder.is_empty() {
            return Err(invalid_data(
                "fixture is not a complete sequence of 64-bit words",
            ));
        }
        let words: Vec<u64> = chunks.iter().copied().map(u64::from_le_bytes).collect();
        let shape = Shape {
            l: usize::try_from(words[0])?,
            r: usize::try_from(words[1])?,
            g: usize::try_from(words[2])?,
            rows: usize::try_from(words[3])?,
        };
        let matrix_len = shape
            .l
            .checked_mul(shape.r)
            .and_then(|size| size.checked_mul(shape.g))
            .ok_or_else(|| invalid_data("matrix shape overflows usize"))?;
        let vector_len = shape
            .l
            .checked_mul(shape.rows)
            .ok_or_else(|| invalid_data("vector shape overflows usize"))?;
        let expected_words = 4_usize
            .checked_add(matrix_len)
            .and_then(|size| size.checked_add(vector_len))
            .and_then(|size| size.checked_add(shape.rows))
            .ok_or_else(|| invalid_data("fixture size overflows usize"))?;
        if words.len() != expected_words {
            return Err(invalid_data(
                "fixture byte length does not match its dimensions",
            ));
        }
        let matrices_start = 4;
        let vectors_start = matrices_start + matrix_len;
        let indices_start = vectors_start + vector_len;
        let matrices = words[matrices_start..vectors_start]
            .iter()
            .copied()
            .map(f64::from_bits)
            .collect();
        let vectors = words[vectors_start..indices_start]
            .iter()
            .copied()
            .map(f64::from_bits)
            .collect();
        let indices = words[indices_start..]
            .iter()
            .copied()
            .map(|word| word as i64)
            .collect();
        Self::new(shape, matrices, vectors, indices)
    }

    pub fn quick() -> Self {
        let shape = Shape {
            l: 24,
            r: 16,
            g: 32,
            rows: 64,
        };
        let mut state = 138_916_u64;
        let mut bounded = |scale: f64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
            scale * (2.0 * unit - 1.0)
        };
        let matrices = (0..shape.l * shape.r * shape.g)
            .map(|_| bounded(0.5))
            .collect();
        let vectors = (0..shape.l * shape.rows).map(|_| bounded(1.0)).collect();
        let indices = (0..shape.rows)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state % shape.g as u64) as i64
            })
            .collect();
        Self::new(shape, matrices, vectors, indices).expect("quick fixture is valid")
    }

    pub fn reference(&self) -> Output {
        let Shape { l, r, rows, .. } = self.shape;
        let mut y = vec![0.0; r * rows];
        let mut gradient = vec![0.0; self.matrices.len()];
        for (b, &index) in self.indices.iter().enumerate() {
            for output in 0..r {
                let matrix_offset = l * (output + index as usize * r);
                // contraction-kernel-ok: independent, untimed scalar check of the AD routes.
                let value = (0..l)
                    .map(|left| self.matrices[matrix_offset + left] * self.vectors[left + l * b])
                    .sum::<f64>();
                y[output + r * b] = value;
                // contraction-kernel-ok: analytic gradient for the independent scalar check.
                for left in 0..l {
                    gradient[matrix_offset + left] += 2.0 * value * self.vectors[left + l * b];
                }
            }
        }
        let loss = y.iter().map(|value| value * value).sum();
        Output { y, loss, gradient }
    }
}

pub fn validate_output(actual: &Output, expected: &Output) -> Result<f64> {
    let mut max_error: f64 = 0.0;
    max_error = max_error.max(validate_values(&actual.y, &expected.y, "output")?);
    max_error = max_error.max(validate_values(&[actual.loss], &[expected.loss], "loss")?);
    max_error = max_error.max(validate_values(
        &actual.gradient,
        &expected.gradient,
        "gradient",
    )?);
    Ok(max_error)
}

fn validate_values(actual: &[f64], expected: &[f64], label: &str) -> Result<f64> {
    if actual.len() != expected.len() {
        return Err(invalid_data(format!(
            "{label} length mismatch: {} != {}",
            actual.len(),
            expected.len()
        )));
    }
    let mut max_error: f64 = 0.0;
    for (position, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        if !actual.is_finite()
            || !expected.is_finite()
            || !error.is_finite()
            || error > 1e-10 + 1e-10 * expected.abs()
        {
            return Err(invalid_data(format!(
                "{label}[{position}] mismatch: {actual} != {expected}"
            )));
        }
        max_error = max_error.max(error);
    }
    Ok(max_error)
}

fn invalid_data(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(io::Error::new(io::ErrorKind::InvalidData, message.into()))
}

#[cfg(test)]
#[path = "fixture/tests.rs"]
mod tests;
