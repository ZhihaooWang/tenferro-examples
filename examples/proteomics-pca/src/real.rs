//! Optional real-data mode using a transparent feature-major f64 container.
use super::*;
use std::io::Read;
use std::time::Instant;

const MAGIC: &[u8; 8] = b"PCAOMICS";
const MAX_CELLS: usize = 20_000_000;

pub(super) fn read_matrix(mut f: impl Read) -> Fallible<(Vec<f64>, usize, usize)> {
    let mut header = [0_u8; 24];
    f.read_exact(&mut header)?;
    if &header[..8] != MAGIC {
        return Err("invalid PCAOMICS magic".into());
    }
    let n = usize::try_from(u64::from_le_bytes(header[8..16].try_into()?))?;
    let p = usize::try_from(u64::from_le_bytes(header[16..24].try_into()?))?;
    let count = n.checked_mul(p).ok_or("matrix size overflow")?;
    if n < 2 || p < n || count > MAX_CELLS {
        return Err("invalid matrix dimensions".into());
    }
    let mut bytes = vec![0; count * 8];
    f.read_exact(&mut bytes)?;
    let mut extra = [0_u8; 1];
    if f.read(&mut extra)? != 0 {
        return Err("unexpected trailing bytes".into());
    }
    let raw: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    if raw.iter().any(|x| !x.is_finite()) {
        return Err("non-finite value in matrix".into());
    }
    Ok((raw, n, p))
}

pub(super) fn run(path: &Path, repeats: usize) -> Fallible<()> {
    if repeats == 0 || repeats > 1000 {
        return Err("REPEATS must be 1..=1000".into());
    }
    let (mut raw, n, p) = read_matrix(std::fs::File::open(path)?)?;
    let report = analyze(raw.clone(), n, p)?;
    // Check finite aggregate metrics, but do not force one method to agree
    // when rank loss is scientifically legitimate.
    let floor = f64::EPSILON * n.max(p) as f64 * norm(&raw);
    center(&mut raw, n);
    let x = TypedTensor::from_vec_col_major(vec![n, p], raw)?;
    let mut engine = CpuEngine::serial();
    let mut svd_times = Vec::new();
    let mut gram_times = Vec::new();
    // Identical time-based priming, outside measurements.
    for s in [true, false] {
        let start = Instant::now();
        while start.elapsed().as_secs_f64() < 2.0 {
            let value = if s {
                svd_modes(&x, n, p, &mut engine, floor)?
            } else {
                gram_modes(&x, n, p, &mut engine, floor, false)?.0
            };
            std::hint::black_box(value);
        }
    }
    // Five warmups for each route, then alternate ordering to reduce drift.
    for i in 0..repeats + 5 {
        for s in if i % 2 == 0 {
            [true, false]
        } else {
            [false, true]
        } {
            let t = Instant::now();
            let value = if s {
                svd_modes(&x, n, p, &mut engine, floor)?
            } else {
                gram_modes(&x, n, p, &mut engine, floor, false)?.0
            };
            std::hint::black_box(value);
            let elapsed = t.elapsed().as_secs_f64() * 1000.;
            if i >= 5 {
                if s {
                    svd_times.push(elapsed)
                } else {
                    gram_times.push(elapsed)
                }
            }
        }
    }
    // Private stdout for cross-runtime validation, not a table committed to the repo.
    for (label, m, recon, ortho, times) in [
        (
            "svd",
            &report.svd,
            report.svd_reconstruction,
            report.svd_orthogonality,
            &svd_times,
        ),
        (
            "gram",
            &report.gram,
            report.gram_reconstruction,
            report.gram_orthogonality,
            &gram_times,
        ),
    ] {
        let leading = &m.left[..n * m.rank.min(5)];
        if !recon.is_finite() || !ortho.is_finite() {
            return Err("non-finite validation metric".into());
        }
        println!("{{\"backend\":\"tenferro\",\"route\":\"{label}\",\"n\":{n},\"p\":{p},\"rank\":{},\"cutoff\":{},\"singular\":{:?},\"leading_left_colmajor\":{:?},\"reconstruction\":{},\"orthogonality\":{},\"times_ms\":{:?}}}",
            m.rank,m.cutoff,m.singular,leading,recon,ortho,times);
    }
    Ok(())
}
