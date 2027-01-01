use super::*;

#[test]
fn centered_repeated_spectrum() -> Fallible<()> {
    let s = [8.0, 4.0, 4.0];
    let r = analyze(fixture(s), N, P)?;
    check(&r, s, (3, 3), TOL)?;
    assert!(relative_error(&r.svd_variance, &[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 0.0]) < TOL);
    // Only the entire tied pair is identifiable, not its individual vectors.
    assert!(subspace_residual(&r.svd.left[N..3 * N], &r.gram.left[N..3 * N], N) < TOL);
    assert!(subspace_residual(&r.svd.right[P..3 * P], &r.gram.right[P..3 * P], P) < TOL);
    Ok(())
}

#[test]
fn weak_mode_is_detectable_by_svd_but_not_gram() -> Fallible<()> {
    let s = [8.0, 4.0, 1e-8];
    let r = analyze(fixture(s), N, P)?;
    check(&r, s, (3, 2), 2e-9)?;
    assert!((r.svd.singular[2] / s[2] - 1.0).abs() < 1e-5);
    assert!(r.svd.singular[2] > r.svd.cutoff);
    assert!(r.svd.singular[2] < r.gram.cutoff);
    let discarded_fraction = s[2] / norm(&s);
    assert!((r.gram_reconstruction - discarded_fraction).abs() < TOL);
    Ok(())
}

#[test]
fn constant_columns_have_zero_rank_without_division() -> Fallible<()> {
    let s = [0.0; 3];
    let r = analyze(fixture(s), N, P)?;
    check(&r, s, (0, 0), TOL)?;
    assert_eq!(r.svd_variance, vec![0.0; N]);
    assert!(r.gram.right.is_empty());
    Ok(())
}

#[test]
fn invalid_shape_and_nonfinite_data_are_rejected() {
    assert!(analyze(vec![0.0; 3], 2, 2).is_err());
    assert!(analyze(vec![0.0; 6], 3, 2).is_err());
    assert!(analyze(vec![0.0; 2], 1, 2).is_err());
    let mut values = fixture([8.0, 4.0, 4.0]);
    values[0] = f64::NAN;
    assert!(analyze(values, N, P).is_err());
    assert!(analyze(vec![f64::MAX; 4], 2, 2).is_err());
}

#[test]
fn nondyadic_constant_offset_is_exactly_centered() -> Fallible<()> {
    let n = 10;
    let p = 16;
    let raw = (0..p)
        .flat_map(|j| std::iter::repeat_n(15.1 + j as f64 / 7.3, n))
        .collect();
    let r = analyze(raw, n, p)?;
    assert_eq!((r.svd.rank, r.gram.rank), (0, 0));
    Ok(())
}

#[test]
fn real_matrix_reader_checks_header_and_size() -> Fallible<()> {
    let mut raw = b"PCAOMICS".to_vec();
    raw.extend(2u64.to_le_bytes());
    raw.extend(2u64.to_le_bytes());
    for a in [1f64, 2., 3., 4.] {
        raw.extend(a.to_le_bytes());
    }
    let (x, n, p) = real::read_matrix(raw.as_slice())?;
    assert_eq!((n, p, x), (2, 2, vec![1., 2., 3., 4.]));
    assert!(real::read_matrix(&raw[..raw.len() - 1]).is_err());
    raw.push(0);
    assert!(real::read_matrix(raw.as_slice()).is_err());
    Ok(())
}

#[test]
fn nondyadic_offsets_preserve_rank_one_signal() -> Fallible<()> {
    let n = 10;
    let p = 16;
    let raw: Vec<f64> = (0..p)
        .flat_map(|j| {
            (0..n)
                .map(move |i| 15.1 + j as f64 / 1.1 + ((i as f64) - 4.5) * (j as f64 + 1.0) / 777.3)
        })
        .collect();
    let r = analyze(raw, n, p)?;
    assert_eq!((r.svd.rank, r.gram.rank), (1, 1));
    assert!(r.svd_reconstruction < 1e-11);
    assert!(r.gram_reconstruction < 1e-11);
    assert!(r.svd.singular[1] <= r.svd.cutoff);
    Ok(())
}
