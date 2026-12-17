use super::{validate_output, Fixture, Output, Shape};

fn encode(shape: Shape, matrices: &[f64], vectors: &[f64], indices: &[i64]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for dimension in [shape.l, shape.r, shape.g, shape.rows] {
        bytes.extend_from_slice(&(dimension as u64).to_le_bytes());
    }
    for &value in matrices.iter().chain(vectors) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for &index in indices {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    bytes
}

fn parse_error(bytes: &[u8]) -> String {
    Fixture::from_bytes(bytes)
        .expect_err("fixture must be rejected")
        .to_string()
}

#[test]
fn quick_fixture_uses_24_by_16_matrices() {
    let fixture = Fixture::quick();

    assert_eq!(
        (
            fixture.shape.l,
            fixture.shape.r,
            fixture.shape.g,
            fixture.shape.rows,
        ),
        (24, 16, 32, 64),
    );
    assert_eq!(fixture.vectors.len(), 24 * 64);
    assert_eq!(fixture.reference().y.len(), 16 * 64);
}

#[test]
fn parser_rejects_truncated_header() {
    let error = parse_error(&[0; 31]);
    assert!(error.contains("complete sequence"), "{error}");
}

#[test]
fn parser_rejects_trailing_data() {
    let shape = Shape {
        l: 1,
        r: 1,
        g: 1,
        rows: 1,
    };
    let mut bytes = encode(shape, &[2.0], &[3.0], &[0]);
    bytes.extend_from_slice(&0_u64.to_le_bytes());

    let error = parse_error(&bytes);
    assert!(error.contains("byte length"), "{error}");
}

#[test]
fn parser_rejects_zero_dimension() {
    let shape = Shape {
        l: 0,
        r: 1,
        g: 1,
        rows: 1,
    };
    let bytes = encode(shape, &[], &[], &[0]);

    let error = parse_error(&bytes);
    assert!(error.contains("dimensions must be positive"), "{error}");
}

#[test]
fn parser_rejects_out_of_range_index() {
    let shape = Shape {
        l: 1,
        r: 1,
        g: 1,
        rows: 1,
    };
    let bytes = encode(shape, &[2.0], &[3.0], &[1]);

    let error = parse_error(&bytes);
    assert!(error.contains("outside the matrix stack"), "{error}");
}

#[test]
fn parser_rejects_non_finite_values() {
    let shape = Shape {
        l: 1,
        r: 1,
        g: 1,
        rows: 1,
    };
    let bytes = encode(shape, &[f64::NAN], &[3.0], &[0]);

    let error = parse_error(&bytes);
    assert!(error.contains("non-finite"), "{error}");
}

#[test]
fn validator_rejects_non_finite_actual_expected_and_error() {
    for (actual, expected) in [
        (f64::NAN, 0.0),
        (f64::INFINITY, 0.0),
        (f64::NEG_INFINITY, 0.0),
        (0.0, f64::NAN),
        (0.0, f64::INFINITY),
        (0.0, f64::NEG_INFINITY),
        (f64::MAX, -f64::MAX),
    ] {
        let actual = Output {
            y: vec![actual],
            loss: 0.0,
            gradient: vec![0.0],
        };
        let expected = Output {
            y: vec![expected],
            loss: 0.0,
            gradient: vec![0.0],
        };
        assert!(
            validate_output(&actual, &expected).is_err(),
            "actual={:?}, expected={:?} must be rejected",
            actual.y,
            expected.y
        );
    }
}

#[test]
fn validator_accepts_near_zero_within_absolute_tolerance() {
    let expected = Output {
        y: vec![0.0],
        loss: 0.0,
        gradient: vec![0.0],
    };
    let actual = Output {
        y: vec![5.0e-11],
        loss: 5.0e-11,
        gradient: vec![-5.0e-11],
    };

    assert!(validate_output(&actual, &expected).is_ok());
}
