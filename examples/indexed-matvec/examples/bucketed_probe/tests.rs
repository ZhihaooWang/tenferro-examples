use super::{validate_output, Fixture, Route, Runner, Shape};

#[test]
fn skewed_case_with_an_unused_matrix_matches_the_scalar_oracle() {
    let shape = Shape {
        l: 2,
        r: 2,
        g: 4,
        rows: 8,
    };
    let fixture = Fixture::new(
        shape,
        (0..16).map(|i| (f64::from(i) - 7.0) / 16.0).collect(),
        (0..16).map(|i| (7.0 - f64::from(i)) / 8.0).collect(),
        vec![3, 0, 2, 3, 0, 3, 3, 0],
    )
    .unwrap();
    let output = Runner::new(&fixture)
        .unwrap()
        .run(Route::Bucketed, None, true)
        .unwrap()
        .1
        .unwrap();
    validate_output(&output, &fixture.reference()).unwrap();
    assert_eq!(&output.gradient[4..8], &[0.0; 4]);
}
