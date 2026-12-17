use super::{timing_boundaries, CommonInputs, GroupedInputs, Route, Runner, Tensor};
use crate::fixture::{validate_output, Fixture, Shape};

#[test]
fn repeated_index_matches_exact_gradient() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let x = [1.0, 2.0, -1.0, 3.0, 2.0, -1.0];
    let indices = [1, 0, 1];
    let expected_y = [17.0, 23.0, 5.0, 9.0, 4.0, 6.0];
    let expected_loss = 976.0;
    let expected_gradient = [-10.0, 30.0, -18.0, 54.0, 50.0, 60.0, 70.0, 80.0];

    let fixture = Fixture::new(
        Shape {
            l: 2,
            r: 2,
            g: 2,
            rows: 3,
        },
        a.to_vec(),
        x.to_vec(),
        indices.to_vec(),
    )
    .expect("exact fixture is valid");
    let common = CommonInputs::new(&fixture).expect("common inputs are prepared");
    let grouped = GroupedInputs::new(&fixture).expect("grouped inputs are prepared");

    assert_eq!(Route::ALL.len(), 4);
    for route in Route::ALL {
        let mut runner = Runner::new().expect("runner is constructed");
        let (_, actual) = runner
            .run_checked(route, &fixture, &common, &grouped)
            .expect("workload succeeds");
        assert_eq!(actual.y, expected_y, "{route:?} output");
        assert_eq!(actual.loss, expected_loss, "{route:?} loss");
        assert_eq!(actual.gradient, expected_gradient, "{route:?} gradient");
    }
}

#[test]
fn prepared_reads_current_vectors() {
    let mut fixture = Fixture::quick();
    let mut common = CommonInputs::new(&fixture).expect("common inputs are prepared");
    let mut runner = Runner::new().expect("runner is constructed");

    for value in [1.0, -3.0] {
        fixture.vectors[0] = value;
        common.vectors = Tensor::from_vec_col_major(
            [fixture.shape.l, fixture.shape.rows],
            fixture.vectors.clone(),
        )
        .expect("updated vectors are valid");
        let grouped = GroupedInputs::new(&fixture).expect("grouped inputs are prepared");
        let (_, actual) = runner
            .run_checked(Route::Prepared, &fixture, &common, &grouped)
            .expect("prepared execution succeeds");
        validate_output(&actual, &fixture.reference())
            .expect("prepared execution uses current vectors");
    }
}

#[test]
fn timing_metadata_declares_compute_only_boundaries() {
    let boundaries = timing_boundaries();

    assert!(boundaries.setup_ns.contains("tensor duplication/import"));
    assert!(boundaries.setup_ns.contains("config construction"));
    assert!(boundaries.forward_ns.contains("excludes setup_ns"));
    assert!(boundaries
        .selection_ns
        .contains("excludes config construction"));
    assert!(boundaries
        .contraction_ns
        .contains("excludes config construction"));
    assert_eq!(boundaries.backward_ns, "reverse-mode backward call only");
}

#[test]
fn grouped_route_skips_ordinary_vector_import() {
    let ordinary = Route::Ordinary.import_plan();
    assert!(ordinary.ordinary_vectors);
    assert!(!ordinary.grouped_vectors);
    assert!(!ordinary.restore_indices);

    let grouped = Route::Grouped.import_plan();
    assert!(!grouped.ordinary_vectors);
    assert!(grouped.grouped_vectors);
    assert!(grouped.restore_indices);
}
