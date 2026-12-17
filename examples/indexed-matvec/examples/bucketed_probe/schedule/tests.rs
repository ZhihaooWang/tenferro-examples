use super::build;

#[test]
fn restores_original_order_without_using_padding_or_empty_matrices() {
    let ids = [3, 0, 2, 3, 0, 3, 3, 0];
    let schedule = build(&ids, 4);

    assert_eq!(schedule.buckets.len(), 2);
    let singleton = &schedule.buckets[0];
    assert_eq!(singleton.matrices, [2]);
    assert_eq!(singleton.width, 1);
    let wider = &schedule.buckets[1];
    assert_eq!(wider.matrices, [0, 3]);
    assert_eq!(wider.width, 4);
    assert_eq!(wider.vectors, [1, 4, 7, 1, 0, 3, 5, 6]);
    assert_eq!(schedule.restore, [5, 1, 0, 6, 2, 7, 8, 3]);

    let packed: Vec<_> = schedule
        .buckets
        .iter()
        .flat_map(|bucket| bucket.vectors.iter().copied())
        .collect();
    let restored: Vec<_> = schedule.restore.iter().map(|&row| packed[row]).collect();
    assert_eq!(restored, (0..ids.len()).collect::<Vec<_>>());
}

#[test]
fn single_matrix_needs_no_padding() {
    let schedule = build(&[2, 2, 2], 4);

    assert_eq!(schedule.buckets.len(), 1);
    assert_eq!(schedule.buckets[0].matrices, [2]);
    assert_eq!(schedule.buckets[0].width, 3);
    assert_eq!(schedule.restore, [0, 1, 2]);
}
