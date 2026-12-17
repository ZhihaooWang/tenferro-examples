use super::ExecutionPlan;

#[test]
fn measurement_plan_has_one_validation_and_no_timed_readbacks() {
    let plan = ExecutionPlan::new(21);

    assert_eq!(plan.warmup_iterations, 1);
    assert_eq!(plan.validation_runs, 1);
    assert_eq!(plan.timing_runs, 21);
    assert_eq!(plan.timed_readbacks, 0);
}
