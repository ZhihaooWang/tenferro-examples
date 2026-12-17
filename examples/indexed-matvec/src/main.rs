mod fixture;
mod workload;

use std::{collections::BTreeMap, env, fs, io, path::PathBuf, time::Instant};

use serde::Serialize;

use fixture::{validate_output, Fixture, Output, Result};
use workload::{
    timing_boundaries, CommonInputs, GroupedInputs, Route, Runner, Timing, TimingBoundaries,
};

const WARMUP_RUNS: usize = 1;

#[derive(Clone, Copy, Debug)]
struct ExecutionPlan {
    warmup_iterations: usize,
    validation_runs: usize,
    timing_runs: usize,
    timed_readbacks: usize,
}

impl ExecutionPlan {
    fn new(timing_runs: usize) -> Self {
        Self {
            warmup_iterations: WARMUP_RUNS,
            validation_runs: 1,
            timing_runs,
            timed_readbacks: 0,
        }
    }
}

#[derive(Debug)]
struct Args {
    input: Option<PathBuf>,
    fixture_sha256: String,
    repeats: usize,
}

#[derive(Serialize)]
struct Measurement {
    samples: Vec<Timing>,
    warmup_iterations: usize,
    validation_runs: usize,
    timing_runs: usize,
    timed_readbacks: usize,
    max_error: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    first: Option<Output>,
}

#[derive(Serialize)]
struct Environment {
    affinity: Option<String>,
    executable: String,
    engine: &'static str,
    engine_threads: usize,
    #[serde(rename = "RAYON_NUM_THREADS")]
    rayon_num_threads: String,
}

#[derive(Serialize)]
struct Report {
    rows: usize,
    fixture_sha256: String,
    shape: fixture::Shape,
    environment: Environment,
    cap: usize,
    /// Matrix and vector tensor construction and index conversion.
    common_setup_ns: u128,
    /// Sampled output coordinate construction.
    sample_setup_ns: u128,
    /// Preparation of the reusable sampled einsum plan.
    plan_setup_ns: u128,
    /// Grouped vector packing, restore-index construction, and their tensors.
    grouping_setup_ns: u128,
    timing_boundaries: TimingBoundaries,
    measurements: BTreeMap<&'static str, Measurement>,
}

fn main() -> Result<()> {
    let args = parse_args()?;
    // The cross-language check needs complete values. Keep CI output compact.
    let include_values = args.input.is_some();
    let fixture = match args.input {
        Some(path) => Fixture::read(&path)?,
        None => Fixture::quick(),
    };
    let expected = fixture.reference();

    let common = CommonInputs::new(&fixture)?;

    let grouping_setup_start = Instant::now();
    let grouped = GroupedInputs::new(&fixture)?;
    let grouping_setup_ns = grouping_setup_start.elapsed().as_nanos();

    let mut measurements = BTreeMap::new();
    for route in Route::ALL {
        let plan = ExecutionPlan::new(args.repeats);
        let mut runner = Runner::new()?;
        for _ in 0..plan.warmup_iterations {
            std::hint::black_box(runner.run_timed(route, &fixture, &common, &grouped)?);
        }

        let (_, first) = runner.run_checked(route, &fixture, &common, &grouped)?;
        let max_error = validate_output(&first, &expected)?;
        let mut samples = Vec::with_capacity(plan.timing_runs);
        for _ in 0..plan.timing_runs {
            samples.push(runner.run_timed(route, &fixture, &common, &grouped)?);
        }
        measurements.insert(
            route.name(),
            Measurement {
                samples,
                warmup_iterations: plan.warmup_iterations,
                validation_runs: plan.validation_runs,
                timing_runs: plan.timing_runs,
                timed_readbacks: plan.timed_readbacks,
                max_error,
                first: include_values.then_some(first),
            },
        );
    }

    let report = Report {
        rows: fixture.shape.rows,
        fixture_sha256: args.fixture_sha256,
        shape: fixture.shape,
        environment: Environment {
            affinity: process_affinity(),
            executable: fs::canonicalize(env::current_exe()?)?.display().to_string(),
            engine: "CpuEngine::serial",
            engine_threads: 1,
            rayon_num_threads: env::var("RAYON_NUM_THREADS").unwrap_or_default(),
        },
        cap: grouped.cap,
        common_setup_ns: common.common_setup_ns,
        sample_setup_ns: common.sample_setup_ns,
        plan_setup_ns: common.plan_setup_ns,
        grouping_setup_ns,
        timing_boundaries: timing_boundaries(),
        measurements,
    };
    serde_json::to_writer(std::io::stdout().lock(), &report)?;
    println!();
    Ok(())
}

fn parse_args() -> Result<Args> {
    let mut input = None;
    let mut fixture_sha256 = None;
    let mut quick = false;
    let mut repeats = None;
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--quick" => quick = true,
            "--input" => {
                let path = arguments
                    .next()
                    .ok_or_else(|| usage("--input needs a path"))?;
                input = Some(PathBuf::from(path));
            }
            "--fixture-sha256" => {
                fixture_sha256 = Some(
                    arguments
                        .next()
                        .ok_or_else(|| usage("--fixture-sha256 needs a value"))?,
                );
            }
            "--repeats" => {
                let value = arguments
                    .next()
                    .ok_or_else(|| usage("--repeats needs a positive integer"))?;
                repeats = Some(value.parse::<usize>()?);
            }
            _ => return Err(usage(format!("unknown argument: {argument}"))),
        }
    }
    if quick == input.is_some() {
        return Err(usage("choose exactly one of --quick or --input PATH"));
    }
    if repeats == Some(0) {
        return Err(usage("--repeats must be positive"));
    }
    if quick && repeats.is_some() {
        return Err(usage("--quick always performs one measured run"));
    }
    if input.is_some() != fixture_sha256.is_some() {
        return Err(usage(
            "--input and --fixture-sha256 must be supplied together",
        ));
    }
    Ok(Args {
        input,
        fixture_sha256: fixture_sha256.unwrap_or_else(|| "quick-generated".to_owned()),
        repeats: if quick { 1 } else { repeats.unwrap_or(21) },
    })
}

fn process_affinity() -> Option<String> {
    // The standalone Rust example also runs on hosts without Linux procfs.
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:").map(str::trim))
        .map(str::to_owned)
}

fn usage(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "{}; usage: indexed_matvec --quick | --input PATH --fixture-sha256 SHA256 [--repeats N]",
            message.into()
        ),
    ))
}

#[cfg(test)]
mod tests;
