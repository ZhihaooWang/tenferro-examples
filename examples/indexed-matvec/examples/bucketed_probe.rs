#[path = "../src/fixture.rs"]
mod fixture;
#[path = "bucketed_probe/schedule.rs"]
mod schedule;

use std::{
    env,
    hint::black_box,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use fixture::{validate_output, Fixture, Output, Result, Shape};
use serde::Serialize;
use tenferro_ad::{AdContext, EagerRuntime, EagerSession, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;
use tenferro_einsum::{EagerEinsumOps, SampleOptions, SampledEinsumPlan, Samples};
use tenferro_runtime::DotGeneralConfig;

const SPEC: &str = "lb,lrg->rbg";

#[derive(Clone, Copy)]
enum Route {
    Sampled,
    Prepared,
    Bucketed,
}

impl Route {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "sampled" => Ok(Self::Sampled),
            "prepared" => Ok(Self::Prepared),
            "bucketed" => Ok(Self::Bucketed),
            _ => Err(format!("unsupported route: {name}").into()),
        }
    }
}

#[derive(Serialize)]
struct Times {
    setup_ns: u128,
    forward_ns: u128,
    backward_ns: u128,
    total_ns: u128,
}

#[derive(Serialize)]
struct Report {
    route: String,
    shape: Shape,
    warmup_ms: u64,
    preparation_ns: u128,
    affinity: String,
    rayon_threads: String,
    bucket_count: usize,
    slot_count: usize,
    output: Output,
    samples: Vec<Times>,
}

struct Runner<'a> {
    fixture: &'a Fixture,
    matrices: Tensor,
    vectors: Tensor,
    engine: CpuEngine,
    runtime: Arc<EagerRuntime>,
}

fn samples(fixture: &Fixture) -> Samples {
    let rows = fixture.shape.rows;
    let positions = (0..rows)
        .chain(fixture.indices.iter().map(|&index| index as usize))
        .collect();
    Samples::new([u32::from(b'b'), u32::from(b'g')], rows, positions)
}

fn grouped(
    session: &mut EagerSession<'_>,
    matrices: &EagerTensor,
    vectors: &EagerTensor,
    fixture: &Fixture,
) -> Result<EagerTensor> {
    let Shape { l, r, g, .. } = fixture.shape;
    let plan = schedule::build(&fixture.indices, g);
    let mut output = Vec::with_capacity(plan.buckets.len());
    for b in plan.buckets {
        let count = b.matrices.len();
        let a = session.index_select(matrices, 2, &b.matrices)?;
        let x = session.index_select(vectors, 1, &b.vectors)?;
        let x = session.reshape(&x, [l, b.width, count])?;
        let product = session.dot_general(
            &a,
            &x,
            DotGeneralConfig {
                lhs_contracting_dims: [0].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [2].as_slice().into(),
                rhs_batch_dims: [2].as_slice().into(),
            },
        )?;
        output.push(session.reshape(&product, [r, b.width * count])?);
    }
    let packed = if output.len() == 1 {
        output.pop().expect("one group")
    } else {
        session.concatenate(&output.iter().collect::<Vec<_>>(), 1)?
    };
    Ok(session.index_select(&packed, 1, &plan.restore)?)
}

impl<'a> Runner<'a> {
    fn new(fixture: &'a Fixture) -> Result<Self> {
        let Shape { l, r, g, rows } = fixture.shape;
        let ad = AdContext::builder()
            .with_semantic_extension_rules(tenferro_einsum::semantic_ad_rules()?)?
            .build()?;
        Ok(Self {
            fixture,
            matrices: Tensor::from_vec_col_major([l, r, g], fixture.matrices.clone())?,
            vectors: Tensor::from_vec_col_major([l, rows], fixture.vectors.clone())?,
            engine: CpuEngine::serial(),
            runtime: EagerRuntime::with_ad_context(&ad)?,
        })
    }

    fn run(
        &mut self,
        route: Route,
        plan: Option<&SampledEinsumPlan>,
        readback: bool,
    ) -> Result<(Times, Option<Output>)> {
        let start = Instant::now();
        let matrices = self.matrices.duplicate()?;
        let original_vectors = &self.vectors;
        let fixture = self.fixture;
        let runtime = Arc::clone(&self.runtime);
        let (setup_ns, forward_ns, backward_ns, before_readback, checked) = runtime
            .with_eager_session(&mut self.engine, |session| -> Result<_> {
                let matrices = session.variable_from(matrices)?;
                let vectors = session.constant_from(original_vectors.duplicate()?)?;
                let forward = Instant::now();
                let y = match route {
                    Route::Sampled => {
                        session.einsum_at(&[&vectors, &matrices], SPEC, &samples(fixture))?
                    }
                    Route::Prepared => plan
                        .expect("prepared route requires plan")
                        .execute_eager(session, &[&vectors, &matrices])?,
                    Route::Bucketed => grouped(session, &matrices, &vectors, fixture)?,
                };
                let square = session.mul(&y, &y)?;
                let loss = session.reduce_sum(&square, None)?;
                let backward = Instant::now();
                black_box(session.backward(&loss)?);
                let end = Instant::now();
                let checked = if readback {
                    Some(Output {
                        y: session.duplicate_value(&y)?.as_slice::<f64>()?.to_vec(),
                        loss: session.duplicate_value(&loss)?.as_slice::<f64>()?[0],
                        gradient: matrices
                            .grad()?
                            .ok_or("missing matrix gradient")?
                            .as_slice::<f64>()?
                            .to_vec(),
                    })
                } else {
                    None
                };
                Ok((
                    forward.duration_since(start).as_nanos(),
                    backward.duration_since(forward).as_nanos(),
                    end.duration_since(backward).as_nanos(),
                    end.duration_since(start).as_nanos(),
                    checked,
                ))
            })?;
        let total_ns = if readback {
            before_readback
        } else {
            start.elapsed().as_nanos()
        };
        Ok((
            Times {
                setup_ns,
                forward_ns,
                backward_ns,
                total_ns,
            },
            checked,
        ))
    }
}

fn affinity() -> Result<String> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .map(|field| field.trim().to_owned())
        .ok_or_else(|| "missing CPU affinity".into())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [input, name, repetitions, warmup] = args.as_slice() else {
        return Err(
            "usage: bucketed_probe INPUT {sampled|prepared|bucketed} REPEATS WARMUP_MS".into(),
        );
    };
    let route = Route::parse(name)?;
    let repetitions: usize = repetitions.parse()?;
    let warmup_ms: u64 = warmup.parse()?;
    let fixture = if input == "-" {
        Fixture::quick()
    } else {
        Fixture::read(Path::new(input))?
    };
    let prepared = schedule::build(&fixture.indices, fixture.shape.g);
    let slot_count = prepared.buckets.iter().map(|b| b.vectors.len()).sum();
    let bucket_count = prepared.buckets.len();
    drop(prepared);
    let mut runner = Runner::new(&fixture)?;
    let t = Instant::now();
    let plan = match route {
        Route::Prepared => Some(SampledEinsumPlan::prepare(
            &[&runner.vectors, &runner.matrices],
            SPEC,
            &samples(&fixture),
            &SampleOptions::default(),
        )?),
        _ => None,
    };
    let preparation_ns = if plan.is_some() {
        t.elapsed().as_nanos()
    } else {
        0
    };
    let (_, output) = runner.run(route, plan.as_ref(), true)?;
    let output = output.ok_or("missing checked output")?;
    validate_output(&output, &fixture.reference())?;

    let prime = Instant::now();
    while prime.elapsed() < Duration::from_millis(warmup_ms) {
        black_box(runner.run(route, plan.as_ref(), false)?);
    }
    let mut timings = Vec::with_capacity(repetitions);
    for _ in 0..repetitions {
        timings.push(runner.run(route, plan.as_ref(), false)?.0);
    }
    let report = Report {
        route: name.clone(),
        shape: fixture.shape,
        warmup_ms,
        preparation_ns,
        affinity: affinity()?,
        rayon_threads: env::var("RAYON_NUM_THREADS")?,
        bucket_count,
        slot_count,
        output,
        samples: timings,
    };
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

#[cfg(test)]
#[path = "bucketed_probe/tests.rs"]
mod tests;
