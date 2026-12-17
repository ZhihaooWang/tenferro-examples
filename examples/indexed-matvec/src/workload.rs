//! Compare explicit matrix gathering, grouped vectors, and one-shot and
//! prepared sampled einsum with eager reverse-mode AD.

use std::{sync::Arc, time::Instant};

use serde::Serialize;
use tenferro_ad::{AdContext, EagerRuntime, EagerSession, EagerTensor, GatherConfig, Tensor};
use tenferro_cpu::CpuEngine;
use tenferro_einsum::{EagerEinsumOps, SampleOptions, SampledEinsumPlan, Samples};
use tenferro_runtime::DotGeneralConfig;

use crate::fixture::{Fixture, Output, Result, Shape};

const SPEC: &str = "lb,lrg->rbg";

#[derive(Clone, Copy, Debug)]
pub enum Route {
    Ordinary,
    Grouped,
    Sampled,
    Prepared,
}

impl Route {
    pub const ALL: [Self; 4] = [Self::Ordinary, Self::Grouped, Self::Sampled, Self::Prepared];

    pub fn name(self) -> &'static str {
        match self {
            Self::Ordinary => "eager_ordinary",
            Self::Grouped => "grouped",
            Self::Sampled => "eager_sampled",
            Self::Prepared => "eager_sampled_prepared",
        }
    }

    const fn import_plan(self) -> ImportPlan {
        match self {
            Self::Ordinary | Self::Sampled | Self::Prepared => ImportPlan {
                ordinary_vectors: true,
                grouped_vectors: false,
                restore_indices: false,
            },
            Self::Grouped => ImportPlan {
                ordinary_vectors: false,
                grouped_vectors: true,
                restore_indices: true,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImportPlan {
    ordinary_vectors: bool,
    grouped_vectors: bool,
    restore_indices: bool,
}

pub struct CommonInputs {
    matrix: Tensor,
    vectors: Tensor,
    positions: Vec<usize>,
    samples: Samples,
    plan: SampledEinsumPlan,
    pub common_setup_ns: u128,
    pub sample_setup_ns: u128,
    pub plan_setup_ns: u128,
}

impl CommonInputs {
    pub fn new(fixture: &Fixture) -> Result<Self> {
        let Shape { l, r, g, rows } = fixture.shape;
        let start = Instant::now();
        let matrix = Tensor::from_vec_col_major([l, r, g], fixture.matrices.clone())?;
        let vectors = Tensor::from_vec_col_major([l, rows], fixture.vectors.clone())?;
        let positions: Vec<usize> = fixture
            .indices
            .iter()
            .map(|&index| index as usize)
            .collect();
        let common_setup_ns = start.elapsed().as_nanos();

        let start = Instant::now();
        let samples = Samples::new(
            [u32::from(b'b'), u32::from(b'g')],
            rows,
            (0..rows).chain(positions.iter().copied()).collect(),
        );
        let sample_setup_ns = start.elapsed().as_nanos();

        let start = Instant::now();
        let plan = SampledEinsumPlan::prepare(
            &[&vectors, &matrix],
            SPEC,
            &samples,
            &SampleOptions::default(),
        )?;
        let plan_setup_ns = start.elapsed().as_nanos();

        Ok(Self {
            matrix,
            vectors,
            positions,
            samples,
            plan,
            common_setup_ns,
            sample_setup_ns,
            plan_setup_ns,
        })
    }
}

pub struct GroupedInputs {
    grouped: Tensor,
    restore: Tensor,
    pub cap: usize,
}

impl GroupedInputs {
    pub fn new(fixture: &Fixture) -> Result<Self> {
        let Shape { l, g, rows, .. } = fixture.shape;
        let mut counts = vec![0_usize; g];
        for &index in &fixture.indices {
            counts[index as usize] += 1;
        }
        let cap = counts.iter().copied().max().unwrap_or(0);
        counts.fill(0);
        let mut grouped = vec![0.0_f64; l * cap * g];
        let mut restore = vec![0_i64; rows];
        for (sample, &index) in fixture.indices.iter().enumerate() {
            let group = index as usize;
            let packed = group * cap + counts[group];
            grouped[l * packed..l * (packed + 1)]
                .copy_from_slice(&fixture.vectors[l * sample..l * (sample + 1)]);
            restore[sample] = packed as i64;
            counts[group] += 1;
        }
        Ok(Self {
            grouped: Tensor::from_vec_col_major([l, cap, g], grouped)?,
            restore: Tensor::from_vec_col_major([rows, 1], restore)?,
            cap,
        })
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Timing {
    pub setup_ns: u128,
    pub selection_ns: u128,
    pub contraction_ns: u128,
    pub forward_ns: u128,
    pub backward_ns: u128,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct TimingBoundaries {
    pub setup_ns: &'static str,
    pub selection_ns: &'static str,
    pub contraction_ns: &'static str,
    pub forward_ns: &'static str,
    pub backward_ns: &'static str,
}

pub fn timing_boundaries() -> TimingBoundaries {
    TimingBoundaries {
        setup_ns: "per-run eager-session entry, route-required tensor duplication/import, AD variable/constant registration, and route config construction",
        selection_ns: "ordinary index_select or grouped restore gather only. This excludes config construction. Zero means no separately timed selection",
        contraction_ns: "ordinary einsum or grouped dot_general plus reshape excludes config construction. Each sampled call is timed as one operation including internal selection and restore. The one-shot call also includes plan preparation",
        forward_ns: "compute only: first tensor operation through squared-loss reduction; excludes setup_ns",
        backward_ns: "reverse-mode backward call only",
    }
}

pub struct Runner {
    runtime: Arc<EagerRuntime>,
    engine: CpuEngine,
}

impl Runner {
    pub fn new() -> Result<Self> {
        let rules = tenferro_einsum::semantic_ad_rules()?;
        let ad = AdContext::builder()
            .with_semantic_extension_rules(rules)?
            .build()?;
        Ok(Self {
            runtime: EagerRuntime::with_ad_context(&ad)?,
            engine: CpuEngine::serial(),
        })
    }

    pub fn run_checked(
        &mut self,
        route: Route,
        fixture: &Fixture,
        common: &CommonInputs,
        grouped_inputs: &GroupedInputs,
    ) -> Result<(Timing, Output)> {
        let (timing, output) = self.run(route, fixture, common, grouped_inputs, true)?;
        Ok((
            timing,
            output.expect("checked execution returns its output"),
        ))
    }

    pub fn run_timed(
        &mut self,
        route: Route,
        fixture: &Fixture,
        common: &CommonInputs,
        grouped_inputs: &GroupedInputs,
    ) -> Result<Timing> {
        let (timing, output) = self.run(route, fixture, common, grouped_inputs, false)?;
        debug_assert!(output.is_none());
        Ok(timing)
    }

    fn run(
        &mut self,
        route: Route,
        fixture: &Fixture,
        common: &CommonInputs,
        grouped_inputs: &GroupedInputs,
        readback: bool,
    ) -> Result<(Timing, Option<Output>)> {
        let setup_start = Instant::now();
        let matrix = common.matrix.duplicate()?;
        let runtime = Arc::clone(&self.runtime);
        runtime.with_eager_session(&mut self.engine, |session| -> Result<_> {
            let imports = route.import_plan();
            let vectors = imports
                .ordinary_vectors
                .then(|| constant(session, &common.vectors))
                .transpose()?;
            let grouped = imports
                .grouped_vectors
                .then(|| constant(session, &grouped_inputs.grouped))
                .transpose()?;
            let restore = imports
                .restore_indices
                .then(|| constant(session, &grouped_inputs.restore))
                .transpose()?;
            let matrix = session.variable_from(matrix)?;
            let dot_config = matches!(route, Route::Grouped).then(|| DotGeneralConfig {
                lhs_contracting_dims: [0].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [2].as_slice().into(),
                rhs_batch_dims: [2].as_slice().into(),
            });
            let gather_config = matches!(route, Route::Grouped).then(|| GatherConfig {
                offset_dims: vec![0],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![fixture.shape.r, 1],
            });

            let mut timing = Timing {
                setup_ns: setup_start.elapsed().as_nanos(),
                ..Timing::default()
            };
            let forward_start = Instant::now();
            let y = match route {
                Route::Ordinary => {
                    let phase = Instant::now();
                    let selected = session.index_select(&matrix, 2, &common.positions)?;
                    timing.selection_ns = phase.elapsed().as_nanos();

                    let phase = Instant::now();
                    let y = session.einsum(
                        &[
                            vectors
                                .as_ref()
                                .expect("ordinary route has ordinary vectors"),
                            &selected,
                        ],
                        "lb,lrb->rb",
                    )?;
                    timing.contraction_ns = phase.elapsed().as_nanos();
                    y
                }
                Route::Grouped => {
                    let phase = Instant::now();
                    let grouped = session.dot_general(
                        &matrix,
                        grouped.as_ref().expect("grouped route has packed vectors"),
                        dot_config.expect("grouped route has a dot config"),
                    )?;
                    let grouped = session.reshape(
                        &grouped,
                        [fixture.shape.r, grouped_inputs.cap * fixture.shape.g],
                    )?;
                    timing.contraction_ns = phase.elapsed().as_nanos();

                    let phase = Instant::now();
                    let y = session.gather(
                        &grouped,
                        restore.as_ref().expect("grouped route has restore indices"),
                        gather_config.expect("grouped route has a gather config"),
                    )?;
                    timing.selection_ns = phase.elapsed().as_nanos();
                    y
                }
                Route::Sampled | Route::Prepared => {
                    let x = vectors.as_ref().expect("sampled route imports X");
                    let phase = Instant::now();
                    let y = if matches!(route, Route::Sampled) {
                        session.einsum_at(&[x, &matrix], SPEC, &common.samples)?
                    } else {
                        common.plan.execute_eager(session, &[x, &matrix])?
                    };
                    timing.contraction_ns = phase.elapsed().as_nanos();
                    y
                }
            };
            let square = session.mul(&y, &y)?;
            let loss = session.reduce_sum(&square, None)?;
            timing.forward_ns = forward_start.elapsed().as_nanos();

            let backward_start = Instant::now();
            std::hint::black_box(session.backward(&loss)?);
            timing.backward_ns = backward_start.elapsed().as_nanos();

            let output = if readback {
                let y = session.duplicate_value(&y)?.as_slice::<f64>()?.to_vec();
                let loss = session.duplicate_value(&loss)?.as_slice::<f64>()?[0];
                let gradient = matrix
                    .grad()?
                    .ok_or("matrix stack did not receive a gradient")?
                    .as_slice::<f64>()?
                    .to_vec();
                Some(Output { y, loss, gradient })
            } else {
                None
            };
            Ok((timing, output))
        })
    }
}

fn constant(session: &mut EagerSession<'_>, tensor: &Tensor) -> tenferro_ad::Result<EagerTensor> {
    session.constant_from(tensor.duplicate()?)
}

#[cfg(test)]
mod tests;
