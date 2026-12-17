# Indexed matrix–vector products

The example shows four ways to compute the same indexed matrix–vector
product and its eager reverse pass. The original verification used
released tenferro 0.13.0. The current workspace and CI use released
tenferro 0.14.0. The ordinary gather exposes the duplicated stack. Manual
grouping changes the layout and can reuse the packed vectors and restore
indices while the vectors and indices stay fixed. The two sampled routes
use identical `(b, i[b])` coordinates. One-shot `einsum_at` plans during
forward. `SampledEinsumPlan::execute_eager` reuses a prepared plan and
records that preparation separately. Both include selection and
restoration in forward. Timing boundaries and reproduction commands are in
the [example README](../../examples/indexed-matvec/README.md).

## Verification of the upstream change

The upstream change groups repeated matrix selections in CPU eager sampled
einsum. [tenferro-rs #3165](https://github.com/tensor4all/tenferro-rs/pull/3165)

The isolated comparison holds the Rust example source and input fixed and
compares each Rust route with itself. The ordinary and manually grouped Rust
routes provide controls. Julia and PyTorch independently check the workload
in each build. Julia uses an analytic BLAS gradient and PyTorch uses eager
autodiff.

- Both builds archived example source at launcher commit
  `9df2c52498469d7570b058709fb0e25c4736b967`. Equivalent Rust source has
  tree object `5c482143fe3885baacfa0f3cac9f9feac2345246` at
  `examples/indexed-matvec/src` even if the public branch has different
  commit IDs.
- The before revision `2879ed9b90edc40063376380cbcc0a4f503c42e5` is the first
  parent of merge `0b30a6cdad8b522044582b05a0b331b96f208be3`.
- The isolated dependency locks share SHA-256 `b1a2973e0523320156fc17de497e867d96ff1390cd02a8c1856acb16afa5b889`.

Both upstream checkouts were clean. Each build resolved all tenferro
dependencies from its corresponding checkout. The released workspace uses its own
crates.io lock. Both isolated builds passed all 13 Rust tests.

The one-CPU Float64 fixture uses L = 24, R = 16, G = 32 and seed 138916.
The recorded generator used Python 3.12.3 and NumPy 1.26.4. Before and
merge consumed byte-identical fixtures. The run-local handoff holds the
exact scratch lock and archived raw reports. The linked README gives
reproduction commands and a shared-lock fallback.

| B | Input SHA-256 |
| ---: | --- |
| 64 | `623b134843effc5b221659ef43e75531f7fd32ec0656dd86af00062fba12ac78` |
| 512 | `5dad78cba992c9c3aca41dff99d8344b3a666a24e209ccd0f4616c4aef21c2cb` |
| 2,048 | `28da1c205ac9883f7e33c729c53a1a9ecdf91cb5139fe3f40b4355513d822074` |

At all three sizes, the released, before, and merge checks compared every
output, the scalar loss and all 12,288 derivatives across four Rust routes,
PyTorch 2.9.1+cpu and Julia 1.10.5 with OpenBLAS. Each Rust route also checked
the same values against the scalar reference. All comparisons passed
atol = rtol = 1e-10. Each build gave the same maximum absolute differences
from its ordinary Rust route. The maxima were `1.7763568394002505e-15` for
the outputs, `1.0913936421275139e-11` for the loss, and
`2.4868995751603507e-14` for the matrix gradients.

The direct comparison of corresponding Rust routes before and after the
merge used the same tolerance. The maximum absolute differences below
cover all three sizes.

| Rust route | Output | Loss | Matrix gradient |
| --- | ---: | ---: | ---: |
| Ordinary | 0 | 0 | 0 |
| Manually grouped | 0 | 0 | 0 |
| One-shot sampled | `1.7763568394002505e-15` | 0 | `1.7763568394002505e-14` |
| Prepared sampled | `1.7763568394002505e-15` | 0 | `1.7763568394002505e-14` |

## Timing limits

Each build ran three processes per implementation and size, with 21
samples per route and process, on CPU 59 of a shared AMD EPYC 7702P host.
The observer used CPUs 60–63, outside the measured L3 cache domain. The
run-local handoff retains all process medians and ranges, plus separate
preparation and session setup. Validation runs from both timing arms
passed the same direct and six-route numerical comparisons.

The host had no exclusive core reservation. The measured core recorded
60 ms of activity in the post-run idle window against a 10 ms limit.
Other cores sharing its L3 exceeded the idle limits before, between and
after the measurement. Both timed arms stayed within the measured-core
contention limits while they ran. The paired timing result is inconclusive.
The driver uses fixed-count warmup, so these timings also lack identical
time-based priming per cell.

The short CI command exercises the released Rust routes and gates on
correctness. The optional driver prints local timing diagnostics.

## Recheck on the tenferro 0.14.0 example

Both #3165 revisions were rebuilt using the updated example from
the same committed launcher as the column-copy comparison below.
They resolved the original shared lock and consumed the same fixture
bytes listed above. Each upstream build passed 13 Rust tests. The
CPU-pinned six-route smoke checked every output, loss and derivative at
B = 64, 512 and 2,048. The direct before/merge comparison reproduced
the exact ordinary and grouped results and the sampled-route maxima
listed above. The earlier paired timing remains inconclusive.
[tenferro-rs #3165](https://github.com/tensor4all/tenferro-rs/pull/3165)

## Column-copy reproducibility check

The scratch comparison keeps tenferro at merge
`0b30a6cdad8b522044582b05a0b331b96f208be3` on both sides. Both
builds archived the example at `4da841b818de9d9559fa17b419fd19c1a406484a`.
Each uses a local overlay of the published `strided-basic 0.18.0`
archive. The candidate applies only the `src/gather_plan.rs` change
from `7f57d009618ceff064a0a964c50328ea505dbad7` to
`911f6c7072037626684530b1c528c16038df1133`. The PR was open at
verification. The patch checksum is
`bac162cbe95f027590af04b269981aa5dcb62e8ed14926d8a3fb7ddcb20c9c6f`.
[strided-rs #596](https://github.com/tensor4all/strided-rs/pull/596)

Both overlay builds used Rust 1.100.0 in release mode with shared lock
SHA-256 `79a5e552b0e1ce82d1024d047c43cab632b8e6e6a18dfce5c628772289287e33`.
The feature graphs matched. The active registry dependencies were
`strided-fused`, `strided-kernel`, `strided-nn`, `strided-perm`,
`strided-traits` and `strided-view` at 0.18.0, with `threadteam` at
0.6.1. The baseline ELF SHA-256 was
`44d90620569cf573605e5aad4d93633fd4070f8c81d9e8695190514e2e198650` and
the candidate ELF SHA-256 was
`9e6cdc9d3fcd5c1a6f1b2920febfb5445ae06a33081ec217463e57b66657c63f`.

Both builds passed 13 Rust tests. The separate one-sample checks used
one shared set of Float64 fixtures with the input SHA-256 values
listed above. A rehash before and after each invocation verified the
bytes. Each Rust route passed the independent scalar check. The
baseline and candidate agreed exactly on every output, loss and matrix
derivative across all four routes and three sizes under
atol = rtol = 1e-10. The timed processes reproduced that agreement.

A separate B = 512 instrumented candidate run counted six L = 24
packing and six R = 16 restoration copies in each sampled route. The
grouped route reached three R = 16 restoration copies. The ordinary
route reached zero column copies. These counts span the warmup,
checked pass and one-sample pass at this batch size. Measurements
used the two uninstrumented release builds.

### One-core timing diagnostic

The paired suite ran on CPU 40 of a shared AMD EPYC 7702P, checking
L3-sharing CPUs 40–43 and confining run-owned observers to CPU 12
(L3 domain 12–15). For each B it ran three process pairs in baseline–
candidate, candidate–baseline, baseline–candidate order. Each route
used one warmup, one validated pass and 21 samples per process.
Each launch required four consecutive 250 ms windows with all L3
siblings at or below 10% busy, followed by a single post-run window
at the same limit. During the pre-launch waits, 74 windows qualified
and five busy windows reset the idle count. All 18 final pre-run and
18 post-run windows passed, with at most 4.17% busy in those windows. The run-local handoff
contains the predeclared commands, input and ELF checksums, CPU
observations, raw JSON, per-process values and validation reports.

The table gives the median of three process medians of forward plus
backward time, with the range of process medians in brackets. All
values are milliseconds for the same workload and same library with
the overlay alone changed.

| B | Route | Baseline | Column-copy patch |
| ---: | --- | ---: | ---: |
| 64 | Ordinary | 0.707 [0.699, 0.838] | 0.725 [0.723, 0.727] |
| 64 | Manually grouped | 0.238 [0.128, 0.286] | 0.123 [0.123, 0.124] |
| 64 | One-shot sampled | 0.626 [0.625, 1.161] | 0.619 [0.618, 0.624] |
| 64 | Prepared sampled | 0.579 [0.575, 0.580] | 0.570 [0.568, 0.573] |
| 512 | Ordinary | 2.480 [2.477, 2.504] | 2.576 [2.575, 2.576] |
| 512 | Manually grouped | 0.287 [0.284, 0.292] | 0.229 [0.227, 0.229] |
| 512 | One-shot sampled | 0.909 [0.905, 0.910] | 0.566 [0.564, 0.569] |
| 512 | Prepared sampled | 0.837 [0.831, 0.839] | 0.495 [0.493, 0.496] |
| 2,048 | Ordinary | 9.968 [9.943, 9.978] | 10.344 [10.327, 10.354] |
| 2,048 | Manually grouped | 0.779 [0.774, 0.782] | 0.554 [0.550, 0.562] |
| 2,048 | One-shot sampled | 2.358 [2.341, 2.367] | 1.159 [1.156, 1.177] |
| 2,048 | Prepared sampled | 2.220 [2.213, 2.234] | 1.030 [1.021, 1.054] |

One-time setup is measured separately and excluded from the route times.
Each entry gives the median and range of the three process setup times.

| B | Preparation | Baseline | Column-copy patch |
| ---: | --- | ---: | ---: |
| 64 | Plan setup | 0.215 [0.143, 0.248] | 0.263 [0.255, 0.269] |
| 64 | Manual grouping | 0.023 [0.010, 0.024] | 0.024 [0.023, 0.024] |
| 512 | Plan setup | 0.292 [0.288, 0.314] | 0.327 [0.299, 0.328] |
| 512 | Manual grouping | 0.106 [0.096, 0.108] | 0.113 [0.108, 0.120] |
| 2,048 | Plan setup | 0.521 [0.459, 0.564] | 0.464 [0.452, 0.540] |
| 2,048 | Manual grouping | 0.306 [0.261, 0.308] | 0.265 [0.263, 0.316] |

The sampled route medians decreased at B = 512 and B = 2,048.
The B = 512 trace showed packing and restoration copies in both routes.
The grouped route also reached the restore gather. The ordinary
medians shifted by a few percent, and its B = 512 trace had zero hits.
Shared-host load outside the guard windows and the example's
single-iteration warmup limit these timings to diagnostics of the
pinned scratch builds.

The exploratory ~17–23× figure comes from a standalone `GatherPlan`
measurement. Its own host guard made that measurement inconclusive.
[strided-rs #596](https://github.com/tensor4all/strided-rs/pull/596)

## Released workspace verification

With Rust 1.100.0 and the 0.14.0 registry pins, formatting and release
Clippy passed, and the release workspace tests passed 165 tests. The
Rust quick run checked the four routes against the independent scalar
reference. Six Python tests passed. A fresh one-CPU cross-language smoke
at B = 64, 512 and 2,048 checked the four Rust routes, PyTorch 2.9.1+cpu
and Julia 1.10.5. It used Python 3.12.3 and NumPy 1.26.4 and reported a
maximum absolute difference of 1.09e-11 across the checked values.
