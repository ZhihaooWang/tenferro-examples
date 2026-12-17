# Indexed matrix–vector products

The example shows four ways to compute the same indexed matrix–vector
product and its eager reverse pass on the released tenferro 0.13.0
workspace. The ordinary gather exposes the duplicated stack. Manual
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
