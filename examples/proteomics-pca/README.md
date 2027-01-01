# Rank-aware PCA for quantitative omics

This small CPU example shows principal component analysis (PCA) when the
number of quantified features is larger than the number of samples, as in a
processed proteomics abundance table. It compares two routes using the public
Tenferro API, not a new PCA library API. The default CI example is deterministic and synthetic; the optional real-data
benchmark adds an independent PyTorch and Julia CPU comparison without adding
runtime dependencies or committing the abundance matrix.

## Run

From the workspace root:

```sh
cargo run --locked --release -p proteomics_pca
cargo test --locked -p proteomics_pca
```

The default run is also the CI short run. It checks three 4-sample × 16-feature
matrices and exits with an error if a numerical check fails. The default resolves the released Tenferro crates in the workspace lockfile.

## Two routes

Each column is a feature, each row a sample. The synthetic input represents
already log2-transformed complete abundances. Subtract each feature's mean
across samples using an anchor-subtracted mean to obtain the centered matrix
X (n samples × p features), using f64 and explicit column-major storage. We do not scale features or impute.

* **Economy SVD:** X = U diag(s) Vᵀ via `LinalgOps::svd`. The default Thin
  shape retains at most n singular vectors for n ≤ p. Variance along mode i
  is sᵢ²/(n − 1), and its fraction of measured variance is sᵢ²/‖X‖²_F.
* **Sample-space Gram:** use `CoreOps::matmul` to form G = XXᵀ (n × n) and
  `LinalgOps::eigh` for G = U diag(λ) Uᵀ. Eigh returns ascending eigenvalues;
  reverse them for PCA. For positive retained λᵢ, sᵢ = √λᵢ, and recover the
  loading vᵢ = Xᵀuᵢ/sᵢ using a second matrix multiplication. No p × p
  covariance or feature-space projector is constructed. Both routes yield
  sample scores U diag(s) and feature loading vectors V; no sample data or
  loading matrix is saved by this example.

Centering forces 1ᵀX = 0, so rank is at most n − 1 even when all features
vary. To account conservatively for floating-point subtraction of the
uncentered input A, define δ = ε max(n,p) ‖A‖_F. Direct SVD uses the
singular-value cutoff max(ε max(n,p) s₁, δ). Using the Frobenius norm avoids a
second uncentered SVD and is an upper bound on the raw spectral norm; this is a
conservative heuristic, not a proof of numerical rank. Gram works on squared
singular values and uses a separate eigenvalue cutoff
max(ε max(n,p) λ₁, δ²); positive eigenvalues below that cutoff are not used to recover
loadings. Negative eigenvalues below minus the cutoff fail the check, rather
than being silently clamped; near-zero negative values are interpreted as
roundoff. Gram squares the condition number, so its practical resolution in
singular-value units is coarser. These are conventional, scale-relative
heuristics, not guaranteed rank estimators for noisy biological samples. In
particular, a truly weak mode may be lost even when direct SVD can resolve it.
The Gram route can nevertheless be accurate for leading components well above
its cutoff. Near-zero signals under a large common offset cannot be inferred
reliably by this heuristic.

## Validation

The fixture combines three orthonormal sample sign contrasts and three
orthonormal feature sign contrasts, with nonzero per-feature offsets removed
by centering. This gives independently specified singular values:

| Fixture | Expected s | Expected SVD / Gram rank |
| --- | --- | --- |
| Repeated spectrum | 8, 4, 4, 0 | 3 / 3 |
| Weak mode | 8, 4, 10⁻⁸, 0 | 3 / 2 |
| Constant features | 0, 0, 0, 0 | 0 / 0 |

The program prints the spectra, retained ranks, cutoffs, explained-variance
fractions, relative squared-spectrum and variance-fraction differences,
centering and eigenpair residuals, retained-factor orthogonality, normalized
reconstruction errors, and common-rank agreement. It compares sample and
feature subspaces by projection residuals, not individual vector signs or
rotations. The tests also check the entire repeated singular-value block and
that the weak mode's discarded energy, not a divide-by-zero artifact, accounts
for the Gram reconstruction error. Zero variance has no defined percentage
allocation; the example reports zero fractions and no retained factors.

Measured on x86_64 Linux, rustc 1.101.0, released Tenferro 0.19.1,
serial CPU engine (local unoptimized build):

| Fixture | SVD / Gram rank | Relative SVD reconstruction | Relative Gram reconstruction | Common-rank agreement |
| --- | --- | ---: | ---: | ---: |
| Repeated spectrum | 3 / 3 | 8.47e-16 | 6.28e-16 | 5.77e-16 |
| Weak mode | 3 / 2 | 8.64e-16 | 1.12e-9 | 3.80e-16 |
| Constant features | 0 / 0 | 0 | 0 | 0 |

In the weak-mode case direct SVD measured a singular value of about 1.0000001e-8;
the Gram eigenvalue's square root was about 1.31e-7, a roundoff-level estimate
below its 4.77e-7 cutoff. The expected discarded relative energy in the
Frobenius norm is 1e-8 / √80 ≈ 1.12e-9. The two retained modes agree with direct
SVD despite that loss. Exact values vary with platform and numerical backend.

No speed comparisons are made on this tiny fixture. The optional real-data
mode below follows [issue #43](https://github.com/tensor4all/tenferro-examples/issues/43).

## Optional real-data comparison

The input is **Supplemental Data S1, ProteinTable** from Jang et al.,
*Molecular & Cellular Proteomics* 22 (2023), 100452,
[doi:10.1016/j.mcpro.2022.100452](https://doi.org/10.1016/j.mcpro.2022.100452).
The publisher's [workbook](https://ars.els-cdn.com/content/image/1-s2.0-S1535947622002602-mmc1.xlsx)
is downloaded only to a user-selected local directory. The open-access article,
including the deposited supplemental material, is available via
[Europe PMC (PMC9792365)](https://europepmc.org/articles/PMC9792365) under its
stated [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/);
please cite the original publication. This example deliberately does not
redistribute sample-level source or derived data. The publication describes
TMT measurements on 15 Parkinson's disease and 15 control postmortem substantia
nigra samples; this example makes no clinical prediction or group inference.
All metadata and the three pooled MP channels are excluded. The 30 HC/PD
abundance columns are selected by exact header pattern; features are retained
only if every value is finite and strictly positive. Of 9,743 protein features,
1,685 have missing or invalid values and 8,058 remain; no complete feature has
a nonpositive value. Abundances are log2-transformed with no imputation or
variance scaling.

Workbook SHA-256: 312628016ee08f2689c3e3f7efa75d1ed0db9a12f0a7195d2d80868c978fe79b.
The generated matrix SHA-256 depends on the Python version and platform libm
because `math.log2` can differ by one ulp. On the tested Linux/Python version,
the generated matrix SHA-256 was:
eba7cd1298aa5fb32ec700935d3e30581d9e5dc850bafcf2895df44792df6e51.
A macOS review run produced a hash beginning with `078683f2`; the workbook
hash remains fixed.
The script verifies the workbook hash and dimensions before preparing a local
binary file. No workbook, sample-level matrix, loadings, scores, or derived
tables are committed. Do not commit downloaded/generated data.

From the workspace root, use Python ≥ 3.11 (`hashlib.file_digest`), NumPy,
openpyxl and CPU PyTorch, and Julia with its standard LinearAlgebra library.
The measured run used Python 3.12.16, NumPy 2.3.5 and openpyxl 3.1.5.
The comparison script is Linux-only because it uses `os.sched_setaffinity`
and `os.sched_getaffinity`. Replace CPU 0 below if it is outside your
process's permitted affinity set.

~~~sh
WORK=$(mktemp -d)
python examples/proteomics-pca/benchmark/prepare.py \
  --workbook "$WORK/mmc1.xlsx" --matrix "$WORK/omics.bin"
cargo build --locked --release -p proteomics_pca
python examples/proteomics-pca/benchmark/compare.py \
  --matrix "$WORK/omics.bin" --tenferro target/release/proteomics_pca \
  --julia julia --repeats 31 --cpu 0
~~~

If the publisher download fails, manually download the
[publisher workbook](https://ars.els-cdn.com/content/image/1-s2.0-S1535947622002602-mmc1.xlsx)
or the [PMC open-access copy](https://pmc-oa-opendata.s3.amazonaws.com/PMC9792365.1/mmc1.xlsx)
to a local file and pass its path via `--workbook`; both copies must match
the pinned workbook SHA-256.

The binary format is documented in prepare.py; Rust rejects incorrect magic,
dimensions, non-finite values, truncation and trailing bytes. The optional
Rust real-data mode is proteomics_pca --matrix PATH REPEATS.
It prints private intermediate spectra/subspaces for the comparison script;
only aggregate metrics and timing samples should be reported. The normal CI
invocation is unchanged.

### Measurement protocol

Each runtime loads the identical log2 matrix in sample × feature orientation,
using f64 and subtracting the anchor and per-feature mean outside the timed
region. Each runtime computes retained sample and loading factors by both
economy SVD and Gram eigendecomposition, including rank filtering and, for
Gram, recovered loadings. Two seconds of sustained priming per route and five warmups precede interleaved paired
timings in alternating order. Timed operations include the native solver and
factor recovery/extraction, not input loading, centering, reconstruction or
output printing. Tensor layouts and copy costs can differ by ecosystem.
Each process is run sequentially with one CPU affinity and one thread; the
script sets OMP, OpenBLAS, MKL, Julia and PyTorch thread limits and uses
the serial Tenferro CPU engine. This is an end-to-end PCA route comparison,
not a claim that different underlying kernels implement identical algorithms.

Cross-framework validation compares the full squared singular spectrum,
reconstruction and retained-factor orthogonality, and the top-five sample
subspace by its normalized projector error. An explicit spectral-gap check
prevents comparing a split degenerate eigenspace. This dataset has rank 29;
the validator fails if a backend unexpectedly changes it. No speed claims
are made from synthetic fixtures or from a single timing.

### Measured CPU diagnostic (real matrix)

All six backend/route combinations retained rank 29, with the first five PCs
explaining 93.1031% of the measured variance. All relative reconstruction
errors were below 5.0e-15; all squared-spectrum errors versus PyTorch SVD were
below 1.8e-15; all leading-five projector errors were below 2.7e-14. No feature
or sample-level results are required to reproduce these aggregate checks.

On a shared virtual Linux x86-64 host reporting AMD EPYC 9V74, one logical CPU
(affinity 8) and one runtime thread, Rust 1.101.0 release build with Tenferro
0.19.1, PyTorch 2.9.1+cpu (MKL 2024.2), Julia 1.12.6 (OpenBLAS ILP64),
31 measured pairs per runtime:

| Backend | Route | Median ms | P10–P90 ms | Relative reconstruction |
|---|---|---:|---:|---:|
| Tenferro | Economy SVD | 3.886 | 3.788–4.140 | 1.31e-15 |
| Tenferro | Sample-space Gram | 1.960 | 1.847–2.231 | 1.00e-15 |
| PyTorch | Economy SVD | 10.160 | 9.123–11.350 | 3.56e-15 |
| PyTorch | Sample-space Gram | 2.554 | 2.173–2.884 | 4.99e-15 |
| Julia | Economy SVD | 10.928 | 9.659–26.623 | 2.16e-15 |
| Julia | Sample-space Gram | 1.608 | 1.430–1.953 | 1.67e-15 |

Within each runtime, the median of paired per-trial SVD/Gram time ratios
was 1.98 (Tenferro), 3.94 (PyTorch), and 7.06 (Julia); all three methods
recover the same leading subspace for this input. The Gram route has less
work in this sample-deficient case, but the synthetic weak-mode example
demonstrates its loss of resolution. Julia's Gram route was the fastest
observed and Julia's direct route showed a wider timing spread. Tenferro's
direct route was fastest observed. This is descriptive timing from one
shared virtual CPU, not a controlled hardware performance claim: physical
frequency, turbo, exclusivity and other tenants are not observable.
No timing samples were excluded.

[Predeclared protocol](benchmark/PROTOCOL.md) and
[all aggregate correctness metrics and paired timing samples](benchmark/aggregate-results.jsonl)
are recorded; no source or processed biological matrix, sample loadings,
scores or spectra are included. All seven native unit tests and the three
default CI fixtures pass on the same released build.

A full repeat after the non-timed binary-reader Clippy fix reproduced every
correctness metric exactly. In the repeat the median SVD/Gram times were
3.866/1.957 ms (Tenferro), 13.791/3.240 ms (PyTorch), and 10.073/1.556 ms
(Julia). PyTorch and Julia variability reinforces the shared-host limitation;
both runs remain available, including all timing observations, in
[repeat aggregate results](benchmark/aggregate-results-repeat.jsonl).
The released-build Clippy check with warnings denied, formatting check, and
seven unit tests also passed after the parser-only fix.
