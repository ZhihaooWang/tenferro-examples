# Predeclared real-data diagnostic timing protocol
Baseline example commit 8391844d3a2bf4cf8665433fde3911bfafad823f; candidate code fd3fd0fb2ab025b23f158d1f44912f00aa295b2b (unpublished local commit).
Both candidate IDs in this file identify local commits, not GitHub revisions: the protocol
was recorded locally before the runs and is preserved in this PR, not independently
timestamped in a public commit before measurement. Baseline example is synthetic-only and has no real-data timing path, so no before/after speedup is asserted. This is a descriptive six-cell cross-runtime comparison, not a tuning experiment or performance release gate.

- Real matrix SHA256 eba7cd1298aa5fb32ec700935d3e30581d9e5dc850bafcf2895df44792df6e51, shape 30×8058, f64; same log2 input and anchor centering prior to timing.
- Released Tenferro 0.19.1, Rust release profile rustc 1.101.0; PyTorch 2.9.1+cpu/MKL; Julia 1.12.6/OpenBLAS. Public APIs only; no vendor source.
- Host advertised AMD EPYC 9V74 80-Core Processor; virtual affinity CPU 8, one thread per backend, sequential runtimes. Physical frequency/turbo, exclusivity, other tenants not observable. Other worker was asked to use 0–7. No other commands from this agent during benchmark. This shared virtual host does not establish an exclusive performance campaign; timings are descriptive and may be affected by host activity.
- Two seconds priming per route, five warmup calls then 31 paired repetitions, alternating route order. Time starts after loading and centering, ends after retained mode extraction/loading recovery; no I/O, reconstruction tests or serialization. Timings must be finite, positive, length 31. All cases included; no selection or retry for favorable timing. 10th/90th quantiles and median; within-runtime paired direct/Gram ratios. No claimed winner beyond observed times.
- Validity gates: every backend rank 29; finite relative reconstruction, maximum orthogonality error, relative squared-spectrum and top-5 projector discrepancy all <1e-9; spectral gap at k=5. No numeric speed threshold because the requested comparison is descriptive, not moving dispatch or claiming improvement. If validity fails, retain failed run and repair correctness before a fresh complete run, not cherry-pick results.
- Earlier Torch/Julia one-repeat runs were syntax/correctness smoke, not benchmark timing evidence; their times are excluded.

Second complete execution predeclared: after the Clippy-only fixed-size binary reader change (unpublished local candidate 999cb0f1d49c3613fb4577530d7cde476c841e97), run all six cells again with the identical protocol; retain both runs, not selectively replace timing records.
