# Indexed matrix–vector products with eager autodiff

Each column of a vector batch selects one matrix from a shared stack. Gathering
one matrix per column materializes L × R × B elements, including duplicate
matrices. This example computes the same Float64 result four ways with a serial
CPU engine and the released tenferro 0.14.0 crates pinned in the workspace.

From the workspace root, run the Rust-only check used by CI.

```sh
cargo run --locked --release -p indexed_matvec -- --quick
```

The check evaluates all four routes on 64 vectors and compares every output,
the squared loss and all matrix derivatives with an independent scalar
calculation. A mismatch exits with an error.

## Calculation

Let A have shape [L, R, G], X have shape [L, B], and i contain B zero-based
matrix indices. The dimensions here are L = 24, R = 16 and G = 32.

```text
Y[r,b] = sum_l A[l,r,i[b]] X[l,b]
loss   = sum_(r,b) Y[r,b]^2
dA[l,r,g] = 2 sum_(b where i[b] = g) X[l,b] Y[r,b]
```

Only A is active. Repeated indices contribute to the same matrix gradient,
and unselected matrices have zero gradient. All four Rust routes use eager
reverse-mode AD.

| Route | Forward computation | Reusable preparation |
| --- | --- | --- |
| Ordinary (`eager_ordinary`) | Select A along G with `index_select`, then contract the resulting [L, R, B] stack with X using `lb,lrb->rb`. | Common tensor and index construction |
| Manually grouped (`grouped`) | Pack X into [L, K, G], where K is the largest group, and pad shorter groups with zeros. Contract over L with G as a batch axis using `dot_general`, then gather the [R, B] output in its original order. | Packed vectors and restore indices, reusable while X and i stay fixed |
| One-shot sampled (`eager_sampled`) | Call the public eager `einsum_at` on `lb,lrg->rbg` with coordinates `(b, i[b])`. The selected output has shape [R, B], and the call prepares its plan on each invocation. | `Samples` coordinate construction |
| Prepared sampled (`eager_sampled_prepared`) | Use the same equation and coordinates. Prepare with `SampledEinsumPlan::prepare`, then call `SampledEinsumPlan::execute_eager` on each pass. | `Samples` construction and one-time plan preparation for compatible inputs and the same coordinates |

The grouped gather discards padded columns before the loss. Skewed index
distributions can increase padding. Both sampled calls include internal
selection and restoration in the operation.

[`src/workload.rs`](src/workload.rs) contains the computations and preparation.
[`src/fixture.rs`](src/fixture.rs) generates or reads inputs and checks results.
[`src/main.rs`](src/main.rs) handles the command line, validation and timings.

## Optional cross-language check on Linux

Use Python 3 with NumPy and CPU PyTorch, Julia with its standard libraries,
and util-linux `taskset`. Set `CPU` to one available CPU number and choose a
new output directory.

```sh
python3 -B -m unittest discover -s examples/indexed-matvec
taskset -c "$CPU" python3 -B examples/indexed-matvec/run_compare.py outputs/check --smoke
```

[`fixture.py`](fixture.py) creates shared inputs for B = 64, 512 and 2,048
with seed 138916. The file contains four little-endian u64 dimensions
(L, R, G, B), column-major f64 A and X, and B signed 64-bit indices. The Rust
quick check uses its own generator. [`pytorch_compare.py`](pytorch_compare.py)
uses `index_select`, `bmm` and autograd. [`julia_compare.jl`](julia_compare.jl)
uses BLAS matrix–vector products and an analytic gradient accumulated with
rank-one updates.

The driver checks input hashes, shapes, every output, the scalar loss and all
12,288 matrix derivatives across the six routes. It uses absolute and
relative tolerances of 1e-10. The Rust routes also check these values against
the scalar reference.

For local timing diagnostics, omit `--smoke` and use a fresh directory.

```sh
taskset -c "$CPU" python3 -B examples/indexed-matvec/run_compare.py outputs/timings
```

For each batch size, the driver starts three Rust processes, three PyTorch
processes, and three Julia processes. Each Rust process runs all four Rust
routes. Each route performs one warmup, one untimed validation and 21 timed
passes per process. The driver prints the median of the three
process medians of forward plus backward time. Forward includes selection,
contraction and loss. The JSON files retain checked values, individual
samples, runtime information and separate Rust timings for common input
construction, grouping, `Samples` construction, reusable plan preparation
and per-pass session setup. The compute times exclude those separate setup
costs, input generation, validation readback and serialization. One-shot
`einsum_at` still includes its internal planning in forward.

The driver uses a fixed-count warmup and leaves host contention unmonitored.
Timing output is a local diagnostic. CI checks correctness.

## Pinned upstream reproduction

The upstream change groups repeated matrix selections in CPU eager
`einsum_at`. [tenferro-rs #3165](https://github.com/tensor4all/tenferro-rs/pull/3165)

Run the same committed example against the merge's first parent and the
merge itself, with the same dependency lock and fixture bytes. Use temporary
workspaces outside this checkout. The release workspace uses the crates.io
pins throughout.

Run this from the examples repository root with Rust 1.100.0, `CPU` set and
the comparison tools above installed. The recorded fixtures used Python
3.12.3 and NumPy 1.26.4. The exact scratch lock and raw reports are in the
run-local handoff. Set `PAIR_LOCK` to that saved `Cargo.lock` to reproduce
the original dependency resolution. Otherwise Cargo resolves one new lock
on the before side and uses it for both builds.

```bash
set -euo pipefail
unset CARGO_TARGET_DIR
pair=$(mktemp -d)
E=examples/indexed-matvec
before=2879ed9b90edc40063376380cbcc0a4f503c42e5
merged=0b30a6cdad8b522044582b05a0b331b96f208be3
git clone --no-checkout https://github.com/tensor4all/tenferro-rs.git "$pair/upstream"
git -C "$pair/upstream" worktree add --detach "$pair/before" "$before"
git -C "$pair/upstream" worktree add --detach "$pair/merged" "$merged"
test "$(git -C "$pair/merged" rev-parse HEAD^1)" = "$before"

for side in before merged; do
  d="$pair/run-$side"
  mkdir "$d"
  git archive HEAD "$E" | tar -x -C "$d"
  git rev-parse HEAD > "$d/example-revision.txt"
  git -C "$pair/$side" rev-parse HEAD > "$d/revision.txt"
  {
    cat <<'TOML'
[workspace]
resolver = "2"
members = ["examples/indexed-matvec"]

[workspace.package]
edition = "2021"
license = "MIT OR Apache-2.0"

[workspace.dependencies]
TOML
    for crate in tenferro-ad tenferro-cpu tenferro-einsum tenferro-runtime tenferro-tensor; do
      printf '%s = { path = "../%s/crates/%s" }\n' "$crate" "$side" "$crate"
    done
  } > "$d/Cargo.toml"

  if [ "$side" = merged ]; then
    cp "$pair/run-before/Cargo.lock" "$d/"
  elif [ -n "${PAIR_LOCK:-}" ]; then
    cp "$PAIR_LOCK" "$d/Cargo.lock"
  else
    cargo generate-lockfile --manifest-path "$d/Cargo.toml"
  fi

  (
    cd "$d"
    cargo tree --locked -p indexed_matvec --depth 1
    cargo test --locked --release -p indexed_matvec
    taskset -c "$CPU" python3 -B "$E/run_compare.py" check --smoke
    sha256sum target/release/indexed_matvec
  )
done

cmp "$pair/run-before/Cargo.lock" "$pair/run-merged/Cargo.lock"
before_check="$pair/run-before/check"
merged_check="$pair/run-merged/check"
for b in 64 512 2048; do
  cmp "$before_check/inputs/batch-$b.bin" "$merged_check/inputs/batch-$b.bin"
done
```

Run the following in the same shell to compare corresponding Rust outputs
and print maximum absolute differences by batch size, route and field. To
replay archived reports, set `before_check` and `merged_check` to the two
saved smoke directories.

```sh
python3 -B - "$before_check" "$merged_check" <<'PYTHON'
import json
from math import isfinite
from pathlib import Path
import sys

before, merged = map(Path, sys.argv[1:])
routes = ("eager_ordinary", "grouped", "eager_sampled", "eager_sampled_prepared")
atol = rtol = 1e-10

print("B,route,max_abs_y,max_abs_loss,max_abs_gradient")
for batch in (64, 512, 2048):
    name = f"{batch}-0-rust.json"
    ref = json.loads((before / name).read_text())
    actual = json.loads((merged / name).read_text())
    shape = {"l": 24, "r": 16, "g": 32, "rows": batch}
    if ref["shape"] != shape or actual["shape"] != shape:
        raise SystemExit(f"B={batch}: shape mismatch")
    if ref["fixture_sha256"] != actual["fixture_sha256"]:
        raise SystemExit(f"B={batch}: fixture hash mismatch")
    if any(set(report["measurements"]) != set(routes) for report in (ref, actual)):
        raise SystemExit(f"B={batch}: unexpected Rust routes")

    for route in routes:
        expected = ref["measurements"][route]["first"]
        measured = actual["measurements"][route]["first"]
        maxima = []
        for field, count in (("y", 16 * batch), ("loss", 1), ("gradient", 12_288)):
            x, y = measured[field], expected[field]
            if field == "loss":
                x, y = [x], [y]
            if len(x) != count or len(y) != count:
                raise SystemExit(f"B={batch} {route}: incomplete {field}")
            maximum = 0.0
            for i, (value, reference) in enumerate(zip(x, y)):
                error = abs(value - reference)
                if not isfinite(error) or error > atol + rtol * abs(reference):
                    raise SystemExit(f"B={batch} {route} {field}[{i}]: {error} exceeds tolerance")
                maximum = max(maximum, error)
            maxima.append(maximum)
        print(batch, route, *maxima, sep=",")
PYTHON
```

Run the diagnostic command from each temporary workspace to collect paired
Rust timings. PyTorch and Julia are cross-language references. Numerical
results and timing limits are recorded in the [work log](../../docs/worklogs/indexed-matvec.md).
