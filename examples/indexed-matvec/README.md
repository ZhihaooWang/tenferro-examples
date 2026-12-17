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

## Skewed indexes on Linux

The optional [bucketed probe](examples/bucketed_probe.rs) groups matrices
with similar selection counts. It uses `index_select` and `dot_general`
with the released dependencies pinned in this workspace. The probe checks
the output, squared loss, and all matrix derivatives against the scalar
reference before collecting samples.

From the workspace root, run the small correctness check.

```sh
RAYON_NUM_THREADS=1 cargo run --locked --release -p indexed_matvec \
  --example bucketed_probe -- - bucketed 0 0
```

To compare the `sampled`, `prepared`, and `bucketed` routes, replace
`-` with the same binary input file, select each route in a separate
invocation, and pass the number of repetitions and warmup milliseconds.
The executable reports its CPU affinity on Linux. Use `taskset` and
`RAYON_NUM_THREADS=1` for a serial comparison. The `prepared` route reports
its one-time plan setup separately. The manual `bucketed` route builds its
grouping during each forward pass.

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

### Contiguous column copies

The optional column-copy comparison fixes tenferro at the #3165 merge on
both sides. It compares two copies of the published `strided-basic 0.18.0`
source, with only `src/gather_plan.rs` patched on the candidate side. The
patch comes from the still-open proposal pinned below. The release workspace
and CI use crates.io tenferro 0.14.0. [strided-rs #596](https://github.com/tensor4all/strided-rs/pull/596)

This comparison isolates contiguous column copies in the stack layout used
by eager sampled einsum. The B = 512 trace also reaches the column-copy
path in the manually grouped route's output restoration. See the
[work log](../../docs/worklogs/indexed-matvec.md) for the trace coverage,
numerical agreement, and timing limits.

Start in the examples checkout with `CPU` set as above. Provide absolute
paths to clones containing the commits below as `TENFERRO_REPO` and
`STRIDED_REPO`, and to the cached crates.io archive
`strided-basic-0.18.0.crate` as `STRIDED_ARCHIVE`. Fetch the proposal's
`refs/pull/596/head` into the strided clone if the candidate commit is
missing. Set `PAIR_LOCK` to the historical lock from the #3165 comparison
to reproduce the recorded dependency resolution.

```bash
set -euo pipefail
pair=$(mktemp -d)
E=examples/indexed-matvec
tf=0b30a6cdad8b522044582b05a0b331b96f208be3
sb=7f57d009618ceff064a0a964c50328ea505dbad7
sc=911f6c7072037626684530b1c528c16038df1133
archive_sha=a6719a2b3596596506a9e99febd0ee69222ff2ed4379692d277580a7bbb621df
patch_sha=bac162cbe95f027590af04b269981aa5dcb62e8ed14926d8a3fb7ddcb20c9c6f
patch="$pair/column-copy.patch"
mkdir "$pair/tenferro"
example=$(git rev-parse HEAD)
printf '%s\n' "$example" > "$pair/example-revision.txt"
git -C "$TENFERRO_REPO" rev-parse "$tf^{commit}" > "$pair/tenferro-revision.txt"
git -C "$STRIDED_REPO" rev-parse "$sb^{commit}" "$sc^{commit}" > "$pair/strided-revisions.txt"
git -C "$TENFERRO_REPO" archive "$tf" | tar -x -C "$pair/tenferro"
git -C "$STRIDED_REPO" diff "$sb" "$sc" -- strided-basic/src/gather_plan.rs > "$patch"
printf '%s  %s\n' "$patch_sha" "$patch" | sha256sum -c -
printf '%s  %s\n' "$archive_sha" "$STRIDED_ARCHIVE" | sha256sum -c -

for side in baseline candidate; do
  d="$pair/$side"
  mkdir -p "$d/vendor/strided-basic"
  git archive "$example" "$E" | tar -x -C "$d"
  tar -xf "$STRIDED_ARCHIVE" --strip-components=1 -C "$d/vendor/strided-basic"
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
      printf '%s = { path = "../tenferro/crates/%s" }\n' "$crate" "$crate"
    done
    cat <<'TOML'

[patch.crates-io]
strided-basic = { path = "vendor/strided-basic" }
TOML
  } > "$d/Cargo.toml"
done

old="$pair/baseline/vendor/strided-basic"
new="$pair/candidate/vendor/strided-basic"
(
  cd "$new"
  export GIT_CEILING_DIRECTORIES="$pair/candidate/vendor"
  git apply --check -p2 "$patch"
  git apply -p2 "$patch"
  git apply --reverse --check -p2 "$patch"
)
LC_ALL=C diff -qr "$old" "$new" > "$pair/vendor.diff" || test "$?" = 1
printf 'Files %s/src/gather_plan.rs and %s/src/gather_plan.rs differ\n' "$old" "$new" |
  cmp - "$pair/vendor.diff"
cmp "$pair/baseline/Cargo.toml" "$pair/candidate/Cargo.toml"

base="$pair/baseline/Cargo.toml"
if [ -n "${PAIR_LOCK:-}" ]; then
  seed_sha=b1a2973e0523320156fc17de497e867d96ff1390cd02a8c1856acb16afa5b889
  printf '%s  %s\n' "$seed_sha" "$PAIR_LOCK" | sha256sum -c -
  cp "$PAIR_LOCK" "$pair/baseline/Cargo.lock"
  cargo +1.100.0 tree --offline --manifest-path "$base" -p indexed_matvec -e features \
    > "$pair/lock-resolution.txt"
  diff -u "$PAIR_LOCK" "$pair/baseline/Cargo.lock" > "$pair/lock.diff" || test "$?" = 1
  lock_sha=79a5e552b0e1ce82d1024d047c43cab632b8e6e6a18dfce5c628772289287e33
  printf '%s  %s\n' "$lock_sha" "$pair/baseline/Cargo.lock" | sha256sum -c -
else
  cargo +1.100.0 generate-lockfile --manifest-path "$base"
fi
cp "$pair/baseline/Cargo.lock" "$pair/candidate/Cargo.lock"

for side in baseline candidate; do
  d="$pair/$side"
  args=(--locked --manifest-path "$d/Cargo.toml")
  export CARGO_TARGET_DIR="$d/target"
  cargo +1.100.0 tree "${args[@]}" -p indexed_matvec -e features > "$d/features.txt"
  cargo +1.100.0 tree "${args[@]}" -i strided-basic@0.18.0 > "$d/overlay.txt"
  expected="strided-basic v0.18.0 ($d/vendor/strided-basic)"
  test "$(head -n1 "$d/overlay.txt")" = "$expected"
  sed -n 's/^.*\(strided-basic v.*\)$/\1/p' "$d/features.txt" |
    sed 's/ (\*)$//' | sort -u > "$d/strided-basic-packages.txt"
  printf '%s\n' "$expected" | cmp - "$d/strided-basic-packages.txt"
  sed "s|$d|<workspace>|g" "$d/features.txt" > "$d/features.normalized.txt"
  cargo +1.100.0 test "${args[@]}" --release -p indexed_matvec
  cargo +1.100.0 build "${args[@]}" --release -p indexed_matvec
done
cmp "$pair/baseline/features.normalized.txt" "$pair/candidate/features.normalized.txt"
cmp "$pair/baseline/Cargo.lock" "$pair/candidate/Cargo.lock"
sha256sum "$patch" "$pair/"*/Cargo.lock "$pair/"*/target/release/indexed_matvec
```

Inspect the matched feature trees for the resolved `strided` and
`threadteam` versions and features. In the seeded resolution,
Cargo changes the registry identity of `strided-basic 0.18.0` to the
local overlay. Review `lock.diff` for this single package source change
and its rendered dependency references. Without the historical lock,
resolve dependencies once with the same source patch and share the new
lock across both builds. Fresh offline resolution may fail when
`pin-project-lite 0.2.17` is the only cached version and is yanked. Use
the historical seed with its dependencies cached, or allow Cargo to fetch
dependencies for the fresh shared lock.

Generate the shared inputs once in the scratch directory. Hash each input
outside the example before and after both invocations. The Rust command
reports the digest it receives.

```bash
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
python3 -B "$pair/baseline/$E/fixture.py" "$pair/inputs" > "$pair/fixture-hashes.json"
for b in 64 512 2048; do
  fixture="$pair/inputs/batch-$b.bin"
  digest=$(sha256sum "$fixture" | cut -d' ' -f1)
  for side in baseline candidate; do
    d="$pair/$side"
    printf '%s  %s\n' "$digest" "$fixture" | sha256sum -c -
    taskset -c "$CPU" "$d/target/release/indexed_matvec" --input "$fixture" \
      --fixture-sha256 "$digest" --repeats 1 > "$d/$b-0-rust.json" 2> "$d/$b.stderr"
    printf '%s  %s\n' "$digest" "$fixture" | sha256sum -c -
  done
done
before_check="$pair/baseline"
merged_check="$pair/candidate"
```

Run the Python comparison from the #3165 recipe with these report
directories to check every corresponding output, loss and matrix
derivative. Each input invocation runs the independent scalar check too.

For the B = 512 path trace, copy the candidate manifest, lock and sources
to a fresh scratch workspace next to both builds.

```bash
trace=$(mktemp -d "$pair/trace.XXXXXX")
cp "$pair/candidate/"{Cargo.toml,Cargo.lock} "$trace/"
cp -R "$pair/candidate/"{examples,vendor} "$trace/"
```

In the trace copy alone, add `eprintln!("route={}", route.name());` just
inside `for route in Route::ALL {` in the example's `src/main.rs`. Add
`eprintln!("column-copy rows={rows}");` just before the
`self.execute_column_copy(dest, operand, start_indices, rows, exec);` call
in `vendor/strided-basic/src/gather_plan.rs`. Then build and collect one
pinned report with that copy.

```bash
CARGO_TARGET_DIR="$trace/target" cargo +1.100.0 build --locked --release \
  --manifest-path "$trace/Cargo.toml" -p indexed_matvec
cmp "$trace/Cargo.lock" "$pair/candidate/Cargo.lock"
fixture="$pair/inputs/batch-512.bin"
digest=$(sha256sum "$fixture" | cut -d' ' -f1)
printf '%s  %s\n' "$digest" "$fixture" | sha256sum -c -
taskset -c "$CPU" "$trace/target/release/indexed_matvec" \
  --input "$fixture" --fixture-sha256 "$digest" --repeats 1 \
  > "$trace/report.json" 2> "$trace/stderr.txt"
printf '%s  %s\n' "$digest" "$fixture" | sha256sum -c -
cat "$trace/stderr.txt"
```

Check the sampled route sections for `column-copy rows=24` (packing) and
`column-copy rows=16` (restoration). The trace build is for path
verification. The timed comparison uses the uninstrumented binaries.
