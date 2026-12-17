"""Diagnostic CPU comparison. Run from the workspace root on Linux."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from fixture import CASES, LEFT, MATRICES, RIGHT, write_fixtures

HERE = Path(__file__).resolve().parent
ROUTES = (("eager_ordinary", "grouped", "eager_sampled", "eager_sampled_prepared"),
          ("pytorch_eager",), ("julia_blas",))
ROUTE_LABELS = {
    "grouped": "grouped (manually prepacked Rust)",
    "julia_blas": "julia_blas (analytic gradient)",
}


def check_reports(reports, digest, shape, repeats):
    """Compare every value against the Rust route checked by a scalar reference."""
    if len(reports) != len(ROUTES):
        raise ValueError("missing implementation")
    reference = reports[0]["measurements"]["eager_ordinary"]["first"]
    lengths = {"y": shape["r"] * shape["rows"], "loss": 1,
               "gradient": shape["l"] * shape["r"] * shape["g"]}
    maximum = 0.
    for report, routes in zip(reports, ROUTES):
        if report["shape"] != shape or report["fixture_sha256"] != digest:
            raise ValueError("input mismatch")
        if set(report["measurements"]) != set(routes):
            raise ValueError("unexpected set of implementations")
        for route in routes:
            row = report["measurements"][route]
            if len(row["samples"]) != repeats:
                raise ValueError(f"{route} has missing or extra samples")
            for sample in row["samples"]:
                for key in ("forward_ns", "backward_ns"):
                    if type(sample[key]) is not int or sample[key] < 0:
                        raise ValueError(f"{route} has invalid {key}")
            for key, length in lengths.items():
                actual, expected = row["first"][key], reference[key]
                if key == "loss":
                    actual, expected = [actual], [expected]
                if len(actual) != length or len(expected) != length:
                    raise ValueError(f"{route} has an incomplete {key}")
                for pos, (x, y) in enumerate(zip(actual, expected)):
                    error = abs(x - y)
                    if not math.isfinite(error) or error > 1e-10 * (1 + abs(y)):
                        raise ValueError(f"{route} disagrees at {key}[{pos}]")
                    maximum = max(maximum, error)
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory for inputs and raw JSON")
    parser.add_argument("--smoke", action="store_true", help="one correctness check per size")
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("pin to one available CPU with taskset -c CPU")
    repeats, processes = (1, 1) if args.smoke else (21, 3)
    env = dict(os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", JULIA_NUM_THREADS="1")
    build = subprocess.check_output(
        ["cargo", "build", "--locked", "--release", "-p", "indexed_matvec",
         "--message-format=json"], env=env, text=True)
    binary = next(item["executable"] for item in map(json.loads, build.splitlines())
                  if item.get("executable") and item["target"]["name"] == "indexed_matvec")
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=False)
    hashes = write_fixtures(out / "inputs")
    results = []
    for rows in CASES:
        path = out / "inputs" / f"batch-{rows}.bin"
        digest = hashes[rows]
        commands = [
            [binary, "--input", path, "--fixture-sha256", digest, "--repeats", str(repeats)],
            [sys.executable, HERE / "pytorch_compare.py", path, str(repeats)],
            ["julia", "--startup-file=no", "--threads=1", HERE / "julia_compare.jl", path, str(repeats)],
        ]
        shape = {"l": LEFT, "r": RIGHT, "g": MATRICES, "rows": rows}
        for rep in range(processes):
            reports = []
            for name, command in zip(("rust", "pytorch", "julia"), commands):
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError("fixture changed")
                raw = subprocess.check_output(command, env=env)
                (out / f"{rows}-{rep}-{name}.json").write_bytes(raw)
                reports.append(json.loads(raw))
            error = check_reports(reports, digest, shape, repeats)
            results.append((rows, reports, error))

    print(f"Checked all outputs, losses and gradients. Max absolute difference {max(r[2] for r in results):.3g}")
    if args.smoke:
        return
    print("Diagnostic medians in ms, one CPU, fixed inputs. Setup is reported separately.")
    for rows in CASES:
        runs = [reports for size, reports, _ in results if size == rows]
        pack = statistics.median(reports[0]["grouping_setup_ns"] for reports in runs)
        print(f"B={rows}, one-time grouping {pack / 1e6:.4f} ms")
        for key in ("sample_setup_ns", "plan_setup_ns"):
            print(f"  {key}: {statistics.median(run[0][key] for run in runs)} ns")
        for i, routes in enumerate(ROUTES):
            for route in routes:
                medians = []
                for reports in runs:
                    samples = reports[i]["measurements"][route]["samples"]
                    medians.append(statistics.median(
                        s["forward_ns"] + s["backward_ns"] for s in samples))
                label = ROUTE_LABELS.get(route, route)
                print(f"  {label:<34} {statistics.median(medians) / 1e6:.4f}")


if __name__ == "__main__":
    main()
