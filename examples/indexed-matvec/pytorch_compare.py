"""PyTorch CPU baseline using index_select, bmm and autograd."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def parallel_backend():
    backends = []
    if torch.backends.mkl.is_available():
        backends.append("mkl")
    if torch.backends.openmp.is_available():
        backends.append("openmp")
    return "+".join(backends) or "none"


def main(argv):
    if len(argv) != 3:
        raise SystemExit("usage: pytorch_compare.py FIXTURE SAMPLES")
    path = Path(argv[1])
    sample_count = int(argv[2])
    if sample_count <= 0:
        raise ValueError("SAMPLES must be positive")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("PyTorch did not honor its one-thread budget")

    raw = path.read_bytes()
    words = np.frombuffer(raw, dtype="<u8")
    floats = np.frombuffer(raw, dtype="<f8")
    left, right, matrices, rows = map(int, words[:4])
    matrix_end = 4 + left * right * matrices
    input_end = matrix_end + left * rows
    weights = torch.from_numpy(
        floats[4:matrix_end].copy().reshape(matrices, right, left)
    ).requires_grad_()
    inputs = torch.from_numpy(
        floats[matrix_end:input_end].copy().reshape(rows, left, 1)
    )
    indices = torch.from_numpy(words[input_end:].astype("int64"))
    if len(indices) != rows or not torch.all((indices >= 0) & (indices < matrices)):
        raise ValueError("fixture has invalid indices or trailing data")

    def evaluate():
        start = time.perf_counter_ns()
        selected = torch.index_select(weights, 0, indices)
        selected_at = time.perf_counter_ns()
        outputs = torch.bmm(selected, inputs).squeeze(-1)
        contracted_at = time.perf_counter_ns()
        loss = outputs.square().sum()
        forward_at = time.perf_counter_ns()
        (gradient,) = torch.autograd.grad(loss, weights)
        stop = time.perf_counter_ns()
        timing = {
            "forward_ns": forward_at - start,
            "backward_ns": stop - forward_at,
            "selection_ns": selected_at - start,
            "contraction_ns": contracted_at - selected_at,
        }
        return timing, outputs, loss, gradient

    evaluate()  # Untimed warmup.
    _, validation_output, validation_loss, validation_gradient = evaluate()
    samples = []
    for _ in range(sample_count):
        timing, _, _, _ = evaluate()
        samples.append(timing)

    report = {
        "rows": rows,
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "shape": {"l": left, "r": right, "g": matrices, "rows": rows},
        "environment": {
            "python_executable": sys.executable,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "numpy_file": np.__file__,
            "pytorch": torch.__version__,
            "pytorch_file": torch.__file__,
            "affinity": sorted(os.sched_getaffinity(0)),
            "intraop_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "parallel_backend": parallel_backend(),
            "parallel_info": torch.__config__.parallel_info(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "measurements": {
            "pytorch_eager": {
                "samples": samples,
                "warmup_iterations": 1,
                "validation_runs": 1,
                "timing_runs": sample_count,
                "timed_readbacks": 0,
                "first": {
                    "y": validation_output.detach().reshape(-1).tolist(),
                    "loss": validation_loss.item(),
                    "gradient": validation_gradient.detach().reshape(-1).tolist(),
                },
            }
        },
    }
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv)
