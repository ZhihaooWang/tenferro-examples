"""Generate synthetic column-major Float64 inputs shared by all three drivers."""

import hashlib
import json
import os
import random
import struct
import sys
import tempfile
from pathlib import Path

CASES = (64, 512, 2048)
LEFT = 24
RIGHT = 16
MATRICES = 32
SEED = 138916


def atomic_write_bytes(path, writer):
    """Publish a fixture only after its complete contents reach stable storage."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}.".format(path.name), suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            if callable(writer):
                writer(output)
            else:
                output.write(writer)
            output.flush()
            os.fsync(output.fileno())
        os.replace(str(temporary), str(path))
        directory = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def write_fixtures(destination):
    """Atomically publish a complete fixture directory and return its identities.

    An interrupted generation deliberately leaves a sibling ``.incomplete``
    directory for diagnosis.  A retry uses a fresh sibling and cannot expose
    the partial set at ``destination``.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise ValueError("fixture destination already exists: {}".format(destination))
    temporary = Path(
        tempfile.mkdtemp(
            prefix=".{}.".format(destination.name),
            suffix=".incomplete",
            dir=str(destination.parent),
        )
    )

    rng = random.Random(SEED)
    weights = [rng.uniform(-0.5, 0.5) for _ in range(LEFT * RIGHT * MATRICES)]
    hashes = {}
    try:
        for rows in CASES:
            inputs = [rng.uniform(-1.0, 1.0) for _ in range(LEFT * rows)]
            indices = [rng.randrange(MATRICES) for _ in range(rows)]
            raw = struct.pack("<4Q", LEFT, RIGHT, MATRICES, rows)
            raw += struct.pack("<" + "d" * len(weights + inputs), *(weights + inputs))
            raw += struct.pack("<" + "q" * rows, *indices)
            path = temporary / "batch-{}.bin".format(rows)
            atomic_write_bytes(path, raw)
            hashes[rows] = hashlib.sha256(raw).hexdigest()
        directory = os.open(str(temporary), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        if destination.exists() or destination.is_symlink():
            raise ValueError(
                "fixture destination appeared during generation: {}".format(destination)
            )
        os.replace(str(temporary), str(destination))
        parent = os.open(str(destination.parent), os.O_RDONLY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    except BaseException:
        # Preserve the clearly named incomplete sibling as interruption evidence.
        raise
    return hashes


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: fixture.py DESTINATION")
    destination = Path(argv[1])
    if destination.exists():
        raise SystemExit("destination already exists: {}".format(destination))
    hashes = write_fixtures(destination)
    print(json.dumps({str(key): value for key, value in hashes.items()}, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv)
