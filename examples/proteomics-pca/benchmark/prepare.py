"""Download the published Jang et al. workbook and produce a local matrix.

No source or transformed data should be committed. Format: 8-byte magic, two
little-endian u64 dimensions (samples, features), then feature-major f64 log2
abundances. All runtimes center identically before their timed PCA.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import urllib.request
import openpyxl

URL = "https://ars.els-cdn.com/content/image/1-s2.0-S1535947622002602-mmc1.xlsx"
USER_AGENT = "tenferro-examples/0.1 (+https://github.com/tensor4all/tenferro-examples)"
SHA256 = "312628016ee08f2689c3e3f7efa75d1ed0db9a12f0a7195d2d80868c978fe79b"
HEADER = re.compile(r"Abundances \(Grouped\): F[123], (?:126|127N|127C|128N|128C|129N|129C|130N|130C|131N)_(?:HC|PD)")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def prepare(workbook, output):
    if sha(workbook) != SHA256:
        raise ValueError("publisher workbook SHA256 mismatch")
    w = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    rows = w["ProteinTable"].values
    headers = next(rows)
    indices = [i for i, h in enumerate(headers) if isinstance(h, str) and HEADER.fullmatch(h)]
    if len(indices) != 30 or len(set(headers[i] for i in indices)) != 30:
        raise ValueError("expected 30 unique HC/PD abundance columns")
    features, seen, invalid, nonpositive = [], 0, 0, 0
    for row in rows:
        seen += 1
        values = [row[i] for i in indices]
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
            invalid += 1
            continue
        if any(x <= 0 for x in values):
            nonpositive += 1
            continue
        features.append([math.log2(x) for x in values])
    w.close()
    if seen != 9743 or len(features) != 8058:
        raise ValueError(f"unexpected source/retained dimensions: {seen}/{len(features)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        f.write(b"PCAOMICS")
        f.write(struct.pack("<QQ", 30, len(features)))
        for column in features:
            f.write(struct.pack("<30d", *column))
    print(json.dumps({"source_sha256": SHA256,"matrix_sha256":sha(output),
        "source_features":seen,"invalid_or_missing":invalid,"nonpositive":nonpositive,
        "retained_features":len(features),"sample_columns":len(indices),
        "orientation":"samples x features, feature-major, log2, not centered"},indent=2))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workbook", type=Path, required=True)
    p.add_argument("--matrix", type=Path, required=True)
    args = p.parse_args()
    if not args.workbook.exists():
        args.workbook.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request) as source, args.workbook.open("wb") as dest:
            shutil.copyfileobj(source, dest)
    prepare(args.workbook,args.matrix)

if __name__ == "__main__":
    main()
