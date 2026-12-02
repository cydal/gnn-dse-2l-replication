"""Sample N ProgramGraph.pb files from ProGraML's Zenodo DeepDataFlow corpus
(zenodo.org/record/4247595, DOI 10.5281/zenodo.4247595) without downloading
the full 3.76GB `graphs_20.06.01.tar.bz2` to disk first.

Verified (see notes/STATUS.md): the brief's originally-named
`llvm_ir_20.06.01.tar.bz2` contains only raw `.ll` text, no graphs -- the
pre-built ProGraML graphs (one `*.ProgramGraph.pb` protobuf per source file)
are in the separate `graphs_20.06.01.tar.bz2`, used here instead.

Sampling method: reservoir sampling (Algorithm R) in a single streaming
pass over the tar stream -- gives a true uniform-random sample over the
full ~469K-file population without a separate listing pass or downloading
the whole archive to disk. The tradeoff is CPU time: because tar is a
sequential format, reaching member N still means decompressing through
every member before it, so a full pass touches the whole compressed
stream regardless of sample size.

Usage:
  python sample_corpus.py --n 10000 --seed 42 --out /path/to/corpus_dir
"""
import argparse
import os
import random
import sys
import tarfile
import time
import urllib.request

GRAPHS_URL = "https://zenodo.org/api/records/4247595/files/graphs_20.06.01.tar.bz2/content"
MEMBER_PREFIX = "dataflow/graphs/"
MEMBER_SUFFIX = ".ProgramGraph.pb"


def reservoir_sample_pb_files(url, n, seed, progress_every=20000):
    """Single streaming pass; returns list of (member_name, raw_bytes)."""
    rng = random.Random(seed)
    reservoir = []  # list of (name, bytes)
    seen = 0
    t0 = time.time()

    resp = urllib.request.urlopen(url, timeout=60)
    with tarfile.open(fileobj=resp, mode="r|bz2") as tf:
        for member in tf:
            if not member.isfile():
                continue
            if not (member.name.startswith(MEMBER_PREFIX) and member.name.endswith(MEMBER_SUFFIX)):
                continue
            f = tf.extractfile(member)
            data = f.read()
            if seen < n:
                reservoir.append((member.name, data))
            else:
                j = rng.randint(0, seen)
                if j < n:
                    reservoir[j] = (member.name, data)
            seen += 1
            if seen % progress_every == 0:
                elapsed = time.time() - t0
                print(f"  seen={seen} reservoir_full={len(reservoir) == n} elapsed={elapsed:.0f}s", flush=True)
    print(f"done: saw {seen} candidate members in {time.time() - t0:.0f}s", flush=True)
    return reservoir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, help="output directory for sampled .pb files")
    ap.add_argument("--url", default=GRAPHS_URL)
    ap.add_argument("--progress_every", type=int, default=20000)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    sample = reservoir_sample_pb_files(args.url, args.n, args.seed, progress_every=args.progress_every)
    print(f"writing {len(sample)} sampled graphs to {args.out}", flush=True)
    manifest_path = os.path.join(args.out, "manifest.txt")
    with open(manifest_path, "w") as manifest:
        for name, data in sample:
            fname = os.path.basename(name)
            with open(os.path.join(args.out, fname), "wb") as f:
                f.write(data)
            manifest.write(fname + "\n")
    print(f"wrote manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
