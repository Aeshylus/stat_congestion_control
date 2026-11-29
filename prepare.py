"""Extract the two delay fields from trusted local challenge pickles."""

import argparse
import hashlib
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def read_delay(path):
    with path.open("rb") as stream:
        observations = pickle.load(stream)["observations"]
    if observations.ndim != 2 or observations.shape[1] != 150:
        raise ValueError(f"Unexpected observation shape in {path}: {observations.shape}")
    delay = np.ascontiguousarray(observations[:, 30:50], dtype=np.float32)
    digest = hashlib.blake2b(delay, digest_size=16).hexdigest()
    return path.name, digest, delay


def extract(source, output, workers):
    paths = sorted(source.glob("*.pkl"))
    if not paths:
        raise FileNotFoundError(f"No pickles in {source}")
    output.mkdir(parents=True, exist_ok=True)
    offsets = [0]
    names, digests, duplicates = [], [], []
    seen = {}
    temporary = output / "delays.tmp"
    with temporary.open("wb") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), 1000):
            for name, digest, delay in pool.map(read_delay, paths[start:start + 1000]):
                if digest in seen:
                    duplicates.append([name, seen[digest]])
                    continue
                seen[digest] = name
                names.append(name)
                digests.append(digest)
                stream.write(delay)
                offsets.append(offsets[-1] + len(delay))
            print(f"{source.name}: {min(start + 1000, len(paths)):,}/{len(paths):,}", flush=True)
    temporary.replace(output / "delays.f32")
    manifest = {"files": len(paths), "names": names, "digests": digests,
                "offsets": offsets, "duplicates": duplicates}
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("C:/data"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for dataset in ("emulated", "testbed"):
        extract(args.data / f"{dataset}_dataset_pickle", args.cache / dataset, args.workers)
