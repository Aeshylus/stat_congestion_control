"""Convert challenge trajectories to the local input format for prepare.py."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def convert_trajectories(data_root):
    for subset in ("testbed", "emulated"):
        input_dir = data_root / f"{subset}_dataset"
        output_dir = data_root / f"{subset}_dataset_pickle"
        paths = sorted(input_dir.glob("*.json"))
        if not paths:
            raise FileNotFoundError(f"No challenge JSON files directly in {input_dir}")
        output_dir.mkdir(exist_ok=True)
        for source in paths:
            with source.open(encoding="utf-8") as stream:
                observations = np.asarray(json.load(stream)["observations"], dtype=np.float32)
            if observations.ndim != 2 or observations.shape[1] != 150:
                raise ValueError(f"Expected observations with shape (N, 150) in {source}")
            destination = output_dir / f"{source.stem}.pkl"
            with destination.open("wb") as stream:
                pickle.dump({"observations": observations}, stream, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"{subset}: converted {len(paths):,} trajectories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing both extracted subsets")
    convert_trajectories(parser.parse_args().data)
