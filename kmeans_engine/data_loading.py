import hashlib
import os
import time

import numpy as np
import pandas as pd

from . import synthetic_data
from .synthetic_data import FEATURE_COLUMNS, IDENTIFIER_COLUMN, REFERENCE_COLUMN

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIRECTORY = os.path.join(PROJECT_ROOT, "data")
DATASET_PATH = os.path.join(DATA_DIRECTORY, "investors_1M.csv")
SYNTHETIC_DIRECTORY = os.path.join(DATA_DIRECTORY, "synthetic")


def load_investors(path=DATASET_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{os.path.basename(path)} was not found. Place it in the data directory.")
    return pd.read_csv(path)


def load_synthetic_investors(n_rows, seed=42):
    return synthetic_data.generate_synthetic_investors(n_rows, seed)


def select_feature_columns(frame):
    numerical_columns = frame.select_dtypes(include="number").columns.tolist()
    detected = [column for column in numerical_columns if column not in (IDENTIFIER_COLUMN, REFERENCE_COLUMN)]
    if detected != FEATURE_COLUMNS:
        raise ValueError(f"Unexpected feature columns: {detected}")
    return detected


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as dataset_file:
        for block in iter(lambda: dataset_file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_synthetic_files(sizes, seed, reference_frame, output_directory=SYNTHETIC_DIRECTORY):
    protected_paths = [DATASET_PATH]
    checksum_before = file_sha256(DATASET_PATH) if os.path.exists(DATASET_PATH) else None
    rows = []
    for n_rows in sizes:
        started = time.perf_counter()
        frame = synthetic_data.generate_synthetic_investors(n_rows, seed)
        generation_seconds = time.perf_counter() - started
        output_path = os.path.join(output_directory, f"synthetic_investors_{n_rows}_seed{seed}.csv")
        saved_path = synthetic_data.save_synthetic_dataset(frame, output_path, protected_paths=protected_paths)
        reloaded = pd.read_csv(saved_path)
        rows.append(
            {
                "rows": n_rows,
                "file": os.path.relpath(saved_path, PROJECT_ROOT),
                "size_mb": round(os.path.getsize(saved_path) / 1024 ** 2, 2),
                "generation_s": round(generation_seconds, 3),
                "columns_match_original": list(reloaded.columns) == list(reference_frame.columns),
                "reload_identical": bool(np.allclose(reloaded.to_numpy(), frame.to_numpy())),
                "segment_counts": np.bincount(reloaded[REFERENCE_COLUMN]).tolist(),
            }
        )
    checksum_after = file_sha256(DATASET_PATH) if os.path.exists(DATASET_PATH) else None
    if checksum_before != checksum_after:
        raise RuntimeError("The original dataset was modified")
    return pd.DataFrame(rows)
