import hashlib
import numbers
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import kmeans_core
from .synthetic_data import FEATURE_COLUMNS, REFERENCE_COLUMN


@dataclass
class PreparedDataset:
    n_rows: int
    features: np.ndarray
    reference_labels: np.ndarray
    scaler: StandardScaler
    checksum: str


def array_checksum(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def validate_source_frame(source_dataframe):
    if not isinstance(source_dataframe, pd.DataFrame):
        raise ValueError(f"The source dataset must be a pandas DataFrame, got {type(source_dataframe).__name__}")
    missing = [column for column in FEATURE_COLUMNS + [REFERENCE_COLUMN] if column not in source_dataframe.columns]
    if missing:
        raise ValueError(f"The source dataset is missing required column(s): {missing}")
    non_numeric = [
        column for column in FEATURE_COLUMNS
        if not (pd.api.types.is_integer_dtype(source_dataframe[column]) or pd.api.types.is_float_dtype(source_dataframe[column]))
    ]
    if non_numeric:
        raise ValueError(f"Feature column(s) must be numeric (integer or float): {non_numeric}")


def prepare_dataset(source_dataframe, n_rows=None):
    validate_source_frame(source_dataframe)
    available_rows = len(source_dataframe)
    if n_rows is None:
        n_rows = available_rows
    if isinstance(n_rows, bool) or not isinstance(n_rows, numbers.Integral):
        raise ValueError(f"n_rows must be an integer, got {n_rows!r}")
    n_rows = int(n_rows)
    if available_rows == 0:
        raise ValueError("The source dataset is empty")
    if n_rows < 1:
        raise ValueError(f"n_rows must be >= 1, got {n_rows}")
    if n_rows > available_rows:
        raise ValueError(
            f"Requested {n_rows:,} rows but the source dataset only has {available_rows:,} rows. "
            "Load a larger dataset or generate a synthetic one of the required size."
        )
    subset = source_dataframe.iloc[:n_rows]
    raw_features = kmeans_core.validate_data(subset[FEATURE_COLUMNS].to_numpy(dtype=np.float64, na_value=np.nan))
    scaler = StandardScaler()
    scaled_features = kmeans_core.validate_data(scaler.fit_transform(raw_features))
    scaled_features = np.ascontiguousarray(scaled_features, dtype=np.float64)
    reference_labels = subset[REFERENCE_COLUMN].to_numpy()
    if scaled_features.shape[0] != n_rows or reference_labels.shape[0] != n_rows:
        raise ValueError(
            f"Prepared dataset has {scaled_features.shape[0]} feature row(s) and {reference_labels.shape[0]} label(s) "
            f"but {n_rows} row(s) were requested"
        )
    return PreparedDataset(
        n_rows=scaled_features.shape[0],
        features=scaled_features,
        reference_labels=reference_labels,
        scaler=scaler,
        checksum=array_checksum(scaled_features),
    )
