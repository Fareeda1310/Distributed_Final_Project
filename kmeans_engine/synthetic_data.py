import os

import numpy as np
import pandas as pd

IDENTIFIER_COLUMN = "investor_id"
REFERENCE_COLUMN = "reference_segment"
FEATURE_COLUMNS = [
    "age",
    "annual_income_usd",
    "investment_amount_usd",
    "risk_tolerance_score",
    "investment_experience_score",
    "financial_goal_score",
]

SEGMENT_MEANS = np.array(
    [
        [25.6, 35900.0, 9300.0, 2.2, 1.7, 2.2],
        [38.0, 65000.0, 19100.0, 5.0, 4.0, 4.0],
        [48.0, 110000.0, 55000.0, 8.0, 7.0, 7.0],
        [55.0, 80000.0, 25400.0, 3.0, 7.9, 6.0],
        [32.0, 95000.0, 70000.0, 8.9, 5.0, 8.0],
    ]
)
SEGMENT_STDS = np.array(
    [
        [6.1, 16500.0, 10900.0, 1.1, 1.1, 1.2],
        [7.0, 18000.0, 14200.0, 1.4, 1.8, 1.5],
        [7.0, 18000.0, 16100.0, 1.5, 2.0, 1.7],
        [7.0, 18000.0, 15200.0, 1.3, 1.7, 1.6],
        [6.9, 18000.0, 16100.0, 1.4, 1.9, 1.5],
    ]
)
LOWER_BOUNDS = np.array([18.0, 12000.0, 500.0, 1.0, 1.0, 1.0])
UPPER_BOUNDS = np.array([85.0, 210000.0, 145000.0, 10.0, 10.0, 10.0])


def generate_synthetic_investors(n_rows, seed=42):
    n_segments = SEGMENT_MEANS.shape[0]
    if n_rows < n_segments:
        raise ValueError(f"n_rows must be at least {n_segments}")
    random_generator = np.random.default_rng(seed)
    segments = np.arange(n_rows) % n_segments
    random_generator.shuffle(segments)
    features = random_generator.normal(SEGMENT_MEANS[segments], SEGMENT_STDS[segments])
    features = np.clip(features, LOWER_BOUNDS, UPPER_BOUNDS).round(3)
    frame = pd.DataFrame(features, columns=FEATURE_COLUMNS)
    frame.insert(0, IDENTIFIER_COLUMN, random_generator.permutation(n_rows) + 1)
    frame[REFERENCE_COLUMN] = segments
    return frame


def save_synthetic_dataset(frame, output_path, protected_paths=()):
    resolved_path = os.path.abspath(output_path)
    for protected_path in protected_paths:
        if os.path.abspath(protected_path) == resolved_path:
            raise ValueError(f"Refusing to overwrite protected dataset: {protected_path}")
    os.makedirs(os.path.dirname(resolved_path), exist_ok=True)
    frame.to_csv(resolved_path, index=False)
    return resolved_path
