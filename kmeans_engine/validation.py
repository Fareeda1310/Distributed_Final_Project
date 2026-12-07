import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

CENTROID_RTOL = 1e-6
CENTROID_ATOL = 1e-6
INERTIA_RTOL = 1e-8
INERTIA_ATOL = 1e-12
LABEL_AGREEMENT_THRESHOLD = 0.9999
VALIDATION_FIELDS = ["centroid_max_abs_diff", "label_agreement", "inertia_relative_difference", "validation_passed"]


def align_clusters_by_labels(reference_labels, candidate_labels, n_clusters):
    pair_codes = reference_labels.astype(np.int64) * n_clusters + candidate_labels.astype(np.int64)
    contingency = np.bincount(pair_codes, minlength=n_clusters * n_clusters).reshape(n_clusters, n_clusters)
    _, candidate_indices = linear_sum_assignment(-contingency)
    agreement = float(contingency[np.arange(n_clusters), candidate_indices].sum() / reference_labels.shape[0])
    return candidate_indices, agreement


def compare_inertia(baseline_inertia, candidate_inertia):
    absolute_difference = abs(candidate_inertia - baseline_inertia)
    reference = abs(baseline_inertia) or abs(candidate_inertia)
    if reference > 0:
        relative_difference = float(absolute_difference / reference)
    else:
        relative_difference = 0.0 if absolute_difference == 0 else float("nan")
    matches = bool(absolute_difference <= INERTIA_ATOL + INERTIA_RTOL * abs(baseline_inertia))
    return relative_difference, matches


def compare_runs(baseline, candidate):
    if baseline.centroids.shape != candidate.centroids.shape:
        raise ValueError(
            f"Cannot compare runs with different centroid shapes: {baseline.centroids.shape} vs {candidate.centroids.shape}"
        )
    if baseline.labels.shape != candidate.labels.shape:
        raise ValueError(
            f"Cannot compare runs with different label counts: {baseline.labels.shape} vs {candidate.labels.shape}"
        )
    centroid_costs = np.linalg.norm(baseline.centroids[:, None, :] - candidate.centroids[None, :, :], axis=2)
    _, centroid_assignment = linear_sum_assignment(centroid_costs)
    aligned_centroids = candidate.centroids[centroid_assignment]
    maximum_centroid_difference = float(np.abs(aligned_centroids - baseline.centroids).max())
    centroids_match = bool(np.allclose(aligned_centroids, baseline.centroids, rtol=CENTROID_RTOL, atol=CENTROID_ATOL))

    label_assignment, label_agreement = align_clusters_by_labels(baseline.labels, candidate.labels, baseline.n_clusters)
    unaligned_agreement = float(np.mean(baseline.labels == candidate.labels))
    labels_match = label_agreement >= LABEL_AGREEMENT_THRESHOLD

    inertia_relative_difference, inertia_match = compare_inertia(baseline.inertia, candidate.inertia)

    return {
        "centroid_max_abs_diff": maximum_centroid_difference,
        "centroids_match": centroids_match,
        "label_agreement": label_agreement,
        "unaligned_label_agreement": unaligned_agreement,
        "labels_match": bool(labels_match),
        "inertia_relative_difference": float(inertia_relative_difference),
        "inertia_match": inertia_match,
        "same_iterations": baseline.iterations == candidate.iterations,
        "cluster_permutation": label_assignment.tolist(),
        "validation_passed": bool(centroids_match and labels_match and inertia_match),
    }


def validation_fields(baseline, run):
    comparison = compare_runs(baseline, run)
    return {name: comparison[name] for name in VALIDATION_FIELDS}


def build_validation_table(runs, parallel_modes=("multiprocessing", "dask"), sklearn_reference=None):
    """Requirement-by-requirement table. If ``sklearn_reference`` (a ``sklearn_reference.SklearnReferenceRun``
    made from the same data and initial centroids) is given, requirement 7 checks every mode against it."""
    available = {mode: run for mode, run in runs.items() if run is not None}
    missing_modes = [mode for mode in ("sequential", *parallel_modes) if mode not in available]
    if "sequential" not in available:
        return pd.DataFrame(
            [{"requirement": "0. Required modes present", "result": "INCOMPLETE: missing " + ", ".join(missing_modes), "passed": False}]
        )
    runs = available
    present_parallel_modes = [mode for mode in parallel_modes if mode in runs]
    baseline = runs["sequential"]
    comparisons = {mode: compare_runs(baseline, runs[mode]) for mode in present_parallel_modes}
    rows = [
        {
            "requirement": "0. Required modes present",
            "result": "all modes present" if not missing_modes else "INCOMPLETE: missing " + ", ".join(missing_modes),
            "passed": not missing_modes,
        },
    ]
    rows += [
        {
            "requirement": "1. Same dataset (checksum)",
            "result": ", ".join(sorted({run.dataset_checksum for run in runs.values()})),
            "passed": len({run.dataset_checksum for run in runs.values()}) == 1,
        },
        {
            "requirement": "2. Same number of clusters",
            "result": str(sorted({run.n_clusters for run in runs.values()})),
            "passed": len({run.n_clusters for run in runs.values()}) == 1,
        },
        {
            "requirement": "3a. Same initial centroids (checksum)",
            "result": ", ".join(sorted({run.initialization_checksum for run in runs.values()})),
            "passed": len({run.initialization_checksum for run in runs.values()}) == 1,
        },
        {
            "requirement": "3b. Same max iterations and tolerance",
            "result": str(sorted({(run.max_iterations, run.tolerance) for run in runs.values()})),
            "passed": len({(run.max_iterations, run.tolerance) for run in runs.values()}) == 1,
        },
    ]
    for mode in present_parallel_modes:
        comparison = comparisons[mode]
        rows.extend(
            [
                {
                    "requirement": f"4. Centroids consistent ({mode})",
                    "result": f"max abs diff = {comparison['centroid_max_abs_diff']:.3e}",
                    "passed": comparison["centroids_match"],
                },
                {
                    "requirement": f"5. Assignments consistent ({mode})",
                    "result": f"label agreement = {comparison['label_agreement']:.6f}",
                    "passed": comparison["labels_match"],
                },
                {
                    "requirement": f"6. Inertia comparable ({mode})",
                    "result": f"relative diff = {comparison['inertia_relative_difference']:.3e}",
                    "passed": comparison["inertia_match"],
                },
                {
                    "requirement": f"   Same iteration count ({mode})",
                    "result": f"{baseline.iterations} vs {runs[mode].iterations}",
                    "passed": comparison["same_iterations"],
                },
            ]
        )
    if sklearn_reference is not None:
        from .sklearn_reference import sklearn_validation_rows      # lazy: avoids a circular import
        rows += sklearn_validation_rows(sklearn_reference, runs)
    return pd.DataFrame(rows)
