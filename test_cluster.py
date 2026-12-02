
import pandas as pd
import numpy as np

from unittest.mock import Mock, patch

from distributed_infrastructure import (
    create_cluster,
    close_cluster,
    get_workers_info,
    split_data,
    iter_data_chunks,
    aggregate_sum,
    aggregate_weighted_mean,
    aggregate_arrays,
    submit_task,
    submit_tasks
)


# ============================================================
# Helper Functions
# ============================================================

def square_number(number):
    return number * number


def add_numbers(a, b):
    return a + b


def sum_chunk(chunk):
    return sum(chunk)


def expect_error(function, expected_error, test_name):
    """
    Check whether a function raises the expected error.
    """

    try:
        function()

    except expected_error as error:
        print(f"Passed - {test_name}: {error}")

    else:
        raise AssertionError(
            f"{test_name}: Expected {expected_error.__name__}"
        )


# ============================================================
# Cluster Configuration Tests
# ============================================================

def test_invalid_cluster_config():
    """
    Test invalid Dask cluster configurations.
    """

    invalid_configs = [
        ({"n_workers": 0}, ValueError),
        ({"n_workers": -1}, ValueError),
        ({"n_workers": 1.5}, TypeError),
        ({"n_workers": True}, TypeError),

        ({"threads_per_worker": 0}, ValueError),
        ({"threads_per_worker": -1}, ValueError),
        ({"threads_per_worker": 1.5}, TypeError),
        ({"threads_per_worker": True}, TypeError),

        ({"memory_limit": 0}, ValueError),
        ({"memory_limit": -1}, ValueError),
        ({"memory_limit": ""}, ValueError),
        ({"memory_limit": "   "}, ValueError),
        ({"memory_limit": True}, TypeError),
        ({"memory_limit": []}, TypeError),
    ]

    for config, expected_error in invalid_configs:
        expect_error(
            lambda config=config: create_cluster(**config),
            expected_error,
            f"Invalid configuration {config}"
        )


def test_custom_cluster_config():
    """
    Test creating a cluster with custom configuration.
    """

    cluster, client = create_cluster(
        n_workers=1,
        threads_per_worker=1,
        memory_limit="512MB"
    )

    try:
        workers = client.scheduler_info()["workers"]

        assert len(workers) == 1

        worker_info = next(iter(workers.values()))

        assert worker_info["memory_limit"] > 0
        assert worker_info["memory_limit"] <= 512 * 1024**2

        print("Custom Cluster Test Passed!")
        print("Number of Workers:", len(workers))
        print("Worker Memory Limit:", worker_info["memory_limit"])

    finally:
        close_cluster(cluster, client)


def test_cluster_edge_cases():
    """
    Test additional cluster configuration cases.
    """

    # NumPy integer configuration.

    cluster, client = create_cluster(
        n_workers=np.int64(1),
        threads_per_worker=np.int64(1),
        memory_limit="512MB"
    )

    try:
        workers = client.scheduler_info()["workers"]

        assert len(workers) == 1

        print("Passed - NumPy Integer Cluster Configuration")

    finally:
        close_cluster(cluster, client)

    # Invalid floating-point memory limits.

    for value in [
        float("nan"),
        float("inf"),
        float("-inf")
    ]:

        expect_error(
            lambda value=value: create_cluster(
                memory_limit=value
            ),
            ValueError,
            f"Invalid Memory Limit: {value}"
        )


def test_cluster_cleanup():
    """
    Test resource cleanup when client creation fails.
    """

    mock_cluster = Mock()

    with patch(
        "distributed_infrastructure.cluster_manager.LocalCluster",
        return_value=mock_cluster
    ), patch(
        "distributed_infrastructure.cluster_manager.Client",
        side_effect=RuntimeError("Client creation failed")
    ):

        expect_error(
            lambda: create_cluster(),
            RuntimeError,
            "Client Creation Failure"
        )

        mock_cluster.close.assert_called_once()

    # Test cluster cleanup if client.close fails.

    mock_client = Mock()
    mock_client.close.side_effect = RuntimeError(
        "Client close failed"
    )

    mock_cluster = Mock()

    expect_error(
        lambda: close_cluster(mock_cluster, mock_client),
        RuntimeError,
        "Client Close Failure"
    )

    mock_client.close.assert_called_once()
    mock_cluster.close.assert_called_once()

    print("Passed - Cluster Cleanup Tests")


# ============================================================
# Worker Manager Tests
# ============================================================

def test_worker_manager_edge_cases():
    """
    Test worker information with missing or invalid metrics.
    """

    # Client cannot be None.

    expect_error(
        lambda: get_workers_info(None),
        ValueError,
        "None Worker Client"
    )

    mock_client = Mock()

    # Worker without metrics.

    mock_client.scheduler_info.return_value = {
        "workers": {
            "worker-1": {
                "name": "worker-1",
                "nthreads": 1,
                "memory_limit": 1000,
                "status": "running"
            }
        }
    }

    info = get_workers_info(mock_client)

    assert len(info) == 1
    assert info[0]["task_counts"] == {}
    assert info[0]["memory_used"] is None

    # Worker with None metrics.

    mock_client.scheduler_info.return_value = {
        "workers": {
            "worker-1": {
                "metrics": None
            }
        }
    }

    info = get_workers_info(mock_client)

    assert info[0]["task_counts"] == {}

    # Invalid worker entry.

    mock_client.scheduler_info.return_value = {
        "workers": {
            "worker-1": None
        }
    }

    assert get_workers_info(mock_client) == []

    # Empty workers.

    mock_client.scheduler_info.return_value = {
        "workers": {}
    }

    assert get_workers_info(mock_client) == []

    print("Passed - Worker Manager Edge Cases")


# ============================================================
# Chunk Manager Tests
# ============================================================

def test_chunk_manager_edge_cases():
    """
    Test additional chunk manager cases.
    """

    data = list(range(7))

    # NumPy integer chunk size.

    chunks = split_data(
        data,
        np.int64(3)
    )

    assert chunks == [
        [0, 1, 2],
        [3, 4, 5],
        [6]
    ]

    # Generator cannot be used with split_data.

    generator_data = (x for x in range(5))

    expect_error(
        lambda: split_data(generator_data, 2),
        TypeError,
        "Generator with split_data"
    )

    # Empty generator.

    empty_generator = (x for x in [])

    assert list(
        iter_data_chunks(empty_generator, 3)
    ) == []

    # None input.

    expect_error(
        lambda: iter_data_chunks(None),
        ValueError,
        "None Iterable"
    )

    print("Passed - Chunk Manager Edge Cases")


# ============================================================
# Aggregation Tests
# ============================================================

def test_aggregation_edge_cases():
    """
    Test additional aggregation cases.
    """

    # Empty and None partial results.

    expect_error(
        lambda: aggregate_sum([]),
        ValueError,
        "Empty Partial Results"
    )

    expect_error(
        lambda: aggregate_sum(None),
        ValueError,
        "None Partial Results"
    )

    # Non-numeric partial results.

    expect_error(
        lambda: aggregate_sum([10, "20"]),
        TypeError,
        "Non-numeric Partial Results"
    )

    # Generator input.

    result = aggregate_sum(
        x for x in [10, 20, 30]
    )

    assert result == 60

    # NumPy integer counts.

    mean = aggregate_weighted_mean(
        [100, 200],
        [np.int64(10), np.int64(20)]
    )

    assert mean == 10

    # None partial sums.

    expect_error(
        lambda: aggregate_weighted_mean(None, [10]),
        ValueError,
        "None Partial Sums"
    )

    # None partial counts.

    expect_error(
        lambda: aggregate_weighted_mean([100], None),
        ValueError,
        "None Partial Counts"
    )

    # Non-numeric partial sums.

    expect_error(
        lambda: aggregate_weighted_mean(["100"], [10]),
        TypeError,
        "Non-numeric Partial Sums"
    )

    # Generator inputs.

    mean = aggregate_weighted_mean(
        (x for x in [100, 200]),
        (x for x in [10, 20])
    )

    assert mean == 10

    # None partial arrays.

    expect_error(
        lambda: aggregate_arrays(None),
        ValueError,
        "None Partial Arrays"
    )

    # Non-numeric arrays.

    expect_error(
        lambda: aggregate_arrays([
            np.array([1, 2]),
            np.array(["a", "b"])
        ]),
        TypeError,
        "Non-numeric Arrays"
    )

    # Generator arrays.

    array_result = aggregate_arrays(
        array for array in [
            np.array([1, 2]),
            np.array([3, 4])
        ]
    )

    np.testing.assert_array_equal(
        array_result,
        np.array([4, 6])
    )

    print("Passed - Aggregation Edge Cases")


# ============================================================
# Task Scheduler Tests
# ============================================================

def test_task_scheduler_edge_cases(client):
    """
    Test invalid task submission arguments and empty data.
    """

    # Invalid client.

    expect_error(
        lambda: submit_task(
            None,
            square_number,
            5
        ),
        ValueError,
        "None Task Client"
    )

    # Invalid function.

    expect_error(
        lambda: submit_task(
            client,
            "not a function",
            5
        ),
        TypeError,
        "Invalid Task Function"
    )

    # Invalid pure argument.

    expect_error(
        lambda: submit_task(
            client,
            square_number,
            5,
            pure=1
        ),
        TypeError,
        "Invalid Pure Argument"
    )

    # None data.

    expect_error(
        lambda: submit_tasks(
            client,
            square_number,
            None
        ),
        ValueError,
        "None Task Data"
    )

    # Empty data.

    futures = submit_tasks(
        client,
        square_number,
        []
    )

    assert futures == []

    print("Passed - Task Scheduler Edge Cases")


# ============================================================
# Main Tests
# ============================================================

def main():

    # Cluster Configuration Tests

    print("\n========== CLUSTER CONFIGURATION TESTS ==========")

    print("\nTesting Invalid Cluster Configurations:")

    test_invalid_cluster_config()

    print("\nTesting Custom Cluster Configuration:")

    test_custom_cluster_config()

    # Additional Edge Case Tests

    print("\n========== ADDITIONAL EDGE CASE TESTS ==========")

    test_cluster_edge_cases()

    test_cluster_cleanup()

    test_worker_manager_edge_cases()

    test_chunk_manager_edge_cases()

    test_aggregation_edge_cases()

    # Create Default Cluster

    cluster, client = create_cluster()

    try:

        print("\n========== CLUSTER INFORMATION ==========")

        print("Dask Cluster Started Successfully!")

        workers = client.scheduler_info()["workers"]

        print("Number of Workers:", len(workers))

        workers_info = get_workers_info(client)

        print("Workers Information:", workers_info)

        # Task Scheduler Edge Cases

        test_task_scheduler_edge_cases(client)

        # Chunk Manager Tests

        print("\n========== CHUNK MANAGER TESTS ==========")

        data = list(range(1, 11))

        chunks = split_data(data, 3)

        print("Original Data:", data)
        print("Data Chunks:", chunks)

        assert chunks == [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
            [10]
        ]

        # Empty Data

        empty_chunks = split_data([])

        print("Empty Data Result:", empty_chunks)

        assert empty_chunks == []

        # Invalid Chunk Size

        expect_error(
            lambda: split_data(data, 0),
            ValueError,
            "Zero Chunk Size"
        )

        # Non-integer Chunk Size

        expect_error(
            lambda: split_data(data, 2.5),
            TypeError,
            "Non-integer Chunk Size"
        )

        # Boolean Chunk Size

        expect_error(
            lambda: split_data(data, True),
            TypeError,
            "Boolean Chunk Size"
        )

        # None Data

        expect_error(
            lambda: split_data(None),
            ValueError,
            "None Data"
        )

        # NumPy Data

        numpy_data = np.array([
            1, 2, 3, 4, 5, 6, 7
        ])

        numpy_chunks = split_data(
            numpy_data,
            chunk_size=3
        )

        print("NumPy Data Chunks:", numpy_chunks)

        assert len(numpy_chunks) == 3

        # Pandas DataFrame

        df = pd.DataFrame({
            "A": [1, 2, 3, 4, 5, 6, 7],
            "B": [10, 20, 30, 40, 50, 60, 70]
        })

        df_chunks = split_data(
            df,
            chunk_size=3
        )

        print("\nPandas DataFrame Chunks:")

        for chunk in df_chunks:
            print(chunk)

        assert len(df_chunks) == 3

        assert sum(
            len(chunk) for chunk in df_chunks
        ) == len(df)

        # Empty Pandas DataFrame

        empty_df = pd.DataFrame(
            columns=["A", "B"]
        )

        empty_df_chunks = split_data(
            empty_df,
            chunk_size=3
        )

        print(
            "Empty Pandas DataFrame Result:",
            empty_df_chunks
        )

        assert empty_df_chunks == []

        # Pandas DataFrame with Custom Index

        indexed_df = pd.DataFrame(
            {"A": [10, 20, 30, 40, 50]},
            index=[101, 103, 105, 107, 109]
        )

        indexed_chunks = split_data(
            indexed_df,
            chunk_size=2
        )

        print("\nCustom Index Chunks:")

        for chunk in indexed_chunks:
            print(chunk)

        assert len(indexed_chunks) == 3

        # Generator Chunking

        generator_data = (
            x for x in range(10)
        )

        generator_chunks = list(
            iter_data_chunks(
                generator_data,
                chunk_size=3
            )
        )

        print("Generator Chunks:", generator_chunks)

        assert generator_chunks == [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9]
        ]

        print(
            "Number of Generator Chunks:",
            len(generator_chunks)
        )

        # Aggregation Tests

        print("\n========== AGGREGATION TESTS ==========")

        partial_results = [10, 20, 30]

        final_result = aggregate_sum(
            partial_results
        )

        print("Partial Results:", partial_results)

        print(
            "Final Aggregated Result:",
            final_result
        )

        assert final_result == 60

        # Weighted Mean

        partial_sums = [100, 200, 300]

        partial_counts = [10, 20, 30]

        final_mean = aggregate_weighted_mean(
            partial_sums,
            partial_counts
        )

        print("Final Weighted Mean:", final_mean)

        assert final_mean == 10

        # Weighted Mean with Invalid Inputs

        expect_error(
            lambda: aggregate_weighted_mean(
                [100, 200],
                [10]
            ),
            ValueError,
            "Mismatched Lengths"
        )

        expect_error(
            lambda: aggregate_weighted_mean(
                [0, 0],
                [0, 0]
            ),
            ValueError,
            "Zero Count"
        )

        expect_error(
            lambda: aggregate_weighted_mean(
                [100, 200],
                [10, -5]
            ),
            ValueError,
            "Negative Count"
        )

        expect_error(
            lambda: aggregate_weighted_mean(
                [100, 200],
                [10, 2.5]
            ),
            ValueError,
            "Float Count"
        )

        expect_error(
            lambda: aggregate_weighted_mean(
                [100, 200],
                [10, True]
            ),
            ValueError,
            "Boolean Count"
        )

        # NumPy Array Aggregation

        partial_arrays = [
            np.array([1, 2, 3]),
            np.array([4, 5, 6])
        ]

        final_array = aggregate_arrays(
            partial_arrays
        )

        print(
            "Final Aggregated Array:",
            final_array
        )

        np.testing.assert_array_equal(
            final_array,
            np.array([5, 7, 9])
        )

        # Arrays with Different Shapes

        expect_error(
            lambda: aggregate_arrays([
                np.array([1, 2, 3]),
                np.array([4, 5])
            ]),
            ValueError,
            "Different Array Shapes"
        )

        # Empty Array Aggregation

        expect_error(
            lambda: aggregate_arrays([]),
            ValueError,
            "Empty Arrays"
        )

        # Task Scheduler Tests

        print("\n========== TASK SCHEDULER TESTS ==========")

        # Single Task Submission

        future = submit_task(
            client,
            square_number,
            5
        )

        result = future.result()

        print("Task Result:", result)

        assert result == 25

        print("Dashboard:", client.dashboard_link)

        # Task Dependencies

        first_task = submit_task(
            client,
            add_numbers,
            5,
            3
        )

        second_task = submit_task(
            client,
            square_number,
            first_task
        )

        assert first_task.result() == 8

        assert second_task.result() == 64

        print(
            "First Task Result:",
            first_task.result()
        )

        print(
            "Dependent Task Result:",
            second_task.result()
        )

        # Multiple Tasks

        numbers = [1, 2, 3, 4, 5]

        multiple_futures = submit_tasks(
            client,
            square_number,
            numbers
        )

        multiple_results = client.gather(
            multiple_futures
        )

        print(
            "Multiple Tasks Results:",
            multiple_results
        )

        assert multiple_results == [
            1, 4, 9, 16, 25
        ]

        print("Gathered Results:", multiple_results)

        # Pure Tasks

        task_1 = submit_task(
            client,
            square_number,
            5,
            pure=True
        )

        task_2 = submit_task(
            client,
            square_number,
            5,
            pure=True
        )

        print(
            "Pure Tasks Same Key:",
            task_1.key == task_2.key
        )

        assert task_1.key == task_2.key

        # Impure Tasks

        task_3 = submit_task(
            client,
            square_number,
            5,
            pure=False
        )

        task_4 = submit_task(
            client,
            square_number,
            5,
            pure=False
        )

        print(
            "Impure Tasks Different Keys:",
            task_3.key != task_4.key
        )

        assert task_3.key != task_4.key

        # Impure Map Tasks

        impure_map_futures = submit_tasks(
            client,
            square_number,
            [5, 5],
            pure=False
        )

        impure_map_different_keys = (
            impure_map_futures[0].key
            != impure_map_futures[1].key
        )

        print(
            "Impure Map Tasks Different Keys:",
            impure_map_different_keys
        )

        assert impure_map_different_keys

        # Distributed Data Processing

        print(
            "\n========== DISTRIBUTED PROCESSING TEST =========="
        )

        data = list(range(1, 101))

        chunks = split_data(
            data,
            chunk_size=25
        )

        print("Number of Chunks:", len(chunks))

        print("Data Chunks:", chunks)

        chunk_futures = submit_tasks(
            client,
            sum_chunk,
            chunks
        )

        partial_results = client.gather(
            chunk_futures
        )

        print("Partial Results:", partial_results)

        final_result = aggregate_sum(
            partial_results
        )

        print(
            "Final Distributed Result:",
            final_result
        )

        assert final_result == 5050

        print(
            "\nAll Distributed Infrastructure Tests Passed!"
        )

    finally:

        close_cluster(cluster, client)

        print("Dask Cluster Closed!")


# ============================================================
# Run Tests
# ============================================================

if __name__ == "__main__":
    main()
