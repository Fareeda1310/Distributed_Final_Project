from itertools import islice
from numbers import Integral

from .config import DEFAULT_CHUNK_SIZE


def _validate_chunk_size(chunk_size):
    """
    Validate and normalize the chunk size.
    """

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral):
        raise TypeError("Chunk size must be an integer")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")

    return int(chunk_size)


def split_data(data, chunk_size=DEFAULT_CHUNK_SIZE):
    """
    Split sized and sliceable data into smaller chunks.

    Supports lists, NumPy arrays, and Pandas DataFrames.

    Args:
        data: Input data to split.
        chunk_size: Number of items in each chunk.

    Returns:
        A list containing the data chunks.

    Note:
        This function creates and stores all chunks in memory.
        Use iter_data_chunks for memory-efficient iteration.
    """

    if data is None:
        raise ValueError("Data cannot be None")

    chunk_size = _validate_chunk_size(chunk_size)

    try:
        data_length = len(data)

    except TypeError:
        raise TypeError(
            "Data must be sized and sliceable. "
            "Use iter_data_chunks for iterables."
        )

    if data_length == 0:
        return []

    chunks = []

    for i in range(0, data_length, chunk_size):
        chunk = data[i:i + chunk_size]
        chunks.append(chunk)

    return chunks


def iter_data_chunks(data, chunk_size=DEFAULT_CHUNK_SIZE):
    """
    Generate chunks from an iterable one at a time.

    Validation happens immediately when the function is called,
    not when the first chunk is requested.

    Args:
        data: Input iterable.
        chunk_size: Number of items in each chunk.

    Returns:
        A generator yielding lists containing the next items.

    Note:
        This function does not store all chunks in memory.
        Each yielded chunk is a Python list.
    """

    if data is None:
        raise ValueError("Data cannot be None")

    chunk_size = _validate_chunk_size(chunk_size)

    iterator = iter(data)  # raises TypeError immediately for non-iterables

    def _generate():
        while True:
            chunk = list(islice(iterator, chunk_size))

            if not chunk:
                break

            yield chunk

    return _generate()


def split_into_n_chunks(data, n_chunks):
    """
    Split sized data into at most n_chunks nearly equal chunks.
    Useful for static scheduling (one chunk per worker).
    """

    if data is None:
        raise ValueError("Data cannot be None")

    n_chunks = _validate_chunk_size(n_chunks)

    try:
        data_length = len(data)
    except TypeError:
        raise TypeError("Data must be sized and sliceable") from None

    if data_length == 0:
        return []

    n_chunks = min(n_chunks, data_length)

    # Balanced: sizes differ by at most one item (e.g. 10 items / 4 -> 3,3,2,2).
    base_size, remainder = divmod(data_length, n_chunks)

    chunks = []
    start = 0

    for index in range(n_chunks):
        size = base_size + (1 if index < remainder else 0)
        chunks.append(data[start:start + size])
        start += size

    return chunks


def chunk_ranges(total, chunk_size=DEFAULT_CHUNK_SIZE):
    """
    Return (start, stop) index pairs covering range(total).

    Lets workers generate their own data (e.g. Monte Carlo simulations)
    instead of receiving it over the network.
    """

    chunk_size = _validate_chunk_size(chunk_size)

    if isinstance(total, bool) or not isinstance(total, Integral) or total < 0:
        raise ValueError("Total must be a non-negative integer")

    total = int(total)

    return [
        (start, min(start + chunk_size, total))
        for start in range(0, total, chunk_size)
    ]