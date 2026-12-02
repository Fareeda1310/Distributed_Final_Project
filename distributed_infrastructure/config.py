# Default Dask Cluster Configuration
import os

DEFAULT_WORKERS = 2
THREADS_PER_WORKER = 1
PROCESSES = True

# Per-worker memory limit. Override without editing code by setting the
# environment variable DISTRIBUTED_MEMORY_LIMIT (e.g. "2GB"), or pass
# memory_limit=... to create_cluster().
MEMORY_LIMIT = os.environ.get("DISTRIBUTED_MEMORY_LIMIT", "1GB")

# Data Chunk Configuration
DEFAULT_CHUNK_SIZE = 1000
