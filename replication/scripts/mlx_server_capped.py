"""mlx_lm.server with a small MLX buffer cache, for the response model during training.

Why: MLX keeps freed GPU buffers in its own cache for reuse, so after a batch of 32 generations the server held
11 to 22 GB (measured 2026-12-22 with footprint) even when idle. During reward scoring the trainer loads the
8B reward model (about 15 GB) next to the policy (about 7 GB), and the GPU limit is 40 GB, so the idle server
must give its cache back. Live KV memory of running requests is not affected, only the idle cache.
Usage: same arguments as `python -m mlx_lm server`; MLX_CACHE_LIMIT_GB (default 2) sets the cache size.
"""
import os

import mlx.core as mx

mx.set_cache_limit(int(float(os.environ.get("MLX_CACHE_LIMIT_GB", "2")) * (1 << 30)))

from mlx_lm.server import main  # noqa: E402

if __name__ == "__main__":
    main()
