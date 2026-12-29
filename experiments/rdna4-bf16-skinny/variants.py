"""Typed kernel parameters shared by the tuner and the lookup table."""

from dot import DotConfig, matmul_dot
from kernel import Config, matmul_bf16
from local_k import LocalKConfig, matmul_local_k
from projection import PrefetchConfig, matmul_prefetch

ProjectionConfig = Config | DotConfig | LocalKConfig | PrefetchConfig
FAMILIES = {
    "wmma": Config,
    "dot": DotConfig,
    "local_k": LocalKConfig,
    "prefetch": PrefetchConfig,
}
_OPS = {
    Config: matmul_bf16,
    DotConfig: matmul_dot,
    LocalKConfig: matmul_local_k,
    PrefetchConfig: matmul_prefetch,
}


def launch(x, weight, config: ProjectionConfig):
    """Run an already selected kernel without a timing search."""
    return _OPS[type(config)](x, weight, config)
