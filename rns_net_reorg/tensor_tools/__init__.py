"""Vendored slim NCP subset of tensortools (MIT). LDS is not included."""

from .data.random_tensor import rand_ktensor
from .optimize import ncp_nnlds
from .tensors import KTensor

__all__ = ["KTensor", "ncp_nnlds", "rand_ktensor"]
