# SPDX-License-Identifier: Apache-2.0
"""External Mooncake Host-memory arenas for accelerator and RDMA access."""

# Future
from __future__ import annotations

# Standard
from importlib import import_module
from typing import Protocol
import ctypes

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.memory_management import PinnedAllocFree


class HostMemoryRegistrar(Protocol):
    """Register an external arena; unregister must also handle partial setup."""

    def register(self, ptr: int, size: int) -> None:
        """Register an arena, retaining enough state to undo partial setup."""
        ...

    def unregister(self, ptr: int) -> None:
        """Undo registration, or do nothing if registration never succeeded."""
        ...


class _CudaHostMemoryRegistrar:
    def __init__(self) -> None:
        self._runtime = torch_dev.cudart()
        self._registered: set[int] = set()

    def register(self, ptr: int, size: int) -> None:
        result = int(self._runtime.cudaHostRegister(ptr, size, 0))
        if result != 0:
            raise RuntimeError(f"cudaHostRegister failed: {result}")
        self._registered.add(ptr)

    def unregister(self, ptr: int) -> None:
        if ptr not in self._registered:
            return
        result = int(self._runtime.cudaHostUnregister(ptr))
        if result != 0:
            raise RuntimeError(f"cudaHostUnregister failed: {result}")
        self._registered.remove(ptr)


def create_mooncake_pinned_alloc_free(
    size: int,
    allocator: str = "mooncake_mmap_huge2m",
    numa_node: int = -1,
) -> PinnedAllocFree:
    """Create callbacks owning one eagerly allocated Mooncake L1 arena.

    Args:
        size: Arena capacity in bytes, positive and page aligned on Ascend.
        allocator: ``mooncake``, ``mooncake_mmap_huge2m``, or
            ``mooncake_mmap_huge2m_numa`` (same ABI as the baseline provider).
        numa_node: NUMA node, or -1 for the allocator's configured policy.

    Returns:
        Callbacks that allocate through Mooncake and register with the active
        accelerator. Mooncake RDMA registration is owned by the L2 adapter.

    Raises:
        ValueError: If the allocator, size, or NUMA node is invalid.
        RuntimeError: If bindings, registration, allocation, or cleanup fail.

    Notes:
        The caller must drain accelerator and network I/O before freeing.
        Failed accelerator unregistration leaves the allocation intact so DMA
        cannot target freed pages. There is no fallback to aclrtMallocHost.
    """
    callbacks = {
        "mooncake": ("get_alloc_func_addr", "get_free_func_addr"),
        "mooncake_mmap_huge2m": (
            "get_mmap_huge2m_alloc_func_addr",
            "get_mmap_huge2m_free_func_addr",
        ),
        "mooncake_mmap_huge2m_numa": (
            "get_mmap_huge2m_numa_alloc_func_addr",
            "get_mmap_huge2m_numa_free_func_addr",
        ),
    }
    if allocator not in callbacks:
        raise ValueError(f"Unsupported Mooncake allocator: {allocator}")
    if size <= 0:
        raise ValueError("Mooncake arena size must be positive")
    if numa_node < -1 or numa_node > 2**31 - 1:
        raise ValueError("numa_node must be -1 or a non-negative int32")
    if allocator == "mooncake" and numa_node != -1:
        raise ValueError("Explicit NUMA selection requires a mmap allocator")
    try:
        store = import_module("mooncake.store")
        alloc_name, free_name = callbacks[allocator]
        alloc_addr = int(getattr(store, alloc_name)())
        free_addr = int(getattr(store, free_name)())
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"Mooncake allocator {allocator} requires compatible "
            "mooncake.store bindings"
        ) from exc
    if alloc_addr == 0 or free_addr == 0:
        raise RuntimeError(
            f"Mooncake allocator {allocator} is unavailable; build Mooncake with "
            "USE_NOF and USE_ASCEND or USE_ASCEND_DIRECT"
        )

    registrar: HostMemoryRegistrar
    if torch_device_type == "npu":
        try:
            plugin = import_module("lmcache_ascend.host_memory")
        except ImportError as exc:
            raise RuntimeError(
                "Mooncake NPU arenas require LMCache-Ascend HostMemoryRegistrar"
            ) from exc
        registrar = plugin.HostMemoryRegistrar()
    elif torch_device_type == "cuda":
        registrar = _CudaHostMemoryRegistrar()
    else:
        raise RuntimeError("Mooncake pinned arenas require an NPU or CUDA backend")

    mmap_allocator = allocator != "mooncake"
    alloc_type = (
        ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32)
        if mmap_allocator
        else ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t)
    )
    raw_alloc = alloc_type(alloc_addr)
    raw_free = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(free_addr)

    def alloc() -> int:
        ptr = int(
            (raw_alloc(size, numa_node) if mmap_allocator else raw_alloc(size)) or 0
        )
        if ptr == 0:
            raise RuntimeError(f"Mooncake failed to allocate {size} bytes")
        try:
            if mmap_allocator and ptr % (2 * 1024 * 1024):
                raise RuntimeError("Mooncake HugeTLB pointer must be 2 MiB aligned")
            registrar.register(ptr, size)
        except Exception:
            # The registrar also owns partially successful registration. If
            # cleanup fails, do not return DMA-visible pages to the allocator.
            registrar.unregister(ptr)
            raw_free(ptr)
            raise
        return ptr

    def free(ptr: int) -> None:
        registrar.unregister(ptr)
        raw_free(ptr)

    return PinnedAllocFree(alloc_fn=alloc, alloc_args=(), free_fn=free, free_args=())
