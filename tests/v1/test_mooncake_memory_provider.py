# SPDX-License-Identifier: Apache-2.0
"""CPU-only callback contracts; runnable directly without native LMCache ops."""

# Future
from __future__ import annotations

# Standard
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch
import ctypes
import sys
import unittest


class TestMooncakeMemoryProvider(unittest.TestCase):
    def setUp(self) -> None:
        self.events = []
        self.ptr = 0x200000
        self.registrar = SimpleNamespace(
            register=Mock(side_effect=lambda p, s: self.events.append("register")),
            unregister=Mock(side_effect=lambda p: self.events.append("unregister")),
        )
        self.alloc_callback = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32
        )(lambda size, node: self._allocate(size, node))
        self.free_callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(
            lambda ptr: self.events.append("free")
        )
        self.store = ModuleType("mooncake.store")
        self.store.get_mmap_huge2m_alloc_func_addr = lambda: ctypes.cast(
            self.alloc_callback, ctypes.c_void_p
        ).value
        self.store.get_mmap_huge2m_free_func_addr = lambda: ctypes.cast(
            self.free_callback, ctypes.c_void_p
        ).value
        self.store.get_mmap_huge2m_numa_alloc_func_addr = (
            self.store.get_mmap_huge2m_alloc_func_addr
        )
        self.store.get_mmap_huge2m_numa_free_func_addr = (
            self.store.get_mmap_huge2m_free_func_addr
        )
        lmcache = ModuleType("lmcache")
        lmcache.torch_dev = None
        lmcache.torch_device_type = "npu"
        memory = ModuleType("lmcache.v1.memory_management")

        class Callbacks:
            def __init__(self, alloc_fn, alloc_args, free_fn, free_args):
                self.alloc = lambda: alloc_fn(*alloc_args)
                self.free = lambda ptr: free_fn(ptr, *free_args)

        memory.PinnedAllocFree = Callbacks
        plugin = ModuleType("lmcache_ascend.host_memory")
        plugin.HostMemoryRegistrar = lambda: self.registrar
        modules = {
            "lmcache": lmcache,
            "lmcache.v1.memory_management": memory,
            "mooncake.store": self.store,
            "lmcache_ascend.host_memory": plugin,
        }
        self.patcher = patch.dict(sys.modules, modules)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        path = (
            Path(__file__).resolve().parents[2]
            / "lmcache/v1/mooncake_memory_provider.py"
        )
        spec = spec_from_file_location("provider_under_test", path)
        self.provider = module_from_spec(spec)
        spec.loader.exec_module(self.provider)

    def _allocate(self, size, node):
        self.request = (size, node)
        self.events.append("allocate")
        return self.ptr

    def test_registers_exact_arena_and_frees_after_unregistration(self) -> None:
        callbacks = self.provider.create_mooncake_pinned_alloc_free(
            4 << 20, numa_node=2
        )
        ptr = callbacks.alloc()
        self.assertEqual(self.request, (4 << 20, 2))
        self.assertEqual(ptr, self.ptr)
        self.registrar.register.assert_called_once_with(ptr, 4 << 20)
        callbacks.free(ptr)
        self.assertEqual(self.events, ["allocate", "register", "unregister", "free"])

    def test_registration_failure_rolls_back_before_free(self) -> None:
        self.registrar.register.side_effect = RuntimeError("ACL registration failed")
        callbacks = self.provider.create_mooncake_pinned_alloc_free(4 << 20)
        with self.assertRaisesRegex(RuntimeError, "ACL registration"):
            callbacks.alloc()
        self.assertEqual(self.events, ["allocate", "unregister", "free"])

    def test_failed_rollback_keeps_memory_alive(self) -> None:
        self.registrar.register.side_effect = RuntimeError("mapping failed")
        self.registrar.unregister.side_effect = RuntimeError("unregister failed")
        callbacks = self.provider.create_mooncake_pinned_alloc_free(4 << 20)
        with self.assertRaisesRegex(RuntimeError, "unregister failed"):
            callbacks.alloc()
        self.assertNotIn("free", self.events)

    def test_failed_unregistration_can_be_retried_without_freeing_early(self) -> None:
        callbacks = self.provider.create_mooncake_pinned_alloc_free(4 << 20)
        ptr = callbacks.alloc()
        self.registrar.unregister.side_effect = RuntimeError("busy")
        with self.assertRaisesRegex(RuntimeError, "busy"):
            callbacks.free(ptr)
        self.assertNotIn("free", self.events)
        self.registrar.unregister.side_effect = lambda p: self.events.append(
            "unregister"
        )
        callbacks.free(ptr)
        self.assertEqual(self.events[-2:], ["unregister", "free"])

    def test_missing_compiled_callback_does_not_allocate(self) -> None:
        self.store.get_mmap_huge2m_alloc_func_addr = lambda: 0
        with self.assertRaisesRegex(RuntimeError, "USE_NOF"):
            self.provider.create_mooncake_pinned_alloc_free(4 << 20)
        self.assertEqual(self.events, [])

    def test_null_allocation_never_registers(self) -> None:
        self.ptr = 0
        callbacks = self.provider.create_mooncake_pinned_alloc_free(4 << 20)
        with self.assertRaisesRegex(RuntimeError, "failed to allocate"):
            callbacks.alloc()
        self.registrar.register.assert_not_called()

    def test_misaligned_hugetlb_allocation_is_released(self) -> None:
        self.ptr += 4096
        callbacks = self.provider.create_mooncake_pinned_alloc_free(4 << 20)
        with self.assertRaisesRegex(RuntimeError, "2 MiB aligned"):
            callbacks.alloc()
        self.registrar.register.assert_not_called()
        self.assertEqual(self.events[-1], "free")

    def test_segmented_numa_uses_same_callback_abi(self) -> None:
        callbacks = self.provider.create_mooncake_pinned_alloc_free(
            4 << 20, "mooncake_mmap_huge2m_numa", 3
        )
        callbacks.free(callbacks.alloc())
        self.assertEqual(self.request, (4 << 20, 3))


if __name__ == "__main__":
    unittest.main()
