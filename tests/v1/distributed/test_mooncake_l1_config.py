# SPDX-License-Identifier: Apache-2.0
"""CPU-only MP L1 CLI/JSON contracts; runnable without native dependencies."""

# Future
from __future__ import annotations

# Standard
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import __future__
import logging
import sys
import unittest


class TestMooncakeL1Config(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        class Backend(Enum):
            DRAM = "DRAM"
            DEVDAX = "DEVDAX"
            GDS = "GDS"

        class Adapters:
            def __init__(self, adapters):
                self.adapters = adapters

        api = ModuleType("lmcache.v1.distributed.api")
        api.L1BackendType = Backend
        l2 = ModuleType("lmcache.v1.distributed.l2_adapters.config")
        l2.L2AdapterConfigBase = type("L2AdapterConfigBase", (), {})
        l2.L2AdaptersConfig = Adapters
        l2.add_l2_adapters_args = lambda parser: parser
        l2.get_type_name_for_config = lambda config: "unused"
        l2.parse_args_to_l2_adapters_config = lambda args: Adapters([])
        platform = ModuleType("lmcache.v1.platform")
        platform.current_device_spec = SimpleNamespace(is_pin_supported=True)
        log = ModuleType("lmcache.logging")
        log.init_logger = logging.getLogger
        gds = ModuleType("lmcache.v1.gpu_connector._gds_backends")
        gds.available_backends = lambda: ("cufile",)
        prefetch = ModuleType(
            "lmcache.v1.distributed.storage_controllers.prefetch_policy"
        )
        prefetch.get_registered_prefetch_policies = lambda: ["default"]
        store = ModuleType("lmcache.v1.distributed.storage_controllers.store_policy")
        store.get_registered_store_policies = lambda: ["default"]
        cls.config = ModuleType("l1_config_under_test")
        modules = {
            cls.config.__name__: cls.config,
            "lmcache.v1.distributed.api": api,
            "lmcache.v1.distributed.l2_adapters.config": l2,
            "lmcache.v1.platform": platform,
            "lmcache.logging": log,
            "lmcache.v1.gpu_connector._gds_backends": gds,
            prefetch.__name__: prefetch,
            store.__name__: store,
        }
        for name in list(modules):
            parts = name.split(".")
            for length in range(1, len(parts)):
                parent = ".".join(parts[:length])
                if parent not in modules:
                    modules[parent] = ModuleType(parent)
        for name, module in modules.items():
            parent, _, attr = name.rpartition(".")
            if parent:
                setattr(modules[parent], attr, module)
        cls.modules = modules
        path = Path(__file__).resolve().parents[3] / "lmcache/v1/distributed/config.py"
        with patch.dict(sys.modules, modules):
            # Permit the hardware-free runner to use Python 3.9 as well as the
            # production Python 3.12, without evaluating PEP 604 annotations.
            code = compile(
                path.read_text(), str(path), "exec",
                flags=__future__.annotations.compiler_flag,
            )
            exec(code, cls.config.__dict__)

    def parse(self, *args):
        with patch.dict(sys.modules, self.modules):
            parser = self.config.get_arg_parser()
            parser.add_argument("--shm-name", default="")
            return self.config.parse_args_to_config(parser.parse_args(args))

    def test_cli_preserves_external_arena_configuration(self) -> None:
        config = self.parse(
            "--l1-size-gb", "64", "--eviction-policy", "LRU",
            "--no-l1-use-lazy", "--shm-name", "",
            "--l1-allocator", "mooncake_mmap_huge2m", "--l1-numa-node", "1",
        ).l1_manager_config.memory_config
        self.assertEqual(config.allocator, "mooncake_mmap_huge2m")
        self.assertEqual(config.size_in_bytes, 64 << 30)
        self.assertEqual(config.numa_node, 1)
        self.assertFalse(config.use_lazy)
        self.assertEqual(config.shm_name, "")

    def test_tagged_l1_json_accepts_external_arena(self) -> None:
        config = self.parse(
            "--eviction-policy", "LRU", "--l1-manager",
            '{"type":"DRAM","tag":"cache","size_gb":64,"use_lazy":false,'
            '"allocator":"mooncake_mmap_huge2m_numa","numa_node":2}',
        ).l1_manager_config.memory_config
        self.assertEqual(config.allocator, "mooncake_mmap_huge2m_numa")
        self.assertEqual(config.numa_node, 2)

    def test_external_arena_rejects_conflicting_owners(self) -> None:
        for change in (
            {"use_lazy": True}, {"shm_name": "pool"},
            {"use_hugepages": True}, {"devdax_path": "/dev/dax0.0"},
            {"size_in_bytes": 4097}, {"align_bytes": 3},
            {"numa_node": True}, {"numa_node": -2},
            {"allocator": "unknown"},
        ):
            with self.subTest(change=change):
                values = dict(
                    size_in_bytes=4096, use_lazy=False, shm_name="",
                    allocator="mooncake_mmap_huge2m",
                )
                values.update(change)
                with self.assertRaises(ValueError):
                    self.config.L1MemoryManagerConfig(**values)

    def test_external_cli_does_not_silently_disable_lazy(self) -> None:
        with self.assertRaisesRegex(ValueError, "no-l1-use-lazy"):
            self.parse(
                "--l1-size-gb", "64", "--eviction-policy", "LRU",
                "--l1-allocator", "mooncake_mmap_huge2m",
            )

    def test_default_configuration_still_uses_original_allocator(self) -> None:
        config = self.parse(
            "--l1-size-gb", "1", "--eviction-policy", "LRU",
        ).l1_manager_config.memory_config
        self.assertEqual(config.allocator, "default")
        self.assertTrue(config.use_lazy)

    def test_json_cannot_be_combined_with_external_allocator_cli(self) -> None:
        with self.assertRaisesRegex(ValueError, "legacy L1 flags"):
            self.parse(
                "--eviction-policy", "LRU", "--l1-manager",
                '{"type":"DRAM","tag":"cache","size_gb":1}',
                "--l1-allocator", "mooncake_mmap_huge2m",
            )


if __name__ == "__main__":
    unittest.main()
