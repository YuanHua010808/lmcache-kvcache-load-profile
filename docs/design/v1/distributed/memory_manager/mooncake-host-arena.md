# External Mooncake Host arenas for MP L1

Ascend allocations from `aclrtMallocHost` are not RDMA-registerable on some
configurations. An opt-in external arena uses the baseline in-process design:
Mooncake allocation, accelerator registration, then L2 RDMA registration.

`L1MemoryManagerConfig.allocator` selects the owner. The L1 factory builds a
`PinnedAllocFree` through `lmcache.v1.mooncake_memory_provider` and injects it
into `MixedMemoryAllocator`. The tensor wraps the supplied address without a
copy. The original platform allocation path remains the default. External
arenas reject lazy allocation, SHM, Device-DAX, platform hugepages, and GDS.
The same fields are accepted by the legacy CLI and tagged DRAM L1 JSON.

The provider dynamically loads Mooncake only when selected. Its callbacks use
the existing Mooncake ABI, including the optional int32 NUMA argument. It does
not register RDMA itself: `L1MemoryDesc` still exposes the complete arena to
`MooncakeStoreL2Adapter`, which owns RDMA registration and its rollback.
The HugeTLB callbacks require Mooncake `USE_NOF=ON` and `USE_HUGEPAGE=ON`.
The latter selects the registered mmap allocator independently of accelerator
transport options. A Host/RDMA build leaves `USE_ASCEND` and
`USE_ASCEND_DIRECT` off; LMCache-Ascend still owns local ACL registration.

On NPU the provider delegates accelerator registration to
`lmcache_ascend.host_memory.HostMemoryRegistrar`. That owner calls
`aclrtHostRegisterV2(PINNED | MAPPED)`, queries `aclrtHostGetDevicePointer`, and
records the actual mapping through the existing native `register_mapping`.
This lets MP kernels resolve object offsets to device addresses without a
staging allocation. The mapped device address is for kernel access; runtime
memory copies must continue to use the Host address.

`StorageManager` closes L2 adapters before L1 managers. After transfers drain,
L2 closes its RDMA registrations; L1 synchronizes the accelerator, unregisters
ACL memory, forgets the native address mapping, then releases the Mooncake
allocation. `forget_mapping` only erases bookkeeping: it must not unregister
ACL a second time. On an ACL cleanup failure the arena and mapping remain
owned and must not be freed; `MixedMemoryAllocator.close()` permits retry.
A provider setup failure follows the same cleanup path, including partial
ACL registration when device-address lookup fails.

Hardware-free tests exercise callback ABI, CLI/JSON validation, non-identical
Host/device addresses, rollback, and failed-unregistration ownership. Hardware
validation additionally needs a compatible CANN/Mooncake build, HugeTLB
capacity, successful RDMA registration, and end-to-end KV store/retrieve.
