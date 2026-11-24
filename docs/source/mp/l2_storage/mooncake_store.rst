Mooncake Store
==============

An L2 adapter backed by the native C++ Mooncake Store connector.  Uses
`Mooncake <https://github.com/kvcache-ai/Mooncake>`_ for high-performance
distributed KV cache storage with RDMA support.

When Mooncake is configured with ``"protocol": "rdma"``, LMCache must also
have a valid contiguous L1 memory region available.  The distributed storage
manager passes this L1 memory descriptor to the adapter factory automatically
in MP mode.  If the descriptor is missing or invalid, adapter creation fails
with ``ValueError`` instead of silently falling back to a non-RDMA path.

**Prerequisites -- Building with Mooncake support:**

The Mooncake extension is **not** built by default.  You must explicitly
enable it:

.. code-block:: bash

    BUILD_MOONCAKE=1 pip install -e . --verbose

The ``BUILD_MOONCAKE`` environment variable controls compilation:

- ``BUILD_MOONCAKE=1``: Enable the Mooncake C++ extension.
- ``BUILD_MOONCAKE=0``: Force disable (highest priority), even if
  ``MOONCAKE_INCLUDE_DIR`` is set.
- **Not set**: Falls back to checking ``MOONCAKE_INCLUDE_DIR`` for
  backward compatibility.  If ``MOONCAKE_INCLUDE_DIR`` is also unset,
  the extension is skipped.

If the Mooncake headers are not installed in the system include path
(e.g., ``/usr/local/include``), you must point to them explicitly:

.. code-block:: bash

    BUILD_MOONCAKE=1 \
    MOONCAKE_INCLUDE_DIR=/path/to/mooncake/include \
    MOONCAKE_LIB_DIR=/path/to/mooncake/lib \
    pip install -e . --verbose

**LMCache-specific fields:**

- ``num_workers``: Number of C++ worker threads for the shared pool
  (default ``4``, must be > 0).

- ``per_op_workers`` (``dict[str, int]``, optional): A dict mapping lane keys
  to dedicated worker thread counts.  Supported keys:

  - ``"lookup"`` — threads for ``EXISTS`` operations.
  - ``"retrieve"`` — threads for ``GET`` / load operations.
  - ``"store"`` — threads for ``SET`` / put operations.
  - ``"delete"`` — threads for ``DELETE`` operations.

  Operations whose lane key is **not** present in the dict use the
  shared ``num_workers`` pool.  There is no requirement to set all
  keys — you can configure only the lanes that need dedicated pools.

- ``replica_num``: Number of in-memory replicas requested per stored object
  (default ``1``, must be >= 0).

- ``nof_replica_num``: Number of NoF SSD replicas requested per stored object
  (default ``0``, must be >= 0). At least one of ``replica_num`` and
  ``nof_replica_num`` must be greater than zero. Set ``replica_num`` to ``0``
  to request NoF-only storage, or ``nof_replica_num`` to ``0`` to request
  memory-only replication.

**Mooncake fields:**

All other keys in the JSON config (except ``type``, ``num_workers``,
``per_op_workers``, ``replica_num``, ``nof_replica_num``, and ``eviction``)
are forwarded **as-is** to Mooncake's
``setup_internal(ConfigDict)``.  Refer to the
`Mooncake documentation <https://github.com/kvcache-ai/Mooncake>`_
for available setup keys (e.g., ``local_hostname``,
``metadata_server``, ``master_server_addr``, ``protocol``,
``rdma_devices``, ``global_segment_size``).

**Configuration example:**

.. code-block:: bash

    # Shared pool (default)
    --l2-adapter '{
      "type": "mooncake_store",
      "num_workers": 4,
      "replica_num": 1,
      "nof_replica_num": 1,
      "local_hostname": "node01",
      "metadata_server": "http://localhost:8080/metadata",
      "master_server_addr": "localhost:50051",
      "protocol": "tcp",
      "local_buffer_size": "3221225472",
      "global_segment_size": "3221225472"
    }'

    # Per-operation pools (GET-heavy workload)
    --l2-adapter '{
      "type": "mooncake_store",
      "per_op_workers": {
        "lookup": 2,
        "retrieve": 16,
        "store": 4
      },
      "local_hostname": "node01",
      "metadata_server": "http://localhost:8080/metadata",
      "master_server_addr": "localhost:50051",
      "protocol": "tcp"
    }'

For full Mooncake setup instructions (master service, metadata server,
etc.), see `Mooncake <https://github.com/kvcache-ai/Mooncake>`_ .

**RDMA notes:**

- ``protocol: "rdma"`` requires a valid LMCache L1 memory descriptor.
- When using ``protocol: "rdma"``, it is recommended to disable lazy L1
  allocation with ``--no-l1-use-lazy`` so the L1 buffer is fully allocated
  before Mooncake registers it.
- ``protocol: "tcp"`` does not require L1 preregistration.
- If Mooncake RDMA initialization fails at adapter creation time, verify that
  LMCache L1 memory is enabled and that the descriptor has a non-zero pointer
  and size.

External Mooncake L1 arenas on Ascend
------------------------------------

Use an external Mooncake Host-memory allocator when the default Ascend
``aclrtMallocHost`` allocation cannot be registered with the RDMA NIC.
The arena is allocated through Mooncake, pinned and mapped using
``aclrtHostRegisterV2``, and then preregistered for RDMA by the L2 adapter.
LMCache-Ascend queries ``aclrtHostGetDevicePointer`` and publishes the device
address to the MP block-transfer ops; Host and device addresses need not match.

Rebuild/install both LMCache and LMCache-Ascend from the matching source trees.
The Ascend native extension must provide ``forget_mapping``. CANN must export
``aclrtHostRegisterV2``, ``aclrtHostGetDevicePointer``, and
``aclrtHostUnregister``.

The Mooncake HugeTLB callbacks require ``USE_NOF=ON`` and
``USE_HUGEPAGE=ON``. Leave ``USE_ASCEND`` and ``USE_ASCEND_DIRECT`` disabled
for a Host-memory/RDMA deployment. The callbacks initialize SPDK and register
external memory with SPDK, even when the L2 protocol is RDMA. Reserve enough
2 MiB HugeTLB pages on the chosen NUMA nodes for the L1 arena, SPDK, and other
users. The allocator does not fall back to ordinary pages.

.. code-block:: bash

    lmcache server \
      --host 0.0.0.0 --port 6555 --http-port 8081 \
      --supported-transfer-mode lmcache_driven \
      --chunk-size 256 --l1-size-gb 64 --eviction-policy LRU \
      --no-l1-use-lazy --shm-name "" \
      --l1-allocator mooncake_mmap_huge2m \
      --l2-adapter '{
        "type": "mooncake_store",
        "local_hostname": "192.168.49.105",
        "metadata_server": "http://192.168.49.105:8080/metadata",
        "master_server_addr": "192.168.49.105:50051",
        "protocol": "rdma",
        "local_buffer_size": "0",
        "global_segment_size": "5gb"
      }'

``--l1-allocator`` accepts:

- ``default``: Existing allocation behavior (the default).
- ``mooncake_mmap_huge2m``: A HugeTLB arena, optionally placed using
  ``--l1-numa-node N``. The default node value is ``-1``.
- ``mooncake_mmap_huge2m_numa``: A contiguous virtual arena divided across nodes
  in ``MC_NOF_HOST_NUMA_NODES``. A configured NUMA node is rotated to the first
  region; ``-1`` preserves the environment's order.
- ``mooncake``: The one-argument Mooncake allocator callback retained for
  baseline compatibility. With ``USE_HUGEPAGE=ON`` this also
  uses the HugeTLB implementation, without an explicit NUMA-node argument.

External arenas require eager allocation and disabled POSIX SHM. They cannot
be combined with ``--l1-use-hugepages``, Device-DAX, or a GDS L1. The existing
``--l1-use-hugepages`` flag selects the platform allocator, not this provider.
For tagged L1 configuration the equivalent fields are:

.. code-block:: json

    {
      "type": "DRAM",
      "tag": "cache",
      "size_gb": 64,
      "use_lazy": false,
      "shm_name": "",
      "allocator": "mooncake_mmap_huge2m",
      "numa_node": -1,
      "eviction": {"eviction_policy": "LRU"}
    }

Use ``--l1-manager`` with this JSON instead of the legacy L1 size/allocator flags.
Wait for server readiness before starting vLLM. Validate an actual L2 write and
subsequent L2 retrieval on Ascend, including output correctness; successful
startup alone does not validate the DMA data path.
