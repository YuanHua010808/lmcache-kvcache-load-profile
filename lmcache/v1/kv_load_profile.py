# SPDX-License-Identifier: Apache-2.0
"""Opt-in host timeline for LMCache MP KV loads."""

import json
import os
from socket import gethostname
from time import monotonic_ns

from lmcache.logging import init_logger

logger = init_logger(__name__)
enabled = os.getenv("VLLM_PREFILL_LATENCY") == "1"
_host = gethostname() if enabled else ""


def mark(stage: str, **fields: object) -> None:
    if enabled:
        record = {
            "stage": stage,
            "ts_ns": monotonic_ns(),
            "host": _host,
            "pid": os.getpid(),
            **fields,
        }
        logger.info("KV_LOAD_PROFILE %s", json.dumps(record, separators=(",", ":")))
