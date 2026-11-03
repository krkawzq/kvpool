"""Keeps a serving process's replicas registered with the node's kvpool
daemon.

The daemon keeps a replica registered only while the session that
registered it is open, and streams its registered replicas to subscribed
routers. `ReplicaRegistration` holds that session on a background thread for
the life of the serving process, and when the daemon restarts it opens a new
session and registers the replicas again.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import asdict, dataclass

from kvpool_vllm.client import KvPoolClient, KvPoolError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Replica:
    # vLLM's kv_transfer_config.engine_id of the replica's engine core; its
    # scheduler reports load under the same id.
    engine_id: str
    # Dynamo instance id the frontend routes to.
    instance_id: int
    dp_rank: int
    endpoint: str
    # GPU KV cache capacity of the replica, in tokens.
    gpu_kv_tokens: int


class ReplicaRegistration:
    def __init__(self, socket_path: str, replicas: list[Replica], name: str = "replica-registration", retry_s: float = 1.0):
        self._socket_path = socket_path
        self._replicas = list(replicas)
        self._name = name
        self._retry_s = retry_s
        self._stopped = threading.Event()
        self._registered = threading.Event()
        self._lock = threading.Lock()
        self._client: KvPoolClient | None = None
        self._thread = threading.Thread(target=self._run, name="kvpool-replicas", daemon=True)

    def start(self, wait_s: float = 5.0) -> bool:
        """Starts the session thread and waits up to `wait_s` for the first
        registration. Returns whether it happened; the thread keeps trying
        either way."""
        self._thread.start()
        return self._registered.wait(wait_s)

    def close(self) -> None:
        """Ends the session, which unregisters the replicas."""
        self._stopped.set()
        with self._lock:
            if self._client is not None:
                self._client.interrupt()
        if self._thread.is_alive():
            self._thread.join(timeout=10)

    def _run(self) -> None:
        failing = False
        while not self._stopped.is_set():
            client = None
            try:
                client = KvPoolClient(self._socket_path, name=self._name)
                # This session never touches block data.
                for fd in client.take_pool_fds():
                    os.close(fd)
                for r in self._replicas:
                    client.register_replica(**asdict(r))
                with self._lock:
                    if self._stopped.is_set():
                        break
                    self._client = client
                logger.info(
                    "kvpool: registered %s with the daemon at %s",
                    ", ".join(f"{r.engine_id} (instance {r.instance_id:x}, dp {r.dp_rank})" for r in self._replicas),
                    self._socket_path,
                )
                failing = False
                self._registered.set()
                client.wait_closed()
                if not self._stopped.is_set():
                    logger.warning("kvpool: daemon at %s ended the replica session; registering again", self._socket_path)
            except (OSError, KvPoolError) as e:
                if not failing:
                    logger.warning(
                        "kvpool: cannot register replicas with the daemon at %s (%s); retrying every %.0fs",
                        self._socket_path,
                        e,
                        self._retry_s,
                    )
                    failing = True
            finally:
                with self._lock:
                    self._client = None
                if client is not None:
                    client.close()
            self._stopped.wait(self._retry_s)
