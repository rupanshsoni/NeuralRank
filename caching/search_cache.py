"""
NeuralRank — Search Result Cache

Provides a unified caching interface with pluggable backends (Redis or
in-memory) for both search results and embedding vectors.  Supports
TTL-based expiration and LRU eviction.
"""

import logging
import json
import hashlib
from typing import Optional, Dict, Any
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class SearchCache:
    """
    Cache layer that stores serialized search results and embedding
    vectors with configurable TTL and automatic eviction.
    """

    def __init__(self, config: dict):
        self.config = config
        self.cache_config = config["caching"]
        self.cache_type = self.cache_config.get("type", "memory")
        self.ttl = self.cache_config.get("ttl_seconds", 300)
        self.max_size = self.cache_config.get("max_size_mb", 512)

        if self.cache_type == "redis":
            self._client = self._init_redis()
        else:
            self._cache: Dict[str, tuple] = {}

    def _init_redis(self):
        """Connect to the configured Redis instance."""
        import redis
        return redis.Redis(
            host=self.cache_config.get("host", "localhost"),
            port=self.cache_config.get("port", 6379),
            decode_responses=True,
        )

    def _make_key(self, query: str, top_k: int, page: int, user_id: str = "") -> str:
        """Produce a deterministic cache key for the given request parameters."""
        raw = f"{query}:{top_k}:{page}:{user_id}"
        return f"nr:{hashlib.md5(raw.encode()).hexdigest()}"

    def get(self, query: str, top_k: int, page: int = 1, user_id: str = "") -> Optional[Dict]:
        """Look up a cached result. Returns None on cache miss."""
        key = self._make_key(query, top_k, page, user_id)

        if self.cache_type == "redis":
            data = self._client.get(key)
            if data:
                logger.debug(f"Cache HIT: {key}")
                return json.loads(data)
        else:
            if key in self._cache:
                data, expiry = self._cache[key]
                if datetime.now() < expiry:
                    logger.debug(f"Cache HIT: {key}")
                    return data
                else:
                    del self._cache[key]

        logger.debug(f"Cache MISS: {key}")
        return None

    def set(self, query: str, top_k: int, page: int, data: Dict, user_id: str = ""):
        """Store a search result in the cache with TTL expiration."""
        if not self.cache_config.get("cache_result", True):
            return

        key = self._make_key(query, top_k, page, user_id)
        expiry = datetime.now() + timedelta(seconds=self.ttl)

        if self.cache_type == "redis":
            self._client.setex(key, self.ttl, json.dumps(data))
        else:
            self._cache[key] = (data, expiry)
            self._evict_if_needed()

    def invalidate(self, query: Optional[str] = None):
        """Invalidate cached entries — all entries or those matching a query."""
        if query:
            key_pattern = f"nr:{hashlib.md5(query.encode()).hexdigest()}"
            if self.cache_type == "redis":
                for key in self._client.scan_iter(f"{key_pattern}*"):
                    self._client.delete(key)
            else:
                self._cache = {k: v for k, v in self._cache.items() if key_pattern not in k}
        else:
            if self.cache_type == "redis":
                for key in self._client.scan_iter("nr:*"):
                    self._client.delete(key)
            else:
                self._cache.clear()

    def get_embedding(self, text: str) -> Optional[list]:
        """Retrieve a cached embedding vector by text key."""
        if not self.cache_config.get("cache_embeddings", True):
            return None
        key = f"emb:{hashlib.md5(text.encode()).hexdigest()}"
        if self.cache_type == "redis":
            data = self._client.get(key)
            return json.loads(data) if data else None
        return None

    def set_embedding(self, text: str, embedding: list):
        """Cache an embedding vector with extended TTL."""
        if not self.cache_config.get("cache_embeddings", True):
            return
        key = f"emb:{hashlib.md5(text.encode()).hexdigest()}"
        if self.cache_type == "redis":
            self._client.setex(key, self.ttl * 24, json.dumps(embedding))

    def get_stats(self) -> Dict:
        """Return cache utilization statistics."""
        if self.cache_type == "redis":
            info = self._client.info()
            return {
                "type": "redis",
                "used_memory_mb": info.get("used_memory", 0) / 1024 / 1024,
                "hits": info.get("keyspace_hits", 0),
                "misses": info.get("keyspace_misses", 0),
            }
        return {
            "type": "memory",
            "entries": len(self._cache),
            "max_entries": int(self.max_size * 1024 * 1024 / 4096),
        }

    def _evict_if_needed(self):
        """Evict the oldest 25% of entries when the cache exceeds capacity."""
        if len(self._cache) > self.max_size * 1024 * 1024 / 4096:
            sorted_items = sorted(
                self._cache.items(),
                key=lambda x: x[1][1],
            )
            to_remove = len(self._cache) // 4
            for key, _ in sorted_items[:to_remove]:
                del self._cache[key]
