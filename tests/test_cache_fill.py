"""Deterministic cache hand-off and failure cases, without a Redis server."""

from unittest.mock import Mock, patch

import fakeredis
from redis.exceptions import ConnectionError

from src.api.cache import CacheStatus, RedisCache


def _cache() -> RedisCache:
    return RedisCache(fakeredis.FakeRedis(), ttl_seconds=60, lock_seconds=5, retry_after_seconds=30)


def test_another_owner_can_finish_between_the_miss_and_acquiring_the_lock() -> None:
    cache = _cache()
    read = cache.client.get
    compute = Mock(return_value="redundant")

    def read_then_fill(key: str) -> bytes | None:
        previous = read(key)
        if previous is None:
            # The first owner finishes after our GET but before we acquire its lock.
            cache.client.set(key, "finished", ex=60)
        return previous

    with patch.object(cache.client, "get", side_effect=read_then_fill):
        assert cache.get_or_compute("sample", compute) == ("finished", CacheStatus.HIT)

    compute.assert_not_called()
    assert read("sample") == b"finished"
    assert read("lock:sample") is None


def test_failed_cache_write_preserves_the_computed_answer_and_reports_bypass() -> None:
    cache = _cache()
    write = cache.client.set
    compute = Mock(return_value="answer")

    def fail_value_write(key: str, *args, **kwargs):
        if key == "sample":
            raise ConnectionError("simulated write failure")
        return write(key, *args, **kwargs)

    with patch.object(cache.client, "set", side_effect=fail_value_write):
        assert cache.get_or_compute("sample", compute) == ("answer", CacheStatus.BYPASS)

    compute.assert_called_once_with()
    assert not cache.available()
    assert cache.client.get("sample") is None
    assert cache.client.get("lock:sample") is None


def test_failed_second_read_computes_once_and_releases_the_lock() -> None:
    cache = _cache()
    compute = Mock(return_value="answer")

    with patch.object(cache.client, "get", side_effect=[None, ConnectionError("read failed")]):
        assert cache.get_or_compute("sample", compute) == ("answer", CacheStatus.BYPASS)

    compute.assert_called_once_with()
    assert not cache.available()
    assert cache.client.get("sample") is None
    assert cache.client.get("lock:sample") is None
