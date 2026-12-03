"""Host-side tests of the checkpoint cache, with a local file URL in place of
the bucket."""

import hashlib

import pytest

from atomforge_aimnet2 import cache


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    return tmp_path / "cache"


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.pt"
    path.write_bytes(b"checkpoint bytes")
    return path


def test_cache_dir_follows_the_environment_variable(isolated_cache):
    assert cache.cache_dir() == isolated_cache


def test_cache_dir_default(monkeypatch, tmp_path):
    monkeypatch.delenv(cache.CACHE_DIR_ENV)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cache.cache_dir() == tmp_path / ".atomforge" / "cache" / "aimnet2"


def test_fetch_downloads_once_and_names_the_file_by_its_hash(source):
    sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    path = cache.fetch_checkpoint(source.as_uri(), sha256)
    assert path == cache.checkpoint_path(sha256)
    assert path.read_bytes() == source.read_bytes()
    source.unlink()
    assert cache.fetch_checkpoint(source.as_uri(), sha256) == path


def test_hash_mismatch_is_an_error_and_leaves_nothing(source, isolated_cache):
    with pytest.raises(ValueError, match="not the pinned"):
        cache.fetch_checkpoint(source.as_uri(), "0" * 64)
    assert list(isolated_cache.iterdir()) == []
