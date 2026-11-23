import hashlib

import pytest

from embedwarp.model import registry


def test_a_path_is_returned_as_it_is(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"weights")
    assert registry.get_checkpoint(path) == str(path)


def test_an_unknown_name_is_rejected():
    with pytest.raises(ValueError):
        registry.get_checkpoint("not_a_released_model")


def test_released_weights_in_the_cache_are_not_downloaded(tmp_path, monkeypatch):
    content = b"weights"
    monkeypatch.setenv("EMBEDWARP_CACHEDIR", str(tmp_path))
    monkeypatch.setitem(registry.MODELS, "embedwarp_lm_2d", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(registry, "RELEASE_URL", "https://example.invalid")
    cached = tmp_path / "models" / "embedwarp_lm_2d.pt"
    cached.parent.mkdir()
    cached.write_bytes(content)
    assert registry.get_checkpoint("embedwarp_lm_2d") == str(cached)
